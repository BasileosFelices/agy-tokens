"""Unit and integration tests for quota parsing, persistence, attribution, and unused estimates."""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agy_tokens.config import load_config
from agy_tokens.db import (
    ConversationUpsert,
    QuotaBucketSample,
    acquire_quota_worker_lease,
    claim_quota_refresh_spawn,
    clear_quota_refresh_cooldown,
    is_unscheduled_quota_reset_jump,
    load_quota_poll_status,
    open_db,
    record_quota_poll_failure,
    record_quota_poll_success,
    release_quota_worker_lease,
    upsert_conversation,
    upsert_invocations,
    write_transaction,
)
from agy_tokens.exceptions import QuotaError
from agy_tokens.pricing import PricingCatalog
from agy_tokens.queries import query_quota_burndown, query_quota_cycles, query_quota_overview
from agy_tokens.quota import (
    _detached_spawn_flags,
    classify_model_quota_group,
    fetch_live_quota,
    maybe_spawn_quota_refresh,
    parse_agy_usage_payload,
    refresh_quota,
)
from agy_tokens.transcript import InvocationRecord

_SAMPLE_PAYLOAD = {
    "conversation_id": "",
    "status": "SUCCESS",
    "command": {
        "name": "usage",
        "data": {
            "groups": [
                {
                    "name": "Gemini Models",
                    "description": "Gemini Neon, Gemini Hydrogen",
                    "buckets": [
                        {
                            "id": "gemini-weekly",
                            "name": "Weekly Limit Remaining",
                            "window": "weekly",
                            "remaining_fraction": 0.4,
                            "reset_time": "2026-12-20T12:00:00Z",
                        },
                        {
                            "id": "gemini-5h",
                            "name": "Five Hour Limit Remaining",
                            "window": "5h",
                            "remaining_fraction": 0.9,
                            "reset_time": "2026-12-19T18:00:00Z",
                        },
                    ],
                },
                {
                    "name": "Claude and GPT models",
                    "description": "Claude Opus 5.5, Claude Sonnet 5.5",
                    "buckets": [
                        {
                            "id": "3p-weekly",
                            "name": "Weekly Limit Remaining",
                            "window": "weekly",
                            "remaining_fraction": 0.5,
                            "reset_time": "2026-12-21T00:00:00Z",
                        },
                        {
                            "id": "3p-5h",
                            "name": "Five Hour Limit Remaining",
                            "window": "5h",
                            "remaining_fraction": 1,
                        },
                    ],
                },
            ],
        },
    },
}


def test_parse_agy_usage_payload_handles_active_and_untouched_buckets() -> None:
    samples = parse_agy_usage_payload(_SAMPLE_PAYLOAD)
    assert len(samples) == 4
    by_id = {s.bucket_id: s for s in samples}
    assert by_id["gemini-weekly"].remaining_fraction == pytest.approx(0.4)
    assert by_id["gemini-weekly"].reset_time == "2026-12-20T12:00:00Z"
    assert by_id["3p-5h"].remaining_fraction == 1.0
    assert by_id["3p-5h"].reset_time is None


def test_parse_agy_usage_payload_rejects_invalid_shapes() -> None:
    with pytest.raises(QuotaError):
        parse_agy_usage_payload(["not-a-dict"])
    with pytest.raises(QuotaError):
        parse_agy_usage_payload({"status": "ERROR"})
    with pytest.raises(QuotaError):
        parse_agy_usage_payload({"status": "SUCCESS", "command": {"data": {"groups": []}}})


def test_classify_model_quota_group() -> None:
    assert classify_model_quota_group("gemini-4-neon-high") == "gemini"
    assert classify_model_quota_group("google/gemini-3-1-pro") == "gemini"
    assert classify_model_quota_group("claude-sonnet-5-5-high") == "3p"
    assert classify_model_quota_group("anthropic/claude-opus-5-5") == "3p"
    assert classify_model_quota_group("gpt-5.2") == "3p"
    assert classify_model_quota_group("unknown") is None
    assert classify_model_quota_group("") is None


def test_fetch_live_quota_error_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agy_tokens.quota.resolve_agy_binary", lambda _explicit=None: None)
    with pytest.raises(QuotaError, match="not found"):
        fetch_live_quota()

    monkeypatch.setattr("agy_tokens.quota.resolve_agy_binary", lambda _explicit=None: "/usr/bin/agy")

    def _timeout(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=["agy"], timeout=10)

    monkeypatch.setattr(subprocess, "run", _timeout)
    with pytest.raises(QuotaError, match="timed out"):
        fetch_live_quota()

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="not logged in\n"),
    )
    with pytest.raises(QuotaError, match="not logged in"):
        fetch_live_quota()

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(args=[], returncode=0, stdout="{bad json", stderr=""),
    )
    with pytest.raises(QuotaError, match="Invalid JSON"):
        fetch_live_quota()


def test_quota_persistence_dedup_reset_tolerance_and_failure_tracking(tmp_path: Path) -> None:
    db_path = tmp_path / "usage.db"
    conn = open_db(db_path)
    try:
        s1 = [
            QuotaBucketSample(
                "gemini-weekly", "Gemini Models", "Weekly", "weekly", "desc", 0.70, "2026-12-20T12:00:00Z"
            )
        ]
        with write_transaction(conn):
            cycles, snaps = record_quota_poll_success(conn, s1, sampled_at="2026-12-15T10:00:00Z")
        assert (cycles, snaps) == (1, 1)

        # Within ±60s jitter and <0.0005 delta: reuses same cycle row and skips duplicate snapshot.
        s2 = [
            QuotaBucketSample(
                "gemini-weekly", "Gemini Models", "Weekly", "weekly", "desc", 0.6998, "2026-12-20T12:00:20Z"
            ),
        ]
        with write_transaction(conn):
            cycles, snaps = record_quota_poll_success(conn, s2, sampled_at="2026-12-15T11:00:00Z")
        assert (cycles, snaps) == (1, 0)
        assert conn.execute("SELECT COUNT(*) FROM quota_cycles").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM quota_snapshots").fetchone()[0] == 1

        # Meaningful drop to 0%: inserts snapshot and sets exhausted_at.
        s3 = [
            QuotaBucketSample("gemini-weekly", "Gemini Models", "Weekly", "weekly", "desc", 0.0, "2026-12-20T12:00:00Z")
        ]
        with write_transaction(conn):
            cycles, snaps = record_quota_poll_success(conn, s3, sampled_at="2026-12-18T12:00:00Z")
        assert (cycles, snaps) == (1, 1)
        row = conn.execute("SELECT exhausted_at, sample_count FROM quota_cycles").fetchone()
        assert row["exhausted_at"] == "2026-12-18T12:00:00Z"
        assert row["sample_count"] == 3

        # Failure records warning and increments counter without erasing last_success_at.
        with write_transaction(conn):
            st1 = record_quota_poll_failure(conn, error_message="network offline", attempted_at="2026-12-18T13:00:00Z")
            st2 = record_quota_poll_failure(conn, error_message="still offline", attempted_at="2026-12-18T14:00:00Z")
        assert st1.consecutive_failures == 1
        assert st2.consecutive_failures == 2
        assert st2.last_success_at == "2026-12-18T12:00:00Z"
        assert st2.last_error == "still offline"

        # Next success clears error and resets consecutive failure count.
        with write_transaction(conn):
            record_quota_poll_success(conn, s3, sampled_at="2026-12-18T15:00:00Z")
        cleared = load_quota_poll_status(conn)
        assert cleared.last_error is None
        assert cleared.consecutive_failures == 0
        assert cleared.last_success_at == "2026-12-18T15:00:00Z"
    finally:
        conn.close()


def test_refresh_quota_records_failure_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_config(db_override=tmp_path / "usage.db")

    def _boom(*_a: object, **_kw: object) -> list[QuotaBucketSample]:
        raise QuotaError("agy CLI missing")

    monkeypatch.setattr("agy_tokens.quota.fetch_live_quota", _boom)
    res = refresh_quota(cfg)
    assert res.ok is False
    assert res.warning == "agy CLI missing"

    conn = open_db(cfg.db_path, readonly=True)
    try:
        st = load_quota_poll_status(conn)
        assert st.last_error == "agy CLI missing"
        assert st.consecutive_failures == 1
    finally:
        conn.close()


def test_cycle_attribution_unused_estimates_and_burndown_anchors(tmp_path: Path) -> None:
    db_path = tmp_path / "usage.db"
    pricing = PricingCatalog.bundled()
    conn = open_db(db_path)
    try:
        with write_transaction(conn):
            upsert_conversation(conn, ConversationUpsert(conversation_id="c1"))
            upsert_invocations(
                conn,
                [
                    # Gemini Neon: 1M uncached ($3) + 1M output ($15) = $18, 2M tokens
                    InvocationRecord(
                        "c1", 1, "2026-12-15T10:00:00Z", "PLANNER", "gemini-4-neon-high", 1_000_000, 0, 1_000_000
                    ),
                    # Unknown model inside window should count as unattributed
                    InvocationRecord("c1", 2, "2026-12-15T11:00:00Z", "PLANNER", "unknown", 500_000, 0, 0),
                    # Claude Sonnet 5.5: 1M uncached ($2) = $2
                    InvocationRecord(
                        "c1", 3, "2026-12-15T12:00:00Z", "PLANNER", "claude-sonnet-5-5-high", 1_000_000, 0, 0
                    ),
                ],
            )
            record_quota_poll_success(
                conn,
                [
                    # 40% left (60% used): implied cap = 18 / 0.6 = $30, unused = $12, unused tokens = 2M * (0.4/0.6)
                    QuotaBucketSample(
                        "gemini-weekly", "Gemini Models", "Weekly", "weekly", None, 0.4, "2026-12-20T12:00:00Z"
                    ),
                    # 98% left (2% used < 5% guard): estimates must be None
                    QuotaBucketSample(
                        "3p-weekly", "Claude and GPT models", "Weekly", "weekly", None, 0.98, "2026-12-21T00:00:00Z"
                    ),
                ],
                sampled_at="2026-12-16T12:00:00Z",
            )
            # Flat update extending last_sampled_at without inserting a new snapshot
            record_quota_poll_success(
                conn,
                [
                    QuotaBucketSample(
                        "gemini-weekly", "Gemini Models", "Weekly", "weekly", None, 0.4, "2026-12-20T12:00:00Z"
                    ),
                ],
                sampled_at="2026-12-17T12:00:00Z",
            )

        now_active = datetime(2026, 12, 19, 12, 0, 0, tzinfo=UTC)
        cycles = query_quota_cycles(conn, pricing=pricing, window_type="weekly", now_utc=now_active)
        by_id = {c.bucket_id: c for c in cycles}

        gem = by_id["gemini-weekly"]
        assert gem.status == "active"
        assert gem.time_left_seconds == 86_400
        assert gem.totals.total_tokens == 2_000_000
        assert gem.unattributed_calls == 1
        assert gem.cost.total_usd == pytest.approx(18.0)
        assert gem.implied_capacity_usd == pytest.approx(30.0)
        assert gem.est_unused_usd == pytest.approx(12.0)
        assert gem.est_unused_tokens == round(2_000_000 * (0.4 / 0.6))

        tp = by_id["3p-weekly"]
        assert tp.cost.total_usd == pytest.approx(2.0)
        assert tp.est_unused_usd is None
        assert tp.est_unused_tokens is None
        assert tp.implied_capacity_usd is None

        # Burndown adds start anchor (1.0) and flat tail point (last_sampled_at)
        win_start, points = query_quota_burndown(conn, bucket_id="gemini-weekly", reset_time="2026-12-20T12:00:00Z")
        assert win_start == "2026-12-13T12:00:00Z"
        assert [(p.sampled_at, p.remaining_fraction) for p in points] == [
            ("2026-12-13T12:00:00Z", 1.0),
            ("2026-12-16T12:00:00Z", 0.4),
            ("2026-12-17T12:00:00Z", 0.4),
        ]

        overview = query_quota_overview(conn, pricing=pricing, now_utc=now_active)
        assert overview.active_burndown_key == ("gemini-weekly", "2026-12-20T12:00:00Z")
    finally:
        conn.close()


def test_sqlite_quota_cooldown_and_worker_lease(tmp_path: Path) -> None:
    db_path = tmp_path / "usage.db"
    conn = open_db(db_path)
    try:
        with write_transaction(conn):
            assert claim_quota_refresh_spawn(conn, cooldown_seconds=300, now_ts=1000.0) is True
            # Still inside cooldown.
            assert claim_quota_refresh_spawn(conn, cooldown_seconds=300, now_ts=1100.0) is False
            # Clearing cooldown (e.g., Popen OSError) allows immediate retry.
            clear_quota_refresh_cooldown(conn)
            assert claim_quota_refresh_spawn(conn, cooldown_seconds=300, now_ts=1100.0) is True
            # Worker lease blocks concurrent worker and spawn even if cooldown is 0.
            assert acquire_quota_worker_lease(conn, now_ts=1100.0, lease_seconds=60) is True
            assert acquire_quota_worker_lease(conn, now_ts=1120.0, lease_seconds=60) is False
            assert claim_quota_refresh_spawn(conn, cooldown_seconds=0, now_ts=1120.0) is False
            # Expired lease self-heals after crash.
            assert acquire_quota_worker_lease(conn, now_ts=1161.0, lease_seconds=60) is True
            # Releasing clears lease and refreshes cooldown.
            release_quota_worker_lease(conn, cooldown_seconds=300, now_ts=1200.0)
            assert claim_quota_refresh_spawn(conn, cooldown_seconds=300, now_ts=1499.0) is False
            assert claim_quota_refresh_spawn(conn, cooldown_seconds=300, now_ts=1501.0) is True
    finally:
        conn.close()


def test_maybe_spawn_clears_cooldown_on_popen_oserror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_config(db_override=tmp_path / "usage.db")

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise OSError("exec failed")

    monkeypatch.setattr("agy_tokens.quota.subprocess.Popen", _boom)
    with pytest.raises(OSError, match="exec failed"):
        maybe_spawn_quota_refresh(cfg)

    conn = open_db(cfg.db_path)
    try:
        with write_transaction(conn):
            assert claim_quota_refresh_spawn(conn, cooldown_seconds=300) is True
    finally:
        conn.close()


def test_fetch_live_quota_uses_utf8_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def _fake_run(_cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured.update(kwargs)
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=json.dumps(_SAMPLE_PAYLOAD), stderr="")

    monkeypatch.setattr("agy_tokens.quota.resolve_agy_binary", lambda _explicit=None: "/usr/bin/agy")
    monkeypatch.setattr(subprocess, "run", _fake_run)
    samples = fetch_live_quota()
    assert len(samples) == 4
    assert captured["stdin"] is subprocess.DEVNULL
    assert captured["encoding"] == "utf-8"
    assert captured["errors"] == "replace"


def test_quota_cycle_window_is_half_open(tmp_path: Path) -> None:
    db_path = tmp_path / "usage.db"
    pricing = PricingCatalog.bundled()
    conn = open_db(db_path)
    try:
        with write_transaction(conn):
            upsert_conversation(conn, ConversationUpsert(conversation_id="c1"))
            upsert_invocations(
                conn,
                [
                    # Exactly on reset boundary of cycle 1 == window_start of cycle 2.
                    InvocationRecord(
                        "c1", 1, "2026-12-20T12:00:00Z", "PLANNER", "gemini-4-neon-high", 100_000, 0, 10_000
                    ),
                ],
            )
            record_quota_poll_success(
                conn,
                [
                    QuotaBucketSample(
                        "gemini-weekly", "Gemini Models", "Weekly", "weekly", None, 0.5, "2026-12-20T12:00:00Z"
                    ),
                    QuotaBucketSample(
                        "gemini-weekly", "Gemini Models", "Weekly", "weekly", None, 0.9, "2026-12-27T12:00:00Z"
                    ),
                ],
                sampled_at="2026-12-21T12:00:00Z",
            )
        cycles = {
            c.reset_time: c
            for c in query_quota_cycles(
                conn, pricing=pricing, window_type="weekly", now_utc=datetime(2026, 12, 21, 13, 0, 0, tzinfo=UTC)
            )
        }
        assert cycles["2026-12-20T12:00:00Z"].totals.calls == 0
        assert cycles["2026-12-27T12:00:00Z"].totals.calls == 1
    finally:
        conn.close()


def test_run_background_quota_refresh_records_unexpected_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agy_tokens.quota import run_background_quota_refresh  # noqa: PLC0415

    cfg = load_config(db_override=tmp_path / "usage.db")

    def _boom(_cfg: object) -> object:
        raise RuntimeError("unexpected crash")

    monkeypatch.setattr("agy_tokens.quota.refresh_quota", _boom)
    assert run_background_quota_refresh(cfg) is None

    conn = open_db(cfg.db_path, readonly=True)
    try:
        st = load_quota_poll_status(conn)
        assert st.last_error == "unexpected crash"
        assert st.consecutive_failures == 1
    finally:
        conn.close()


def test_detached_spawn_flags_posix_and_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agy_tokens.quota.sys.platform", "darwin")
    assert _detached_spawn_flags() == (0, True)

    monkeypatch.setattr("agy_tokens.quota.sys.platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    assert _detached_spawn_flags() == (0x200 | 0x08000000, False)


def test_unscheduled_reset_jump_thresholds() -> None:
    # Normal upward backend jitter (<5% and not returning near 100%) must not trigger.
    assert is_unscheduled_quota_reset_jump(0.985, 0.994) is False
    assert is_unscheduled_quota_reset_jump(0.933, 0.938) is False
    assert is_unscheduled_quota_reset_jump(0.975, 0.995) is False
    assert is_unscheduled_quota_reset_jump(0.985, 1.0) is False  # +1.5% < 2.5% even at 100%
    assert is_unscheduled_quota_reset_jump(0.98, 1.0) is False  # +2.0% < 2.5%
    assert is_unscheduled_quota_reset_jump(0.979, 1.0) is False  # +2.1% < 2.5%
    assert is_unscheduled_quota_reset_jump(0.975, 0.999) is False  # +2.4% < 2.5%
    assert is_unscheduled_quota_reset_jump(0.97, 0.9949) is False  # +2.49% < 2.5%
    assert is_unscheduled_quota_reset_jump(0.96, 0.9849) is False  # below 98.5% threshold

    # >= 5% jump always triggers regardless of destination remaining %.
    assert is_unscheduled_quota_reset_jump(0.84, 0.99) is True
    assert is_unscheduled_quota_reset_jump(0.20, 0.70) is True
    assert is_unscheduled_quota_reset_jump(0.80, 0.85) is True

    # >= 2.5% jump when returning near 100% (>= 0.985) triggers.
    assert is_unscheduled_quota_reset_jump(0.975, 1.0) is True
    assert is_unscheduled_quota_reset_jump(0.96, 0.985) is True
    assert is_unscheduled_quota_reset_jump(0.953628, 0.998589) is True  # +4.50% to 99.86%

    # Decreases never trigger.
    assert is_unscheduled_quota_reset_jump(0.90, 0.80) is False


def test_unscheduled_near_full_reset_splits_at_first_post_reset_invocation(tmp_path: Path) -> None:
    db_path = tmp_path / "usage.db"
    pricing = PricingCatalog.bundled()
    conn = open_db(db_path)
    try:
        with write_transaction(conn):
            upsert_conversation(conn, ConversationUpsert(conversation_id="c1"))
            upsert_invocations(
                conn,
                [
                    InvocationRecord(
                        "c1", 1, "2026-12-28T12:33:00Z", "PLANNER", "gemini-4-neon-high", 100_000, 0, 10_000
                    ),
                    # First call after reset drops remaining from 1.0 to 0.9986 (< 0.999) before poll.
                    InvocationRecord(
                        "c1", 2, "2026-12-28T21:36:41Z", "PLANNER", "gemini-4-neon-high", 20_000, 0, 1_000
                    ),
                ],
            )
            reset = "2027-01-02T22:15:23Z"
            for ts, rem in (
                ("2026-12-28T10:25:33Z", 0.9877),
                ("2026-12-28T12:33:07Z", 0.953628),
                ("2026-12-28T21:37:46Z", 0.998589),
                ("2026-12-28T22:08:43Z", 0.973875),
            ):
                record_quota_poll_success(
                    conn,
                    [QuotaBucketSample("gemini-weekly", "Gemini Models", "Weekly", "weekly", None, rem, reset)],
                    sampled_at=ts,
                )

        cycles = query_quota_cycles(
            conn,
            pricing=pricing,
            window_type="weekly",
            now_utc=datetime(2026, 12, 28, 22, 15, 0, tzinfo=UTC),
        )
        assert len(cycles) == 2
        post, pre = cycles
        assert post.status == "active"
        assert post.reset_early is False
        assert post.window_start == "2026-12-28T21:36:41Z"
        assert post.totals.calls == 1

        assert pre.status == "reset_early"
        assert pre.reset_early is True
        assert pre.reset_time == "2026-12-28T21:36:41Z"
        assert pre.totals.calls == 1
        assert pre.implied_capacity_usd is None
        assert pre.est_unused_usd is None
    finally:
        conn.close()


def test_unscheduled_mid_cycle_reset_splits_autonomously_with_inactivity_gap(tmp_path: Path) -> None:
    db_path = tmp_path / "usage.db"
    pricing = PricingCatalog.bundled()
    conn = open_db(db_path)
    try:
        with write_transaction(conn):
            upsert_conversation(conn, ConversationUpsert(conversation_id="c1"))
            upsert_invocations(
                conn,
                [
                    # Pre-reset spend (Gemini Neon: 1M uncached $3 + 1M out $15 = $18)
                    InvocationRecord(
                        "c1", 1, "2026-12-23T22:00:00Z", "PLANNER", "gemini-4-neon-high", 1_000_000, 0, 1_000_000
                    ),
                    # Trailing pre-reset call right after last pre-reset poll (before long sleep gap)
                    InvocationRecord("c1", 2, "2026-12-24T00:40:10Z", "PLANNER", "gemini-4-neon-high", 0, 0, 0),
                    # First post-reset call right before post-reset poll (caused 1.0 -> 0.99)
                    InvocationRecord("c1", 3, "2026-12-24T23:28:35Z", "PLANNER", "gemini-4-neon-high", 0, 0, 0),
                    # Main post-reset spend ($36)
                    InvocationRecord(
                        "c1", 4, "2026-12-25T18:00:00Z", "PLANNER", "gemini-4-neon-high", 2_000_000, 0, 2_000_000
                    ),
                ],
            )
            reset = "2026-12-26T22:15:23Z"
            # Pre-reset burn including small normal upward jitter (+0.88%) that must NOT split.
            for ts, rem in (
                ("2026-12-19T22:16:02Z", 1.0),
                ("2026-12-20T22:42:02Z", 0.985),
                ("2026-12-21T13:43:55Z", 0.9938),  # +0.88% jitter
                ("2026-12-24T00:39:05Z", 0.85),
                # Unscheduled reset occurred in the gap; first post-reset poll reads 99%
                ("2026-12-24T23:28:54Z", 0.99),
                ("2026-12-25T18:26:37Z", 0.70),
            ):
                record_quota_poll_success(
                    conn,
                    [QuotaBucketSample("gemini-weekly", "Gemini Models", "Weekly", "weekly", None, rem, reset)],
                    sampled_at=ts,
                )

        now_active = datetime(2026, 12, 26, 10, 0, 0, tzinfo=UTC)
        cycles = query_quota_cycles(conn, pricing=pricing, window_type="weekly", now_utc=now_active)
        assert len(cycles) == 2

        # Newest-first: active post-reset segment, then early-reset segment.
        post, pre = cycles
        assert post.status == "active"
        assert post.reset_early is False
        assert post.window_start == "2026-12-24T23:28:35Z"
        assert post.reset_time == "2026-12-26T22:15:23Z"
        assert post.totals.calls == 2
        assert post.cost.total_usd == pytest.approx(36.0)
        assert post.last_remaining_fraction == pytest.approx(0.70)
        assert post.implied_capacity_usd == pytest.approx(36.0 / 0.30)

        assert pre.status == "reset_early"
        assert pre.reset_early is True
        assert pre.window_start == "2026-12-19T22:15:23Z"
        assert pre.reset_time == "2026-12-24T23:28:35Z"
        assert pre.totals.calls == 2
        assert pre.cost.total_usd == pytest.approx(18.0)
        assert pre.last_remaining_fraction == pytest.approx(0.85)
        assert pre.implied_capacity_usd == pytest.approx(18.0 / 0.15)

        # Separate autonomous burndowns for both segments.
        post_start, post_pts = query_quota_burndown(conn, bucket_id="gemini-weekly", reset_time=post.reset_time)
        assert post_start == "2026-12-24T23:28:35Z"
        assert [(p.sampled_at, p.remaining_fraction) for p in post_pts] == [
            ("2026-12-24T23:28:35Z", 1.0),
            ("2026-12-24T23:28:54Z", 0.99),
            ("2026-12-25T18:26:37Z", 0.70),
        ]

        pre_start, pre_pts = query_quota_burndown(conn, bucket_id="gemini-weekly", reset_time=pre.reset_time)
        assert pre_start == "2026-12-19T22:15:23Z"
        assert [(p.sampled_at, p.remaining_fraction) for p in pre_pts] == [
            ("2026-12-19T22:15:23Z", 1.0),
            ("2026-12-19T22:16:02Z", 1.0),
            ("2026-12-20T22:42:02Z", 0.985),
            ("2026-12-21T13:43:55Z", 0.9938),
            ("2026-12-24T00:39:05Z", 0.85),
        ]

        # Rich renderer shows the Reset early badge cleanly.
        from rich.console import Console  # noqa: PLC0415

        from agy_tokens.render import render_quota  # noqa: PLC0415

        overview = query_quota_overview(conn, pricing=pricing, now_utc=now_active)
        console = Console(record=True, width=140)
        render_quota(console, overview, tz=UTC, detail=True)
        rendered = console.export_text()
        assert "Reset early" in rendered
    finally:
        conn.close()


def test_unscheduled_reset_to_full_at_two_percent_and_exhaustion_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "usage.db"
    pricing = PricingCatalog.bundled()
    conn = open_db(db_path)
    try:
        with write_transaction(conn):
            upsert_conversation(conn, ConversationUpsert(conversation_id="c1"))
            upsert_invocations(
                conn,
                [
                    InvocationRecord("c1", 1, "2026-12-21T10:00:00Z", "PLANNER", "gemini-4-neon-high", 100_000, 0, 0),
                    InvocationRecord("c1", 2, "2026-12-23T12:00:00Z", "PLANNER", "gemini-4-neon-high", 200_000, 0, 0),
                ],
            )
            reset = "2026-12-26T12:00:00Z"
            # Segment 1 hits 0% -> unscheduled reset -> Segment 2 uses 2.5% -> resets back to 100% -> Segment 3 active
            for ts, rem in (
                ("2026-12-20T12:00:00Z", 0.50),
                ("2026-12-21T12:00:00Z", 0.0),
                # Deduplicated flat poll at 0% before the reset should be preserved as flat tail!
                ("2026-12-22T06:00:00Z", 0.0),
                ("2026-12-22T12:00:00Z", 1.0),
                ("2026-12-23T14:00:00Z", 0.975),
                ("2026-12-24T00:00:00Z", 1.0),  # +2.5% at 100% triggers 2nd split
                ("2026-12-25T12:00:00Z", 0.80),
            ):
                record_quota_poll_success(
                    conn,
                    [QuotaBucketSample("gemini-weekly", "Gemini Models", "Weekly", "weekly", None, rem, reset)],
                    sampled_at=ts,
                )

        # Verify write-path preserved the closing 0% flat tail at 2026-12-22T06:00:00Z.
        snap_times = [
            (str(r["sampled_at"]), float(r["remaining_fraction"]))
            for r in conn.execute("SELECT sampled_at, remaining_fraction FROM quota_snapshots ORDER BY sampled_at, id")
        ]
        assert ("2026-12-22T06:00:00Z", 0.0) in snap_times

        cycles = query_quota_cycles(
            conn,
            pricing=pricing,
            window_type="weekly",
            now_utc=datetime(2026, 12, 26, 0, 0, 0, tzinfo=UTC),
        )
        assert len(cycles) == 3
        seg3, seg2, seg1 = cycles

        # Segment 1 was exhausted before its early reset; exhaustion must not leak to later segments.
        assert seg1.status == "ended_exhausted"
        assert seg1.reset_early is True
        assert seg1.exhausted_at == "2026-12-21T12:00:00Z"
        assert seg1.reset_time == "2026-12-22T12:00:00Z"
        assert seg1.time_left_seconds == 86_400

        # Segment 2 ended early when quota jumped 0.975 -> 1.0 at 2026-12-24T00:00:00Z.
        assert seg2.status == "reset_early"
        assert seg2.reset_early is True
        assert seg2.exhausted_at is None
        assert seg2.window_start == "2026-12-22T12:00:00Z"
        assert seg2.reset_time == "2026-12-24T00:00:00Z"
        assert seg2.totals.calls == 1

        # Segment 3 is clean active cycle with no exhaustion.
        assert seg3.status == "active"
        assert seg3.reset_early is False
        assert seg3.exhausted_at is None
        assert seg3.min_remaining_fraction == pytest.approx(0.80)
        assert seg3.window_start == "2026-12-24T00:00:00Z"
        assert seg3.reset_time == reset
    finally:
        conn.close()
