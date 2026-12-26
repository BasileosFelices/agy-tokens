"""Tests for API pricing resolution, cost math, parsers, cache overrides, and query aggregation."""

import json
import ssl
from datetime import UTC
from pathlib import Path

import pytest
import truststore

from agy_tokens import pricing as pricing_mod
from agy_tokens.db import ConversationUpsert, open_db, upsert_conversation, upsert_invocations, write_transaction
from agy_tokens.exceptions import PricingError
from agy_tokens.pricing import (
    ModelRate,
    PricingCatalog,
    _build_ssl_context,
    _fetch_json,
    load_pricing_catalog,
    normalize_model_key,
    parse_litellm_models,
    parse_openrouter_models,
    update_pricing_cache,
)
from agy_tokens.queries import (
    QueryFilter,
    query_by_conversation,
    query_by_day,
    query_by_model,
    query_by_project,
    query_conversation_detail,
    query_summary,
)
from agy_tokens.transcript import InvocationRecord


def test_normalize_and_resolve_models() -> None:
    catalog = PricingCatalog.bundled()

    assert normalize_model_key("google/gemini-4-neon") == "gemini-4-neon"
    assert normalize_model_key("anthropic/claude-sonnet-5.5") == "claude-sonnet-5-5"
    assert normalize_model_key("vertex_ai/gemini-3.1-pro") == "gemini-3-1-pro"

    assert catalog.resolve("unknown") is None
    assert catalog.resolve("") is None

    neon_high = catalog.resolve("gemini-4-neon-high")
    assert neon_high is not None
    assert neon_high.model_key == "gemini-4-neon"
    neon_xhigh = catalog.resolve("gemini-4-neon-xhigh")
    assert neon_xhigh is not None
    assert neon_xhigh.model_key == "gemini-4-neon"

    hydrogen_tiered = catalog.resolve("gemini-4-hydrogen-tiered-high")
    assert hydrogen_tiered is not None
    assert hydrogen_tiered.model_key == "gemini-4-hydrogen"

    helium_med = catalog.resolve("gemini-helium-medium")
    assert helium_med is not None
    assert helium_med.model_key == "gemini-helium"

    sonnet_low = catalog.resolve("claude-sonnet-5-5-low")
    assert sonnet_low is not None
    assert sonnet_low.model_key == "claude-sonnet-5-5"

    opus_high = catalog.resolve("claude-opus-5-5-high")
    assert opus_high is not None
    assert opus_high.model_key == "claude-opus-5-5"

    # Dated snapshot matches via boundary-delimited longest prefix.
    dated = catalog.resolve("claude-sonnet-5-5-20261001")
    assert dated is not None
    assert dated.model_key == "claude-sonnet-5-5"

    # Longest-prefix disambiguation: flash-lite must NOT match flash.
    flash_lite = catalog.resolve("gemini-3-5-flash-lite-high")
    assert flash_lite is not None
    assert flash_lite.model_key == "gemini-3-5-flash-lite"


def test_cost_estimation_math_and_coverage() -> None:
    catalog = PricingCatalog.bundled()
    # gemini-4-neon: $3.00 / $0.15 / $15.00 per 1M
    c = catalog.estimate_tokens(
        "gemini-4-neon-high",
        calls=2,
        uncached_input=1_000_000,
        cache_read=2_000_000,
        output=500_000,
    )
    assert c.input_usd == pytest.approx(3.0)
    assert c.cache_read_usd == pytest.approx(0.3)
    assert c.output_usd == pytest.approx(7.5)
    assert c.total_usd == pytest.approx(10.8)
    assert c.cost_per_call_usd == pytest.approx(5.4)
    assert c.to_dict()["est_cost_per_call_usd"] == pytest.approx(5.4)
    assert c.priced_calls == 2
    assert c.unpriced_calls == 0
    assert not c.is_partial
    assert not c.is_unpriced

    unp = catalog.estimate_tokens("unknown", calls=3, uncached_input=1000, cache_read=0, output=100)
    assert unp.is_unpriced
    assert unp.cost_per_call_usd is None
    assert unp.to_dict()["est_cost_usd"] is None
    assert unp.to_dict()["est_cost_per_call_usd"] is None
    assert unp.unpriced_calls == 3

    # Mixed priced + unpriced row divides $/call by priced_calls only.
    mixed = pricing_mod.sum_costs([c, unp])
    assert mixed.is_partial
    assert mixed.cost_per_call_usd == pytest.approx(5.4)
    assert mixed.to_dict()["est_cost_per_call_usd"] == pytest.approx(5.4)


def test_parse_openrouter_models_filters_and_normalizes() -> None:
    payload = {
        "data": [
            {
                "id": "google/gemini-4-neon",
                "pricing": {
                    "prompt": "0.000003",
                    "completion": "0.000015",
                    "input_cache_read": "0.00000015",
                },
            },
            {
                "id": "google/gemini-4-neon:batch",
                "pricing": {"prompt": "0.0000015", "completion": "0.0000075"},
            },
            {
                "id": "~google/gemini-helium-latest",
                "pricing": {"prompt": "0.0000015", "completion": "0.0000075"},
            },
            {
                "id": "anthropic/claude-sonnet-5.5",
                "pricing": {
                    "prompt": "0.000002",
                    "completion": "0.00001",
                    "input_cache_read": "0.0000001",
                },
            },
            {
                "id": "openai/gpt-free:free",
                "pricing": {"prompt": "0", "completion": "0"},
            },
            {
                "id": "vendor/ignore-me",
                "pricing": {"prompt": "0.00001", "completion": "0.00002"},
            },
        ],
    }
    rates = parse_openrouter_models(payload)
    assert set(rates) == {"gemini-4-neon", "claude-sonnet-5-5"}
    assert rates["gemini-4-neon"].input_per_1m == 3.0
    assert rates["gemini-4-neon"].cache_read_per_1m == 0.15
    assert rates["gemini-4-neon"].output_per_1m == 15.0
    assert rates["claude-sonnet-5-5"].output_per_1m == 10.0


def test_parse_litellm_models_skips_resellers_and_regional() -> None:
    payload = {
        "gemini-4-neon": {
            "litellm_provider": "gemini",
            "mode": "chat",
            "input_cost_per_token": 3e-6,
            "cache_read_input_token_cost": 1.5e-7,
            "output_cost_per_token": 1.5e-5,
        },
        "databricks/system.ai.gemini-4-neon": {
            "litellm_provider": "databricks",
            "mode": "chat",
            "input_cost_per_token": 3.75e-6,
            "output_cost_per_token": 1.875e-5,
        },
        "apac.anthropic.claude-sonnet-5-5": {
            "litellm_provider": "bedrock_converse",
            "mode": "chat",
            "input_cost_per_token": 2.2e-6,
            "output_cost_per_token": 1.1e-5,
        },
        "claude-sonnet-5-5": {
            "litellm_provider": "anthropic",
            "mode": "chat",
            "input_cost_per_token": 2e-6,
            "cache_read_input_token_cost": 1e-7,
            "output_cost_per_token": 1e-5,
        },
        "gemini/gemini-4-neon:batch": {
            "litellm_provider": "gemini",
            "mode": "chat",
            "input_cost_per_token": 1.5e-6,
            "output_cost_per_token": 7.5e-6,
        },
    }
    rates = parse_litellm_models(payload)
    assert set(rates) == {"gemini-4-neon", "claude-sonnet-5-5"}
    assert rates["gemini-4-neon"].cache_read_per_1m == 0.15
    assert rates["claude-sonnet-5-5"].input_per_1m == 2.0


def test_update_pricing_cache_preserves_overrides_and_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pricing_path = tmp_path / "pricing.json"
    pricing_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": "openrouter",
                "fetched_at": "2026-12-01T00:00:00Z",
                "rates": {
                    "gemini-4-neon": {"input_per_1m": 3.0, "cache_read_per_1m": 0.15, "output_per_1m": 15.0},
                },
                "overrides": {
                    "gemini-4-neon": {"input_per_1m": 2.5, "cache_read_per_1m": 0.1, "output_per_1m": 12.0},
                },
            },
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        pricing_mod,
        "fetch_pricing_rates",
        lambda **_kwargs: {
            "gemini-4-neon": ModelRate("gemini-4-neon", 3.5, 0.175, 17.5, origin="fetched"),
            "gemini-new-model": ModelRate("gemini-new-model", 1.0, 0.05, 5.0, origin="fetched"),
        },
    )

    report = update_pricing_cache(pricing_path, source="openrouter")
    assert report.rates_fetched == 2
    assert report.rates_changed == 2
    assert report.overrides_preserved == 1

    catalog = load_pricing_catalog(pricing_path)
    neon = catalog.resolve("gemini-4-neon-high")
    assert neon is not None
    assert neon.origin == "override"
    assert neon.input_per_1m == 2.5

    new_m = catalog.resolve("gemini-new-model-high")
    assert new_m is not None
    assert new_m.origin == "fetched"
    assert new_m.output_per_1m == 5.0

    # Malformed pricing file raises PricingError loudly.
    bad_path = tmp_path / "bad.json"
    bad_path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(PricingError):
        load_pricing_catalog(bad_path)


def test_multimodel_query_cost_aggregation_is_exact(tmp_path: Path) -> None:
    db_path = tmp_path / "usage.db"
    conn = open_db(db_path)
    try:
        with write_transaction(conn):
            upsert_conversation(
                conn,
                ConversationUpsert(
                    conversation_id="root-1",
                    root_conversation_id="root-1",
                    project_id="proj-a",
                    project_name="Alpha",
                    title="Mixed models",
                ),
            )
            upsert_conversation(
                conn,
                ConversationUpsert(
                    conversation_id="sub-1",
                    root_conversation_id="root-1",
                    parent_conversation_id="root-1",
                    project_id="proj-a",
                    project_name="Alpha",
                    title="Subagent helium",
                ),
            )
            upsert_invocations(
                conn,
                [
                    InvocationRecord(
                        "root-1",
                        1,
                        "2026-12-19T10:00:00Z",
                        "PLANNER_RESPONSE",
                        "gemini-4-neon-high",
                        1_000_000,
                        0,
                        0,
                    ),
                    InvocationRecord(
                        "sub-1",
                        1,
                        "2026-12-19T10:01:00Z",
                        "PLANNER_RESPONSE",
                        "gemini-helium-high",
                        0,
                        1_000_000,
                        200_000,
                    ),
                    InvocationRecord(
                        "root-1",
                        2,
                        "2026-12-19T10:02:00Z",
                        "PLANNER_RESPONSE",
                        "unknown",
                        500_000,
                        0,
                        100_000,
                    ),
                ],
            )

        expected = 3.0 + 1.575
        flt = QueryFilter(tz=UTC)
        summary = query_summary(conn, flt)
        assert summary.cost.total_usd == pytest.approx(expected)
        assert summary.cost.priced_calls == 2
        assert summary.cost.unpriced_calls == 1
        assert summary.cost.is_partial

        days = query_by_day(conn, flt)
        assert len(days) == 1
        assert days[0].cost.total_usd == pytest.approx(expected)
        assert days[0].cost.unpriced_calls == 1

        models = query_by_model(conn, flt)
        by_name = {m.model: m for m in models}
        assert by_name["gemini-4-neon-high"].cost.total_usd == pytest.approx(3.0)
        assert by_name["gemini-helium-high"].cost.total_usd == pytest.approx(1.575)
        assert by_name["unknown"].cost.is_unpriced

        projects = query_by_project(conn, flt)
        assert len(projects) == 1
        assert projects[0].cost.total_usd == pytest.approx(expected)

        convs_rollup = query_by_conversation(conn, flt, rollup_subagents=True)
        assert len(convs_rollup) == 1
        assert convs_rollup[0].cost.total_usd == pytest.approx(expected)

        convs_raw = {c.conversation_id: c for c in query_by_conversation(conn, flt, rollup_subagents=False)}
        assert convs_raw["root-1"].cost.total_usd == pytest.approx(3.0)
        assert convs_raw["sub-1"].cost.total_usd == pytest.approx(1.575)

        detail = query_conversation_detail(conn, "root-1", tz=UTC, rollup_subagents=True)
        assert detail.cost.total_usd == pytest.approx(expected)
        assert detail.by_day[0].cost.total_usd == pytest.approx(expected)
        assert detail.subagents[0].cost.total_usd == pytest.approx(1.575)
    finally:
        conn.close()


def test_build_ssl_context_and_fetch_json_truststore(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "SSL_CERT_DIR"):
        monkeypatch.delenv(var, raising=False)

    ctx = _build_ssl_context()
    assert isinstance(ctx, truststore.SSLContext)

    seen_calls: list[tuple[str | None, str | None]] = []
    sentinel_ctx = object()

    def _fake_default_ctx(*, cafile: str | None = None, capath: str | None = None) -> object:
        seen_calls.append((cafile, capath))
        return sentinel_ctx

    monkeypatch.setattr(ssl, "create_default_context", _fake_default_ctx)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/corp/ca.pem")
    assert _build_ssl_context() is sentinel_ctx
    assert seen_calls[-1] == ("/corp/ca.pem", None)

    monkeypatch.setenv("SSL_CERT_FILE", "/corp/ssl.pem")
    monkeypatch.setenv("SSL_CERT_DIR", "/corp/certs")
    assert _build_ssl_context() is sentinel_ctx
    assert seen_calls[-1] == ("/corp/ssl.pem", "/corp/certs")

    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)

    captured: dict[str, object] = {}

    class _FakeResponse:
        def __enter__(self) -> "_FakeResponse":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"ok": true}'

    def _fake_urlopen(req: object, *, timeout: float, context: object) -> _FakeResponse:
        captured["req"] = req
        captured["timeout"] = timeout
        captured["context"] = context
        return _FakeResponse()

    monkeypatch.setattr("agy_tokens.pricing.urllib.request.urlopen", _fake_urlopen)
    assert _fetch_json("https://example.com/models.json", timeout_seconds=5.0) == {"ok": True}
    assert isinstance(captured["context"], truststore.SSLContext)
    assert captured["timeout"] == 5.0
