"""Tests for multi-device snapshot export/merge, AES-256-GCM encryption, sync.json, and S3/R2 storage."""

import gzip
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agy_tokens.cli import app
from agy_tokens.config import S3Config, SyncMode, load_config, load_sync_config, sanitize_device_id
from agy_tokens.db import (
    ConversationUpsert,
    QuotaBucketSample,
    open_db,
    record_quota_poll_success,
    upsert_conversation,
    upsert_invocations,
    upsert_projects,
    write_transaction,
)
from agy_tokens.exceptions import SnapshotError, ValidationError
from agy_tokens.projects import ProjectInfo
from agy_tokens.snapshot import (
    ENCRYPTED_MAGIC,
    decrypt_snapshot_bytes,
    encrypt_snapshot_bytes,
    export_snapshot,
    generate_encryption_key,
    merge_snapshots,
)
from agy_tokens.storage import (
    LocalDirStore,
    S3Store,
    device_id_from_snapshot_name,
    parse_s3_uri,
    snapshot_filename,
)
from agy_tokens.transcript import InvocationRecord

runner = CliRunner()


def _seed_device_db(
    db_path: Path,
    *,
    conv_id: str,
    title: str,
    project_id: str,
    project_name: str,
    workspace_path: str,
    transcript_path: str,
    created_at: str,
    tokens: tuple[int, int, int],
    quota_sampled_at: str,
    quota_remaining: float,
    quota_reset: str,
    subagent_id: str | None = None,
) -> None:
    conn = open_db(db_path)
    try:
        with write_transaction(conn):
            upsert_projects(
                conn,
                {
                    project_id: ProjectInfo(
                        project_id=project_id,
                        name=project_name,
                        workspace_paths=(workspace_path,),
                    ),
                },
            )
            upsert_conversation(
                conn,
                ConversationUpsert(
                    conversation_id=conv_id,
                    root_conversation_id=conv_id,
                    project_id=project_id,
                    project_name=project_name,
                    project_is_authoritative=True,
                    title=title,
                    title_source="api_title",
                    workspace_paths=(workspace_path,),
                    source_app="antigravity",
                    transcript_path=transcript_path,
                    first_seen_at=created_at,
                    last_seen_at=created_at,
                ),
            )
            upsert_invocations(
                conn,
                [
                    InvocationRecord(
                        conversation_id=conv_id,
                        step_index=1,
                        created_at=created_at,
                        step_type="PLANNER_RESPONSE",
                        model="gemini-4-neon-high",
                        uncached_input_tokens=tokens[0],
                        cache_read_tokens=tokens[1],
                        output_tokens=tokens[2],
                    ),
                ],
            )
            if subagent_id is not None:
                upsert_conversation(
                    conn,
                    ConversationUpsert(
                        conversation_id=subagent_id,
                        root_conversation_id=conv_id,
                        parent_conversation_id=conv_id,
                        title="Subagent task",
                        title_source="transcript",
                        source_app="antigravity",
                        first_seen_at=created_at,
                        last_seen_at=created_at,
                    ),
                )
                upsert_invocations(
                    conn,
                    [
                        InvocationRecord(
                            conversation_id=subagent_id,
                            step_index=1,
                            created_at=created_at,
                            step_type="PLANNER_RESPONSE",
                            model="gemini-4-hydrogen-medium",
                            uncached_input_tokens=100,
                            cache_read_tokens=200,
                            output_tokens=50,
                        ),
                    ],
                )
            record_quota_poll_success(
                conn,
                [
                    QuotaBucketSample(
                        bucket_id="gemini-weekly",
                        group_name="Gemini",
                        bucket_name="Weekly",
                        window_type="weekly",
                        models_description="Gemini models",
                        remaining_fraction=quota_remaining,
                        reset_time=quota_reset,
                    ),
                ],
                sampled_at=quota_sampled_at,
            )
    finally:
        conn.close()


def test_sync_config_precedence_and_relative_key_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "data" / "usage.db"
    cfg = load_config(db_override=db_path)
    sync_file = db_path.parent / "sync.json"
    sync_file.parent.mkdir(parents=True, exist_ok=True)
    key_file = sync_file.parent / "sync.key"
    key_file.write_text("file-passphrase\n", encoding="utf-8")

    sync_file.write_text(
        json.dumps(
            {
                "target": "s3://bucket-from-file/snaps",
                "s3": {
                    "endpoint": "https://acct.r2.cloudflarestorage.com",
                    "region": "auto",
                    "access_key_id": "file-ak",
                    "secret_access_key": "file-sk",
                },
                "encryption_key_file": "sync.key",
                "redact_titles": True,
            },
        ),
        encoding="utf-8",
    )

    loaded = load_sync_config(cfg)
    assert loaded.config_exists is True
    assert loaded.target == "s3://bucket-from-file/snaps"
    assert loaded.mode is SyncMode.BIDIRECTIONAL
    assert loaded.s3.endpoint == "https://acct.r2.cloudflarestorage.com"
    assert loaded.s3.region == "auto"
    assert loaded.s3.access_key_id == "file-ak"
    assert loaded.s3.secret_access_key == "file-sk"
    assert loaded.encryption_key is None
    assert loaded.encryption_key_file == key_file.resolve()
    assert loaded.has_encryption_key is True
    assert loaded.redact_titles is True

    # Env vars override sync.json; CLI overrides env vars.
    monkeypatch.setenv("AGY_TOKENS_SYNC_TARGET", "s3://bucket-from-env/p")
    monkeypatch.setenv("AGY_TOKENS_DEVICE_ID", "VPS Server #01!")
    monkeypatch.setenv("AGY_TOKENS_SYNC_KEY", "env-secret")
    monkeypatch.setenv("AGY_TOKENS_REDACT_TITLES", "0")

    overridden = load_sync_config(cfg, target_override="/local/override", device_override="MacBook Pro")
    assert overridden.target == "/local/override"
    assert overridden.device_id == "macbook-pro"
    assert overridden.encryption_key == "env-secret"
    assert overridden.encryption_key_file is None
    assert overridden.redact_titles is False
    assert sanitize_device_id("...") == "unknown-device"


def test_encryption_roundtrip_and_failure_modes() -> None:
    plaintext = gzip.compress(b'{"hello":"world"}')

    # Passphrase mode (scrypt)
    enc_pass = encrypt_snapshot_bytes(plaintext, "correct-horse-battery-staple")
    assert enc_pass.startswith(ENCRYPTED_MAGIC)
    assert decrypt_snapshot_bytes(enc_pass, "correct-horse-battery-staple") == plaintext

    # Raw 256-bit base64 key mode
    raw_key = generate_encryption_key()
    assert raw_key.startswith("base64:")
    enc_raw = encrypt_snapshot_bytes(plaintext, raw_key)
    assert decrypt_snapshot_bytes(enc_raw, raw_key) == plaintext

    # Wrong passphrase fails cleanly
    with pytest.raises(SnapshotError, match="wrong encryption key"):
        decrypt_snapshot_bytes(enc_pass, "wrong-passphrase")

    # Tampered ciphertext fails authentication
    tampered = bytearray(enc_raw)
    tampered[-1] ^= 0x01
    with pytest.raises(SnapshotError, match="wrong encryption key"):
        decrypt_snapshot_bytes(bytes(tampered), raw_key)

    # Tampered AAD header fails authentication
    tampered_hdr = bytearray(enc_raw)
    tampered_hdr[6] ^= 0xFF
    with pytest.raises(SnapshotError, match="wrong encryption key"):
        decrypt_snapshot_bytes(bytes(tampered_hdr), raw_key)

    # Mode mismatch (raw key vs passphrase)
    with pytest.raises(SnapshotError, match="raw `base64:` key"):
        decrypt_snapshot_bytes(enc_raw, "some-passphrase")
    with pytest.raises(SnapshotError, match="passphrase"):
        decrypt_snapshot_bytes(enc_pass, raw_key)

    # Invalid base64 key length
    with pytest.raises(ValidationError, match="32 bytes"):
        encrypt_snapshot_bytes(plaintext, "base64:AAAA")


def _assert_merged_mac_state(db_mac: Path) -> None:
    conn = open_db(db_mac, readonly=True)
    try:
        local_conv = conn.execute(
            "SELECT transcript_path FROM conversations WHERE conversation_id = 'conv-shared'",
        ).fetchone()
        assert local_conv["transcript_path"] == "/Users/alice/.gemini/antigravity/brain/conv-shared/transcript.jsonl"
        remote_conv = conn.execute(
            "SELECT transcript_path FROM conversations WHERE conversation_id = 'conv-vps'",
        ).fetchone()
        assert remote_conv["transcript_path"] is None

        sub_conv = conn.execute(
            "SELECT project_id FROM conversations WHERE conversation_id = 'conv-vps-sub'",
        ).fetchone()
        assert sub_conv["project_id"] == "proj-1"

        proj = conn.execute("SELECT workspace_paths_json FROM projects WHERE project_id = 'proj-1'").fetchone()
        assert json.loads(proj["workspace_paths_json"]) == ["/Users/alice/myapp", "/home/ubuntu/myapp"]

        cycles = conn.execute("SELECT * FROM quota_cycles").fetchall()
        assert len(cycles) == 1
        assert cycles[0]["first_sampled_at"] == "2026-12-20T10:05:00Z"
        assert cycles[0]["last_sampled_at"] == "2026-12-20T12:05:00Z"
        assert cycles[0]["min_remaining_fraction"] == pytest.approx(0.65)
        assert conn.execute("SELECT COUNT(*) FROM quota_snapshots").fetchone()[0] == 2
    finally:
        conn.close()


def test_cross_device_merge_is_idempotent_and_preserves_local_paths(tmp_path: Path) -> None:
    db_mac = tmp_path / "mac" / "usage.db"
    db_vps = tmp_path / "vps" / "usage.db"
    shared_dir = tmp_path / "shared"

    _seed_device_db(
        db_mac,
        conv_id="conv-shared",
        title="Mac title",
        project_id="proj-1",
        project_name="MyApp",
        workspace_path="/Users/alice/myapp",
        transcript_path="/Users/alice/.gemini/antigravity/brain/conv-shared/transcript.jsonl",
        created_at="2026-12-20T10:00:00Z",
        tokens=(1000, 4000, 200),
        quota_sampled_at="2026-12-20T10:05:00Z",
        quota_remaining=0.80,
        quota_reset="2026-12-27T00:00:00Z",
    )
    _seed_device_db(
        db_vps,
        conv_id="conv-vps",
        title="VPS secret prompt",
        project_id="proj-1",
        project_name="MyApp",
        workspace_path="/home/ubuntu/myapp",
        transcript_path="/home/ubuntu/.gemini/antigravity/brain/conv-vps/transcript.jsonl",
        created_at="2026-12-20T12:00:00Z",
        tokens=(2000, 6000, 500),
        quota_sampled_at="2026-12-20T12:05:00Z",
        quota_remaining=0.65,
        # 25 seconds drift — should merge into the same quota cycle!
        quota_reset="2026-12-27T00:00:25Z",
        subagent_id="conv-vps-sub",
    )

    key = generate_encryption_key()
    cfg_mac = load_config(db_override=db_mac)
    cfg_vps = load_config(db_override=db_vps)
    sync_doc = json.dumps({"target": str(shared_dir), "encryption_key": key})
    (db_mac.parent / "sync.json").write_text(sync_doc, encoding="utf-8")
    (db_vps.parent / "sync.json").write_text(sync_doc, encoding="utf-8")
    sync_mac = load_sync_config(cfg_mac, device_override="macbook")
    sync_vps = load_sync_config(cfg_vps, device_override="vps-eu")

    exp_mac = export_snapshot(cfg_mac, sync_mac)
    exp_vps = export_snapshot(cfg_vps, sync_vps)
    assert exp_mac.encrypted
    assert exp_vps.encrypted
    assert Path(exp_mac.destination).name == snapshot_filename("macbook", encrypted=True)
    assert Path(exp_vps.destination).name == snapshot_filename("vps-eu", encrypted=True)

    # Dry-run on Mac sees VPS changes without writing
    dry = merge_snapshots(cfg_mac, sync_mac, dry_run=True)
    assert (dry.dry_run, len(dry.sources_merged), dry.sources_skipped_self) == (True, 1, 1)
    assert (dry.invocations_inserted, dry.conversations_inserted, dry.quota_snapshots_inserted) == (2, 2, 1)

    conn = open_db(db_mac, readonly=True)
    try:
        assert conn.execute("SELECT COUNT(*) FROM invocations").fetchone()[0] == 1
    finally:
        conn.close()

    # Real merge on Mac
    merged = merge_snapshots(cfg_mac, sync_mac)
    assert (merged.invocations_inserted, merged.conversations_inserted, merged.projects_updated) == (2, 2, 1)
    assert (merged.quota_latest_updated, merged.quota_cycles_updated, merged.quota_snapshots_inserted) == (1, 1, 1)

    # Second merge is strictly idempotent (zero changes)
    again = merge_snapshots(cfg_mac, sync_mac)
    assert (
        again.invocations_inserted,
        again.invocations_updated,
        again.conversations_inserted,
        again.conversations_updated,
        again.projects_updated,
        again.quota_latest_updated,
        again.quota_cycles_updated,
        again.quota_snapshots_inserted,
    ) == (0, 0, 0, 0, 0, 0, 0, 0)
    _assert_merged_mac_state(db_mac)


def test_redact_titles_strips_titles_on_export(tmp_path: Path) -> None:
    db_src = tmp_path / "src.db"
    db_dst = tmp_path / "dst.db"
    out_file = tmp_path / "redacted.agy-snapshot.json.gz"

    _seed_device_db(
        db_src,
        conv_id="conv-secret",
        title="Top secret client prompt",
        project_id="proj-1",
        project_name="Client",
        workspace_path=str(tmp_path / "client"),
        transcript_path=str(tmp_path / "t.jsonl"),
        created_at="2026-12-20T10:00:00Z",
        tokens=(100, 200, 50),
        quota_sampled_at="2026-12-20T10:05:00Z",
        quota_remaining=0.9,
        quota_reset="2026-12-27T00:00:00Z",
    )

    cfg_src = load_config(db_override=db_src)
    sync_src = load_sync_config(cfg_src, device_override="laptop", redact_titles_override=True)
    rep = export_snapshot(cfg_src, sync_src, output_path=out_file)
    assert rep.redacted_titles is True
    assert rep.encrypted is False

    raw_doc = json.loads(gzip.decompress(out_file.read_bytes()).decode("utf-8"))
    assert raw_doc["conversations"][0]["title"] is None
    assert raw_doc["conversations"][0]["title_source"] is None

    cfg_dst = load_config(db_override=db_dst)
    sync_dst = load_sync_config(cfg_dst, device_override="desktop")
    merge_rep = merge_snapshots(cfg_dst, sync_dst, sources=[out_file])
    assert merge_rep.invocations_inserted == 1


def test_s3_store_put_paginated_list_and_get_against_local_http_server() -> None:
    """Exercise real S3Store SigV4 HTTP requests against an in-process S3-compatible mock server."""
    objects: dict[str, bytes] = {}
    recorded_auth: list[str] = []

    class FakeS3Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_PUT(self) -> None:
            auth = self.headers.get("Authorization", "")
            recorded_auth.append(auth)
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            parsed = urllib.parse.urlsplit(self.path)
            # Path-style: /<bucket>/<key>
            _, bucket, key = parsed.path.split("/", 2)
            assert bucket == "my-bucket"
            objects[key] = body
            self.send_response(200)
            self.end_headers()

        def do_GET(self) -> None:
            auth = self.headers.get("Authorization", "")
            recorded_auth.append(auth)
            parsed = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            parts = parsed.path.lstrip("/").split("/", 1)
            bucket = parts[0]
            assert bucket == "my-bucket"

            if len(parts) == 1 and qs.get("list-type") == ["2"]:
                prefix = qs.get("prefix", [""])[0]
                token = qs.get("continuation-token", [None])[0]
                matching = sorted(k for k in objects if k.startswith(prefix))
                # Return 1 object per page to test pagination thoroughly
                start = int(token) if token is not None else 0
                page = matching[start : start + 1]
                has_more = start + 1 < len(matching)
                contents_xml = "".join(
                    f"<Contents><Key>{k}</Key><Size>{len(objects[k])}</Size>"
                    f"<LastModified>2026-12-20T12:00:00.000Z</LastModified></Contents>"
                    for k in page
                )
                trunc_xml = (
                    f"<IsTruncated>true</IsTruncated><NextContinuationToken>{start + 1}</NextContinuationToken>"
                    if has_more
                    else "<IsTruncated>false</IsTruncated>"
                )
                xml_body = (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                    f"{trunc_xml}{contents_xml}</ListBucketResult>"
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/xml")
                self.send_header("Content-Length", str(len(xml_body)))
                self.end_headers()
                self.wfile.write(xml_body)
                return

            key = parts[1]
            if key not in objects:
                err_xml = b"<Error><Code>NoSuchKey</Code><Message>Object missing</Message></Error>"
                self.send_response(404)
                self.send_header("Content-Length", str(len(err_xml)))
                self.end_headers()
                self.wfile.write(err_xml)
                return

            payload = objects[key]
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = HTTPServer(("127.0.0.1", 0), FakeS3Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        store = S3Store(
            bucket="my-bucket",
            prefix="snapshots",
            s3_config=S3Config(
                endpoint=f"http://127.0.0.1:{port}",
                region="auto",
                access_key_id="AKIA_TEST",
                secret_access_key="SECRET_TEST",
            ),
        )
        # Put two device snapshots + one unrelated nested file that should be ignored
        uri_a = store.put(snapshot_filename("macbook", encrypted=True), b"data-a")
        uri_b = store.put(snapshot_filename("vps", encrypted=False), b"data-b")
        objects["snapshots/nested/ignored.agy-snapshot.json.gz"] = b"ignore"
        objects["snapshots/notes.txt"] = b"ignore"

        assert uri_a == "s3://my-bucket/snapshots/macbook.agy-snapshot.json.gz.enc"
        assert uri_b == "s3://my-bucket/snapshots/vps.agy-snapshot.json.gz"

        listed = store.list_snapshots()
        assert [obj.device_id for obj in listed] == ["macbook", "vps"]
        assert store.get(listed[0].key) == b"data-a"
        assert store.get(listed[1].key) == b"data-b"

        with pytest.raises(SnapshotError, match=r"HTTP 404.*NoSuchKey"):
            store.get("snapshots/missing.agy-snapshot.json.gz")

        assert all(hdr.startswith("AWS4-HMAC-SHA256 Credential=AKIA_TEST/") for hdr in recorded_auth)
        assert all("/auto/s3/aws4_request" in hdr for hdr in recorded_auth)
    finally:
        server.shutdown()
        server.server_close()


def test_storage_uri_and_filename_helpers(tmp_path: Path) -> None:
    assert parse_s3_uri("s3://my-bucket/foo/bar/") == ("my-bucket", "foo/bar")
    assert parse_s3_uri("s3://my-bucket") == ("my-bucket", "")
    with pytest.raises(ValidationError):
        parse_s3_uri("s3:///missing-bucket")

    assert device_id_from_snapshot_name("macbook.agy-snapshot.json.gz") == "macbook"
    assert device_id_from_snapshot_name("vps-1.agy-snapshot.json.gz.enc") == "vps-1"
    assert device_id_from_snapshot_name("README.md") is None

    local_store = LocalDirStore(tmp_path / "snaps")
    local_store.put("macbook.agy-snapshot.json.gz", b"payload")
    assert len(local_store.list_snapshots()) == 1


def test_cli_export_merge_sync_remote_and_info(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared_dir = tmp_path / "remote-dir"
    db_a = tmp_path / "device-a" / "usage.db"
    db_b = tmp_path / "device-b" / "usage.db"
    brain_b = tmp_path / "device-b" / "brain"
    proj_b = tmp_path / "device-b" / "projects"
    proj_b.mkdir(parents=True)

    # Seed device A DB and export via CLI
    _seed_device_db(
        db_a,
        conv_id="conv-from-a",
        title="Device A work",
        project_id="proj-shared",
        project_name="SharedProj",
        workspace_path="/Users/a/proj",
        transcript_path="/Users/a/t.jsonl",
        created_at="2026-12-21T08:00:00Z",
        tokens=(500, 1500, 100),
        quota_sampled_at="2026-12-21T08:05:00Z",
        quota_remaining=0.75,
        quota_reset="2026-12-28T00:00:00Z",
    )

    sync_json = tmp_path / "shared-sync.json"
    sync_json.write_text(
        json.dumps(
            {
                "target": str(shared_dir),
                "encryption_key": "shared-test-passphrase",
            },
        ),
        encoding="utf-8",
    )

    res_exp = runner.invoke(
        app,
        [
            "snapshot",
            "export",
            "--db",
            str(db_a),
            "--sync-config",
            str(sync_json),
            "--device",
            "device-a",
            "--format",
            "json",
        ],
    )
    assert res_exp.exit_code == 0, res_exp.output
    exp_json = json.loads(res_exp.stdout)
    assert exp_json["device_id"] == "device-a"
    assert exp_json["encrypted"] is True
    assert exp_json["invocations"] == 1

    # Seed device B transcript
    tpath_b = brain_b / "conv-from-b" / ".system_generated" / "logs" / "transcript.jsonl"
    tpath_b.parent.mkdir(parents=True)
    tpath_b.write_text(
        json.dumps(
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-21T09:00:00Z",
                "model": "gemini-4-neon-high",
                "input_tokens": 300,
                "cache_read_tokens": 700,
                "output_tokens": 80,
            },
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AGY_BRAIN_DIRS", str(brain_b))
    monkeypatch.setenv("AGY_PROJECTS_DIR", str(proj_b))

    # Passing --sync-config without --remote must fail (remote sync is strictly opt-in)
    res_bad = runner.invoke(app, ["sync", "--no-api", "--no-quota", "--db", str(db_b), "--sync-config", str(sync_json)])
    assert res_bad.exit_code == 1
    assert "--remote" in res_bad.output

    # Default `sync` stays 100% local (does not pull device-a or push device-b)
    res_local = runner.invoke(app, ["sync", "--no-api", "--no-quota", "--db", str(db_b)])
    assert res_local.exit_code == 0
    assert list(shared_dir.iterdir()) == [shared_dir / "device-a.agy-snapshot.json.gz.enc"]

    # Opt-in `sync --remote --format json` merges device-a and pushes device-b with structured JSON
    res_remote = runner.invoke(
        app,
        [
            "sync",
            "--no-api",
            "--no-quota",
            "--remote",
            "--db",
            str(db_b),
            "--sync-config",
            str(sync_json),
            "--device",
            "device-b",
            "--format",
            "json",
        ],
    )
    assert res_remote.exit_code == 0, res_remote.output
    remote_json = json.loads(res_remote.stdout)
    assert (
        remote_json["sync"]["transcripts_found"],
        remote_json["quota"],
        remote_json["remote_merge"]["totals"]["invocations_inserted"],
        remote_json["remote_export"]["device_id"],
    ) == (1, None, 1, "device-b")
    assert (shared_dir / "device-b.agy-snapshot.json.gz.enc").is_file()

    # `snapshot merge --dry-run --format json` works under `snapshot` subcommand
    res_merge = runner.invoke(
        app,
        [
            "snapshot",
            "merge",
            "--dry-run",
            "--db",
            str(db_b),
            "--sync-config",
            str(sync_json),
            "--device",
            "device-b",
            "--format",
            "json",
        ],
    )
    assert res_merge.exit_code == 0, res_merge.output
    assert json.loads(res_merge.stdout)["dry_run"] is True

    # Device B now has both conversations (1 local + 1 from device A)
    res_sum = runner.invoke(app, ["summary", "--db", str(db_b), "--format", "json"])
    assert res_sum.exit_code == 0
    assert json.loads(res_sum.stdout)["totals"]["calls"] == 2

    # `info --format json` shows sync status + last export/import timestamps without exposing secrets
    res_info = runner.invoke(
        app,
        ["info", "--db", str(db_b), "--sync-config", str(sync_json), "--format", "json"],
    )
    assert res_info.exit_code == 0
    sync_info = json.loads(res_info.stdout)["sync"]
    assert (
        sync_info["configured"],
        sync_info["encrypted"],
        sync_info["last_export_target"],
        sync_info["last_import_target"],
        sync_info["last_import_snapshots"],
    ) == (True, True, str(shared_dir / "device-b.agy-snapshot.json.gz.enc"), str(shared_dir), 1)
    assert sync_info["last_export_at"] is not None
    assert sync_info["last_import_at"] is not None
    assert "shared-test-passphrase" not in res_info.stdout

    # Table output also renders last export and last import cleanly
    res_table = runner.invoke(
        app,
        ["info", "--db", str(db_b), "--sync-config", str(sync_json)],
    )
    assert res_table.exit_code == 0
    assert all(token in res_table.stdout for token in ("last export", "last import", "1 snapshot"))


def test_export_cleans_up_counterpart_when_switching_encryption_mode(tmp_path: Path) -> None:
    db_path = tmp_path / "usage.db"
    shared_dir = tmp_path / "shared"
    _seed_device_db(
        db_path,
        conv_id="conv-mode-switch",
        title="Mode switch test",
        project_id="proj-1",
        project_name="Demo",
        workspace_path=str(tmp_path / "demo"),
        transcript_path=str(tmp_path / "t.jsonl"),
        created_at="2026-12-20T10:00:00Z",
        tokens=(100, 200, 50),
        quota_sampled_at="2026-12-20T10:05:00Z",
        quota_remaining=0.9,
        quota_reset="2026-12-27T00:00:00Z",
    )
    (db_path.parent / "sync.json").write_text(
        json.dumps({"target": str(shared_dir), "encryption_key": generate_encryption_key()}),
        encoding="utf-8",
    )
    cfg = load_config(db_override=db_path)
    sync_cfg = load_sync_config(cfg, device_override="laptop")

    # 1. Start with plaintext export
    rep1 = export_snapshot(cfg, sync_cfg, encrypt=False)
    assert rep1.encrypted is False
    assert rep1.removed_counterpart is None
    assert [p.name for p in shared_dir.iterdir()] == ["laptop.agy-snapshot.json.gz"]

    # 2. Switch to encrypted -> old plaintext file is automatically removed
    rep2 = export_snapshot(cfg, sync_cfg, encrypt=True)
    assert rep2.encrypted is True
    assert rep2.removed_counterpart == "laptop.agy-snapshot.json.gz"
    assert rep2.cleanup_warning is None
    assert [p.name for p in shared_dir.iterdir()] == ["laptop.agy-snapshot.json.gz.enc"]

    # 3. Steady-state encrypted export -> nothing removed
    rep3 = export_snapshot(cfg, sync_cfg, encrypt=True)
    assert rep3.removed_counterpart is None

    # 4. Switch back to plaintext -> old encrypted file is automatically removed
    rep4 = export_snapshot(cfg, sync_cfg, encrypt=False)
    assert rep4.encrypted is False
    assert rep4.removed_counterpart == "laptop.agy-snapshot.json.gz.enc"
    assert [p.name for p in shared_dir.iterdir()] == ["laptop.agy-snapshot.json.gz"]


def test_s3_counterpart_cleanup_and_403_non_fatal_warning(tmp_path: Path) -> None:
    db_path = tmp_path / "usage.db"
    _seed_device_db(
        db_path,
        conv_id="conv-s3-switch",
        title="S3 mode switch",
        project_id="proj-1",
        project_name="Demo",
        workspace_path=str(tmp_path / "demo"),
        transcript_path=str(tmp_path / "t.jsonl"),
        created_at="2026-12-20T10:00:00Z",
        tokens=(100, 200, 50),
        quota_sampled_at="2026-12-20T10:05:00Z",
        quota_remaining=0.9,
        quota_reset="2026-12-27T00:00:00Z",
    )

    objects: dict[str, bytes] = {}
    methods_seen: list[tuple[str, str]] = []
    deny_delete = False

    class CleanupS3Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _extract_key(self) -> str:
            parsed = urllib.parse.urlsplit(self.path)
            _, _bucket, key = parsed.path.split("/", 2)
            return key

        def do_PUT(self) -> None:
            key = self._extract_key()
            methods_seen.append(("PUT", key))
            length = int(self.headers.get("Content-Length", "0"))
            objects[key] = self.rfile.read(length)
            self.send_response(200)
            self.end_headers()

        def do_HEAD(self) -> None:
            key = self._extract_key()
            methods_seen.append(("HEAD", key))
            self.send_response(200 if key in objects else 404)
            self.end_headers()

        def do_DELETE(self) -> None:
            key = self._extract_key()
            methods_seen.append(("DELETE", key))
            if deny_delete:
                body = b"<Error><Code>AccessDenied</Code><Message>Delete forbidden</Message></Error>"
                self.send_response(403)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            objects.pop(key, None)
            self.send_response(204)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), CleanupS3Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        store = S3Store(
            bucket="my-bucket",
            prefix="snapshots",
            s3_config=S3Config(
                endpoint=f"http://127.0.0.1:{port}",
                region="auto",
                access_key_id="AKIA_TEST",
                secret_access_key="SECRET_TEST",
            ),
        )
        (db_path.parent / "sync.json").write_text(
            json.dumps({"encryption_key": generate_encryption_key()}),
            encoding="utf-8",
        )
        cfg = load_config(db_override=db_path)
        sync_cfg = load_sync_config(cfg, device_override="vps")

        # Steady-state plaintext export: HEAD gets 404 -> no DELETE called
        r1 = export_snapshot(cfg, sync_cfg, encrypt=False, store=store)
        assert r1.removed_counterpart is None
        assert not any(m == "DELETE" for m, _ in methods_seen)

        # Switch to encrypted: PUT new .enc first, then HEAD(200) + DELETE old .json.gz
        r2 = export_snapshot(cfg, sync_cfg, encrypt=True, store=store)
        assert r2.removed_counterpart == "vps.agy-snapshot.json.gz"
        assert r2.cleanup_warning is None
        assert list(objects) == ["snapshots/vps.agy-snapshot.json.gz.enc"]

        # Switch back with DELETE denied (403): upload still succeeds and returns a warning
        deny_delete = True
        r3 = export_snapshot(cfg, sync_cfg, encrypt=False, store=store)
        assert r3.removed_counterpart is None
        assert r3.cleanup_warning is not None
        assert "HTTP 403" in r3.cleanup_warning
        assert "snapshots/vps.agy-snapshot.json.gz" in objects
    finally:
        server.shutdown()
        server.server_close()


def test_remote_sync_tracks_last_export_and_import_respecting_dry_run(tmp_path: Path) -> None:
    db_a = tmp_path / "a.db"
    db_b = tmp_path / "b.db"
    shared_dir = tmp_path / "shared"

    _seed_device_db(
        db_a,
        conv_id="conv-a",
        title="Work A",
        project_id="proj-1",
        project_name="Proj",
        workspace_path=str(tmp_path / "ws"),
        transcript_path=str(tmp_path / "t.jsonl"),
        created_at="2026-12-22T10:00:00Z",
        tokens=(100, 200, 50),
        quota_sampled_at="2026-12-22T10:05:00Z",
        quota_remaining=0.9,
        quota_reset="2026-12-29T00:00:00Z",
    )

    cfg_a = load_config(db_override=db_a)
    sync_a = load_sync_config(cfg_a, target_override=str(shared_dir), device_override="dev-a")
    exp = export_snapshot(cfg_a, sync_a)

    # Device A recorded export, but has never imported
    res_a = runner.invoke(app, ["info", "--db", str(db_a), "--format", "json"])
    assert res_a.exit_code == 0
    sync_info_a = json.loads(res_a.stdout)["sync"]
    assert sync_info_a["last_export_at"] == exp.exported_at
    assert sync_info_a["last_export_target"] == exp.destination
    assert sync_info_a["last_import_at"] is None
    assert sync_info_a["last_import_snapshots"] == 0

    # Dry-run merge on Device B must NOT create DB or record last_import_at
    cfg_b = load_config(db_override=db_b)
    sync_b = load_sync_config(cfg_b, target_override=str(shared_dir), device_override="dev-b")
    dry = merge_snapshots(cfg_b, sync_b, dry_run=True)
    assert len(dry.sources_merged) == 1
    assert not db_b.exists()

    # Real merge on Device B records last_import_at, target, and count
    real = merge_snapshots(cfg_b, sync_b)
    assert len(real.sources_merged) == 1
    res_b = runner.invoke(app, ["info", "--db", str(db_b), "--format", "json"])
    assert res_b.exit_code == 0
    sync_info_b = json.loads(res_b.stdout)["sync"]
    assert sync_info_b["last_export_at"] is None
    assert sync_info_b["last_import_at"] is not None
    assert sync_info_b["last_import_target"] == str(shared_dir)
    assert sync_info_b["last_import_snapshots"] == 1

    # Merging an empty target (no other devices) still updates last_import_at with 0 snapshots
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    merge_snapshots(cfg_b, sync_b, target_override=str(empty_dir))
    res_b2 = runner.invoke(app, ["info", "--db", str(db_b), "--format", "json"])
    assert res_b2.exit_code == 0
    sync_info_b2 = json.loads(res_b2.stdout)["sync"]
    assert sync_info_b2["last_import_target"] == str(empty_dir)
    assert sync_info_b2["last_import_snapshots"] == 0


def test_snapshot_roundtrip_preserves_timings_and_accepts_legacy_v1(tmp_path: Path) -> None:
    db_src = tmp_path / "src.db"
    db_dst = tmp_path / "dst.db"
    snap_new = tmp_path / "new.agy-snapshot.json.gz"
    snap_legacy = tmp_path / "legacy.agy-snapshot.json.gz"

    conn = open_db(db_src)
    try:
        with write_transaction(conn):
            upsert_conversation(conn, ConversationUpsert(conversation_id="conv-t", title="Timed conv"))
            upsert_invocations(
                conn,
                [
                    InvocationRecord(
                        conversation_id="conv-t",
                        step_index=1,
                        created_at="2026-12-20T10:00:00Z",
                        step_type="PLANNER_RESPONSE",
                        model="gemini-4-neon-high",
                        uncached_input_tokens=500,
                        cache_read_tokens=2000,
                        output_tokens=300,
                        model_seconds=18,
                        tool_seconds=4,
                        user_wait_seconds=60,
                        has_heavy_media=True,
                    ),
                ],
            )
    finally:
        conn.close()

    cfg_src = load_config(db_override=db_src)
    sync_src = load_sync_config(cfg_src, device_override="dev-src")
    export_snapshot(cfg_src, sync_src, output_path=snap_new)

    cfg_dst = load_config(db_override=db_dst)
    sync_dst = load_sync_config(cfg_dst, device_override="dev-dst")
    merge_snapshots(cfg_dst, sync_dst, sources=[snap_new])

    # Build a legacy v1 snapshot omitting timing & heavy-media fields and merge it over the timed row.
    raw_doc = json.loads(gzip.decompress(snap_new.read_bytes()).decode("utf-8"))
    for key in ("model_seconds", "tool_seconds", "user_wait_seconds", "has_heavy_media"):
        raw_doc["invocations"][0].pop(key, None)
    snap_legacy.write_bytes(gzip.compress(json.dumps(raw_doc).encode("utf-8")))

    rep = merge_snapshots(cfg_dst, sync_dst, sources=[snap_legacy])
    assert rep.invocations_updated == 0

    conn_dst = open_db(db_dst, readonly=True)
    try:
        row = conn_dst.execute(
            "SELECT model_seconds, tool_seconds, user_wait_seconds, has_heavy_media "
            "FROM invocations WHERE conversation_id = 'conv-t'",
        ).fetchone()
        assert (row["model_seconds"], row["tool_seconds"], row["user_wait_seconds"], row["has_heavy_media"]) == (
            18,
            4,
            60,
            1,
        )
    finally:
        conn_dst.close()


def test_sync_mode_config_parsing_precedence_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "data" / "usage.db"
    cfg = load_config(db_override=db_path)
    sync_file = db_path.parent / "sync.json"
    sync_file.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.delenv("AGY_TOKENS_SYNC_MODE", raising=False)

    # Default when sync.json is missing
    assert load_sync_config(cfg).mode is SyncMode.BIDIRECTIONAL

    # Case-insensitive and whitespace-trimmed parsing from sync.json
    sync_file.write_text(json.dumps({"mode": " Export-Only "}), encoding="utf-8")
    loaded = load_sync_config(cfg)
    assert loaded.mode is SyncMode.EXPORT_ONLY
    assert loaded.mode.allows_export is True
    assert loaded.mode.allows_import is False

    # Env var overrides sync.json (e.g. intentional one-off override)
    monkeypatch.setenv("AGY_TOKENS_SYNC_MODE", "import-only")
    overridden = load_sync_config(cfg)
    assert overridden.mode is SyncMode.IMPORT_ONLY
    assert overridden.mode.allows_export is False
    assert overridden.mode.allows_import is True

    # Invalid env var fails fast
    monkeypatch.setenv("AGY_TOKENS_SYNC_MODE", "push-only")
    with pytest.raises(ValidationError, match="AGY_TOKENS_SYNC_MODE"):
        load_sync_config(cfg)
    monkeypatch.delenv("AGY_TOKENS_SYNC_MODE", raising=False)

    # Invalid mode string and non-string mode in sync.json fail fast
    sync_file.write_text(json.dumps({"mode": "bogus"}), encoding="utf-8")
    with pytest.raises(ValidationError, match="Invalid sync mode"):
        load_sync_config(cfg)

    sync_file.write_text(json.dumps({"mode": True}), encoding="utf-8")
    with pytest.raises(ValidationError, match="expected a string"):
        load_sync_config(cfg)


def _write_minimal_transcript(brain_dir: Path, conv_id: str) -> None:
    tpath = brain_dir / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True)
    tpath.write_text(
        json.dumps(
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-21T09:00:00Z",
                "model": "gemini-4-neon-high",
                "input_tokens": 200,
                "cache_read_tokens": 600,
                "output_tokens": 50,
            },
        )
        + "\n",
        encoding="utf-8",
    )


def test_export_only_mode_blocks_all_merges_and_skips_merge_in_sync_remote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared_dir = tmp_path / "remote-dir"
    db_hub = tmp_path / "hub" / "usage.db"
    db_ext = tmp_path / "ext" / "usage.db"
    brain_ext = tmp_path / "ext" / "brain"
    proj_ext = tmp_path / "ext" / "projects"
    proj_ext.mkdir(parents=True)
    monkeypatch.delenv("AGY_TOKENS_SYNC_MODE", raising=False)

    _seed_device_db(
        db_hub,
        conv_id="conv-hub",
        title="Hub private work",
        project_id="proj-hub",
        project_name="HubProj",
        workspace_path="/Users/hub/proj",
        transcript_path="/Users/hub/t.jsonl",
        created_at="2026-12-21T08:00:00Z",
        tokens=(500, 1500, 100),
        quota_sampled_at="2026-12-21T08:05:00Z",
        quota_remaining=0.8,
        quota_reset="2026-12-28T00:00:00Z",
    )
    cfg_hub = load_config(db_override=db_hub)
    sync_hub = load_sync_config(cfg_hub, target_override=str(shared_dir), device_override="hub")
    export_snapshot(cfg_hub, sync_hub)
    local_file = tmp_path / "hub-local.agy-snapshot.json.gz"
    export_snapshot(cfg_hub, sync_hub, output_path=local_file)

    _write_minimal_transcript(brain_ext, "conv-ext")
    ext_sync_json = db_ext.parent / "sync.json"
    ext_sync_json.parent.mkdir(parents=True, exist_ok=True)
    ext_sync_json.write_text(
        json.dumps({"target": str(shared_dir), "device_id": "external-box", "mode": "export-only"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("AGY_BRAIN_DIRS", str(brain_ext))
    monkeypatch.setenv("AGY_PROJECTS_DIR", str(proj_ext))

    # `sync --remote` skips merge and exports only the external machine's data
    res_sync = runner.invoke(
        app,
        ["sync", "--no-api", "--no-quota", "--remote", "--db", str(db_ext), "--format", "json"],
    )
    assert res_sync.exit_code == 0, res_sync.output
    out = json.loads(res_sync.stdout)
    assert (out["remote_mode"], out["remote_merge"], out["remote_export"]["device_id"]) == (
        "export-only",
        None,
        "external-box",
    )
    assert (shared_dir / "external-box.agy-snapshot.json.gz").is_file()

    res_sync_txt = runner.invoke(app, ["sync", "--no-api", "--no-quota", "--remote", "--db", str(db_ext)])
    assert res_sync_txt.exit_code == 0, res_sync_txt.output
    assert "Skipped remote merge (sync mode: export-only)" in res_sync_txt.output

    # External DB must NOT contain hub's conversation
    conn = open_db(db_ext, readonly=True)
    try:
        assert [r["conversation_id"] for r in conn.execute("SELECT conversation_id FROM conversations")] == ["conv-ext"]
    finally:
        conn.close()

    # `snapshot merge` is blocked for remote target, explicit local file, and --dry-run
    for args in (
        ["snapshot", "merge", "--db", str(db_ext)],
        ["snapshot", "merge", str(local_file), "--db", str(db_ext)],
        ["snapshot", "merge", "--dry-run", "--db", str(db_ext)],
        ["snapshot", "merge", str(local_file), "--dry-run", "--db", str(db_ext)],
    ):
        res_blocked = runner.invoke(app, args)
        assert res_blocked.exit_code == 1
        assert "export-only" in res_blocked.output
        assert "AGY_TOKENS_SYNC_MODE=bidirectional" in res_blocked.output

    # `info` surfaces `export-only` in both JSON and table output
    res_info_json = runner.invoke(app, ["info", "--db", str(db_ext), "--format", "json"])
    assert res_info_json.exit_code == 0
    sync_info = json.loads(res_info_json.stdout)["sync"]
    assert (sync_info["mode"], sync_info["last_import_at"]) == ("export-only", None)
    assert sync_info["last_export_at"] is not None

    res_info_tbl = runner.invoke(app, ["info", "--db", str(db_ext)])
    assert res_info_tbl.exit_code == 0
    assert "export-only" in res_info_tbl.stdout

    # Intentional one-off override via AGY_TOKENS_SYNC_MODE=bidirectional unlocks merge
    monkeypatch.setenv("AGY_TOKENS_SYNC_MODE", "bidirectional")
    res_override = runner.invoke(app, ["snapshot", "merge", "--db", str(db_ext), "--format", "json"])
    assert res_override.exit_code == 0, res_override.output
    assert json.loads(res_override.stdout)["totals"]["invocations_inserted"] == 1


def test_import_only_mode_blocks_all_exports_and_skips_export_in_sync_remote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared_dir = tmp_path / "remote-dir"
    db_src = tmp_path / "src" / "usage.db"
    db_viewer = tmp_path / "viewer" / "usage.db"
    brain_viewer = tmp_path / "viewer" / "brain"
    proj_viewer = tmp_path / "viewer" / "projects"
    proj_viewer.mkdir(parents=True)
    monkeypatch.delenv("AGY_TOKENS_SYNC_MODE", raising=False)

    # Seed source machine and export to shared dir
    _seed_device_db(
        db_src,
        conv_id="conv-src",
        title="Source machine work",
        project_id="proj-src",
        project_name="SrcProj",
        workspace_path="/Users/src/proj",
        transcript_path="/Users/src/t.jsonl",
        created_at="2026-12-21T10:00:00Z",
        tokens=(300, 900, 75),
        quota_sampled_at="2026-12-21T10:05:00Z",
        quota_remaining=0.7,
        quota_reset="2026-12-28T00:00:00Z",
    )
    cfg_src = load_config(db_override=db_src)
    export_snapshot(cfg_src, load_sync_config(cfg_src, target_override=str(shared_dir), device_override="src-box"))

    # Viewer machine configured as import-only
    viewer_sync_json = db_viewer.parent / "sync.json"
    viewer_sync_json.parent.mkdir(parents=True, exist_ok=True)
    viewer_sync_json.write_text(
        json.dumps({"target": str(shared_dir), "device_id": "viewer-box", "mode": "import-only"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("AGY_BRAIN_DIRS", str(brain_viewer))
    monkeypatch.setenv("AGY_PROJECTS_DIR", str(proj_viewer))

    # `sync --remote` merges source snapshot and skips uploading viewer snapshot
    res_sync = runner.invoke(
        app,
        ["sync", "--no-api", "--no-quota", "--remote", "--db", str(db_viewer), "--format", "json"],
    )
    assert res_sync.exit_code == 0, res_sync.output
    out = json.loads(res_sync.stdout)
    assert out["remote_mode"] == "import-only"
    assert out["remote_merge"]["totals"]["invocations_inserted"] == 1
    assert out["remote_export"] is None
    assert [p.name for p in shared_dir.iterdir()] == ["src-box.agy-snapshot.json.gz"]

    # Text mode reports that export was skipped
    res_sync_txt = runner.invoke(app, ["sync", "--no-api", "--no-quota", "--remote", "--db", str(db_viewer)])
    assert res_sync_txt.exit_code == 0, res_sync_txt.output
    assert "Skipped remote export (sync mode: import-only)" in res_sync_txt.output

    # `snapshot export` is blocked for both remote target and explicit `-o` local file
    local_out = tmp_path / "should-not-exist.agy-snapshot.json.gz"
    for args in (
        ["snapshot", "export", "--db", str(db_viewer)],
        ["snapshot", "export", "-o", str(local_out), "--db", str(db_viewer)],
    ):
        res_blocked = runner.invoke(app, args)
        assert res_blocked.exit_code == 1
        assert "import-only" in res_blocked.output
        assert "AGY_TOKENS_SYNC_MODE=bidirectional" in res_blocked.output
    assert not local_out.exists()

    # `info` surfaces `import-only` even when target is omitted in a separate config
    no_target_cfg = tmp_path / "no-target-sync.json"
    no_target_cfg.write_text(json.dumps({"mode": "import-only"}), encoding="utf-8")
    res_info_nt = runner.invoke(app, ["info", "--db", str(db_viewer), "--sync-config", str(no_target_cfg)])
    assert res_info_nt.exit_code == 0
    assert "import-only" in res_info_nt.stdout
