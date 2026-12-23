"""Snapshot storage backends: local directories (atomic writes) and S3/R2 (stdlib SigV4)."""

import hashlib
import hmac
import os
import ssl
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import truststore

from agy_tokens import __version__
from agy_tokens.config import DEFAULT_S3_REGION, S3Config, SyncConfig
from agy_tokens.exceptions import SnapshotError, ValidationError

SNAPSHOT_EXT_PLAIN = ".agy-snapshot.json.gz"
SNAPSHOT_EXT_ENC = ".agy-snapshot.json.gz.enc"
_SNAPSHOT_SUFFIXES: tuple[str, ...] = (SNAPSHOT_EXT_ENC, SNAPSHOT_EXT_PLAIN)
_S3_SCHEME = "s3://"
_DEFAULT_S3_TIMEOUT_SECONDS = 30.0
_DEFAULT_HTTP_PORTS = {"http": 80, "https": 443}
_MAX_LIST_PAGES = 1000
_ERROR_SNIPPET_LEN = 240
_HTTP_NOT_FOUND = 404


@dataclass(frozen=True, slots=True)
class SnapshotObject:
    """Metadata describing one snapshot file stored in a local directory or S3 bucket."""

    key: str
    name: str
    device_id: str
    size_bytes: int | None = None
    last_modified: str | None = None


class SnapshotStore(Protocol):
    """Minimal storage interface shared by local folders, S3/R2, and future remote backends."""

    @property
    def display_target(self) -> str: ...

    def put(self, name: str, data: bytes) -> str: ...

    def list_snapshots(self) -> list[SnapshotObject]: ...

    def get(self, key: str) -> bytes: ...

    def delete_if_exists(self, name: str) -> bool: ...


def snapshot_filename(device_id: str, *, encrypted: bool) -> str:
    """Build the canonical per-device snapshot filename."""
    suffix = SNAPSHOT_EXT_ENC if encrypted else SNAPSHOT_EXT_PLAIN
    return f"{device_id}{suffix}"


def device_id_from_snapshot_name(name: str) -> str | None:
    """Extract the `device_id` from a canonical snapshot filename, or return `None`."""
    for suffix in _SNAPSHOT_SUFFIXES:
        if name.endswith(suffix):
            stem = name[: -len(suffix)]
            if stem and "/" not in stem and "\\" not in stem:
                return stem
    return None


def is_s3_target(target: str) -> bool:
    """Return True if the target string is an `s3://` URI."""
    return target.strip().lower().startswith(_S3_SCHEME)


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """Parse `s3://<bucket>[/<prefix>]` into `(bucket, normalized_prefix)`."""
    raw = uri.strip()
    if not raw.lower().startswith(_S3_SCHEME):
        raise ValidationError(f"Expected an s3:// URI, got: {uri!r}")
    rest = raw[len(_S3_SCHEME) :]
    bucket, _, raw_prefix = rest.partition("/")
    bucket = bucket.strip()
    if not bucket or any(ch.isspace() for ch in bucket):
        raise ValidationError(f"Invalid S3 URI (missing or malformed bucket name): {uri!r}")
    prefix = raw_prefix.strip("/")
    return (bucket, prefix)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write `data` to `path` atomically via a same-directory temporary file and rename."""
    dst = path.expanduser()
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{dst.name}.",
                suffix=".tmp",
                dir=dst.parent,
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(data)
                tmp.flush()
                os.fsync(tmp.fileno())
            tmp_path.replace(dst)
        except BaseException:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
    except OSError as exc:
        raise SnapshotError(f"Failed to write snapshot to {dst}: {exc}") from exc


class LocalDirStore:
    """Snapshot store backed by a local or cloud-synced filesystem directory."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory.expanduser()

    @property
    def display_target(self) -> str:
        return str(self.directory)

    def put(self, name: str, data: bytes) -> str:
        dst = self.directory / name
        write_bytes_atomic(dst, data)
        return str(dst)

    def list_snapshots(self) -> list[SnapshotObject]:
        if not self.directory.exists():
            return []
        if not self.directory.is_dir():
            raise SnapshotError(f"Sync target is not a directory: {self.directory}")
        items: list[SnapshotObject] = []
        for entry in sorted(self.directory.iterdir(), key=lambda p: p.name):
            if not entry.is_file():
                continue
            device_id = device_id_from_snapshot_name(entry.name)
            if device_id is None:
                continue
            stat = entry.stat()
            mtime_iso = datetime.fromtimestamp(stat.st_mtime, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            items.append(
                SnapshotObject(
                    key=entry.name,
                    name=entry.name,
                    device_id=device_id,
                    size_bytes=stat.st_size,
                    last_modified=mtime_iso,
                ),
            )
        items.sort(key=lambda obj: (obj.last_modified or "", obj.name))
        return items

    def get(self, key: str) -> bytes:
        path = self.directory / key
        try:
            return path.read_bytes()
        except OSError as exc:
            raise SnapshotError(f"Failed to read snapshot {path}: {exc}") from exc

    def delete_if_exists(self, name: str) -> bool:
        path = self.directory / name
        if not path.exists() and not path.is_symlink():
            return False
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise SnapshotError(f"Failed to delete snapshot {path}: {exc}") from exc
        return True


def _build_ssl_context() -> ssl.SSLContext:
    """Use native OS trust store unless custom CA environment variables are set."""
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("SSL_CERT_DIR"):
        cafile = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
        capath = os.environ.get("SSL_CERT_DIR")
        return ssl.create_default_context(cafile=cafile, capath=capath)
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def _hmac_sha256(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def _sigv4_signing_key(secret_key: str, date_stamp: str, region: str, service: str = "s3") -> bytes:
    k_date = _hmac_sha256(f"AWS4{secret_key}".encode(), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, service)
    return _hmac_sha256(k_service, "aws4_request")


def _encode_s3_path(path: str) -> str:
    return urllib.parse.quote(path, safe="/-_.~")


def _canonical_query_string(params: dict[str, str]) -> str:
    encoded = [(urllib.parse.quote(k, safe="-_.~"), urllib.parse.quote(v, safe="-_.~")) for k, v in params.items()]
    encoded.sort(key=lambda pair: (pair[0], pair[1]))
    return "&".join(f"{k}={v}" for k, v in encoded)


def _format_host_header(parsed: urllib.parse.SplitResult) -> str:
    hostname = parsed.hostname or ""
    port = parsed.port
    default_port = _DEFAULT_HTTP_PORTS.get(parsed.scheme.lower())
    if port is not None and port != default_port:
        return f"{hostname}:{port}"
    return hostname


def _sign_s3_request(
    *,
    method: str,
    endpoint_url: str,
    path: str,
    query: dict[str, str],
    body: bytes,
    region: str,
    access_key_id: str,
    secret_access_key: str,
    session_token: str | None = None,
    content_type: str | None = None,
    now: datetime | None = None,
) -> tuple[str, dict[str, str]]:
    """Build URL and AWS SigV4 signed headers for an S3-compatible HTTP request."""
    parsed = urllib.parse.urlsplit(endpoint_url)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        raise ValidationError(f"Invalid S3 endpoint URL (must be http:// or https://): {endpoint_url!r}")

    base_path = parsed.path.rstrip("/")
    full_path = f"{base_path}/{path.lstrip('/')}" if path else (base_path or "/")
    canonical_uri = _encode_s3_path(full_path)
    canonical_qs = _canonical_query_string(query)
    host = _format_host_header(parsed)

    dt = (now or datetime.now(UTC)).astimezone(UTC)
    amz_date = dt.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = dt.strftime("%Y%m%d")
    payload_hash = hashlib.sha256(body).hexdigest()

    headers_to_sign: dict[str, str] = {
        "host": host,
        "x-amz-content-sha256": payload_hash,
        "x-amz-date": amz_date,
    }
    if session_token:
        headers_to_sign["x-amz-security-token"] = session_token

    sorted_keys = sorted(headers_to_sign)
    canonical_headers = "".join(f"{k}:{headers_to_sign[k]}\n" for k in sorted_keys)
    signed_headers = ";".join(sorted_keys)

    canonical_request = (
        f"{method}\n{canonical_uri}\n{canonical_qs}\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
    )
    credential_scope = f"{date_stamp}/{region}/s3/aws4_request"
    canonical_hash = hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()
    string_to_sign = f"AWS4-HMAC-SHA256\n{amz_date}\n{credential_scope}\n{canonical_hash}"
    signing_key = _sigv4_signing_key(secret_access_key, date_stamp, region, "s3")
    signature = hmac.new(signing_key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    auth_header = (
        f"AWS4-HMAC-SHA256 Credential={access_key_id}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )

    request_headers: dict[str, str] = {
        "Host": host,
        "X-Amz-Date": amz_date,
        "X-Amz-Content-Sha256": payload_hash,
        "Authorization": auth_header,
        "User-Agent": f"agy-tokens/{__version__}",
    }
    if session_token:
        request_headers["X-Amz-Security-Token"] = session_token
    if content_type is not None:
        request_headers["Content-Type"] = content_type

    url = f"{scheme}://{host}{canonical_uri}"
    if canonical_qs:
        url = f"{url}?{canonical_qs}"
    return (url, request_headers)


def _xml_local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _parse_s3_error_body(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    try:
        root = ET.fromstring(text)  # noqa: S314 — Python expat does not fetch external XML entities.
    except ET.ParseError:
        return " ".join(text.split())[:_ERROR_SNIPPET_LEN]
    code = ""
    message = ""
    for child in root:
        local = _xml_local_tag(child.tag)
        if local == "Code" and child.text:
            code = child.text.strip()
        elif local == "Message" and child.text:
            message = child.text.strip()
    if code and message:
        return f"{code}: {message}"[:_ERROR_SNIPPET_LEN]
    return (code or message or " ".join(text.split()))[:_ERROR_SNIPPET_LEN]


def _parse_list_objects_v2_xml(raw: bytes) -> tuple[list[tuple[str, int | None, str | None]], str | None]:
    try:
        root = ET.fromstring(raw)  # noqa: S314 — Python expat does not fetch external XML entities.
    except ET.ParseError as exc:
        raise SnapshotError(f"Invalid XML returned by S3 ListObjectsV2: {exc}") from exc

    entries: list[tuple[str, int | None, str | None]] = []
    is_truncated = False
    next_token: str | None = None

    for child in root:
        local = _xml_local_tag(child.tag)
        if local == "IsTruncated" and child.text:
            is_truncated = child.text.strip().lower() == "true"
        elif local == "NextContinuationToken" and child.text:
            next_token = child.text.strip() or None
        elif local == "Contents":
            key: str | None = None
            size_bytes: int | None = None
            last_modified: str | None = None
            for elem in child:
                elem_tag = _xml_local_tag(elem.tag)
                elem_text = elem.text.strip() if elem.text else ""
                if elem_tag == "Key" and elem_text:
                    key = elem_text
                elif elem_tag == "Size" and elem_text:
                    try:
                        size_bytes = int(elem_text)
                    except ValueError:
                        size_bytes = None
                elif elem_tag == "LastModified" and elem_text:
                    last_modified = elem_text
            if key is not None:
                entries.append((key, size_bytes, last_modified))

    return (entries, next_token if is_truncated else None)


class S3Store:
    """Universal S3-compatible object store (Cloudflare R2, AWS S3, MinIO, B2, Spaces)."""

    def __init__(
        self,
        *,
        bucket: str,
        prefix: str = "",
        s3_config: S3Config,
        timeout_seconds: float = _DEFAULT_S3_TIMEOUT_SECONDS,
    ) -> None:
        self.bucket = bucket.strip()
        self.prefix = prefix.strip("/")
        self.region = (s3_config.region or DEFAULT_S3_REGION).strip()
        self.timeout_seconds = timeout_seconds

        if s3_config.endpoint:
            self.endpoint = s3_config.endpoint.strip().rstrip("/")
        elif self.region and self.region != "auto":
            self.endpoint = f"https://s3.{self.region}.amazonaws.com"
        else:
            raise ValidationError(
                "S3 endpoint is required when region is 'auto' (e.g. Cloudflare R2: "
                "https://<account-id>.r2.cloudflarestorage.com). "
                "Set `s3.endpoint` in sync.json or `AGY_TOKENS_S3_ENDPOINT`.",
            )

        if not s3_config.access_key_id or not s3_config.secret_access_key:
            raise ValidationError(
                "S3 credentials are missing. Set `s3.access_key_id` and `s3.secret_access_key` "
                "in sync.json or `AGY_TOKENS_S3_ACCESS_KEY_ID` / `AGY_TOKENS_S3_SECRET_ACCESS_KEY`.",
            )
        self._access_key_id = s3_config.access_key_id
        self._secret_access_key = s3_config.secret_access_key
        self._session_token = s3_config.session_token

    @property
    def display_target(self) -> str:
        return f"s3://{self.bucket}/{self.prefix}" if self.prefix else f"s3://{self.bucket}"

    def _object_key(self, name: str) -> str:
        return f"{self.prefix}/{name}" if self.prefix else name

    def _request_optional(
        self,
        method: str,
        *,
        path: str,
        query: dict[str, str] | None = None,
        body: bytes = b"",
        content_type: str | None = None,
        allow_not_found: bool = False,
    ) -> bytes | None:
        url, headers = _sign_s3_request(
            method=method,
            endpoint_url=self.endpoint,
            path=path,
            query=query or {},
            body=body,
            region=self.region,
            access_key_id=self._access_key_id,
            secret_access_key=self._secret_access_key,
            session_token=self._session_token,
            content_type=content_type,
        )
        req = urllib.request.Request(  # noqa: S310 — URL scheme validated as http/https in _sign_s3_request.
            url,
            data=body if method == "PUT" else None,
            headers=headers,
            method=method,
        )
        ssl_ctx = _build_ssl_context() if url.startswith("https://") else None
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds, context=ssl_ctx) as resp:  # noqa: S310
                return resp.read()
        except urllib.error.HTTPError as exc:
            if allow_not_found and exc.code == _HTTP_NOT_FOUND:
                return None
            err_body = exc.read()
            detail = _parse_s3_error_body(err_body)
            suffix = f" ({detail})" if detail else ""
            raise SnapshotError(f"S3 {method} {self.display_target} failed with HTTP {exc.code}{suffix}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SnapshotError(f"S3 {method} {self.display_target} failed: {exc}") from exc

    def _request(
        self,
        method: str,
        *,
        path: str,
        query: dict[str, str] | None = None,
        body: bytes = b"",
        content_type: str | None = None,
    ) -> bytes:
        result = self._request_optional(
            method,
            path=path,
            query=query,
            body=body,
            content_type=content_type,
            allow_not_found=False,
        )
        return result if result is not None else b""

    def put(self, name: str, data: bytes) -> str:
        key = self._object_key(name)
        self._request(
            "PUT",
            path=f"{self.bucket}/{key}",
            body=data,
            content_type="application/octet-stream",
        )
        return f"s3://{self.bucket}/{key}"

    def list_snapshots(self) -> list[SnapshotObject]:
        list_prefix = f"{self.prefix}/" if self.prefix else ""
        continuation_token: str | None = None
        items: list[SnapshotObject] = []

        for _ in range(_MAX_LIST_PAGES):
            query: dict[str, str] = {"list-type": "2"}
            if list_prefix:
                query["prefix"] = list_prefix
            if continuation_token:
                query["continuation-token"] = continuation_token
            raw = self._request("GET", path=self.bucket, query=query)
            page_entries, next_token = _parse_list_objects_v2_xml(raw)
            for key, size_bytes, last_modified in page_entries:
                rel = key[len(list_prefix) :] if list_prefix and key.startswith(list_prefix) else key
                if "/" in rel:
                    continue
                device_id = device_id_from_snapshot_name(rel)
                if device_id is None:
                    continue
                items.append(
                    SnapshotObject(
                        key=key,
                        name=rel,
                        device_id=device_id,
                        size_bytes=size_bytes,
                        last_modified=last_modified,
                    ),
                )
            if not next_token:
                break
            continuation_token = next_token

        items.sort(key=lambda obj: (obj.last_modified or "", obj.name))
        return items

    def get(self, key: str) -> bytes:
        return self._request("GET", path=f"{self.bucket}/{key.lstrip('/')}")

    def delete_if_exists(self, name: str) -> bool:
        key = self._object_key(name)
        path = f"{self.bucket}/{key}"
        if self._request_optional("HEAD", path=path, allow_not_found=True) is None:
            return False
        return self._request_optional("DELETE", path=path, allow_not_found=True) is not None


def open_snapshot_store(sync_config: SyncConfig, *, target_override: str | None = None) -> SnapshotStore:
    """Instantiate either `S3Store` or `LocalDirStore` from resolved sync configuration."""
    target = (target_override.strip() if target_override and target_override.strip() else sync_config.target) or ""
    if not target:
        raise ValidationError(
            "No sync target configured. Pass `--target <dir|s3://bucket/prefix>`, "
            "set `AGY_TOKENS_SYNC_TARGET`, or configure `target` in sync.json.",
        )
    if is_s3_target(target):
        bucket, prefix = parse_s3_uri(target)
        return S3Store(bucket=bucket, prefix=prefix, s3_config=sync_config.s3)
    return LocalDirStore(Path(target))
