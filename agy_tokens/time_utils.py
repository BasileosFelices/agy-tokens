"""UTC and explicit-timezone date utilities (never relying on naive date.today())."""

from datetime import UTC, date, datetime, timedelta, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from agy_tokens.exceptions import ValidationError


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(UTC)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in canonical RFC 3339 format."""
    return format_utc_iso(utc_now())


def format_utc_iso(dt: datetime) -> str:
    """Format a timezone-aware datetime as canonical UTC `YYYY-MM-DDTHH:MM:SSZ`."""
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_timestamp(value: str) -> datetime:
    """Parse an ISO-8601 / RFC 3339 timestamp into a timezone-aware UTC datetime."""
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def resolve_timezone(tz_name: str | None = None) -> tzinfo:
    """Resolve an IANA timezone name, falling back to the machine's local timezone."""
    if tz_name is not None and tz_name.strip():
        cleaned = tz_name.strip()
        try:
            return ZoneInfo(cleaned)
        except ZoneInfoNotFoundError as exc:
            raise ValidationError(f"Unknown IANA timezone: {cleaned!r}") from exc
    local_tz = datetime.now(UTC).astimezone().tzinfo
    return local_tz if local_tz is not None else UTC


def local_today(tz: tzinfo) -> date:
    """Return today's calendar date in the given timezone."""
    return datetime.now(UTC).astimezone(tz).date()


def to_local_date(utc_iso: str, tz: tzinfo) -> date:
    """Convert a UTC ISO timestamp string to its calendar date in `tz`."""
    return parse_utc_timestamp(utc_iso).astimezone(tz).date()


def parse_date_arg(value: str) -> date:
    """Parse a strict `YYYY-MM-DD` date string."""
    cleaned = value.strip()
    try:
        return date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValidationError(f"Invalid date {value!r}; expected YYYY-MM-DD.") from exc


def local_date_bounds_to_utc(
    since: date | None,
    until: date | None,
    tz: tzinfo,
) -> tuple[str | None, str | None]:
    """Convert inclusive local calendar dates into `[start_utc, end_utc_exclusive)` ISO strings."""
    if since is not None and until is not None and since > until:
        raise ValidationError(f"--since ({since.isoformat()}) must not be after --until ({until.isoformat()}).")

    start_utc: str | None = None
    end_utc: str | None = None

    if since is not None:
        start_local = datetime(since.year, since.month, since.day, 0, 0, 0, tzinfo=tz)
        start_utc = format_utc_iso(start_local)
    if until is not None:
        next_day = until + timedelta(days=1)
        end_local = datetime(next_day.year, next_day.month, next_day.day, 0, 0, 0, tzinfo=tz)
        end_utc = format_utc_iso(end_local)

    return start_utc, end_utc
