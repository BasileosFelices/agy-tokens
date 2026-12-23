"""Transport-agnostic domain exceptions for agy-tokens."""


class DomainError(Exception):
    """Base error raised by storage, parsing, and query layers."""

    default_detail: str = "Application error"

    def __init__(self, detail: str | None = None) -> None:
        self.detail = detail or self.default_detail
        super().__init__(self.detail)


class NotFoundError(DomainError):
    """Raised when a requested conversation or resource does not exist."""

    default_detail = "Resource not found"


class ValidationError(DomainError):
    """Raised on invalid user arguments (dates, timezones, ambiguous prefixes)."""

    default_detail = "Invalid input"


class StorageError(DomainError):
    """Raised when SQLite storage cannot be initialized or queried."""

    default_detail = "Database error"


class PricingError(DomainError):
    """Raised when pricing rates cannot be fetched or parsed."""

    default_detail = "Pricing error"


class QuotaError(DomainError):
    """Raised when live quota usage cannot be fetched or parsed."""

    default_detail = "Quota error"


class SnapshotError(DomainError):
    """Raised when snapshots cannot be exported, encrypted, transferred, or merged."""

    default_detail = "Snapshot error"
