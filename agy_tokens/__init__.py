"""Long-term SQLite token usage tracker and Rich CLI for Google Antigravity."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("agy-tokens")
except PackageNotFoundError:
    __version__ = "0.0.0"
