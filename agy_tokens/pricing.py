"""API pricing catalog, cost estimation, and on-demand rate fetcher."""

import json
import os
import re
import ssl
import tempfile
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import truststore

from agy_tokens import __version__
from agy_tokens.exceptions import PricingError
from agy_tokens.time_utils import utc_now_iso

TOKENS_PER_MILLION = 1_000_000.0
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
LITELLM_PRICES_URL = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
PRICING_SCHEMA_VERSION = 1

PricingSource = Literal["openrouter", "litellm"]
RateOrigin = Literal["bundled", "fetched", "override"]

_DOT_BETWEEN_DIGITS_RE = re.compile(r"(?<=\d)\.(?=\d)")
_EFFORT_SUFFIXES = (
    "-xhigh",
    "-high",
    "-medium",
    "-low",
    "-minimal",
    "-thinking",
    "-tiered",
    "-preview",
    "-latest",
    "-customtools",
)
_OPENROUTER_PREFIXES = ("google/", "anthropic/", "openai/")
_LITELLM_PROVIDERS = frozenset({"gemini", "vertex_ai-language-models", "anthropic", "openai"})
_LITELLM_PREFIXES = frozenset({"gemini", "vertex_ai", "anthropic", "openai"})
_LITELLM_REGIONAL_PREFIXES = ("us.", "eu.", "apac.", "au.", "ca.", "global.")
_LITELLM_ALLOWED_MODES = frozenset({None, "chat", "responses"})
_USD_ROUND_DIGITS = 6

# Standard global pay-as-you-go rates (USD per 1M tokens): (input, cache_read, output).
BUNDLED_RATES: dict[str, tuple[float, float, float]] = {
    "gemini-4-carbon": (4.00, 0.20, 20.00),
    "gemini-4-argon": (4.00, 0.20, 20.00),
    "gemini-4-neon": (3.00, 0.15, 15.00),
    "gemini-4-hydrogen": (1.50, 0.075, 7.50),
    "gemini-helium": (1.50, 0.075, 7.50),
    "gemini-3-8-flash": (0.75, 0.075, 3.75),
    "gemini-3-7-flash": (0.75, 0.075, 3.75),
    "gemini-3-5-flash": (1.50, 0.15, 9.00),
    "gemini-3-5-flash-lite": (0.30, 0.03, 2.50),
    "gemini-3-1-pro": (2.00, 0.20, 12.00),
    "gemini-3-1-flash-lite": (0.25, 0.025, 1.50),
    "gemini-2-5-pro": (1.25, 0.125, 10.00),
    "gemini-2-5-flash": (0.30, 0.03, 2.50),
    "gemini-2-5-flash-lite": (0.10, 0.01, 0.40),
    "claude-opus-5-5": (4.00, 0.20, 20.00),
    "claude-sonnet-5-5": (2.00, 0.10, 10.00),
    "claude-opus-5": (5.00, 0.50, 25.00),
    "claude-sonnet-5": (2.00, 0.20, 10.00),
    "claude-opus-4-8": (5.00, 0.50, 25.00),
    "claude-opus-4-7": (5.00, 0.50, 25.00),
    "claude-sonnet-4-5": (3.00, 0.30, 15.00),
}


@dataclass(frozen=True, slots=True)
class ModelRate:
    """Standard per-1M-token API rate for a canonical model key."""

    model_key: str
    input_per_1m: float
    cache_read_per_1m: float
    output_per_1m: float
    origin: RateOrigin = "bundled"

    def to_dict(self) -> dict[str, object]:
        return {
            "model_key": self.model_key,
            "input_per_1m": self.input_per_1m,
            "cache_read_per_1m": self.cache_read_per_1m,
            "output_per_1m": self.output_per_1m,
            "origin": self.origin,
        }

    def to_cache_entry(self) -> dict[str, float]:
        return {
            "input_per_1m": self.input_per_1m,
            "cache_read_per_1m": self.cache_read_per_1m,
            "output_per_1m": self.output_per_1m,
        }


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    """Estimated API-equivalent cost breakdown in USD with pricing coverage counts."""

    input_usd: float = 0.0
    cache_read_usd: float = 0.0
    output_usd: float = 0.0
    priced_calls: int = 0
    unpriced_calls: int = 0

    @property
    def total_usd(self) -> float:
        return self.input_usd + self.cache_read_usd + self.output_usd

    @property
    def has_priced(self) -> bool:
        return self.priced_calls > 0

    @property
    def is_partial(self) -> bool:
        return self.priced_calls > 0 and self.unpriced_calls > 0

    @property
    def is_unpriced(self) -> bool:
        return self.priced_calls == 0 and self.unpriced_calls > 0

    @property
    def cost_per_call_usd(self) -> float | None:
        return (self.total_usd / self.priced_calls) if self.priced_calls > 0 else None

    def to_dict(self) -> dict[str, float | int | None]:
        if self.has_priced:
            per_call = self.cost_per_call_usd
            return {
                "est_cost_usd": round(self.total_usd, _USD_ROUND_DIGITS),
                "est_input_cost_usd": round(self.input_usd, _USD_ROUND_DIGITS),
                "est_cache_cost_usd": round(self.cache_read_usd, _USD_ROUND_DIGITS),
                "est_output_cost_usd": round(self.output_usd, _USD_ROUND_DIGITS),
                "est_cost_per_call_usd": round(per_call, _USD_ROUND_DIGITS) if per_call is not None else None,
                "priced_calls": self.priced_calls,
                "unpriced_calls": self.unpriced_calls,
            }
        return {
            "est_cost_usd": None,
            "est_input_cost_usd": None,
            "est_cache_cost_usd": None,
            "est_output_cost_usd": None,
            "est_cost_per_call_usd": None,
            "priced_calls": self.priced_calls,
            "unpriced_calls": self.unpriced_calls,
        }


def sum_costs(items: Sequence[CostBreakdown]) -> CostBreakdown:
    """Sum a sequence of `CostBreakdown` objects."""
    return CostBreakdown(
        input_usd=sum(c.input_usd for c in items),
        cache_read_usd=sum(c.cache_read_usd for c in items),
        output_usd=sum(c.output_usd for c in items),
        priced_calls=sum(c.priced_calls for c in items),
        unpriced_calls=sum(c.unpriced_calls for c in items),
    )


def normalize_model_key(raw: str) -> str:
    """Normalize provider prefixes and dotted version numbers to canonical lookup key."""
    cleaned = raw.strip().lower()
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[1]
    return _DOT_BETWEEN_DIGITS_RE.sub("-", cleaned)


def _strip_known_suffix_once(candidate: str) -> str | None:
    for suffix in _EFFORT_SUFFIXES:
        if candidate.endswith(suffix) and len(candidate) > len(suffix):
            return candidate[: -len(suffix)]
    return None


@dataclass(frozen=True, slots=True)
class PricingCatalog:
    """Layered API pricing catalog (`override > fetched > bundled`)."""

    rates: dict[str, ModelRate]
    fetched_source: str | None = None
    fetched_at: str | None = None
    pricing_path: Path | None = None
    override_count: int = 0
    fetched_count: int = 0

    @classmethod
    def bundled(cls, *, pricing_path: Path | None = None) -> "PricingCatalog":
        """Create a catalog containing only the built-in default rates."""
        rates = {
            key: ModelRate(
                model_key=key,
                input_per_1m=inp,
                cache_read_per_1m=cr,
                output_per_1m=out,
                origin="bundled",
            )
            for key, (inp, cr, out) in BUNDLED_RATES.items()
        }
        return cls(rates=rates, pricing_path=pricing_path)

    def resolve(self, model_name: str) -> ModelRate | None:
        """Resolve an Antigravity or API model name to its canonical `ModelRate`."""
        raw = model_name.strip().lower()
        if not raw or raw == "unknown":
            return None

        norm = normalize_model_key(raw)
        if norm in self.rates:
            return self.rates[norm]

        candidate = norm
        candidates = [norm]
        while True:
            stripped = _strip_known_suffix_once(candidate)
            if stripped is None:
                break
            if stripped in self.rates:
                return self.rates[stripped]
            candidates.append(stripped)
            candidate = stripped

        # Longest boundary-delimited prefix match handles dated snapshots like `claude-sonnet-5-5-20261001`.
        best_key: str | None = None
        for cand in candidates:
            for key in self.rates:
                if cand.startswith(f"{key}-") and (best_key is None or len(key) > len(best_key)):
                    best_key = key
        return self.rates[best_key] if best_key is not None else None

    def estimate_tokens(
        self,
        model_name: str,
        *,
        calls: int,
        uncached_input: int,
        cache_read: int,
        output: int,
    ) -> CostBreakdown:
        """Estimate API-equivalent USD cost for token counts attributed to `model_name`."""
        rate = self.resolve(model_name)
        if rate is None:
            return CostBreakdown(unpriced_calls=calls)
        return CostBreakdown(
            input_usd=(uncached_input / TOKENS_PER_MILLION) * rate.input_per_1m,
            cache_read_usd=(cache_read / TOKENS_PER_MILLION) * rate.cache_read_per_1m,
            output_usd=(output / TOKENS_PER_MILLION) * rate.output_per_1m,
            priced_calls=calls,
            unpriced_calls=0,
        )

    def metadata_dict(self) -> dict[str, object]:
        """Return JSON-serializable catalog status metadata."""
        return {
            "source": self.fetched_source or "bundled",
            "fetched_at": self.fetched_at,
            "pricing_path": str(self.pricing_path) if self.pricing_path is not None else None,
            "bundled_count": len(BUNDLED_RATES),
            "fetched_count": self.fetched_count,
            "override_count": self.override_count,
            "total_rates": len(self.rates),
        }


@dataclass(frozen=True, slots=True)
class PricingUpdateReport:
    """Summary returned after fetching and saving updated pricing rates."""

    source: PricingSource
    pricing_path: Path
    fetched_at: str
    rates_fetched: int
    rates_changed: int
    overrides_preserved: int


def _parse_non_negative_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            num = float(stripped)
        except ValueError:
            return None
    else:
        return None
    if num < 0.0:
        return None
    return num


def _parse_rate_entry(model_key: str, raw_entry: object, *, origin: RateOrigin, source_label: str) -> ModelRate:
    if not isinstance(raw_entry, dict):
        raise PricingError(f"Invalid pricing entry for {model_key!r} in {source_label}: expected JSON object.")
    inp = _parse_non_negative_float(raw_entry.get("input_per_1m"))
    out = _parse_non_negative_float(raw_entry.get("output_per_1m"))
    if inp is None or out is None:
        raise PricingError(
            f"Invalid pricing entry for {model_key!r} in {source_label}: "
            "input_per_1m and output_per_1m must be non-negative numbers.",
        )
    raw_cache = raw_entry.get("cache_read_per_1m")
    cache_read = _parse_non_negative_float(raw_cache) if raw_cache is not None else inp
    if cache_read is None:
        raise PricingError(
            f"Invalid pricing entry for {model_key!r} in {source_label}: "
            "cache_read_per_1m must be a non-negative number.",
        )
    return ModelRate(
        model_key=model_key,
        input_per_1m=inp,
        cache_read_per_1m=cache_read,
        output_per_1m=out,
        origin=origin,
    )


def _read_pricing_file(pricing_path: Path) -> dict[str, object]:
    try:
        raw_text = pricing_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise PricingError(f"Failed to read pricing file {pricing_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise PricingError(f"Invalid pricing file {pricing_path}: root value must be a JSON object.")
    return data


def load_pricing_catalog(pricing_path: Path | None) -> PricingCatalog:
    """Load bundled defaults layered with optional cached fetched rates and user overrides."""
    base = PricingCatalog.bundled(pricing_path=pricing_path)
    if pricing_path is None or not pricing_path.is_file():
        return base

    data = _read_pricing_file(pricing_path)
    rates = dict(base.rates)

    fetched_raw = data.get("rates")
    fetched_count = 0
    if fetched_raw is not None:
        if not isinstance(fetched_raw, dict):
            raise PricingError(f"Invalid pricing file {pricing_path}: 'rates' must be a JSON object.")
        for raw_key, entry in fetched_raw.items():
            if not isinstance(raw_key, str) or not raw_key.strip():
                continue
            key = normalize_model_key(raw_key)
            rates[key] = _parse_rate_entry(key, entry, origin="fetched", source_label=str(pricing_path))
            fetched_count += 1

    overrides_raw = data.get("overrides")
    override_count = 0
    if overrides_raw is not None:
        if not isinstance(overrides_raw, dict):
            raise PricingError(f"Invalid pricing file {pricing_path}: 'overrides' must be a JSON object.")
        for raw_key, entry in overrides_raw.items():
            if not isinstance(raw_key, str) or not raw_key.strip():
                continue
            key = normalize_model_key(raw_key)
            rates[key] = _parse_rate_entry(key, entry, origin="override", source_label=str(pricing_path))
            override_count += 1

    raw_source = data.get("source")
    fetched_source = raw_source.strip() if isinstance(raw_source, str) and raw_source.strip() else None
    raw_fetched_at = data.get("fetched_at")
    fetched_at = raw_fetched_at.strip() if isinstance(raw_fetched_at, str) and raw_fetched_at.strip() else None

    return PricingCatalog(
        rates=rates,
        fetched_source=fetched_source,
        fetched_at=fetched_at,
        pricing_path=pricing_path,
        override_count=override_count,
        fetched_count=fetched_count,
    )


def parse_openrouter_models(payload: object) -> dict[str, ModelRate]:
    """Extract normalized standard text rates from an OpenRouter `/api/v1/models` payload."""
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise PricingError("Unexpected OpenRouter response schema: expected object with 'data' list.")

    parsed: dict[str, ModelRate] = {}
    for item in payload["data"]:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if not isinstance(model_id, str):
            continue
        if model_id.startswith("~") or ":" in model_id or not model_id.startswith(_OPENROUTER_PREFIXES):
            continue

        pricing = item.get("pricing")
        if not isinstance(pricing, dict):
            continue
        prompt_tok = _parse_non_negative_float(pricing.get("prompt"))
        comp_tok = _parse_non_negative_float(pricing.get("completion"))
        if prompt_tok is None or comp_tok is None or (prompt_tok == 0.0 and comp_tok == 0.0):
            continue

        inp_1m = round(prompt_tok * TOKENS_PER_MILLION, _USD_ROUND_DIGITS)
        out_1m = round(comp_tok * TOKENS_PER_MILLION, _USD_ROUND_DIGITS)
        cache_tok = _parse_non_negative_float(pricing.get("input_cache_read"))
        cache_1m = round(cache_tok * TOKENS_PER_MILLION, _USD_ROUND_DIGITS) if cache_tok is not None else inp_1m

        key = normalize_model_key(model_id)
        if not key:
            continue
        # Don't let alias entries clobber a clean base model key already parsed.
        if key in parsed and (model_id.endswith(("-latest", "-preview"))):
            continue
        parsed[key] = ModelRate(
            model_key=key,
            input_per_1m=inp_1m,
            cache_read_per_1m=cache_1m,
            output_per_1m=out_1m,
            origin="fetched",
        )
    return parsed


def parse_litellm_models(payload: object) -> dict[str, ModelRate]:
    """Extract normalized standard text rates from LiteLLM's `model_prices_and_context_window.json`."""
    if not isinstance(payload, dict):
        raise PricingError("Unexpected LiteLLM response schema: expected top-level JSON object.")

    parsed: dict[str, ModelRate] = {}
    for model_id, entry in payload.items():
        if not isinstance(model_id, str) or not isinstance(entry, dict):
            continue
        if model_id.startswith(_LITELLM_REGIONAL_PREFIXES) or ":batch" in model_id:
            continue
        provider = entry.get("litellm_provider")
        if provider not in _LITELLM_PROVIDERS:
            continue
        mode = entry.get("mode")
        if mode not in _LITELLM_ALLOWED_MODES:
            continue
        if "/" in model_id:
            prefix = model_id.split("/", 1)[0]
            if prefix not in _LITELLM_PREFIXES:
                continue

        prompt_tok = _parse_non_negative_float(entry.get("input_cost_per_token"))
        comp_tok = _parse_non_negative_float(entry.get("output_cost_per_token"))
        if prompt_tok is None or comp_tok is None or (prompt_tok == 0.0 and comp_tok == 0.0):
            continue

        inp_1m = round(prompt_tok * TOKENS_PER_MILLION, _USD_ROUND_DIGITS)
        out_1m = round(comp_tok * TOKENS_PER_MILLION, _USD_ROUND_DIGITS)
        cache_tok = _parse_non_negative_float(entry.get("cache_read_input_token_cost"))
        cache_1m = round(cache_tok * TOKENS_PER_MILLION, _USD_ROUND_DIGITS) if cache_tok is not None else inp_1m

        key = normalize_model_key(model_id)
        if not key:
            continue
        # Prefer direct provider keys without slash prefixes if both appear.
        if key in parsed and "/" in model_id:
            continue
        parsed[key] = ModelRate(
            model_key=key,
            input_per_1m=inp_1m,
            cache_read_per_1m=cache_1m,
            output_per_1m=out_1m,
            origin="fetched",
        )
    return parsed


def _build_ssl_context() -> ssl.SSLContext:
    """Use explicit CA env vars when set, otherwise delegate to the OS trust store via truststore."""
    ca_file = os.environ.get("SSL_CERT_FILE", "").strip() or os.environ.get("REQUESTS_CA_BUNDLE", "").strip() or None
    ca_dir = os.environ.get("SSL_CERT_DIR", "").strip() or None
    if ca_file or ca_dir:
        return ssl.create_default_context(cafile=ca_file, capath=ca_dir)
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def _fetch_json(url: str, *, timeout_seconds: float) -> object:
    if not url.startswith("https://"):
        raise PricingError(f"Refusing to fetch pricing from non-HTTPS URL: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": f"agy-tokens/{__version__}"})  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds, context=_build_ssl_context()) as resp:  # noqa: S310
            raw = resp.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError, UnicodeDecodeError) as exc:
        raise PricingError(f"Failed to fetch pricing from {url}: {exc}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PricingError(f"Invalid JSON received from {url}: {exc}") from exc


def fetch_pricing_rates(
    *,
    source: PricingSource = "openrouter",
    timeout_seconds: float = 15.0,
) -> dict[str, ModelRate]:
    """Fetch and normalize current model pricing from OpenRouter or LiteLLM."""
    if source == "openrouter":
        payload = _fetch_json(OPENROUTER_MODELS_URL, timeout_seconds=timeout_seconds)
        rates = parse_openrouter_models(payload)
    elif source == "litellm":
        payload = _fetch_json(LITELLM_PRICES_URL, timeout_seconds=timeout_seconds)
        rates = parse_litellm_models(payload)
    else:
        raise PricingError(f"Unsupported pricing source: {source!r}.")

    if not rates:
        raise PricingError(f"No usable model rates were found in {source} response.")
    return rates


def update_pricing_cache(
    pricing_path: Path,
    *,
    source: PricingSource = "openrouter",
    timeout_seconds: float = 15.0,
) -> PricingUpdateReport:
    """Fetch fresh rates and atomically update `pricing_path`, preserving user `overrides`."""
    existing_rates: dict[str, ModelRate] = {}
    existing_overrides: dict[str, object] = {}
    if pricing_path.is_file():
        existing_data = _read_pricing_file(pricing_path)
        raw_overrides = existing_data.get("overrides")
        if raw_overrides is not None:
            if not isinstance(raw_overrides, dict):
                raise PricingError(f"Invalid pricing file {pricing_path}: 'overrides' must be a JSON object.")
            existing_overrides = raw_overrides
        raw_prev_rates = existing_data.get("rates")
        if isinstance(raw_prev_rates, dict):
            for raw_key, entry in raw_prev_rates.items():
                if not isinstance(raw_key, str) or not raw_key.strip():
                    continue
                key = normalize_model_key(raw_key)
                try:
                    existing_rates[key] = _parse_rate_entry(
                        key,
                        entry,
                        origin="fetched",
                        source_label=str(pricing_path),
                    )
                except PricingError:
                    continue

    fetched = fetch_pricing_rates(source=source, timeout_seconds=timeout_seconds)
    rates_changed = sum(
        1
        for key, rate in fetched.items()
        if (prev := existing_rates.get(key)) is None or prev.to_cache_entry() != rate.to_cache_entry()
    )

    fetched_at = utc_now_iso()
    payload = {
        "schema_version": PRICING_SCHEMA_VERSION,
        "source": source,
        "fetched_at": fetched_at,
        "rates": {key: fetched[key].to_cache_entry() for key in sorted(fetched)},
        "overrides": existing_overrides,
    }

    pricing_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=pricing_path.parent,
            prefix=f".{pricing_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(json.dumps(payload, indent=2) + "\n")
        tmp_path.replace(pricing_path)
    except OSError as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise PricingError(f"Failed to write pricing cache to {pricing_path}: {exc}") from exc

    return PricingUpdateReport(
        source=source,
        pricing_path=pricing_path,
        fetched_at=fetched_at,
        rates_fetched=len(fetched),
        rates_changed=rates_changed,
        overrides_preserved=len(existing_overrides),
    )
