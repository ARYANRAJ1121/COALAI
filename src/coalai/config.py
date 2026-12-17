from __future__ import annotations

from pathlib import Path

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def normalize_database_url(url: str) -> str:
    """Hosting platforms hand out postgres:// or postgresql:// URLs.

    The app and Alembic use the asyncpg driver, so rewrite the scheme.
    """
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+asyncpg://" + url[len(prefix):]
    return url


class Settings(BaseSettings):
    """
    All COALAI configuration is sourced from environment variables.
    No configuration lives in code. No defaults expose credentials.

    Load order: environment variables → .env file → field defaults.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Application ───────────────────────────────────────────────────────────
    app_name: str = "COALAI"
    app_version: str = "0.1.0"
    debug: bool = False

    # ── Database ──────────────────────────────────────────────────────────────
    database_url: str = "postgresql+asyncpg://coalai:coalai@localhost:5432/coalai"
    database_url_file: str = ""
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_pool_timeout_seconds: float = 30.0

    # ── Redis ─────────────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    redis_url_file: str = ""
    # Any single Redis operation that exceeds this is abandoned (fail-open).
    redis_timeout_seconds: float = 0.5

    # ── Ollama ────────────────────────────────────────────────────────────────
    ollama_base_url: str = "http://ollama:11434"
    # Default model used when the client does not specify one.
    ollama_default_model: str = "llama3.2:3b"

    # ── Groq (free tier cloud inference) ──────────────────────────────────────
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com"
    groq_default_model: str = "openai/gpt-oss-20b"
    groq_enabled: bool = False

    # ── Anthropic (Claude). Off unless a key is set and anthropic_enabled is true. ──
    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_default_model: str = "claude-sonnet-5-5"
    anthropic_enabled: bool = False

    # ── OpenRouter (free model aggregator) ────────────────────────────────────
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai"
    openrouter_default_model: str = "meta-llama/llama-3.1-8b-instruct:free"
    openrouter_enabled: bool = False

    # ── Reliability ───────────────────────────────────────────────────────────
    provider_timeout_seconds: float = 30.0
    provider_streaming_timeout_seconds: float = 300.0
    retry_max_attempts: int = 3
    retry_initial_delay_seconds: float = 1.0
    retry_backoff_factor: float = 2.0
    # Fraction of computed delay used as random jitter band (±).
    retry_jitter_factor: float = 0.25

    # ── Circuit Breaker ───────────────────────────────────────────────────────
    circuit_breaker_failure_threshold: int = 5
    circuit_breaker_recovery_time_seconds: float = 30.0
    circuit_breaker_half_open_success_threshold: int = 2
    circuit_breaker_half_open_max_trials: int = 2
    circuit_breaker_canary_timeout_seconds: float = 10.0
    circuit_breaker_redis_enabled: bool = True

    # ── Auth ──────────────────────────────────────────────────────────────────
    # How long a verified TenantContext is cached in Redis before re-validation.
    api_key_cache_ttl_seconds: int = 300

    # ── Response Cache ────────────────────────────────────────────────────────
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600  # 1 hour default

    # ── Abuse limits ──────────────────────────────────────────────────────────
    # Largest request body accepted, in bytes (2 MiB). Larger bodies get a 413 before they are
    # parsed. 0 disables the cap. A 128k-token prompt is roughly 0.5 MiB of text.
    max_request_body_bytes: int = 2 * 1024 * 1024
    # Unknown API keys cost a database lookup. After this many unknown-key lookups in one second
    # (across all instances), further lookups for keys that are not cached get a 429 until the
    # next second. Cached keys are unaffected. 0 disables the throttle.
    auth_failure_limit_per_second: int = 20

    # Prometheus endpoint authentication. In Compose, use the mounted secret file.
    metrics_api_key: str = ""
    metrics_api_key_file: str = ""

    # ── CORS ──────────────────────────────────────────────────────────────────
    cors_allowed_origins: str = ""
    cors_allow_credentials: bool = False

    # ── Tracing ───────────────────────────────────────────────────────────────
    # When True, the gateway reads an incoming W3C `traceparent` header and
    # uses its trace-id rather than generating a fresh one.
    traceparent_propagation_enabled: bool = True

    # ── Context-window guard (fallback routing) ───────────────────────────────
    # When a conversation does not fit a fallback model's window: skip that model (default),
    # or, if compaction is enabled, drop the oldest turns so the call can still go through.
    context_compaction_enabled: bool = False
    context_keep_recent_messages: int = 6
    # Rolling summary of the dropped turns (needs compaction on). Summaries contain user
    # content and are kept in Redis for context_summary_ttl_seconds. The summarizer must be
    # a zero-cost target such as Ollama.
    context_summary_enabled: bool = False
    context_summarizer_target: str = "ollama:llama3.2:3b"
    context_summary_ttl_seconds: int = 86400
    context_summary_block: int = 8  # dropped turns move in blocks, keeping the prefix stable
    context_summary_timeout_seconds: float = 15.0
    context_summary_max_input_chars: int = 12000
    # Start summarizing in the background once a chat uses this share of the smallest window.
    context_precompute_ratio: float = 0.6
    # Real context size of the Ollama server (OLLAMA_CONTEXT_LENGTH). Ollama's own default is
    # small (4096 in its FAQ), far below the model's maximum, so never assume 128k.
    ollama_context_length: int = 4096
    # Extra or overriding windows, keyed like "ollama:llama3.2:3b" (JSON in the environment).
    context_windows: dict[str, int] = {}

    @model_validator(mode="after")
    def load_connection_urls_from_secret_files(self) -> Settings:
        """Allow orchestrators to mount secret URLs as files instead of env vars."""
        for field_name, file_name in (
            ("database_url", self.database_url_file),
            ("redis_url", self.redis_url_file),
        ):
            if file_name:
                try:
                    secret_value = Path(file_name).read_text(encoding="utf-8").strip()
                except OSError as exc:
                    raise ValueError(f"Could not read configured {field_name}_file") from exc
                if not secret_value:
                    raise ValueError(f"Configured {field_name}_file is empty")
                setattr(self, field_name, secret_value)
        self.database_url = normalize_database_url(self.database_url)
        return self

    # Graceful shutdown
    shutdown_drain_timeout_seconds: float = 30.0

    # ── Accounting ────────────────────────────────────────────────────────────
    # PENDING accounting rows older than this window are anomalies.
    accounting_pending_ttl_minutes: int = 10
    # How often this process sweeps stale PENDING rows (seconds). 0 disables the sweep.
    accounting_reconcile_interval_seconds: float = 300.0
    # Fold ledger rows older than this many days into monthly totals. 0 keeps everything.
    # The current month is never touched. 90 is a sensible value for a small database.
    ledger_retention_days: int = 0
    ledger_retention_interval_seconds: float = 86400.0
    ledger_retention_batch_size: int = 5000

    @field_validator("groq_api_key", "anthropic_api_key", "openrouter_api_key")
    @classmethod
    def strip_api_key_whitespace(cls, v: str) -> str:
        # A pasted key often carries a trailing newline, which makes the HTTP
        # library reject the Authorization header.
        return v.strip()

    @field_validator("retry_jitter_factor")
    @classmethod
    def jitter_in_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("retry_jitter_factor must be between 0.0 and 1.0")
        return v

    @field_validator("db_pool_size")
    @classmethod
    def pool_size_positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("db_pool_size must be >= 1")
        return v


# Module-level singleton. All application code imports from here.
settings = Settings()
