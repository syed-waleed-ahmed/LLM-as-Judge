"""Application configuration.

Configuration is loaded from environment variables (and an optional ``.env``
file) using ``pydantic-settings``. Importing this module never raises: required
secrets are checked when a component actually needs them, via
:meth:`Settings.require_api_key`. That keeps the package usable without an API
key for tests, documentation builds and commands such as ``list-criteria``.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .exceptions import ConfigurationError


def parse_prices(value: str) -> dict[str, tuple[float, float]]:
    """``"model=input/output, ..."`` as (input, output) prices per million tokens, by model.

    Model names may contain ``/`` and ``:``, so the last ``=`` ends the name.
    """
    prices: dict[str, tuple[float, float]] = {}
    for item in (part.strip() for part in value.split(",")):
        if not item:
            continue
        model, _, pair = item.rpartition("=")
        try:
            price_in, price_out = (float(price) for price in pair.split("/"))
        except ValueError:
            price_in = price_out = math.nan
        if not model.strip() or not (0 <= price_in < math.inf and 0 <= price_out < math.inf):
            raise ValueError(
                f"JUDGE_PRICES entry '{item}' isn't model=input/output, such as "
                "openai/gpt-oss-120b=0.15/0.60 (prices per million tokens)."
            )
        prices[model.strip()] = (price_in, price_out)
    return prices


class Settings(BaseSettings):
    """Runtime settings sourced from the environment and ``.env``.

    All values have sensible defaults except ``groq_api_key``, which is optional
    at construction time but required before making a real API call.
    """

    # ``populate_by_name`` lets code build settings by field name. It also makes the field
    # names environment variables, and the prefix keeps those apart from the variables of
    # other tools: without it an ``OPENAI_API_KEY`` in the shell became the judge's key. The
    # aliases are the documented names and take no prefix.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="JUDGE_",
        extra="ignore",
        populate_by_name=True,
    )

    # Which judge backend to use: groq | ollama | openai_compatible | mock | <plugin>.
    provider: str = Field(default="groq", alias="JUDGE_PROVIDER")

    # Secrets use repr=False so they never appear in logs or tracebacks of Settings. A base
    # URL has it too: it may carry the login of a server (https://user:password@host).
    groq_api_key: str | None = Field(default=None, alias="GROQ_API_KEY", repr=False)
    # Groq retires models over time; `llm-judge health` checks the configured one.
    groq_model: str = Field(default="openai/gpt-oss-120b", alias="GROQ_MODEL")

    # Local inference with Ollama (https://ollama.com).
    ollama_base_url: str = Field(
        default="http://localhost:11434", alias="JUDGE_OLLAMA_BASE_URL", repr=False
    )
    ollama_model: str = Field(default="llama3.2", alias="JUDGE_OLLAMA_MODEL")
    # Context window in tokens; 0 leaves it to the server (4,096 below 24 GiB of VRAM).
    ollama_num_ctx: int = Field(default=0, ge=0, alias="JUDGE_OLLAMA_NUM_CTX")

    # Any OpenAI-compatible endpoint. Deliberately prefixed, so a paid
    # OPENAI_API_KEY in the environment is never picked up by accident.
    openai_base_url: str | None = Field(default=None, alias="JUDGE_OPENAI_BASE_URL", repr=False)
    openai_api_key: str | None = Field(default=None, alias="JUDGE_OPENAI_API_KEY", repr=False)
    openai_model: str | None = Field(default=None, alias="JUDGE_OPENAI_MODEL")
    openai_json_mode: bool = Field(default=True, alias="JUDGE_OPENAI_JSON_MODE")
    # Longest reply in tokens, thinking included; 0 leaves it to the server, and some stop at 256.
    openai_max_tokens: int = Field(default=0, ge=0, alias="JUDGE_OPENAI_MAX_TOKENS")

    # Optional embeddings for semantic similarity in reference grading.
    embeddings_provider: str = Field(default="", alias="JUDGE_EMBEDDINGS_PROVIDER")
    embeddings_model: str | None = Field(default=None, alias="JUDGE_EMBEDDINGS_MODEL")
    embeddings_base_url: str | None = Field(
        default=None, alias="JUDGE_EMBEDDINGS_BASE_URL", repr=False
    )
    embeddings_api_key: str | None = Field(
        default=None, alias="JUDGE_EMBEDDINGS_API_KEY", repr=False
    )

    # Opt-in fallback: comma-separated providers tried, in order, when a call to
    # the primary provider fails (e.g. "ollama"). Empty disables fallback.
    fallback_providers: str = Field(default="", alias="JUDGE_FALLBACK_PROVIDERS")

    # The judges of JUDGE_PROVIDER=panel, as comma-separated provider:model, or only the
    # provider to use the model configured for it. Every one of them judges everything.
    panel: str = Field(default="", alias="JUDGE_PANEL")

    # Generation / request behaviour.
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, alias="JUDGE_TEMPERATURE")
    # Ask the server for the same sample every time. Best effort, and mostly of use above
    # temperature 0; the provider's model or hardware can still change under it.
    seed: int | None = Field(default=None, alias="JUDGE_SEED")
    # How much a reasoning model thinks before it answers, such as low, medium or high. Empty
    # leaves it to the model. A model that has no such setting refuses the request.
    reasoning_effort: str = Field(default="", alias="JUDGE_REASONING_EFFORT")
    # Hold replies to a JSON schema where the server supports it, else use its JSON mode.
    strict_json: bool = Field(default=True, alias="JUDGE_STRICT_JSON")
    request_timeout: float = Field(default=60.0, gt=0, alias="JUDGE_REQUEST_TIMEOUT")
    max_retries: int = Field(default=3, ge=0, le=10, alias="JUDGE_MAX_RETRIES")

    # Malformed or schema-violating replies are retried this many times, each
    # time telling the judge what was wrong (a "repair" retry).
    max_parse_retries: int = Field(default=1, ge=0, le=5, alias="JUDGE_MAX_PARSE_RETRIES")

    # Evaluation behaviour.
    mitigate_position_bias: bool = Field(default=False, alias="JUDGE_MITIGATE_POSITION_BIAS")
    # Run the two bias-mitigation orderings concurrently (requires a
    # thread-safe provider; all bundled providers are).
    parallel_bias_runs: bool = Field(default=True, alias="JUDGE_PARALLEL_BIAS_RUNS")
    # Normalised (0-1) score difference treated as a tie. 0.06 is just over
    # half a point on a 1-10 scale, so whole-point differences pick a winner.
    tie_margin: float = Field(default=0.06, ge=0.0, le=0.5, alias="JUDGE_TIE_MARGIN")
    # Warn when the winner is at least this many times longer (in words).
    verbosity_ratio_threshold: float = Field(default=2.0, ge=1.0, alias="JUDGE_VERBOSITY_RATIO")
    max_criteria: int = Field(default=20, ge=1, le=100, alias="JUDGE_MAX_CRITERIA")
    # Round-robin ranking makes n(n-1)/2 comparisons, so keep n modest on free tiers.
    max_candidates: int = Field(default=8, ge=2, le=32, alias="JUDGE_MAX_CANDIDATES")

    # Batch behaviour.
    batch_max_workers: int = Field(default=4, ge=1, le=64, alias="JUDGE_BATCH_MAX_WORKERS")

    # REST API (llm-judge serve). Secrets use repr=False.
    api_keys: str | None = Field(default=None, alias="JUDGE_API_KEYS", repr=False)
    api_admin_key: str | None = Field(default=None, alias="JUDGE_API_ADMIN_KEY", repr=False)
    api_rate_limit_per_minute: int = Field(default=60, ge=0, alias="JUDGE_API_RATE_LIMIT")
    # The reverse proxies in front of `llm-judge serve`, as comma-separated addresses or
    # networks. Only from them is X-Forwarded-For believed; empty: from nobody.
    api_trusted_proxies: str = Field(default="", alias="JUDGE_API_TRUSTED_PROXIES")
    api_max_body_bytes: int = Field(default=1_000_000, gt=0, alias="JUDGE_API_MAX_BODY_BYTES")
    api_max_concurrent: int = Field(default=4, ge=1, le=64, alias="JUDGE_API_MAX_CONCURRENT")
    api_max_batch_rows: int = Field(default=50, ge=1, alias="JUDGE_API_MAX_BATCH_ROWS")
    api_max_job_rows: int = Field(default=1_000, ge=1, alias="JUDGE_API_MAX_JOB_ROWS")
    api_max_queued_jobs: int = Field(default=10, ge=1, alias="JUDGE_API_MAX_QUEUED_JOBS")
    # Optional folder that keeps jobs across restarts. It holds the rows of a job, texts
    # included, until the job ends. Empty: jobs live in memory only.
    api_jobs_dir: str = Field(default="", alias="JUDGE_API_JOBS_DIR")
    api_cors_origins: str = Field(default="", alias="JUDGE_API_CORS_ORIGINS")

    # Public demo safeguards for the Streamlit dashboard (JUDGE_DEMO_MODE=true on a
    # public deployment): live-call budgets, input caps, and session-only storage.
    demo_mode: bool = Field(default=False, alias="JUDGE_DEMO_MODE")
    demo_session_calls: int = Field(default=25, ge=0, alias="JUDGE_DEMO_SESSION_CALLS")
    demo_daily_calls: int = Field(default=90, ge=0, alias="JUDGE_DEMO_DAILY_CALLS")
    demo_max_input_chars: int = Field(default=4_000, gt=0, alias="JUDGE_DEMO_MAX_INPUT_CHARS")
    demo_max_rows: int = Field(default=25, ge=1, alias="JUDGE_DEMO_MAX_ROWS")
    demo_max_candidates: int = Field(default=5, ge=2, alias="JUDGE_DEMO_MAX_CANDIDATES")

    # Experiment store: a SQLite file, ``:memory:``, or a PostgreSQL URL such as a
    # Supabase connection string. Hidden from repr because a URL can contain a password.
    db_path: str = Field(default=".llm_judge/experiments.db", alias="JUDGE_DB_PATH", repr=False)

    # Opt-in: also store the judged texts with each run, to read them next to the verdicts.
    # Off, the store keeps only their hashes.
    store_inputs: bool = Field(default=False, alias="JUDGE_STORE_INPUTS")

    # Dataset limits: files are rejected before parsing if they exceed these.
    max_dataset_bytes: int = Field(default=50_000_000, gt=0, alias="JUDGE_MAX_DATASET_BYTES")
    max_dataset_rows: int = Field(default=100_000, gt=0, alias="JUDGE_MAX_DATASET_ROWS")

    # Safety limit to avoid sending pathologically large prompts. Longer inputs
    # are truncated and the result carries an "input_truncated" warning.
    max_input_chars: int = Field(default=50_000, gt=0, alias="JUDGE_MAX_INPUT_CHARS")
    # The same limit for the evaluator guidance (``instructions``).
    max_instructions_chars: int = Field(
        default=2_000, gt=0, le=20_000, alias="JUDGE_MAX_INSTRUCTIONS_CHARS"
    )

    # Opt-in in-memory result cache: how many results to keep (0 disables it).
    # Only used at temperature 0; see llm_judge.cache.
    cache_size: int = Field(default=0, ge=0, le=100_000, alias="JUDGE_CACHE_SIZE")

    # Optional prices per million tokens, "model=input/output" separated by commas, in any
    # one currency. With them, results also say what their judge calls cost.
    prices: str = Field(default="", alias="JUDGE_PRICES")

    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    # "json" writes one JSON object per line, and one line per evaluation; see llm_judge.observe.
    log_format: Literal["text", "json"] = Field(default="text", alias="LOG_FORMAT")

    @field_validator("prices")
    @classmethod
    def _check_prices(cls, value: str) -> str:
        parse_prices(value)
        return value

    @field_validator("db_path", mode="before")
    @classmethod
    def _blank_db_path(cls, value: object) -> object:
        # Blank means unset. SQLite would open an empty name as a private database that is
        # gone when it closes, and every recorded run with it.
        if isinstance(value, str) and not value.strip():
            return cls.model_fields["db_path"].default
        return value

    @field_validator("seed", mode="before")
    @classmethod
    def _blank_seed(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("reasoning_effort")
    @classmethod
    def _normalise_effort(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("log_level")
    @classmethod
    def _normalise_log_level(cls, value: str) -> str:
        return value.upper()

    @field_validator("log_format", mode="before")
    @classmethod
    def _lenient_log_format(cls, value: object) -> object:
        # The name has no prefix, so the environment may hold it for another program, with a
        # value of that program's own. Whatever isn't "json" is the text format, as before
        # this setting existed.
        if isinstance(value, str):
            return "json" if value.strip().lower() == "json" else "text"
        return value

    @field_validator("provider")
    @classmethod
    def _normalise_provider(cls, value: str) -> str:
        return value.strip().lower().replace("-", "_")

    def require_api_key(self) -> str:
        """Return the Groq API key or raise :class:`ConfigurationError`.

        Call this at the point of use so that importing the package (and running
        offline tooling) never requires a configured key.
        """
        if not self.groq_api_key:
            raise ConfigurationError(
                "GROQ_API_KEY is not set. Create a .env file (see .env.example) or "
                "export GROQ_API_KEY. To try the tool without a key, use the offline mock "
                "judge: --provider mock (or JUDGE_PROVIDER=mock)."
            )
        return self.groq_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a process-wide cached :class:`Settings` instance."""
    return Settings()
