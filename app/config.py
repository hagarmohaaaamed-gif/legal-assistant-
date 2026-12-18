import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    debug: bool = True
    jwt_secret: str = "change-me"

    # Server bind — use 0.0.0.0 so phones on the same LAN can reach the API
    host: str = "0.0.0.0"
    port: int = 8000

    # CORS: comma-separated origins, or "*" for local Flutter/web clients
    cors_origins: str = "*"

    llm_provider: str = "openai"
    llm_model: str = "gpt-4.1-mini"
    # Comma-separated failover chain. If empty, falls back to [llm_model].
    llm_models: str = "gpt-4.1-mini,gpt-4o-mini"
    llm_call_timeout_seconds: float = 60.0  # per-model attempt before trying the next
    embed_model: str = "text-embedding-3-small"
    google_api_key: str | None = None
    openai_api_key: str | None = None

    data_dir: str = "./data"
    chroma_path: str = "./storage/chroma"
    ingestion_cache_path: str = "./storage/ingestion_docstore.json"
    checkpoint_db: str = "./storage/checkpoints.sqlite"
    conversation_log_dir: str = "./storage/logs"
    conversation_log_enabled: bool = True
    turn_timeout_seconds: float = 90.0  # hard cap so Flutter never hangs forever

    max_clarify_turns: int = 5      # hard cap so intake can never loop forever
    max_candidates: int = 50        # return all matching lawyers

    currency: str = "sar"
    knowledge_score_min: float = 0.25
    platform_fee_pct: float = 0.10
    tax_rate: float = 0.0

    stripe_secret_key: str | None = None
    stripe_publishable_key: str | None = None
    stripe_webhook_secret: str | None = None

    # External Backend APIs (decoupled middleware mode)
    use_backend_api: bool = False
    backend_api_url: str | None = None
    backend_api_key: str | None = None
    backend_timeout_seconds: float = 15.0

    # Auth & Persistence
    jwt_algorithm: str = "HS256"
    postgres_dsn: str | None = None

    # Voice Messages & Voice Call
    voice_stt_model: str = "whisper-1"
    voice_tts_model: str = "tts-1"
    voice_tts_voice: str = "alloy"
    voice_realtime_model: str = "gpt-4o-realtime-preview"

    @property
    def cors_origin_list(self) -> list[str]:
        raw = (self.cors_origins or "*").strip()
        if raw == "*":
            return ["*"]
        return [o.strip() for o in raw.split(",") if o.strip()]

    @property
    def llm_model_list(self) -> list[str]:
        """Ordered unique models for sequential failover."""
        raw = (self.llm_models or "").strip()
        parts = [p.strip() for p in raw.split(",") if p.strip()] if raw else []
        if not parts and self.llm_model:
            parts = [self.llm_model.strip()]
        seen: set[str] = set()
        out: list[str] = []
        for m in parts:
            if m not in seen:
                seen.add(m)
                out.append(m)
        return out or [self.llm_model]


settings = Settings()

# Chat and embeddings both read OPENAI_API_KEY from the process env.
if settings.openai_api_key:
    os.environ["OPENAI_API_KEY"] = settings.openai_api_key
