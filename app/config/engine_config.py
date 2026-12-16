from functools import lru_cache

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class EngineConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_prefix="ENGINE_")

    brand_name: str = "VeriPolicy AI"
    org_name: str = "Enterprise"

    # --- Retrieval & Reranking ---
    retrieve_top_n: int = 20
    rerank_top_n: int = 5
    vector_weight: float = 0.7
    text_weight: float = 0.3
    rrf_k: int = 60
    entity_boost_weight: float = 0.15
    enable_cross_encoder_rerank: bool = True
    rerank_model_name: str = "ms-marco-MiniLM-L-12-v2"

    # --- Structured Facts ---
    enable_fact_extraction: bool = True
    fact_retrieve_top_n: int = 8

    # --- Confidence & Groundedness Verification ---
    high_confidence_threshold: float = 0.6
    medium_confidence_threshold: float = 0.4
    enable_verification: bool = True
    max_verification_retries: int = 1
    verification_min_support_ratio: float = 0.7
    enable_confident_verify_skip: bool = True
    verify_skip_min_confidence_score: float = 0.85

    # --- Token Optimization & Fast Paths ---
    enable_deterministic_intent_fastpath: bool = True
    enable_deterministic_query_entities: bool = True

    # --- Security & Guardrails ---
    enable_indirect_injection_guard: bool = True
    enable_dlp_guardrails: bool = True

    # --- Ingestion ---
    ingestion_call_pacing_seconds: float = 4.5
    embedding_batch_size: int = 20
    max_chunk_chars: int = 2000
    chunk_overlap_chars: int = 200

    # --- Reliability / Circuit Breakers ---
    gemini_breaker_failure_threshold: int = 3
    gemini_breaker_recovery_timeout_seconds: float = 30.0

    postgres_breaker_failure_threshold: int = 5
    postgres_breaker_recovery_timeout_seconds: float = 20.0
    postgres_pool_min: int = 1
    postgres_pool_max: int = 10
    postgres_connect_timeout_seconds: int = 5

    redis_breaker_failure_threshold: int = 3
    redis_breaker_recovery_timeout_seconds: float = 15.0

    # --- Caching ---
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    cache_ttl_seconds: int = 86400  # 24 hours
    cache_semantic_similarity_threshold: float = 0.86
    enable_pre_intent_cache: bool = True

    # --- Multi-Turn & Gemini LLM ---
    conversation_history_window: int = 6
    llm_model: str = "gemini-3.1-flash-lite"
    llm_max_retries: int = 2
    llm_retry_base_delay_seconds: float = 0.5

    @model_validator(mode="after")
    def _enforce_valid_weights(self) -> "EngineConfig":
        self.validate_weights()
        return self

    def validate_weights(self) -> None:
        total = self.vector_weight + self.text_weight
        if abs(total - 1.0) > 0.001:
            raise ValueError(
                f"vector_weight + text_weight should sum to 1.0, got {total}"
            )


@lru_cache
def get_engine_config() -> EngineConfig:
    return EngineConfig()
