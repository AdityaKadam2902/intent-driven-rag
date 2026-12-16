"""
Shared state schema for the query-time LangGraph pipeline.
"""
from typing import Literal, TypedDict

IntentionLabel = Literal[
    "chitchat", "meta", "informational", "follow_up", "actionable", "escalation"
]


class GraphState(TypedDict, total=False):
    user_message: str
    conversation_history: list[dict]
    user_role: str  # Optional RBAC scope ("admin", "manager", "employee", "intern")

    guardrail_blocked: bool
    blocked_reason: str
    dlp_redacted: bool
    dlp_categories: list[str]

    intention: IntentionLabel
    resolved_query: str
    retrieved_chunks: list
    retrieved_facts: list
    db_unavailable: bool
    stream_tokens: bool

    # Cache fields - set by cache_precheck / cache_lookup, consumed by cache_write
    cache_hit: bool
    _cache_query_embedding: list
    _cache_query_entities: dict
    _cache_document_versions: dict

    # Verification & bounded self-correction retry fields
    verification_passed: bool
    verification_feedback: str
    verification_attempts: int
    supported_claim_ratio: float

    answer: str
    confidence: Literal["High", "Medium", "Low"]
    sources: list[dict]
