"""
Shared multi-turn conversation history formatting for routing and follow-up resolution.
"""
from app.config.engine_config import get_engine_config


def format_recent_history(
    history: list[dict] | None,
    window: int | None = None,
) -> str:
    """Formats the most recent `window` turns with explicit speaker roles
    so multi-turn follow-ups (3+ turns deep) retain full context."""
    if not history:
        return ""
    limit = get_engine_config().conversation_history_window if window is None else window
    recent = history[-max(1, limit) :]
    lines = []
    for turn in recent:
        role = (turn.get("role") or "user").strip().capitalize()
        content = (turn.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)
