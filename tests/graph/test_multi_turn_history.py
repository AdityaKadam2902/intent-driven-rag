from unittest.mock import MagicMock, patch

from app.graph.nodes.retrieval.resolve_follow_up import ResolvedQuery, resolve_follow_up
from app.graph.nodes.routing.classify_intention import IntentionClassification, classify_intention


def test_multi_turn_window_preserves_roles_and_earlier_turns():
    history = [
        {"role": "user", "content": "Who approves WFH?"},
        {"role": "assistant", "content": "Team Lead and Vikas Sir."},
        {"role": "user", "content": "What about interns?"},
        {"role": "assistant", "content": "Interns are not allowed WFH."},
    ]
    with patch(
        "app.graph.nodes.routing.classify_intention.generate_content_safe",
        return_value=MagicMock(parsed=IntentionClassification(intention="follow_up")),
    ) as mock_cls:
        classify_intention({"user_message": "what if they are sick?", "conversation_history": history})

    prompt_cls = mock_cls.call_args.kwargs["contents"]
    assert "User: Who approves WFH?" in prompt_cls
    assert "Assistant: Interns are not allowed WFH." in prompt_cls

    with patch(
        "app.graph.nodes.retrieval.resolve_follow_up.generate_content_safe",
        return_value=MagicMock(parsed=ResolvedQuery(resolved_query="Can a sick intern work from home?")),
    ) as mock_res:
        res = resolve_follow_up({"user_message": "what if they are sick?", "conversation_history": history})

    prompt_res = mock_res.call_args.kwargs["contents"]
    assert "User: What about interns?" in prompt_res
    assert res["resolved_query"] == "Can a sick intern work from home?"
