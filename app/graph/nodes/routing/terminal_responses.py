"""
Terminal nodes for intention outcomes that answer directly, without
touching retrieval at all - guaranteeing zero DB/embedding calls on
non-SOP intents.
"""
from app.config.engine_config import get_engine_config
from app.graph.state import GraphState


def answer_chitchat(state: GraphState) -> dict:
    return {
        "answer": "Hi! I can help answer questions about company SOPs and policies - "
        "leave, WFH, onboarding, testing processes, and more. What would "
        "you like to know?",
        "confidence": "High",
        "sources": [],
    }


def answer_meta(state: GraphState) -> dict:
    brand = get_engine_config().brand_name
    return {
        "answer": f"I'm {brand}, your policy and SOP assistant. I answer questions "
        "using only the published company documents as my source - I always cite where "
        "an answer comes from, and I'll tell you clearly if I'm not confident "
        "rather than guess.",
        "confidence": "High",
        "sources": [],
    }


def answer_actionable(state: GraphState) -> dict:
    return {
        "answer": "I can explain the process for that, but I can't "
        "perform actions in company systems on your behalf yet - you'll need to "
        "submit that step yourself in the appropriate portal. Ask me how the process works "
        "and I can walk you through it.",
        "confidence": "High",
        "sources": [],
    }


def route_to_escalation(state: GraphState) -> dict:
    return {
        "answer": "This sounds like something that needs a person, not "
        "a chatbot - please reach out to HR or your Team Lead directly "
        "for support.",
        "confidence": "High",
        "sources": [],
    }
