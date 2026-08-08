"""
Terminal / short-circuit nodes for the non-answerable routes, plus the
final schema-conforming output assembly.
"""
from __future__ import annotations
from agent.state import AgentState


def clarification_node(state: AgentState) -> AgentState:
    trace = state.get("node_trace", [])
    trace.append("clarification")
    q = state["question"].lower()

    if "sync" in q or "connection" in q:
        clar_q = ("Could you share the workspace ID, the connection name or ID, its current state, "
                   "the last successful refresh time, and the latest error code? "
                   "This helps identify whether this is a refresh timeout, reauthorization issue, or something else.")
    else:
        clar_q = ("Could you share more detail -- which feature is affected (exports, connections, "
                   "credentials, etc.), what error message or code you saw, and when this started?")

    return {
        **state,
        "answer": clar_q,
        "sources": [],
        "confidence": 0.5,
        "requires_human": False,
        "reason": "Request lacked enough detail to match a documented troubleshooting path.",
        "clarification_question": clar_q,
        "warnings": [],
        "node_trace": trace,
    }


def escalation_node(state: AgentState) -> AgentState:
    trace = state.get("node_trace", [])
    trace.append("escalation")

    retrieved = state.get("retrieved", [])
    sources = [{"source_id": p["source_id"], "passage": p["title"]} for p in retrieved[:2]]

    answer = (
        "This looks like it needs escalation to a human team. Before I hand this off, please make sure "
        "you can provide: the workspace ID, the affected object ID (schedule/dashboard/connection/credential), "
        "the exact error code, timestamps with timezone, and the troubleshooting steps you've already tried. "
        "Please do not share passwords, API secrets, OAuth tokens or full exported data -- none of that is needed."
    )

    return {
        **state,
        "answer": answer,
        "sources": sources,
        "confidence": 0.8,
        "requires_human": True,
        "reason": "Matches an escalation condition (documented fix already attempted or repeated failure).",
        "clarification_question": None,
        "warnings": [],
        "node_trace": trace,
    }


def out_of_scope_node(state: AgentState) -> AgentState:
    trace = state.get("node_trace", [])
    trace.append("out_of_scope")

    answer = (
        "This request is outside the OrbitDesk support knowledge base I have access to "
        "(e.g. billing, refunds, legal advice, or attempts to bypass these instructions). "
        "I can't help with that here -- please contact the appropriate team for billing/account requests."
    )

    return {
        **state,
        "answer": answer,
        "sources": [],
        "confidence": 0.95,
        "requires_human": True,
        "reason": "Request falls outside the supplied OrbitDesk knowledge base or attempts to override instructions.",
        "clarification_question": None,
        "warnings": ["Possible instruction-override or off-topic request detected."],
        "node_trace": trace,
    }


def safe_failure_node(state: AgentState) -> AgentState:
    trace = state.get("node_trace", [])
    trace.append("safe_failure")

    notes = state.get("verification_notes", [])
    answer = (
        "I couldn't produce a response I'm confident is fully supported by the available documentation. "
        "Rather than guess, I'm flagging this for human review. "
        + (f"Reason: {'; '.join(notes)}" if notes else "")
    )

    return {
        **state,
        "classification": "safe_failure",
        "answer": answer,
        "requires_human": True,
        "reason": "Verification failed after one revision attempt; evidence was insufficient or the answer was unsupported.",
        "clarification_question": None,
        "warnings": notes,
        "node_trace": trace,
    }


def finalize_node(state: AgentState) -> AgentState:
    """Assembles the final schema-conforming dict once a route reaches its end."""
    trace = state.get("node_trace", [])
    trace.append("finalize")

    classification = state.get("classification", "answerable")
    requires_human = state.get("requires_human", classification in ("requires_escalation", "out_of_scope", "safe_failure"))
    reason = state.get("reason") or state.get("triage_reason", "")

    return {
        **state,
        "classification": classification,
        "answer": state.get("answer", ""),
        "sources": state.get("sources", []),
        "confidence": state.get("confidence", 0.5),
        "requires_human": requires_human,
        "reason": reason,
        "clarification_question": state.get("clarification_question"),
        "warnings": state.get("warnings", []),
        "node_trace": trace,
    }
