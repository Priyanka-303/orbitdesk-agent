"""
Graph orchestration.

Node responsibilities (per assignment's 4 required responsibilities):
  1. Triage        -> nodes_triage.triage_node
  2. Retrieval      -> nodes_retrieval.retrieval_node
  3. Generation      -> nodes_generation.generation_node
  4. Verification     -> nodes_verification.verification_node

Routing:
  START -> triage
  triage --(classification)--> retrieval | clarification | escalation | out_of_scope
  retrieval -> generation -> verification
  verification --(pass)--> finalize -> END
  verification --(fail, revision_count < 1)--> generation (revise, count++)
  verification --(fail, revision_count >= 1)--> safe_failure -> finalize -> END
  clarification | escalation | out_of_scope -> finalize -> END

The revision_count field + MAX_REVISIONS bound in nodes_verification is the
loop guard: even in the worst case, generation can run at most twice for
any single question, so the graph cannot spin indefinitely.
"""
from __future__ import annotations
from functools import partial
from langgraph.graph import StateGraph, END

from agent.state import AgentState
from agent.nodes_triage import triage_node
from agent.nodes_retrieval import retrieval_node
from agent.nodes_generation import generation_node
from agent.nodes_verification import verification_node, should_revise_or_finish
from agent.nodes_terminal import (
    clarification_node, escalation_node, out_of_scope_node,
    safe_failure_node, finalize_node,
)


def route_after_triage(state: AgentState) -> str:
    return {
        "answerable": "retrieval",
        "requires_clarification": "clarification",
        "requires_escalation": "escalation",
        "out_of_scope": "out_of_scope",
    }.get(state["classification"], "retrieval")


def _generation_with_revision_tracking(state: AgentState, llm) -> AgentState:
    """Increments revision_count only when this is a revise-pass (i.e. verification already ran once)."""
    feedback = ""
    revision_count = state.get("revision_count", 0)
    if state.get("verification_notes"):
        feedback = "; ".join(state["verification_notes"])
        revision_count += 1
    new_state = generation_node(state, llm, revision_feedback=feedback)
    new_state["revision_count"] = revision_count
    return new_state


def build_graph(llm, retriever):
    graph = StateGraph(AgentState)

    graph.add_node("triage", partial(triage_node, llm=llm))
    graph.add_node("retrieval", partial(retrieval_node, retriever=retriever))
    graph.add_node("generation", partial(_generation_with_revision_tracking, llm=llm))
    graph.add_node("verification", verification_node)
    graph.add_node("clarification", clarification_node)
    graph.add_node("escalation", escalation_node)
    graph.add_node("out_of_scope", out_of_scope_node)
    graph.add_node("safe_failure", safe_failure_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("triage")

    graph.add_conditional_edges("triage", route_after_triage, {
        "retrieval": "retrieval",
        "clarification": "clarification",
        "escalation": "escalation",
        "out_of_scope": "out_of_scope",
    })

    graph.add_edge("retrieval", "generation")
    graph.add_edge("generation", "verification")

    graph.add_conditional_edges("verification", should_revise_or_finish, {
        "finish": "finalize",
        "revise": "generation",
        "safe_failure": "safe_failure",
    })

    graph.add_edge("safe_failure", "finalize")
    graph.add_edge("clarification", "finalize")
    graph.add_edge("escalation", "finalize")
    graph.add_edge("out_of_scope", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()
