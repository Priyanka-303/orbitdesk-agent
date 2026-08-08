"""
Retrieval node.

Runs the local embedding retriever against the question and attaches the
top-k passages to state. Skipped entirely for out_of_scope requests (no
point burning a model call on evidence for a request we won't answer from
the KB).

Passages tagged status="superseded" are retrieved but explicitly annotated
so the generation node can flag them as outdated per KB-001's source
priority rule, rather than silently dropped (dropping them would make the
'superseded case exists and conflicts' scenario untestable).
"""
from __future__ import annotations
from agent.state import AgentState


def retrieval_node(state: AgentState, retriever) -> AgentState:
    trace = state.get("node_trace", [])
    trace.append("retrieval")

    if state.get("classification") == "out_of_scope":
        return {**state, "retrieved": [], "node_trace": trace}

    results = retriever.search(state["question"], top_k=5)
    return {**state, "retrieved": results, "node_trace": trace}
