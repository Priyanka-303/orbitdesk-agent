"""
Shared typed state passed between every node in the graph.

Keeping this as a single TypedDict (rather than passing loose args around)
is what makes the graph's data flow inspectable and testable -- every node
reads a subset of this and writes a subset of this, nothing else.
"""
from __future__ import annotations
from typing import TypedDict, List, Dict, Any, Optional, Literal

Classification = Literal[
    "answerable",
    "requires_clarification",
    "requires_escalation",
    "out_of_scope",
    "safe_failure",
]


class RetrievedPassage(TypedDict):
    source_id: str          # e.g. "KB-003" or "CASE-1041"
    title: str
    passage: str
    score: float


class AgentState(TypedDict, total=False):
    # --- input ---
    question: str
    question_id: str

    # --- triage node output ---
    classification: Classification
    triage_reason: str

    # --- retrieval node output ---
    retrieved: List[RetrievedPassage]

    # --- generation node output ---
    answer: str
    sources: List[Dict[str, str]]
    confidence: float

    verification_passed: bool
    verification_notes: List[str]
    revision_count: int          # loop guard
    clarification_question: Optional[str]
    warnings: List[str]
    force_fail_once: bool        # testing hook: forces one verification failure on demand

    # --- final structured output (matches output_schema.json) ---
    requires_human: bool
    reason: str

    # --- tracing / logging ---
    node_trace: List[str]
