"""
Loads the knowledge-base markdown files and resolved_cases.json into a flat
list of retrievable passages. Each passage carries the source document id
(pulled from YAML front-matter) so the final answer can cite it.

This is deliberately simple: markdown files are chunked by ## heading, since
the KB docs in this assignment are short and already well-segmented. For a
larger corpus you'd want a smarter splitter (e.g. token-based windows with
overlap), but heading-based chunking keeps each passage semantically whole,
which matters more than chunk-size uniformity for a KB this size.
"""
from __future__ import annotations
import json
import re
from pathlib import Path
from typing import List, Dict, Any

FRONT_MATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


def _parse_front_matter(text: str) -> Dict[str, str]:
    m = FRONT_MATTER_RE.match(text)
    if not m:
        return {}
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip("[]")
    return meta


def load_kb_docs(kb_dir: str) -> List[Dict[str, Any]]:
    """Returns a list of {source_id, title, doc_title, passage} chunks."""
    passages = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta = _parse_front_matter(raw)
        doc_id = meta.get("document_id", path.stem)
        doc_title = meta.get("title", path.stem)
        body = FRONT_MATTER_RE.sub("", raw)

        # split on markdown ## headings, keep the heading with its section
        sections = re.split(r"\n(?=## )", body.strip())
        for sec in sections:
            sec = sec.strip()
            if not sec:
                continue
            heading_match = re.match(r"^##\s+(.*)", sec)
            heading = heading_match.group(1) if heading_match else doc_title
            passages.append({
                "source_id": doc_id,
                "title": f"{doc_title} — {heading}",
                "passage": sec,
                "status": meta.get("status", "current"),
            })
    return passages


def load_resolved_cases(cases_path: str) -> List[Dict[str, Any]]:
    """Flattens resolved_cases.json into passages, one per case."""
    data = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    passages = []
    for case in data.get("cases", []):
        text_parts = [f"Title: {case['title']}"]
        if case.get("symptoms"):
            text_parts.append("Symptoms: " + "; ".join(case["symptoms"]))
        if case.get("resolution"):
            text_parts.append("Resolution: " + " -> ".join(case["resolution"]))
        if case.get("important_limit"):
            text_parts.append("Important limit: " + case["important_limit"])
        if case.get("superseded_reason"):
            text_parts.append("Superseded reason: " + case["superseded_reason"])

        passages.append({
            "source_id": case["case_id"],
            "title": case["title"],
            "passage": "\n".join(text_parts),
            "status": case["status"],  # resolved | escalated | superseded
        })
    return passages


def load_all_passages(kb_dir: str, cases_path: str) -> List[Dict[str, Any]]:
    """
    Combines KB docs + resolved cases into one retrievable pool.
    Superseded cases are kept (so they CAN be retrieved and explicitly
    flagged as outdated per KB-001's source-priority rule) but are tagged
    so the generation node can down-weight / caveat them.
    """
    return load_kb_docs(kb_dir) + load_resolved_cases(cases_path)
