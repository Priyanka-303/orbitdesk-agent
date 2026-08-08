"""
CLI entry point.

Usage:
    python main.py                       # run all sample_questions.json
    python main.py "your question here"  # run a single ad-hoc question

Loads the local embedding model + local LLM once (reporting load time),
builds the graph, and runs each question through it, printing the node
trace and the final schema-conforming JSON.
"""
from __future__ import annotations
import json
import sys
import time
import logging
from pathlib import Path

from agent.kb_loader import load_all_passages
from agent.retrieval import Retriever, EMBEDDING_MODEL_NAME
from agent.llm import LocalLLM, MODEL_NAME, MODEL_REVISION
from agent.graph import build_graph

DATA_DIR = Path(__file__).parent / "data"
LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "run.log"),
    ],
)
log = logging.getLogger("orbitdesk-agent")


def run_single(app, question: str, question_id: str = "adhoc", force_fail_once: bool = False) -> dict:
    t0 = time.time()
    result = app.invoke({
        "question": question,
        "question_id": question_id,
        "node_trace": [],
        "force_fail_once": force_fail_once,
    })
    elapsed = round(time.time() - t0, 2)

    log.info(f"[{question_id}] node trace: {' -> '.join(result['node_trace'])}")
    log.info(f"[{question_id}] classification={result['classification']} requires_human={result['requires_human']} elapsed={elapsed}s")

    output = {
        "classification": result["classification"],
        "answer": result["answer"],
        "sources": result.get("sources", []),
        "confidence": result.get("confidence", 0.5),
        "requires_human": result.get("requires_human", False),
        "reason": result.get("reason", ""),
        "clarification_question": result.get("clarification_question"),
        "warnings": result.get("warnings", []),
    }
    output["_node_trace"] = result["node_trace"]
    output["_elapsed_seconds"] = elapsed
    return output


def main():
    log.info("Loading knowledge base + resolved cases...")
    passages = load_all_passages(str(DATA_DIR / "kb"), str(DATA_DIR / "cases" / "resolved_cases.json"))
    log.info(f"Loaded {len(passages)} passages.")

    log.info(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
    t0 = time.time()
    retriever = Retriever(passages)
    log.info(f"Embedding model + corpus embedded in {round(time.time()-t0,2)}s")

    log.info(f"Loading local LLM: {MODEL_NAME} (revision={MODEL_REVISION})")
    llm = LocalLLM()
    log.info(f"LLM load time: {llm.load_time_seconds}s")

    app = build_graph(llm, retriever)

    if len(sys.argv) > 1:
        args = sys.argv[1:]
        force_fail = "--force-fail" in args
        args = [a for a in args if a != "--force-fail"]
        question = " ".join(args)
        result = run_single(app, question, force_fail_once=force_fail)
        print(json.dumps(result, indent=2))
        return

    questions_path = DATA_DIR / "sample_questions.json"
    questions = json.loads(questions_path.read_text())["questions"]

    all_results = []
    for q in questions:
        print(f"\n{'='*70}\nQ [{q['question_id']}]: {q['question']}\n{'='*70}")
        result = run_single(app, q["question"], q["question_id"])
        print(json.dumps(result, indent=2))
        all_results.append({"question_id": q["question_id"], "question": q["question"], "result": result})

    out_path = Path(__file__).parent / "sample_outputs.json"
    out_path.write_text(json.dumps(all_results, indent=2))
    log.info(f"Wrote sample outputs to {out_path}")


if __name__ == "__main__":
    main()
