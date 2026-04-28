"""
app.py
------
Main entry point for the AI Investigation & Research Assistant.

Modes:
  1. Interactive CLI  – run `python app.py`
  2. FastAPI server   – run `uvicorn app:api --reload`
                        POST /ask  {"question": "..."}
"""

from __future__ import annotations

import sys
from typing import Optional

from retriever import Retriever
from agent import Agent
from evaluator import evaluate


# ------------------------------------------------------------------ #
#  Bootstrap                                                          #
# ------------------------------------------------------------------ #

KNOWLEDGE_BASE_PATH = "data/docs.txt"


def build_pipeline(kb_path: str = KNOWLEDGE_BASE_PATH):
    """Initialise and return (retriever, agent) ready to serve queries."""
    retriever = Retriever()
    retriever.load_file(kb_path)
    print(f"[System] Loaded {retriever.corpus_size} chunks from '{kb_path}'.")
    agent = Agent(retriever=retriever)
    return retriever, agent


# ------------------------------------------------------------------ #
#  Core ask() function                                                #
# ------------------------------------------------------------------ #

def ask(question: str, agent: Agent) -> dict:
    """
    Run the full pipeline for a single question.

    Returns a dict with keys: question, answer, query_type,
    sub_questions, evaluation, warnings.
    """
    response = agent.run(question)
    eval_result = evaluate(response.answer, response.retrieved_chunks)

    print(f"[Evaluator] {eval_result.summary()}")

    return {
        "question": response.question,
        "answer": response.answer,
        "query_type": response.query_type,
        "sub_questions": response.sub_questions,
        "evaluation": {
            "hallucination_score": eval_result.hallucination_score,
            "hallucination_risk": eval_result.hallucination_risk,
            "context_overlap": eval_result.context_overlap_label,
            "length_ok": eval_result.length_ok,
            "passed": eval_result.passed,
        },
        "warnings": eval_result.warnings,
    }


# ------------------------------------------------------------------ #
#  CLI loop                                                           #
# ------------------------------------------------------------------ #

def run_cli() -> None:
    """Interactive command-line loop."""
    print("=" * 60)
    print("  AI Investigation & Research Assistant")
    print("  Type 'exit' or 'quit' to stop.")
    print("=" * 60)

    _, agent = build_pipeline()

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[System] Goodbye.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("[System] Goodbye.")
            break

        result = ask(question, agent)

        print(f"\nAnswer:\n{result['answer']}")
        risk = result["evaluation"]["hallucination_risk"]
        score = result["evaluation"]["hallucination_score"]
        print(f"\nHallucination Risk: {risk} (score: {score:.2f})")

        if result["warnings"]:
            print("\nWarnings:")
            for w in result["warnings"]:
                print(f"  ⚠  {w}")


# ------------------------------------------------------------------ #
#  FastAPI server (optional)                                          #
# ------------------------------------------------------------------ #

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    api = FastAPI(
        title="AI Investigation & Research Assistant",
        description="Agentic RAG system with hallucination evaluation.",
        version="1.0.0",
    )

    # Initialise pipeline once at startup
    _retriever: Optional[Retriever] = None
    _agent: Optional[Agent] = None

    @api.on_event("startup")
    def _startup():
        global _retriever, _agent
        _retriever, _agent = build_pipeline()

    class AskRequest(BaseModel):
        question: str

    @api.post("/ask")
    def ask_endpoint(req: AskRequest):
        if not req.question.strip():
            raise HTTPException(status_code=400, detail="Question must not be empty.")
        return ask(req.question, _agent)

    @api.get("/health")
    def health():
        return {"status": "ok", "corpus_size": _retriever.corpus_size if _retriever else 0}

except ImportError:
    # FastAPI not installed – CLI-only mode
    api = None  # type: ignore


# ------------------------------------------------------------------ #
#  Entrypoint                                                         #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    run_cli()
