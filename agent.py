"""
agent.py
--------
Query Planner / Reasoning Agent.

Responsibilities:
  1. Classify an incoming query as *simple* or *complex*.
  2. Decompose complex queries into sub-questions.
  3. Orchestrate retrieval for each sub-question or for the single query.
  4. Call the LLM (or mock) with the assembled context.
  5. Return a structured AgentResponse.
"""

from __future__ import annotations

import os
import re
import textwrap
from dataclasses import dataclass, field
from typing import List, Optional

from retriever import Retriever, RetrievedChunk, build_context


# ------------------------------------------------------------------ #
#  Data structures                                                     #
# ------------------------------------------------------------------ #

@dataclass
class AgentResponse:
    """Structured response produced by the agent."""
    question: str
    answer: str
    query_type: str                      # "simple" | "complex"
    sub_questions: List[str]             # empty for simple queries
    retrieved_chunks: List[RetrievedChunk]
    context_used: str
    raw_prompt: str


# ------------------------------------------------------------------ #
#  Query classification                                               #
# ------------------------------------------------------------------ #

# Signals that typically indicate a complex, multi-part query
_COMPLEX_PATTERNS = [
    r"\band\b.{1,60}\?",        # "X and Y?"
    r"\bcompare\b",
    r"\bdifference between\b",
    r"\bhow does .+ relate\b",
    r"\bwhat are the (steps|stages|phases)\b",
    r"\bwhy .+ and (also|additionally)\b",
    r"\blist .+ (and|as well as)\b",
]

_COMPLEX_RE = re.compile("|".join(_COMPLEX_PATTERNS), re.IGNORECASE)


def classify_query(question: str) -> str:
    """
    Return "complex" if the question appears to require multi-step
    reasoning, otherwise return "simple".
    """
    word_count = len(question.split())
    has_complex_signal = bool(_COMPLEX_RE.search(question))

    if word_count > 20 or has_complex_signal:
        return "complex"
    return "simple"


# ------------------------------------------------------------------ #
#  Query decomposition                                                #
# ------------------------------------------------------------------ #

def decompose_query(question: str) -> List[str]:
    """
    Naively split a complex question into sub-questions.

    Strategy:
      - If the question contains " and " joining two clauses, split there.
      - Otherwise return a list with the original question only.

    This can be swapped out for an LLM-based decomposer.
    """
    parts: List[str] = []

    # Split on " and " only when both sides look like questions/clauses
    segments = re.split(r"\s+and\s+", question, flags=re.IGNORECASE)
    if len(segments) > 1:
        for seg in segments:
            seg = seg.strip().rstrip("?").strip()
            if seg:
                parts.append(seg + "?")
    else:
        parts = [question]

    return parts


# ------------------------------------------------------------------ #
#  LLM call (OpenAI with mock fallback)                              #
# ------------------------------------------------------------------ #

def _call_llm(prompt: str) -> str:
    """
    Send prompt to OpenAI chat completions.
    Falls back to a context-only mock if the SDK or key is unavailable.
    """
    api_key = os.environ.get("OPENAI_API_KEY", "")

    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=512,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            print(f"[Agent] OpenAI call failed ({exc}), falling back to mock.")

    # ---- Mock fallback: extract key sentences from context ----
    return _mock_response(prompt)


def _mock_response(prompt: str) -> str:
    """
    Minimal mock: return the first 3 sentences from the context block
    embedded in the prompt, framing them as an answer.
    """
    # Extract the context section from the prompt
    context_match = re.search(
        r"Context:\n(.*?)\nQuestion:", prompt, re.DOTALL
    )
    if not context_match:
        return "I could not find relevant information to answer this question."

    context = context_match.group(1).strip()

    # Pull up to 3 sentences
    sentences = re.split(r"(?<=[.!?])\s+", context)
    answer_sentences = [s for s in sentences if len(s) > 20][:3]

    if not answer_sentences:
        return "Based on the available context, no specific answer could be formed."

    return " ".join(answer_sentences)


# ------------------------------------------------------------------ #
#  Prompt builder                                                     #
# ------------------------------------------------------------------ #

def _build_prompt(question: str, context: str) -> str:
    return textwrap.dedent(f"""
        You are a precise research assistant. Answer the question using ONLY
        the provided context. If the context does not contain enough information
        to answer, say so honestly. Do not fabricate facts.

        Context:
        {context}

        Question: {question}

        Answer:
    """).strip()


# ------------------------------------------------------------------ #
#  Main agent orchestrator                                            #
# ------------------------------------------------------------------ #

class Agent:
    """
    Agentic RAG orchestrator.

    Usage
    -----
    >>> from retriever import Retriever
    >>> from agent import Agent
    >>> r = Retriever()
    >>> r.load_file("data/docs.txt")
    >>> agent = Agent(retriever=r)
    >>> response = agent.run("What is RAG?")
    >>> print(response.answer)
    """

    def __init__(self, retriever: Retriever, top_k: int = 4) -> None:
        self.retriever = retriever
        self.top_k = top_k

    def run(self, question: str) -> AgentResponse:
        """
        Full pipeline: classify → decompose → retrieve → generate.

        Args:
            question: User's natural-language question.

        Returns:
            AgentResponse with answer, metadata, and retrieved chunks.
        """
        query_type = classify_query(question)
        print(f"[Agent] Query classified as: {query_type}")

        # --- Determine sub-questions ---
        if query_type == "complex":
            sub_questions = decompose_query(question)
        else:
            sub_questions = []

        queries_to_retrieve = sub_questions if sub_questions else [question]

        # --- Retrieve for each sub-question and merge ---
        all_chunks: List[RetrievedChunk] = []
        seen_texts: set = set()

        for q in queries_to_retrieve:
            chunks = self.retriever.retrieve(q, top_k=self.top_k)
            for chunk in chunks:
                if chunk.text not in seen_texts:
                    all_chunks.append(chunk)
                    seen_texts.add(chunk.text)

        # Sort merged results by score descending
        all_chunks.sort(key=lambda c: c.score, reverse=True)
        top_chunks = all_chunks[: self.top_k]

        print(
            f"[Retriever] Found {len(top_chunks)} relevant chunk(s)"
            + (f" (top score: {top_chunks[0].score:.2f})" if top_chunks else "")
        )

        # --- Build context & prompt ---
        context = build_context(top_chunks)
        prompt = _build_prompt(question, context)

        # --- Generate answer ---
        answer = _call_llm(prompt)

        return AgentResponse(
            question=question,
            answer=answer,
            query_type=query_type,
            sub_questions=sub_questions,
            retrieved_chunks=top_chunks,
            context_used=context,
            raw_prompt=prompt,
        )
