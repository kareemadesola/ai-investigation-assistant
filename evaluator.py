"""
evaluator.py
------------
Response evaluation layer.

Checks each agent response for three quality signals:
  1. Length check    – flags suspiciously short or empty answers.
  2. Context overlap – measures token overlap between answer and retrieved chunks.
  3. Hallucination score – derived from (1 - overlap); higher = riskier.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from retriever import RetrievedChunk


# ------------------------------------------------------------------ #
#  Data structures                                                    #
# ------------------------------------------------------------------ #

@dataclass
class EvaluationResult:
    """Quantitative quality assessment of a single agent response."""

    # Length check
    length_ok: bool
    token_count: int

    # Context overlap
    overlap_ratio: float       # [0, 1]; fraction of answer tokens found in context
    context_overlap_label: str # "HIGH" | "MEDIUM" | "LOW"

    # Hallucination
    hallucination_score: float  # [0, 1]; 0 = fully grounded, 1 = no overlap
    hallucination_risk: str     # "LOW" | "MEDIUM" | "HIGH"

    # Overall pass/fail
    passed: bool
    warnings: List[str]

    def summary(self) -> str:
        """One-line human-readable summary."""
        return (
            f"Hallucination score: {self.hallucination_score:.2f} | "
            f"Length {'OK' if self.length_ok else 'WARN'} | "
            f"Context overlap: {self.context_overlap_label}"
        )


# ------------------------------------------------------------------ #
#  Tokenisation helper                                                #
# ------------------------------------------------------------------ #

def _tokenise(text: str) -> set[str]:
    """
    Very lightweight tokeniser: lowercase, strip punctuation, return unique tokens.
    No external dependencies required.
    """
    tokens = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
    # Remove common English stop-words to reduce noise
    stop_words = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "shall",
        "should", "may", "might", "must", "can", "could", "to", "of", "in",
        "on", "at", "by", "for", "with", "about", "against", "between",
        "into", "through", "during", "before", "after", "above", "below",
        "from", "up", "down", "out", "off", "over", "under", "again",
        "then", "once", "and", "but", "or", "nor", "so", "yet", "both",
        "either", "neither", "that", "this", "these", "those", "it", "its",
        "i", "me", "my", "we", "our", "you", "your", "he", "she", "they",
        "them", "their", "what", "which", "who", "whom", "not", "no",
    }
    return {t for t in tokens if t not in stop_words and len(t) > 1}


# ------------------------------------------------------------------ #
#  Thresholds                                                         #
# ------------------------------------------------------------------ #

MIN_TOKEN_COUNT = 10          # Responses shorter than this are flagged
HIGH_OVERLAP_THRESHOLD = 0.5  # overlap_ratio >= this → HIGH overlap
LOW_OVERLAP_THRESHOLD = 0.2   # overlap_ratio <  this → LOW overlap

HIGH_HALLUCINATION_THRESHOLD = 0.7  # score >= this → HIGH risk
LOW_HALLUCINATION_THRESHOLD = 0.4   # score <  this → LOW risk


# ------------------------------------------------------------------ #
#  Core evaluator                                                     #
# ------------------------------------------------------------------ #

def evaluate(
    answer: str,
    retrieved_chunks: List[RetrievedChunk],
) -> EvaluationResult:
    """
    Evaluate an agent answer against the retrieved context.

    Args:
        answer:           The LLM (or mock) generated answer string.
        retrieved_chunks: List of RetrievedChunk objects used as context.

    Returns:
        EvaluationResult with scores, labels, and human-readable warnings.
    """
    warnings: List[str] = []

    # --- 1. Length check ---
    answer_tokens = _tokenise(answer)
    token_count = len(answer_tokens)
    length_ok = token_count >= MIN_TOKEN_COUNT
    if not length_ok:
        warnings.append(
            f"Answer is very short ({token_count} meaningful tokens). "
            "It may be incomplete."
        )

    # --- 2. Context overlap ---
    context_tokens: set[str] = set()
    for chunk in retrieved_chunks:
        context_tokens.update(_tokenise(chunk.text))

    if answer_tokens and context_tokens:
        overlap = len(answer_tokens & context_tokens)
        overlap_ratio = overlap / len(answer_tokens)
    else:
        overlap_ratio = 0.0

    if overlap_ratio >= HIGH_OVERLAP_THRESHOLD:
        context_overlap_label = "HIGH"
    elif overlap_ratio >= LOW_OVERLAP_THRESHOLD:
        context_overlap_label = "MEDIUM"
    else:
        context_overlap_label = "LOW"
        warnings.append(
            "Low context overlap detected. The answer may not be well-grounded "
            "in retrieved documents."
        )

    # --- 3. Hallucination score ---
    hallucination_score = max(0.0, 1.0 - overlap_ratio)

    if hallucination_score >= HIGH_HALLUCINATION_THRESHOLD:
        hallucination_risk = "HIGH"
        warnings.append(
            f"High hallucination risk (score: {hallucination_score:.2f}). "
            "Recommend verifying the answer against source documents."
        )
    elif hallucination_score >= LOW_HALLUCINATION_THRESHOLD:
        hallucination_risk = "MEDIUM"
    else:
        hallucination_risk = "LOW"

    # --- 4. Overall pass ---
    passed = length_ok and hallucination_risk != "HIGH"

    return EvaluationResult(
        length_ok=length_ok,
        token_count=token_count,
        overlap_ratio=round(overlap_ratio, 4),
        context_overlap_label=context_overlap_label,
        hallucination_score=round(hallucination_score, 4),
        hallucination_risk=hallucination_risk,
        passed=passed,
        warnings=warnings,
    )
