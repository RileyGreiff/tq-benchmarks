"""Answer scoring for single and multi-needle tasks.

Supports:
- Single-needle: binary substring match
- Multi-needle: per-needle scoring with distractor confusion detection
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from tq_benchmarks.tasks.base import Needle


def score_answer(model_answer: str, expected: str) -> bool:
    """Score a single answer — True if expected substring is in the model output.

    Normalizes whitespace and punctuation before matching so that
    tokenization artifacts (e.g. "550 6" for "5506") don't cause
    false negatives.
    """
    answer = model_answer.lower().strip()
    exp = expected.lower().strip()

    if exp in answer:
        return True

    # Normalize: collapse whitespace and strip punctuation
    answer_norm = re.sub(r"[\s.,;:!?'\"-]+", "", answer)
    exp_norm = re.sub(r"[\s.,;:!?'\"-]+", "", exp)
    return exp_norm in answer_norm


@dataclass
class MultiNeedleScore:
    """Scoring result for a multi-needle task.

    Attributes:
        needles_found: Number of real needles correctly answered.
        needles_total: Total number of real needles.
        needle_accuracy: Fraction of needles found correctly.
        all_correct: True if every needle was answered correctly.
        distractor_confusions: Number of times a distractor answer was given
            instead of the real answer.
        per_needle: Per-needle scoring details.
    """
    needles_found: int = 0
    needles_total: int = 0
    needle_accuracy: float = 0.0
    all_correct: bool = False
    distractor_confusions: int = 0
    per_needle: list[dict] = field(default_factory=list)


def score_multi_needle(
    model_answers: list[str],
    needles: list[Needle],
    distractors: list[Needle] | None = None,
) -> MultiNeedleScore:
    """Score a multi-needle task.

    Args:
        model_answers: List of model answers, one per needle question
            (in the same order as needles).
        needles: The real needles.
        distractors: Optional distractor needles for confusion detection.

    Returns:
        MultiNeedleScore with per-needle details.
    """
    if len(model_answers) != len(needles):
        raise ValueError(
            f"Got {len(model_answers)} answers for {len(needles)} needles"
        )

    # Build distractor lookup: needle_id -> distractor answers
    distractor_answers: dict[str, list[str]] = {}
    if distractors:
        for d in distractors:
            if d.distractor_for:
                distractor_answers.setdefault(d.distractor_for, []).append(d.answer)

    found = 0
    confusions = 0
    per_needle: list[dict] = []

    for answer, needle in zip(model_answers, needles):
        correct = score_answer(answer, needle.answer)
        if correct:
            found += 1

        # Check if model gave a distractor's answer instead
        confused = False
        if not correct and needle.needle_id in distractor_answers:
            for d_answer in distractor_answers[needle.needle_id]:
                if score_answer(answer, d_answer):
                    confused = True
                    confusions += 1
                    break

        per_needle.append({
            "needle_id": needle.needle_id,
            "expected": needle.answer,
            "correct": correct,
            "distractor_confused": confused,
        })

    total = len(needles)
    accuracy = found / total if total > 0 else 0.0

    return MultiNeedleScore(
        needles_found=found,
        needles_total=total,
        needle_accuracy=accuracy,
        all_correct=(found == total),
        distractor_confusions=confusions,
        per_needle=per_needle,
    )
