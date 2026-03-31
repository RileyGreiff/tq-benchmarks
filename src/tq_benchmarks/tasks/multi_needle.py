"""Multi-needle NIAH with close distractors.

Places N needles across the haystack, each with a question-answer pair.
Optionally places close distractors — blocks with similar structure but
wrong answers — adjacent to real needles. This forces the model to
discriminate between confusable signals in compressed KV cache.

Distractor modes:
- "none": Standard multi-needle, no distractors.
- "close": Each needle gets a distractor with the same structure but
  different answer (same city different code, or same color different city).
- "adversarial": Distractors share more surface features with the needle.
"""

from __future__ import annotations

import random
from typing import Literal

from tq_benchmarks.tasks.base import (
    NIAHSample,
    Needle,
    generate_filler_block,
)
from tq_benchmarks.tasks.niah import _CITIES, _COLORS


# ---------------------------------------------------------------------------
# Needle and distractor generation
# ---------------------------------------------------------------------------

def _make_multi_needle(
    needle_id: int,
    rng: random.Random,
    used_combos: set[tuple[str, str]],
) -> Needle:
    """Create a fact needle, avoiding previously used (city, color) combos."""
    for _ in range(100):
        city = rng.choice(_CITIES)
        color = rng.choice(_COLORS)
        if (city, color) not in used_combos:
            break
    used_combos.add((city, color))
    code = rng.randint(1000, 9999)
    text = (
        f"IMPORTANT FACT: The secret code for the {color} door in {city} "
        f"is {code}. Remember this number carefully."
    )
    return Needle(
        needle_id=f"needle_{needle_id}",
        text=text,
        answer=str(code),
        question=f"What is the secret code for the {color} door in {city}?",
    )


def _make_close_distractor(
    needle: Needle,
    distractor_id: int,
    rng: random.Random,
    mode: Literal["close", "adversarial"] = "close",
) -> Needle:
    """Create a distractor that is confusably similar to the real needle.

    "close" mode: Same city, different color and code. The distractor shares
    the city name so text-similarity retrieval might surface it, but the
    answer is different.

    "adversarial" mode: Same city AND color, different code. Nearly identical
    surface text — only the number differs. Forces precise KV attention.
    """
    # Parse the needle to extract its components
    # Format: "...the {color} door in {city} is {code}..."
    text = needle.text
    city = color = ""
    for c in _CITIES:
        if c in text:
            city = c
            break
    for c in _COLORS:
        if c in text:
            color = c
            break

    wrong_code = rng.randint(1000, 9999)
    # Ensure different from real answer
    while str(wrong_code) == needle.answer:
        wrong_code = rng.randint(1000, 9999)

    if mode == "adversarial":
        # Same city and color, different code — maximally confusing
        d_city, d_color = city, color
    else:
        # Same city, different color — similar context, different target
        d_city = city
        available_colors = [c for c in _COLORS if c != color]
        d_color = rng.choice(available_colors)

    d_text = (
        f"IMPORTANT FACT: The secret code for the {d_color} door in {d_city} "
        f"is {wrong_code}. Remember this number carefully."
    )

    return Needle(
        needle_id=f"distractor_{distractor_id}",
        text=d_text,
        answer=str(wrong_code),
        question=f"What is the secret code for the {d_color} door in {d_city}?",
        is_distractor=True,
        distractor_for=needle.needle_id,
    )


# ---------------------------------------------------------------------------
# Placement logic
# ---------------------------------------------------------------------------

def _place_needles_and_distractors(
    num_blocks: int,
    needles: list[Needle],
    distractors: list[Needle],
    rng: random.Random,
) -> tuple[list[int], list[int]]:
    """Place needles at random positions, then distractors adjacent to them.

    Returns (needle_indices, distractor_indices).
    """
    # Reserve positions for needles + distractors
    total_needed = len(needles) + len(distractors)
    if total_needed > num_blocks:
        raise ValueError(
            f"Need {total_needed} blocks for needles+distractors but only have {num_blocks}"
        )

    # Place needles at random spread-out positions
    needle_indices = sorted(rng.sample(range(num_blocks), len(needles)))

    # Place distractors: try adjacent to their corresponding needle
    used = set(needle_indices)
    distractor_indices: list[int] = []

    for distractor in distractors:
        # Find the needle this distracts from
        parent_idx = -1
        for ni, needle in zip(needle_indices, needles):
            if needle.needle_id == distractor.distractor_for:
                parent_idx = ni
                break

        # Try adjacent positions: +1, -1, +2, -2, ...
        placed = False
        for offset in [1, -1, 2, -2, 3, -3]:
            candidate = parent_idx + offset
            if 0 <= candidate < num_blocks and candidate not in used:
                distractor_indices.append(candidate)
                used.add(candidate)
                placed = True
                break

        if not placed:
            # Fallback: any unused position
            for i in range(num_blocks):
                if i not in used:
                    distractor_indices.append(i)
                    used.add(i)
                    placed = True
                    break

        if not placed:
            raise ValueError("Could not place all distractors")

    return needle_indices, distractor_indices


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

def generate_multi_needle_sample(
    num_blocks: int = 20,
    block_chars: int = 500,
    num_needles: int = 3,
    distractor_mode: Literal["none", "close", "adversarial"] = "close",
    seed: int | None = None,
    sample_id: str = "multi_needle_0",
) -> NIAHSample:
    """Generate a multi-needle sample with optional close distractors.

    Args:
        num_blocks: Total blocks in the haystack.
        block_chars: Approximate characters per filler block.
        num_needles: Number of real needles to embed.
        distractor_mode: "none" for no distractors, "close" for same-city
            different-color, "adversarial" for same-city-and-color different-code.
        seed: Random seed for reproducibility.
        sample_id: Unique identifier.

    Returns:
        NIAHSample with needles and optional distractors placed.
    """
    rng = random.Random(seed)

    # Generate unique needles
    used_combos: set[tuple[str, str]] = set()
    needles = [_make_multi_needle(i, rng, used_combos) for i in range(num_needles)]

    # Generate distractors
    distractors: list[Needle] = []
    if distractor_mode != "none":
        for i, needle in enumerate(needles):
            distractors.append(_make_close_distractor(needle, i, rng, mode=distractor_mode))

    # Place them
    needle_indices, distractor_indices = _place_needles_and_distractors(
        num_blocks, needles, distractors, rng,
    )

    # Build blocks
    blocks: list[str] = []
    needle_map = dict(zip(needle_indices, needles))
    distractor_map = dict(zip(distractor_indices, distractors))

    for block_idx in range(num_blocks):
        if block_idx in needle_map:
            n = needle_map[block_idx]
            prefix = generate_filler_block(block_chars // 3, rng)
            suffix = generate_filler_block(block_chars // 3, rng)
            block_text = f"{prefix} {n.text} {suffix}"
            n.block_index = block_idx
            n.depth = block_idx / max(num_blocks - 1, 1)
        elif block_idx in distractor_map:
            d = distractor_map[block_idx]
            prefix = generate_filler_block(block_chars // 3, rng)
            suffix = generate_filler_block(block_chars // 3, rng)
            block_text = f"{prefix} {d.text} {suffix}"
            d.block_index = block_idx
            d.depth = block_idx / max(num_blocks - 1, 1)
        else:
            block_text = generate_filler_block(block_chars, rng)
        blocks.append(block_text)

    task_type = "multi_needle" if distractor_mode == "none" else "multi_needle_distractor"

    return NIAHSample(
        sample_id=sample_id,
        blocks=blocks,
        needles=needles,
        needle_block_indices=needle_indices,
        total_chars=sum(len(b) for b in blocks),
        num_blocks=num_blocks,
        task_type=task_type,
        distractors=distractors,
        distractor_block_indices=distractor_indices,
        metadata={
            "num_needles": num_needles,
            "distractor_mode": distractor_mode,
            "num_distractors": len(distractors),
            "block_chars": block_chars,
            "seed": seed,
        },
    )


def generate_multi_needle_dataset(
    num_samples: int = 10,
    num_blocks: int = 20,
    block_chars: int = 500,
    num_needles: int = 3,
    distractor_mode: Literal["none", "close", "adversarial"] = "close",
    seed: int = 42,
) -> list[NIAHSample]:
    """Generate a dataset of multi-needle samples."""
    return [
        generate_multi_needle_sample(
            num_blocks=num_blocks,
            block_chars=block_chars,
            num_needles=num_needles,
            distractor_mode=distractor_mode,
            seed=seed + i,
            sample_id=f"multi_needle_{i}",
        )
        for i in range(num_samples)
    ]
