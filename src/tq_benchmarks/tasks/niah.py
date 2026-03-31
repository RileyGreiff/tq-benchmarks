"""Single-needle NIAH task generator.

Adapted from msa_turboquant_local's niah.py to work with the benchmark
package's data structures.
"""

from __future__ import annotations

import random
from typing import Literal

from tq_benchmarks.tasks.base import (
    NIAHSample,
    Needle,
    generate_filler_block,
    generate_passkey,
)


# ---------------------------------------------------------------------------
# Needle templates
# ---------------------------------------------------------------------------

_CITIES = [
    "Paris", "Tokyo", "Berlin", "Mumbai", "Sydney",
    "Cairo", "Toronto", "Santiago", "Oslo", "Bangkok",
]

_COLORS = [
    "red", "blue", "green", "purple", "orange",
    "silver", "golden", "crimson", "turquoise", "amber",
]


def make_fact_needle(fact_id: int = 0, rng: random.Random | None = None) -> Needle:
    rng = rng or random.Random()
    city = rng.choice(_CITIES)
    color = rng.choice(_COLORS)
    secret_number = rng.randint(1000, 9999)
    text = (
        f"IMPORTANT FACT: The secret code for the {color} door in {city} "
        f"is {secret_number}. Remember this number carefully."
    )
    question = f"What is the secret code for the {color} door in {city}?"
    answer = str(secret_number)
    return Needle(needle_id=f"fact_{fact_id}", text=text, answer=answer, question=question)


def make_passkey_needle(passkey_id: int = 0, rng: random.Random | None = None) -> Needle:
    rng = rng or random.Random()
    passkey = generate_passkey(5, rng)
    text = f"The passkey is {passkey}. Please remember it."
    return Needle(
        needle_id=f"passkey_{passkey_id}", text=text, answer=passkey,
        question="What is the passkey?",
    )


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------

def _compute_needle_positions(
    num_blocks: int,
    num_needles: int,
    position: Literal["random", "early", "middle", "late"] | float,
    rng: random.Random,
) -> list[int]:
    if num_needles > num_blocks:
        raise ValueError(f"Cannot place {num_needles} needles in {num_blocks} blocks")
    if isinstance(position, (int, float)) and not isinstance(position, bool):
        center = int(position * (num_blocks - 1))
        indices = set()
        for i in range(num_needles):
            idx = min(max(center + i - num_needles // 2, 0), num_blocks - 1)
            indices.add(idx)
        offset = 1
        while len(indices) < num_needles:
            for candidate in [center + offset, center - offset]:
                if 0 <= candidate < num_blocks and candidate not in indices:
                    indices.add(candidate)
                    if len(indices) >= num_needles:
                        break
            offset += 1
        return sorted(indices)
    if position == "random":
        return sorted(rng.sample(range(num_blocks), num_needles))
    elif position == "early":
        end = max(num_needles, num_blocks // 4)
        return sorted(rng.sample(range(end), num_needles))
    elif position == "middle":
        start = num_blocks // 4
        end = max(start + num_blocks // 2, start + num_needles)
        return sorted(rng.sample(range(start, min(end, num_blocks)), num_needles))
    elif position == "late":
        start = max(0, num_blocks - max(num_needles, num_blocks // 4))
        return sorted(rng.sample(range(start, num_blocks), num_needles))
    else:
        raise ValueError(f"Unknown position strategy: {position}")


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

def generate_niah_sample(
    num_blocks: int = 20,
    block_chars: int = 500,
    num_needles: int = 1,
    needle_type: Literal["fact", "passkey"] = "fact",
    position: Literal["random", "early", "middle", "late"] | float = "random",
    seed: int | None = None,
    sample_id: str = "niah_0",
) -> NIAHSample:
    """Generate a single needle-in-a-haystack sample."""
    rng = random.Random(seed)
    needles: list[Needle] = []
    for i in range(num_needles):
        if needle_type == "fact":
            needles.append(make_fact_needle(fact_id=i, rng=rng))
        elif needle_type == "passkey":
            needles.append(make_passkey_needle(passkey_id=i, rng=rng))
        else:
            raise ValueError(f"Unknown needle_type: {needle_type}")

    needle_indices = _compute_needle_positions(num_blocks, num_needles, position, rng)
    blocks: list[str] = []
    needle_iter = iter(needles)
    placed: list[Needle] = []

    for block_idx in range(num_blocks):
        if block_idx in needle_indices:
            needle = next(needle_iter)
            prefix = generate_filler_block(block_chars // 3, rng)
            suffix = generate_filler_block(block_chars // 3, rng)
            block_text = f"{prefix} {needle.text} {suffix}"
            needle.block_index = block_idx
            needle.depth = block_idx / max(num_blocks - 1, 1)
            placed.append(needle)
        else:
            block_text = generate_filler_block(block_chars, rng)
        blocks.append(block_text)

    return NIAHSample(
        sample_id=sample_id,
        blocks=blocks,
        needles=placed,
        needle_block_indices=needle_indices,
        total_chars=sum(len(b) for b in blocks),
        num_blocks=num_blocks,
        task_type="single_needle",
        metadata={
            "num_needles": num_needles,
            "needle_type": needle_type,
            "position": position if isinstance(position, str) else float(position),
            "block_chars": block_chars,
            "seed": seed,
        },
    )


def generate_niah_dataset(
    num_samples: int = 10,
    num_blocks_list: list[int] | None = None,
    block_chars: int = 500,
    num_needles: int = 1,
    needle_type: Literal["fact", "passkey"] = "fact",
    position: Literal["random", "early", "middle", "late"] | float = "random",
    seed: int = 42,
) -> list[NIAHSample]:
    """Generate a dataset of NIAH samples."""
    samples: list[NIAHSample] = []
    if num_blocks_list is not None:
        for i, nb in enumerate(num_blocks_list):
            samples.append(generate_niah_sample(
                num_blocks=nb, block_chars=block_chars, num_needles=num_needles,
                needle_type=needle_type, position=position, seed=seed + i,
                sample_id=f"niah_{i}_nb{nb}",
            ))
    else:
        for i in range(num_samples):
            samples.append(generate_niah_sample(
                num_blocks=20, block_chars=block_chars, num_needles=num_needles,
                needle_type=needle_type, position=position, seed=seed + i,
                sample_id=f"niah_{i}",
            ))
    return samples
