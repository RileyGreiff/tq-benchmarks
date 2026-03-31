"""Base data structures for evaluation tasks.

These are the core types shared across all task generators (single-needle,
multi-needle, multi-hop, etc.).
"""

from __future__ import annotations

import json
import random
import string
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal


# ---------------------------------------------------------------------------
# Task types
# ---------------------------------------------------------------------------

TaskType = Literal[
    "single_needle",
    "multi_needle",
    "multi_needle_distractor",
    "multi_hop_2",
    "multi_hop_3",
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Needle:
    """A target fact to be hidden in the haystack.

    Attributes:
        needle_id: Unique identifier.
        text: The needle text content embedded in a block.
        answer: The expected answer.
        question: The question that should retrieve this needle.
        block_index: Which block the needle was placed in.
        depth: Relative position in the haystack (0.0 = start, 1.0 = end).
        is_distractor: True if this is a distractor needle (wrong answer).
        distractor_for: needle_id of the real needle this distracts from.
    """
    needle_id: str
    text: str
    answer: str
    question: str
    block_index: int = -1
    depth: float = 0.0
    is_distractor: bool = False
    distractor_for: str = ""


@dataclass
class NIAHSample:
    """A single evaluation sample with blocks, needles, and metadata.

    Works for all task types: single-needle, multi-needle, multi-needle
    with distractors, multi-hop.
    """
    sample_id: str
    blocks: list[str]
    needles: list[Needle]
    needle_block_indices: list[int]
    total_chars: int
    num_blocks: int
    task_type: TaskType = "single_needle"
    distractors: list[Needle] = field(default_factory=list)
    distractor_block_indices: list[int] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def full_context(self) -> str:
        return "\n\n".join(self.blocks)

    @property
    def all_gold_indices(self) -> list[int]:
        """All block indices the model should ideally retrieve (needles only)."""
        return self.needle_block_indices

    @property
    def all_relevant_indices(self) -> list[int]:
        """All indices with any signal (needles + distractors)."""
        return sorted(set(self.needle_block_indices + self.distractor_block_indices))

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "blocks": self.blocks,
            "needles": [asdict(n) for n in self.needles],
            "needle_block_indices": self.needle_block_indices,
            "total_chars": self.total_chars,
            "num_blocks": self.num_blocks,
            "task_type": self.task_type,
            "distractors": [asdict(d) for d in self.distractors],
            "distractor_block_indices": self.distractor_block_indices,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> NIAHSample:
        needles = [Needle(**n) for n in d["needles"]]
        distractors = [Needle(**n) for n in d.get("distractors", [])]
        return cls(
            sample_id=d["sample_id"],
            blocks=d["blocks"],
            needles=needles,
            needle_block_indices=d["needle_block_indices"],
            total_chars=d["total_chars"],
            num_blocks=d["num_blocks"],
            task_type=d.get("task_type", "single_needle"),
            distractors=distractors,
            distractor_block_indices=d.get("distractor_block_indices", []),
            metadata=d.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Text generators (shared across task types)
# ---------------------------------------------------------------------------

_FILLER_TOPICS = [
    "The history of bridge construction spans thousands of years, from ancient "
    "stone arches to modern suspension bridges. Engineers have continuously "
    "improved materials and designs to create longer, stronger structures.",

    "Ocean currents play a vital role in regulating Earth's climate. The Gulf "
    "Stream, for instance, carries warm water from the tropics northward, "
    "moderating temperatures in Western Europe.",

    "The process of photosynthesis converts sunlight, water, and carbon dioxide "
    "into glucose and oxygen. This fundamental biological process sustains "
    "nearly all life on Earth.",

    "Medieval European castles served both as residences and military "
    "fortifications. Their design evolved from simple wooden structures to "
    "elaborate stone complexes with multiple layers of defense.",

    "The development of the printing press in the 15th century revolutionized "
    "information dissemination. Books became more accessible, literacy rates "
    "increased, and new ideas spread rapidly across Europe.",

    "Volcanic activity shapes landscapes through both destructive and creative "
    "forces. Lava flows can destroy existing terrain while simultaneously "
    "building new land masses and enriching soil with minerals.",

    "The study of ancient languages has revealed connections between seemingly "
    "unrelated cultures. Linguistic analysis helps historians trace migration "
    "patterns and cultural exchanges across millennia.",

    "Railroad networks transformed commerce and society in the 19th century. "
    "They enabled rapid transport of goods, created new towns, and connected "
    "remote regions to urban centers.",

    "Coral reefs support an extraordinary diversity of marine life despite "
    "covering less than one percent of the ocean floor. These ecosystems are "
    "sensitive indicators of ocean health.",

    "The invention of the telescope in the early 17th century opened new "
    "frontiers in astronomy. Galileo's observations of Jupiter's moons "
    "provided evidence supporting the heliocentric model of the solar system.",

    "Traditional fermentation techniques have been used for thousands of years "
    "to preserve food and create beverages. The biochemical processes involved "
    "were not understood until the work of Louis Pasteur.",

    "Desert ecosystems demonstrate remarkable adaptations to extreme "
    "conditions. Plants like cacti have evolved specialized water storage "
    "mechanisms, while animals often adopt nocturnal behaviors.",
]


def generate_filler_block(target_chars: int, rng: random.Random) -> str:
    """Generate a block of plausible filler text."""
    parts: list[str] = []
    current_len = 0
    while current_len < target_chars:
        topic = rng.choice(_FILLER_TOPICS)
        parts.append(topic)
        current_len += len(topic) + 1
    text = " ".join(parts)
    if len(text) > target_chars:
        truncated = text[:target_chars]
        last_period = truncated.rfind(".")
        if last_period > target_chars * 0.7:
            text = truncated[:last_period + 1]
        else:
            text = truncated
    return text


def generate_passkey(length: int = 5, rng: random.Random | None = None) -> str:
    rng = rng or random.Random()
    return "".join(rng.choices(string.digits, k=length))


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_dataset(samples: list[NIAHSample], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "num_samples": len(samples),
        "samples": [s.to_dict() for s in samples],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return path


def load_dataset(path: Path | str) -> list[NIAHSample]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [NIAHSample.from_dict(s) for s in data["samples"]]
