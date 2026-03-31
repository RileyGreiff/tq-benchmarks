"""Sweep configuration with support for bit-budget axis and task types.

Extends the original SweepConfig with:
- Parameterized compression methods (e.g., "turboquant_mse_3b")
- Task type axis (single_needle, multi_needle, multi_needle_distractor)
- Bit-budget filtering (only generate combos that make sense)
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from tq_benchmarks.tasks.base import TaskType


class SweepConfig(BaseModel):
    """Parameter space for a compression benchmark sweep.

    Attributes:
        modes: Eval modes to test.
        bank_sizes: Number of blocks in the memory bank.
        block_chars: Character count per block.
        top_k_values: Number of blocks to retrieve.
        compression_methods: Compression method names. Supports parameterized
            names like "turboquant_mse_3b", "turboquant_mse_2b".
        task_types: Task types to generate samples for.
        num_needles: Number of needles for multi-needle tasks.
        distractor_mode: Distractor mode for multi_needle_distractor tasks.
        num_trials: Repeated trials per combination.
        seed_base: Base random seed.
        router_engine: Router backend.
        max_new_tokens: Max tokens to generate.
        max_context_chars: Max context chars.
        exclude_dense_above: Skip dense mode above this bank size.
    """

    model_config = ConfigDict(extra="forbid")

    modes: list[str] = ["kv_inject", "kv_inject_compressed", "oracle_kv_inject_compressed"]
    bank_sizes: list[int] = [10, 50]
    block_chars: list[int] = [500]
    top_k_values: list[int] = [3, 5]
    compression_methods: list[str] = ["none", "int4", "turboquant_mse"]
    task_types: list[str] = ["single_needle"]
    num_needles: int = 3
    distractor_mode: str = "close"
    num_trials: int = 1
    seed_base: int = 42
    router_engine: str = "torch_cosine"
    max_new_tokens: int = 64
    max_context_chars: int | None = None
    exclude_dense_above: int = 30

    @field_validator("bank_sizes", "block_chars", "top_k_values")
    @classmethod
    def _positive_lists(cls, v: list[int]) -> list[int]:
        if any(x <= 0 for x in v):
            raise ValueError("All values must be positive")
        return v

    @field_validator("num_trials")
    @classmethod
    def _positive_trials(cls, v: int) -> int:
        if v < 1:
            raise ValueError("num_trials must be >= 1")
        return v

    def parameter_grid(self) -> list[dict[str, Any]]:
        """Generate the cross-product of sweep parameters with filtering."""
        combos = list(itertools.product(
            self.modes,
            self.bank_sizes,
            self.block_chars,
            self.top_k_values,
            self.compression_methods,
            self.task_types,
        ))

        grid = []
        for mode, bank_size, bchars, top_k, comp, task_type in combos:
            # Dense mode limits
            if mode == "dense" and bank_size > self.exclude_dense_above:
                continue
            if mode == "dense" and (top_k != self.top_k_values[0] or comp != self.compression_methods[0]):
                continue

            # Non-compression modes: only "none"
            _no_comp_modes = ("dense", "sparse", "sparse_text", "kv_inject", "oracle_kv_inject")
            if mode in _no_comp_modes and comp != "none":
                continue

            # Compression modes need a compressor
            _comp_modes = (
                "kv_inject_compressed", "oracle_kv_inject_compressed",
                "compression_only", "sparse_plus_compression", "oracle_plus_compression",
            )
            if mode in _comp_modes and comp == "none":
                continue

            grid.append({
                "mode": mode,
                "bank_size": bank_size,
                "block_chars": bchars,
                "top_k": top_k,
                "compression_method": comp,
                "task_type": task_type,
            })

        return grid

    def total_runs(self) -> int:
        return len(self.parameter_grid()) * self.num_trials


@dataclass
class SweepRunRecord:
    """Results from a single sweep run."""
    params: dict[str, Any] = field(default_factory=dict)
    trial: int = 0
    run_id: str = ""
    accuracy: float = 0.0
    needle_accuracy: float = 0.0
    all_correct_rate: float = 0.0
    distractor_confusions: int = 0
    recall_at_k: float = 0.0
    mrr: float = 0.0
    hit_rate: float = 0.0
    wall_time_ms: float = 0.0
    peak_gpu_mb: float = 0.0
    peak_ram_mb: float = 0.0
    bytes_fetched: int = 0
    compression_ratio: float = 0.0
    effective_bpv: float = 0.0
    tokens_per_second: float = 0.0

    def to_flat_dict(self) -> dict[str, Any]:
        d = dict(self.params)
        d.update({
            "trial": self.trial,
            "run_id": self.run_id,
            "accuracy": round(self.accuracy, 4),
            "needle_accuracy": round(self.needle_accuracy, 4),
            "all_correct_rate": round(self.all_correct_rate, 4),
            "distractor_confusions": self.distractor_confusions,
            "recall_at_k": round(self.recall_at_k, 4),
            "mrr": round(self.mrr, 4),
            "hit_rate": round(self.hit_rate, 4),
            "wall_time_ms": round(self.wall_time_ms, 2),
            "peak_gpu_mb": round(self.peak_gpu_mb, 1),
            "peak_ram_mb": round(self.peak_ram_mb, 1),
            "bytes_fetched": self.bytes_fetched,
            "compression_ratio": round(self.compression_ratio, 2),
            "effective_bpv": round(self.effective_bpv, 2),
            "tokens_per_second": round(self.tokens_per_second, 2),
        })
        return d


@dataclass
class SweepResult:
    """Aggregated results from a full sweep."""
    config: SweepConfig
    records: list[SweepRunRecord] = field(default_factory=list)

    def summary_table(self) -> list[dict[str, Any]]:
        return [r.to_flat_dict() for r in self.records]

    def averaged_summary(self) -> list[dict[str, Any]]:
        groups: dict[str, list[SweepRunRecord]] = defaultdict(list)
        for rec in self.records:
            key = str(sorted(rec.params.items()))
            groups[key].append(rec)

        averaged = []
        metric_keys = [
            "accuracy", "needle_accuracy", "all_correct_rate",
            "distractor_confusions", "recall_at_k", "mrr", "hit_rate",
            "wall_time_ms", "peak_gpu_mb", "peak_ram_mb",
            "bytes_fetched", "compression_ratio", "effective_bpv",
            "tokens_per_second",
        ]
        for group_recs in groups.values():
            n = len(group_recs)
            row = dict(group_recs[0].params)
            row["num_trials"] = n
            for key in metric_keys:
                vals = [getattr(r, key) for r in group_recs]
                row[key] = round(sum(vals) / n, 4) if n > 0 else 0.0
            averaged.append(row)

        return averaged


def parse_compression_method(method: str) -> dict[str, Any]:
    """Parse a parameterized compression method string.

    Examples:
        "int4" -> {"method": "int4"}
        "turboquant_mse" -> {"method": "turboquant_mse", "bits": 4}
        "turboquant_mse_3b" -> {"method": "turboquant_mse", "bits": 3}
        "turboquant_mse_2b" -> {"method": "turboquant_mse", "bits": 2}

    Returns:
        Dict with "method" and optional "bits" keys.
    """
    if method.startswith("turboquant_mse_") and method.endswith("b"):
        bits_str = method[len("turboquant_mse_"):-1]
        return {"method": "turboquant_mse", "bits": int(bits_str)}
    elif method == "turboquant_mse":
        return {"method": "turboquant_mse", "bits": 4}
    else:
        return {"method": method}
