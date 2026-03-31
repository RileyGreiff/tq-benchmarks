"""Task generators for compression benchmarking."""

from tq_benchmarks.tasks.base import Needle, NIAHSample, TaskType
from tq_benchmarks.tasks.niah import generate_niah_sample, generate_niah_dataset
from tq_benchmarks.tasks.multi_needle import (
    generate_multi_needle_sample,
    generate_multi_needle_dataset,
)

__all__ = [
    "Needle",
    "NIAHSample",
    "TaskType",
    "generate_niah_sample",
    "generate_niah_dataset",
    "generate_multi_needle_sample",
    "generate_multi_needle_dataset",
]
