"""Tests for task generators: single-needle NIAH and multi-needle with distractors."""

from __future__ import annotations

import pytest

from tq_benchmarks.tasks.base import NIAHSample, Needle, save_dataset, load_dataset
from tq_benchmarks.tasks.niah import (
    generate_niah_sample,
    generate_niah_dataset,
    make_fact_needle,
    make_passkey_needle,
)
from tq_benchmarks.tasks.multi_needle import (
    generate_multi_needle_sample,
    generate_multi_needle_dataset,
)


# ---------------------------------------------------------------------------
# Single-needle NIAH
# ---------------------------------------------------------------------------

class TestNeedleGeneration:

    def test_fact_needle_has_all_fields(self) -> None:
        n = make_fact_needle(fact_id=0)
        assert n.needle_id == "fact_0"
        assert n.text
        assert n.answer
        assert n.question
        assert n.answer in n.text

    def test_passkey_needle(self) -> None:
        n = make_passkey_needle(passkey_id=0)
        assert len(n.answer) == 5
        assert n.answer.isdigit()

    def test_deterministic_with_seed(self) -> None:
        import random
        n1 = make_fact_needle(0, rng=random.Random(42))
        n2 = make_fact_needle(0, rng=random.Random(42))
        assert n1.answer == n2.answer


class TestSingleNeedleNIAH:

    def test_basic_generation(self) -> None:
        sample = generate_niah_sample(num_blocks=10, block_chars=200, seed=42)
        assert sample.num_blocks == 10
        assert len(sample.blocks) == 10
        assert len(sample.needles) == 1
        assert len(sample.needle_block_indices) == 1
        assert sample.task_type == "single_needle"

    def test_needle_embedded_in_block(self) -> None:
        sample = generate_niah_sample(num_blocks=10, block_chars=200, seed=42)
        needle = sample.needles[0]
        idx = sample.needle_block_indices[0]
        assert needle.answer in sample.blocks[idx]

    def test_multi_needle_placement(self) -> None:
        sample = generate_niah_sample(num_blocks=20, num_needles=3, seed=42)
        assert len(sample.needles) == 3
        assert len(sample.needle_block_indices) == 3
        for n, idx in zip(sample.needles, sample.needle_block_indices):
            assert n.block_index == idx
            assert n.answer in sample.blocks[idx]

    def test_deterministic(self) -> None:
        s1 = generate_niah_sample(num_blocks=10, seed=42)
        s2 = generate_niah_sample(num_blocks=10, seed=42)
        assert s1.needles[0].answer == s2.needles[0].answer
        assert s1.needle_block_indices == s2.needle_block_indices

    def test_dataset_generation(self) -> None:
        ds = generate_niah_dataset(num_samples=5, seed=42)
        assert len(ds) == 5
        assert all(isinstance(s, NIAHSample) for s in ds)

    def test_serialization_roundtrip(self, tmp_path) -> None:
        s = generate_niah_sample(num_blocks=5, seed=42)
        path = save_dataset([s], tmp_path / "test.json")
        loaded = load_dataset(path)
        assert len(loaded) == 1
        assert loaded[0].needles[0].answer == s.needles[0].answer


# ---------------------------------------------------------------------------
# Multi-needle with distractors
# ---------------------------------------------------------------------------

class TestMultiNeedleSample:

    def test_basic_no_distractors(self) -> None:
        sample = generate_multi_needle_sample(
            num_blocks=20, num_needles=3, distractor_mode="none", seed=42,
        )
        assert len(sample.needles) == 3
        assert len(sample.distractors) == 0
        assert sample.task_type == "multi_needle"
        assert len(sample.needle_block_indices) == 3

    def test_close_distractors(self) -> None:
        sample = generate_multi_needle_sample(
            num_blocks=20, num_needles=3, distractor_mode="close", seed=42,
        )
        assert len(sample.needles) == 3
        assert len(sample.distractors) == 3
        assert sample.task_type == "multi_needle_distractor"
        assert len(sample.distractor_block_indices) == 3

    def test_adversarial_distractors(self) -> None:
        sample = generate_multi_needle_sample(
            num_blocks=20, num_needles=3, distractor_mode="adversarial", seed=42,
        )
        assert len(sample.distractors) == 3
        # Adversarial: same city and color, different code
        for d, n in zip(sample.distractors, sample.needles):
            assert d.answer != n.answer
            assert d.is_distractor
            assert d.distractor_for == n.needle_id

    def test_distractors_adjacent_to_needles(self) -> None:
        sample = generate_multi_needle_sample(
            num_blocks=30, num_needles=3, distractor_mode="close", seed=42,
        )
        for d_idx, d in zip(sample.distractor_block_indices, sample.distractors):
            # Find the parent needle index
            parent_idx = None
            for n_idx, n in zip(sample.needle_block_indices, sample.needles):
                if n.needle_id == d.distractor_for:
                    parent_idx = n_idx
                    break
            assert parent_idx is not None
            # Distractor should be within 3 blocks of its parent
            assert abs(d_idx - parent_idx) <= 3

    def test_no_overlap_between_needles_and_distractors(self) -> None:
        sample = generate_multi_needle_sample(
            num_blocks=20, num_needles=3, distractor_mode="close", seed=42,
        )
        needle_set = set(sample.needle_block_indices)
        distractor_set = set(sample.distractor_block_indices)
        assert needle_set.isdisjoint(distractor_set)

    def test_distractor_answers_differ_from_needle(self) -> None:
        sample = generate_multi_needle_sample(
            num_blocks=20, num_needles=3, distractor_mode="close", seed=42,
        )
        for d in sample.distractors:
            # Find parent needle
            parent = None
            for n in sample.needles:
                if n.needle_id == d.distractor_for:
                    parent = n
                    break
            assert parent is not None
            assert d.answer != parent.answer

    def test_needle_text_in_blocks(self) -> None:
        sample = generate_multi_needle_sample(
            num_blocks=20, num_needles=3, distractor_mode="close", seed=42,
        )
        for n, idx in zip(sample.needles, sample.needle_block_indices):
            assert n.answer in sample.blocks[idx]
        for d, idx in zip(sample.distractors, sample.distractor_block_indices):
            assert d.answer in sample.blocks[idx]

    def test_all_gold_indices(self) -> None:
        sample = generate_multi_needle_sample(
            num_blocks=20, num_needles=3, distractor_mode="close", seed=42,
        )
        # Gold = only needle blocks (not distractor blocks)
        assert sample.all_gold_indices == sample.needle_block_indices
        # Relevant = needles + distractors
        assert len(sample.all_relevant_indices) == 6

    def test_unique_needles(self) -> None:
        sample = generate_multi_needle_sample(
            num_blocks=30, num_needles=5, distractor_mode="none", seed=42,
        )
        questions = [n.question for n in sample.needles]
        assert len(set(questions)) == 5  # All unique

    def test_dataset_generation(self) -> None:
        ds = generate_multi_needle_dataset(
            num_samples=5, num_blocks=20, num_needles=3,
            distractor_mode="close", seed=42,
        )
        assert len(ds) == 5
        assert all(s.task_type == "multi_needle_distractor" for s in ds)

    def test_deterministic(self) -> None:
        s1 = generate_multi_needle_sample(num_blocks=20, num_needles=3, seed=42)
        s2 = generate_multi_needle_sample(num_blocks=20, num_needles=3, seed=42)
        assert [n.answer for n in s1.needles] == [n.answer for n in s2.needles]
        assert s1.needle_block_indices == s2.needle_block_indices

    def test_too_many_needles_raises(self) -> None:
        with pytest.raises(ValueError):
            generate_multi_needle_sample(num_blocks=3, num_needles=10, seed=42)

    def test_serialization_roundtrip(self, tmp_path) -> None:
        s = generate_multi_needle_sample(
            num_blocks=20, num_needles=3, distractor_mode="close", seed=42,
        )
        path = save_dataset([s], tmp_path / "multi.json")
        loaded = load_dataset(path)
        assert len(loaded) == 1
        assert len(loaded[0].distractors) == 3
        assert loaded[0].task_type == "multi_needle_distractor"
