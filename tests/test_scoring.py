"""Tests for scoring metrics."""

from __future__ import annotations

from tq_benchmarks.metrics.scoring import score_answer, score_multi_needle, MultiNeedleScore
from tq_benchmarks.tasks.base import Needle


class TestScoreAnswer:

    def test_exact_match(self) -> None:
        assert score_answer("1234", "1234")

    def test_substring_match(self) -> None:
        assert score_answer("The answer is 1234 I think", "1234")

    def test_case_insensitive(self) -> None:
        assert score_answer("PARIS", "paris")

    def test_no_match(self) -> None:
        assert not score_answer("5678", "1234")

    def test_empty_model_answer(self) -> None:
        assert not score_answer("", "1234")


class TestMultiNeedleScore:

    def _make_needles(self) -> list[Needle]:
        return [
            Needle(needle_id="n0", text="", answer="1234", question="q0"),
            Needle(needle_id="n1", text="", answer="5678", question="q1"),
            Needle(needle_id="n2", text="", answer="9012", question="q2"),
        ]

    def _make_distractors(self) -> list[Needle]:
        return [
            Needle(needle_id="d0", text="", answer="4321", question="dq0",
                   is_distractor=True, distractor_for="n0"),
            Needle(needle_id="d1", text="", answer="8765", question="dq1",
                   is_distractor=True, distractor_for="n1"),
        ]

    def test_all_correct(self) -> None:
        needles = self._make_needles()
        answers = ["answer is 1234", "code 5678", "number 9012"]
        result = score_multi_needle(answers, needles)
        assert result.needles_found == 3
        assert result.needle_accuracy == 1.0
        assert result.all_correct

    def test_partial_correct(self) -> None:
        needles = self._make_needles()
        answers = ["1234", "wrong", "9012"]
        result = score_multi_needle(answers, needles)
        assert result.needles_found == 2
        assert abs(result.needle_accuracy - 2 / 3) < 0.01
        assert not result.all_correct

    def test_none_correct(self) -> None:
        needles = self._make_needles()
        answers = ["wrong", "wrong", "wrong"]
        result = score_multi_needle(answers, needles)
        assert result.needles_found == 0
        assert result.needle_accuracy == 0.0

    def test_distractor_confusion_detected(self) -> None:
        needles = self._make_needles()
        distractors = self._make_distractors()
        # Answer with distractor's value for n0, correct for n1, wrong for n2
        answers = ["4321", "5678", "wrong"]
        result = score_multi_needle(answers, needles, distractors)
        assert result.needles_found == 1  # only n1 correct
        assert result.distractor_confusions == 1  # n0 confused with d0
        assert result.per_needle[0]["distractor_confused"]
        assert not result.per_needle[1]["distractor_confused"]

    def test_per_needle_details(self) -> None:
        needles = self._make_needles()
        answers = ["1234", "wrong", "9012"]
        result = score_multi_needle(answers, needles)
        assert len(result.per_needle) == 3
        assert result.per_needle[0]["correct"]
        assert not result.per_needle[1]["correct"]
        assert result.per_needle[2]["correct"]

    def test_mismatched_lengths_raises(self) -> None:
        needles = self._make_needles()
        import pytest
        with pytest.raises(ValueError, match="2 answers for 3 needles"):
            score_multi_needle(["a", "b"], needles)
