"""Tests for sweep configuration and parameterized compression methods."""

from __future__ import annotations

import pytest

from tq_benchmarks.sweep.config import SweepConfig, SweepRunRecord, parse_compression_method


class TestParseCompressionMethod:

    def test_simple_method(self) -> None:
        assert parse_compression_method("int4") == {"method": "int4"}

    def test_none(self) -> None:
        assert parse_compression_method("none") == {"method": "none"}

    def test_turboquant_default(self) -> None:
        result = parse_compression_method("turboquant_mse")
        assert result == {"method": "turboquant_mse", "bits": 4}

    def test_turboquant_3b(self) -> None:
        result = parse_compression_method("turboquant_mse_3b")
        assert result == {"method": "turboquant_mse", "bits": 3}

    def test_turboquant_2b(self) -> None:
        result = parse_compression_method("turboquant_mse_2b")
        assert result == {"method": "turboquant_mse", "bits": 2}

    def test_turboquant_5b(self) -> None:
        result = parse_compression_method("turboquant_mse_5b")
        assert result == {"method": "turboquant_mse", "bits": 5}


class TestSweepConfig:

    def test_default_grid(self) -> None:
        config = SweepConfig()
        grid = config.parameter_grid()
        assert len(grid) > 0

    def test_grid_includes_task_type(self) -> None:
        config = SweepConfig(task_types=["single_needle", "multi_needle_distractor"])
        grid = config.parameter_grid()
        task_types = set(p["task_type"] for p in grid)
        assert "single_needle" in task_types
        assert "multi_needle_distractor" in task_types

    def test_compression_only_with_compressor(self) -> None:
        config = SweepConfig(
            modes=["kv_inject_compressed"],
            compression_methods=["none", "int4"],
        )
        grid = config.parameter_grid()
        # "none" compression should be excluded from compression modes
        assert all(p["compression_method"] != "none" for p in grid)

    def test_non_compression_only_none(self) -> None:
        config = SweepConfig(
            modes=["kv_inject"],
            compression_methods=["none", "int4"],
        )
        grid = config.parameter_grid()
        assert all(p["compression_method"] == "none" for p in grid)

    def test_bit_budget_methods_in_grid(self) -> None:
        config = SweepConfig(
            modes=["kv_inject_compressed"],
            compression_methods=["int4", "turboquant_mse", "turboquant_mse_3b", "turboquant_mse_2b"],
            bank_sizes=[10],
            top_k_values=[3],
            block_chars=[200],
        )
        grid = config.parameter_grid()
        methods = [p["compression_method"] for p in grid]
        assert "turboquant_mse" in methods
        assert "turboquant_mse_3b" in methods
        assert "turboquant_mse_2b" in methods

    def test_total_runs(self) -> None:
        config = SweepConfig(
            modes=["kv_inject"],
            bank_sizes=[10],
            top_k_values=[3],
            compression_methods=["none"],
            num_trials=5,
        )
        assert config.total_runs() == 5

    def test_positive_validation(self) -> None:
        with pytest.raises(Exception):
            SweepConfig(bank_sizes=[0])
        with pytest.raises(Exception):
            SweepConfig(num_trials=0)


class TestSweepRunRecord:

    def test_to_flat_dict(self) -> None:
        rec = SweepRunRecord(
            params={"mode": "kv_inject", "compression_method": "int4"},
            accuracy=0.95,
            needle_accuracy=0.8,
            distractor_confusions=2,
        )
        d = rec.to_flat_dict()
        assert d["mode"] == "kv_inject"
        assert d["accuracy"] == 0.95
        assert d["needle_accuracy"] == 0.8
        assert d["distractor_confusions"] == 2
