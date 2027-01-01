"""
Tests for edge-case handling in DevoTG statistical analysis utilities.
"""

import importlib.util
import os
import sys
import types

import pandas as pd

try:
    import seaborn  # noqa: F401
except ModuleNotFoundError:
    sys.modules["seaborn"] = types.ModuleType("seaborn")

_MODULE_PATH = os.path.join(
    os.path.dirname(__file__), "devotg", "analysis", "statistics.py"
)
_SPEC = importlib.util.spec_from_file_location("devotg_statistics", _MODULE_PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
basic_dataset_statistics = _MOD.basic_dataset_statistics
temporal_analysis = _MOD.temporal_analysis


def test_basic_dataset_statistics_handles_empty_parent_cell():
    df = pd.DataFrame(columns=["Parent Cell", "Daughter 1", "Daughter 2", "Birth Time"])
    stats = basic_dataset_statistics(df)
    assert stats["parent_cell_stats"]["unique_parents"] == 0
    assert stats["parent_cell_stats"]["avg_divisions_per_parent"] == 0.0
    assert stats["parent_cell_stats"]["max_divisions_single_parent"] == 0


def test_basic_dataset_statistics_computes_avg_divisions():
    df = pd.DataFrame(
        {
            "Parent Cell": ["A", "A", "B"],
            "Daughter 1": ["A1", "A3", "B1"],
            "Daughter 2": ["A2", "A4", "B2"],
        }
    )
    stats = basic_dataset_statistics(df)
    assert stats["parent_cell_stats"]["unique_parents"] == 2
    assert stats["parent_cell_stats"]["avg_divisions_per_parent"] == 1.5


def test_temporal_analysis_handles_empty_or_all_nan_birth_times():
    empty_df = pd.DataFrame({"Birth Time": pd.Series([], dtype=float)})
    all_nan_df = pd.DataFrame({"Birth Time": [float("nan"), float("nan")]})

    for df in (empty_df, all_nan_df):
        result = temporal_analysis(df)
        assert result["basic_stats"]["unique_time_points"] == 0
        assert result["distribution"]["histogram_counts"] == []
        assert result["activity_over_time"]["peak_activity_count"] == 0
