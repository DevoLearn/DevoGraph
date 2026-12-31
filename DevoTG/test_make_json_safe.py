"""
Tests for JSON serialization helpers in DevoTG.
"""

import importlib.util
import json
import os

import numpy as np
import pandas as pd

_MODULE_PATH = os.path.join(
    os.path.dirname(__file__), "devotg", "utils", "make_json_safe.py"
)
_SPEC = importlib.util.spec_from_file_location("make_json_safe", _MODULE_PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
make_json_safe = _MOD.make_json_safe


def test_converts_numpy_and_pandas_scalars():
    payload = {
        np.int64(1): np.int32(42),
        "flag": np.bool_(True),
        "float": np.float64(3.5),
        "ts": pd.Timestamp("2026-01-02T03:04:05"),
    }
    safe = make_json_safe(payload)
    assert safe == {
        "1": 42,
        "flag": True,
        "float": 3.5,
        "ts": "2026-01-02T03:04:05",
    }
    json.dumps(safe, allow_nan=False)


def test_coerces_non_finite_floats_and_missing_values_to_none():
    payload = {
        "nan": float("nan"),
        "pos_inf": float("inf"),
        "neg_inf": float("-inf"),
        "np_nan": np.float64("nan"),
        "np_inf": np.float32("inf"),
        "nat": pd.NaT,
        "na": pd.NA,
    }
    safe = make_json_safe(payload)
    assert all(v is None for v in safe.values())
    json.dumps(safe, allow_nan=False)


def test_converts_nested_arrays_and_tuples():
    payload = {
        "array": np.array([[1.0, np.nan], [np.inf, 4.0]]),
        "tuple": (np.int64(1), np.float32(2.5), float("-inf")),
    }
    safe = make_json_safe(payload)
    assert safe == {
        "array": [[1.0, None], [None, 4.0]],
        "tuple": [1, 2.5, None],
    }
    json.dumps(safe, allow_nan=False)
