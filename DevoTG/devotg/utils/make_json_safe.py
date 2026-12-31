import math

import numpy as np
import pandas as pd


def make_json_safe(obj):
    """Recursively convert numpy/pandas types and non-finite floats to JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        return make_json_safe(obj.tolist())
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    elif isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    elif obj is pd.NA or obj is pd.NaT:
        return None
    else:
        return obj