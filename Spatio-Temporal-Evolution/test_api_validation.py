import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "api")]

from fastapi import HTTPException  # noqa: E402

from service import _validate  # noqa: E402


def embryo() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"cell": f"c{i}", "time": t, "x": i, "y": 1.5, "z": 2.0, "size": 10, "blot": 5}
            for t in (1, 2)
            for i in range(12)
        ]
    )


def test_valid_embryo_is_accepted():
    _validate(embryo())
    _validate(embryo().astype(str))


@pytest.mark.parametrize("column", ["time", "x", "y", "z", "size", "blot"])
@pytest.mark.parametrize("value", ["abc", None, "inf"])
def test_bad_value_is_rejected(column, value):
    df = embryo().astype(object)
    df.loc[3, column] = value

    with pytest.raises(HTTPException) as error:
        _validate(df)

    assert error.value.status_code == 400
    assert f"'{column}'" in error.value.detail
    assert "data row 4" in error.value.detail
