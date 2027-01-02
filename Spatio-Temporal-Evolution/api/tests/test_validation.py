from fastapi import HTTPException
import pandas as pd
import pytest
from service import _validate

# create sample dataframe
@pytest.fixture
def valid_df():
    return pd.DataFrame({
        "cell": [f"cell_{i}" for i in range(12)],
        "time": [1 for i in range(12)],
        "x": [1.0]*12,
        "y": [2]*12,
        "z": [3]*12,
        "size": [4]*12,
        "blot": [5]*12,
    })

def test_validate(valid_df):
    """ Check if _validate() accepts a clean dataframe. """
    assert _validate(valid_df) is None


@pytest.mark.parametrize("column", [
    "time", "x", "y", "z", "size", "blot"
])
@pytest.mark.parametrize("invalid_value", [
    "hello",
    float("nan"),
    float("inf"),
    float("-inf")

])
def test_validate_invalid_data(column, invalid_value, valid_df):
    """ Check if _validate() raises error when dataframe has invalid numeric data. """
    valid_df[column] = valid_df[column].astype(object)
    valid_df.loc[1, column] = invalid_value
    with pytest.raises(HTTPException) as exc_info:
        _validate(valid_df)
    assert exc_info.value.status_code == 400


def test_validate_numeric_string(valid_df):
    """ Check if _validate() accepts a dataframe when its column has valid numeric strings. """
    for column in ["time", "x", "y", "z", "size", "blot"]:
        valid_df[column] = valid_df[column].astype(str)
    assert _validate(valid_df) is None