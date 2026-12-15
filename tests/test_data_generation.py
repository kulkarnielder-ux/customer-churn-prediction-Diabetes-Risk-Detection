import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn_prediction import make_synthetic_telecom_data
from diabetes_risk import make_synthetic_diabetes_data


def test_churn_data_is_reproducible_and_has_binary_target():
    first = make_synthetic_telecom_data(250, random_state=7)
    second = make_synthetic_telecom_data(250, random_state=7)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 250
    assert set(first["churn"].unique()).issubset({0, 1})


def test_diabetes_data_is_reproducible_and_has_expected_columns():
    first = make_synthetic_diabetes_data(250, random_state=9)
    second = make_synthetic_diabetes_data(250, random_state=9)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 250
    assert "outcome" in first.columns
    assert set(first["outcome"].unique()).issubset({0, 1})
