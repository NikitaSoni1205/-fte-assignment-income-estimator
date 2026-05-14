import pytest
from income_estimator import IncomeEstimator


def get_valid_input():
    return {
        "age": 39,
        "workclass": "Private",
        "education": "Bachelors",
        "years_of_education": 13,
        "marital_status": "Never-married",
        "occupation": "Tech-support",
        "ethnicity": "White",
        "gender": "Male",
        "capital_gain": 0,
        "capital_loss": 0,
        "working_hours_per_week": 40,
        "origin_country": "United-States"
    }


def test_prediction():
    estimator = IncomeEstimator("model/model.pkl")
    result = estimator.predict(get_valid_input())

    assert "prediction" in result
    assert "conf_score" in result


def test_invalid_input():
    estimator = IncomeEstimator("model/model.pkl")

    invalid_input = get_valid_input()
    invalid_input["age"] = "thirty"

    with pytest.raises(Exception):
        estimator.predict(invalid_input)