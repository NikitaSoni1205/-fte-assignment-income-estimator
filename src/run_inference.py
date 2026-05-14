import json
from income_estimator import IncomeEstimator
from config import MODEL_PATH, THRESHOLD


def main():
    estimator = IncomeEstimator(MODEL_PATH, THRESHOLD)

    with open("data/testcases.json", "r") as f:
        testcases = json.load(f)

    for i, case in enumerate(testcases):
        # Fix key typo
        if "ethinicity" in case:
            case["ethnicity"] = case.pop("ethinicity")
        # Remove target column
        case.pop("target", None)
        try:
            result = estimator.predict(case)
            print(f"Testcase {i+1}: {result}")
        except Exception as e:
            print(f"Testcase {i+1} failed: {e}")


if __name__ == "__main__":
    main()