# Income Estimator

## Overview

This project implements an `IncomeEstimator` module to predict whether an individual earns more than 50K annually based on demographic and employment-related attributes.

The solution is designed with a focus on clean, modular, and maintainable code, following best practices in Python development.

---

## Features

- Modular codebase using OOP principles  
- Input validation using Pydantic  
- Consistent preprocessing between training and inference  
- Threshold-based prediction logic  
- Unit tests using pytest  
- Config-driven design for flexibility  

---

## Project Structure

```
.
├── src/
│   ├── income_estimator.py
│   ├── preprocessing.py
│   ├── schema.py
│   ├── config.py
│   └── run_inference.py
│
├── model/
│   ├── model.pkl
│   └── columns.pkl
│
├── data/
│   └── testcases.json
│
├── tests/
│   └── test_income_estimator.py
│
├── requirements.txt
└── README.md
```

---

## Installation

Install dependencies using:

```bash
pip install -r requirements.txt
```

---

## Running Inference

To run predictions on the provided test cases:

```bash
python src/run_inference.py
```

This will output predictions along with confidence scores for each testcase.

---

## Running Tests

To run unit tests:

```bash
pytest
```

---

## Design Decisions

- **Model Choice**: Logistic Regression was used for simplicity and interpretability.  
- **Class Imbalance Handling**: Used `class_weight='balanced'` to improve performance on minority class.  
- **Threshold-Based Prediction**: Instead of default classification, a configurable threshold is used to control prediction sensitivity.  
- **Preprocessing Consistency**: Training-time feature columns are saved and reused during inference to ensure alignment.  
- **Validation**: Input data is validated using Pydantic to enforce type safety and schema correctness.  

---

## Assumptions

- Input data follows the same schema as training data.  
- Categorical values may contain leading/trailing spaces and are cleaned during preprocessing.  
- The `target` field in testcases is ignored during inference.  
- Minor inconsistencies in input keys (e.g., typos) are handled before validation.  

---

## Example Output

```
Testcase 1: {'prediction': '>50K', 'conf_score': 0.71}
Testcase 2: {'prediction': '<=50K', 'conf_score': 0.63}
```

---

## Notes

- The focus of this implementation is on code quality, structure, and maintainability rather than model performance.  
- The module is designed to be easily extendable for future improvements.  

---