import joblib

import pandas as pd

from typing import Dict, Any

from pydantic import ValidationError

from schema import InputSchema

from preprocessing import preprocess_input

class IncomeEstimator:

    """

    A class to estimate income category based on input features.

    This class handles:

    - Input validation

    - Preprocessing

    - Model inference

    - Threshold-based prediction

    """

    def __init__(self, model_path: str, threshold: float = 0.5):

        """

        Initialize the IncomeEstimator.

        Args:

            model_path (str): Path to the trained model file.

            threshold (float): Probability threshold for predicting >50K.

        """

        self.model = joblib.load(model_path)

        self.threshold = threshold

        # Load training columns for alignment

        self.training_columns = joblib.load("model/columns.pkl")

    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:

        """

        Predict income category and confidence score.

        Args:

            input_data (dict): Dictionary containing input features.

        Returns:

            dict: {

                "prediction": str,

                "conf_score": float

            }

        Raises:

            ValueError: If input validation fails.

        """

        try:

            # Validate input

            validated_data = InputSchema(**input_data)

        except ValidationError as e:

            raise ValueError(f"Invalid input: {e}")

        # Convert to dict

        data_dict = validated_data.dict()

        # Preprocess

        processed_df = preprocess_input(data_dict, self.training_columns)

        # Predict probabilities

        probs = self.model.predict_proba(processed_df)[0]

        prob_less = probs[0]

        prob_more = probs[1]

        # Apply threshold logic

        if prob_more >= self.threshold:

            return {

                "prediction": ">50K",

                "conf_score": float(prob_more)

            }

        else:

            return {

                "prediction": "<=50K",

                "conf_score": float(prob_less)

            }