import pandas as pd
from typing import Dict, List


def preprocess_input(data: Dict, training_columns: List[str]) -> pd.DataFrame:
    """
    Preprocess input data to match training format.

    Args:
        data (dict): Raw input data
        training_columns (list): Columns used during training

    Returns:
        pd.DataFrame: Preprocessed dataframe
    """

    df = pd.DataFrame([data])

    # Strip spaces from categorical columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    # One-hot encoding
    df = pd.get_dummies(df)

    # Align with training columns
    df = df.reindex(columns=training_columns, fill_value=0)

    return df