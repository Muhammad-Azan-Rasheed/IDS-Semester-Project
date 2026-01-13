# preprocess.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preprocess_data():
    df = pd.read_csv("data/dataset.csv")

    # Remove rows where target is missing
    df = df[df["value_euro"].notna()]

    # Select numeric features only
    df_numeric = df.select_dtypes(include=["int64", "float64"])

    # Drop target from features
    X = df_numeric.drop("value_euro", axis=1)
    y = df_numeric["value_euro"]

    # Handle missing values
    X = X.fillna(X.mean())

    # Feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/test split
    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)
