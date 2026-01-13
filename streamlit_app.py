# app.py

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Football Player Market Value Prediction")

st.title("⚽ Football Player Market Value Prediction")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("data/dataset.csv")

df = load_data()

# Prepare data
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
numeric_cols = numeric_cols.drop("value_euro")

X = df[numeric_cols].fillna(df[numeric_cols].mean())
y = df["value_euro"]

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model (cached)
@st.cache_resource
def train_model(X, y):
    model = RandomForestRegressor(
        n_estimators=50,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X, y)
    return model

model = train_model(X_scaled, y)

# Sidebar inputs
st.sidebar.header("Player Attributes")

user_input = {}
for col in ["age", "overall_rating", "potential", "height_cm", "weight_kgs"]:
    user_input[col] = st.sidebar.number_input(
        col,
        value=float(df[col].median())
    )

# Build input vector
input_data = []
for col in numeric_cols:
    if col in user_input:
        input_data.append(user_input[col])
    else:
        input_data.append(df[col].median())

X_pred = np.array(input_data).reshape(1, -1)
X_pred_scaled = scaler.transform(X_pred)

# Predict
if st.button("Predict Market Value"):
    prediction = model.predict(X_pred_scaled)[0]
    st.success(f"💰 Predicted Market Value: €{int(prediction):,}")

