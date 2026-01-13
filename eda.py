# eda.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/dataset.csv")

# 1. Basic info
print("Dataset shape:", df.shape)
print(df.info())
print(df.describe())

# 2. Missing values
print("\nMissing values:")
print(df.isnull().sum())

# 3. Top 10 players by market value
top10 = df.sort_values(by="value_euro", ascending=False).head(10)
print("\nTop 10 by Market Value:")
print(top10[["name", "value_euro"]])

# 4. Distribution plots
numeric_cols = df.select_dtypes(include="number").columns

for col in ["age", "overall_rating", "potential", "value_euro"]:
    plt.figure(figsize=(6,4))
    sns.histplot(df[col].dropna(), kde=True)
    plt.title(f"Distribution of {col}")
    plt.savefig(f"eda_{col}.png")
    plt.close()

# 5. Correlation heatmap (sample)
plt.figure(figsize=(12,10))
sns.heatmap(df[["age", "overall_rating", "potential", "value_euro"]].corr(), annot=True)
plt.savefig("eda_correlation.png")
plt.close()

print("EDA complete! Plots saved.")
