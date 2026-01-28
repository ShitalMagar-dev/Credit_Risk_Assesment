import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load and examine the dataset
df = pd.read_csv('credit_risk_dataset (1).csv')

print("=== DATASET OVERVIEW ===")
print(f"Dataset shape: {df.shape}")
print(f"\nColumns: {list(df.columns)}")

print("\n=== TARGET VARIABLE DISTRIBUTION ===")
print(df['credit_risk'].value_counts())
print(f"Default rate: {df['credit_risk'].mean():.2%}")

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== BASIC STATISTICS ===")
print(df.describe())

print("\n=== CATEGORICAL VARIABLES ===")
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts())