
# ==========================================
# BREAST CANCER DETECTION
# STEP 2: DATA PREPROCESSING
# ==========================================

import pandas as pd
import numpy as np

# Step 1: Load dataset

df = pd.read_csv("dataset/breast_cancer.csv")

print("\nDATASET LOADED SUCCESSFULLY")

# Step 2: Display dataset shape

print("\nOriginal Dataset Shape:")
print(df.shape)

# Step 3: Check column names

print("\nAll Columns:")
print(df.columns.tolist())

# Step 4: Check data types

print("\nData Types:")
print(df.dtypes)

# Step 5: Check missing values

print("\nMissing Values:")
print(df.isnull().sum())

# Step 6: Check duplicate records

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Step 7: Check categorical columns

print("\nCategorical Columns:")

categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns

print(categorical_columns.tolist())

# Step 8: Display unique values
# in categorical columns

print("\nCategorical Column Values:")

for col in categorical_columns:
    print("\n", col)
    print(df[col].value_counts(dropna=False))

# Step 9: Check constant columns

print("\nConstant Columns:")

constant_columns = [
    col for col in df.columns
    if df[col].nunique(dropna=False) <= 1
]

print(constant_columns)

# Step 10: Check completely empty columns

print("\nCompletely Empty Columns:")

empty_columns = df.columns[df.isnull().all()].tolist()

print(empty_columns)

print("\n================================")
print("DATASET INSPECTION COMPLETED")
print("================================")