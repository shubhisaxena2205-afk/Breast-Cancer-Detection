
# ============================================
# BREAST CANCER DETECTION
# STEP 3: DATA PREPARATION
# ============================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

# Step 1: Load dataset

df = pd.read_csv("dataset/breast_cancer.csv")

print("\nDataset loaded successfully!")

# Step 2: Remove ID column

# ID is only an identifier, not a tumour measurement.

if "id" in df.columns:
    df = df.drop(columns=["id"])

print("\nID column removed.")

# Step 3: Encode target column

# B = 0 (Benign)
# M = 1 (Malignant)

df["diagnosis"] = df["diagnosis"].map({
    "B": 0,
    "M": 1
})

# Check encoding

print("\nEncoded Diagnosis:")
print(df["diagnosis"].value_counts())

# Check for invalid labels

if df["diagnosis"].isnull().any():
    raise ValueError("Unknown diagnosis labels found!")

# Step 4: Separate features and target

X = df.drop(columns=["diagnosis"])

y = df["diagnosis"]

print("\nFeatures shape:", X.shape)

print("Target shape:", y.shape)

# Step 5: Check feature correlation with target

correlations = X.corrwith(y).sort_values(
    ascending=False,
    key=abs
)

print("\nFeature Correlation with Diagnosis:")

print(correlations)

# Step 6: Split dataset into training and testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 7: Display split information

print("\n========== DATA SPLITTING ==========")

print("Training features:", X_train.shape)

print("Testing features:", X_test.shape)

print("Training target:", y_train.shape)

print("Testing target:", y_test.shape)

# Step 8: Check class distribution

print("\nTraining Class Distribution:")

print(y_train.value_counts())

print("\nTesting Class Distribution:")

print(y_test.value_counts())

# Step 9: Final summary

print("\n========== PREPARATION COMPLETED ==========")

print("Total records:", len(df))

print("Training records:", len(X_train))

print("Testing records:", len(X_test))

print("Total input features:", X.shape[1])

print("\nReady for further preprocessing!")