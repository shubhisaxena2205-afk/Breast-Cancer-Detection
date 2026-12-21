
# ============================================
# BREAST CANCER DETECTION PROJECT
# STEP 1: DATA EXPLORATION (EDA)
# ============================================

# Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ============================================
# STEP 1: CREATE GRAPHS FOLDER
# ============================================

os.makedirs("graphs", exist_ok=True)

print("Graphs folder is ready!")

# ============================================
# STEP 2: LOAD DATASET
# ============================================

df = pd.read_csv("dataset/breast_cancer.csv")

print("\nDataset loaded successfully!")

# ============================================
# STEP 3: DISPLAY FIRST FIVE ROWS
# ============================================

print("\n========== FIRST FIVE ROWS ==========")

print(df.head())

# ============================================
# STEP 4: DISPLAY LAST FIVE ROWS
# ============================================

print("\n========== LAST FIVE ROWS ==========")

print(df.tail())

# ============================================
# STEP 5: CHECK DATASET SHAPE
# ============================================

print("\n========== DATASET SHAPE ==========")

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# ============================================
# STEP 6: DISPLAY COLUMN NAMES
# ============================================

print("\n========== COLUMN NAMES ==========")

print(df.columns.tolist())

# ============================================
# STEP 7: DATASET INFORMATION
# ============================================

print("\n========== DATASET INFORMATION ==========")

df.info()

# ============================================
# STEP 8: STATISTICAL SUMMARY
# ============================================

print("\n========== STATISTICAL SUMMARY ==========")

print(df.describe())

# ============================================
# STEP 9: CHECK MISSING VALUES
# ============================================

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

print("\nTotal missing values:", df.isnull().sum().sum())

# ============================================
# STEP 10: CHECK DUPLICATES
# ============================================

print("\n========== DUPLICATE RECORDS ==========")

print("Duplicate rows:", df.duplicated().sum())

# ============================================
# STEP 11: CHECK UNIQUE VALUES
# ============================================

print("\n========== UNIQUE VALUES ==========")

for col in df.columns:

    print(col, ":", df[col].nunique())

# ============================================
# STEP 12: VISUALIZATION 1
# MISSING VALUES HEATMAP
# ============================================

plt.figure(figsize=(12, 5))

sns.heatmap(
    df.isnull(),
    cbar=False,
    cmap="viridis"
)

plt.title("Missing Values in Dataset")
plt.xlabel("Columns")
plt.ylabel("Records")

plt.tight_layout()

plt.savefig(
    "graphs/missing_values.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()

print("\nMissing values graph saved!")

# ============================================
# STEP 13: VISUALIZATION 2
# FEATURE DISTRIBUTION
# ============================================

numeric_df = df.select_dtypes(include=np.number)

numeric_df.hist(
    figsize=(16, 12),
    bins=20,
    edgecolor="black"
)

plt.suptitle(
    "Feature Distributions",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "graphs/feature_distributions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()

print("\nFeature distribution graphs saved!")

# ============================================
# STEP 14: VISUALIZATION 3
# CORRELATION HEATMAP
# ============================================

plt.figure(figsize=(14, 10))

sns.heatmap(
    numeric_df.corr(),
    cmap="coolwarm",
    annot=False,
    linewidths=0.5
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    "graphs/correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()

print("\nCorrelation heatmap saved!")

# ============================================
# STEP 15: FINAL SUMMARY
# ============================================

print("\n===================================")
print("DATA EXPLORATION COMPLETED")
print("===================================")

print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

print("Missing Values:", df.isnull().sum().sum())

print("Duplicate Rows:", df.duplicated().sum())

print("\nAll graphs saved inside graphs folder!")

print("\nFiles generated:")

print("1. missing_values.png")
print("2. feature_distributions.png")
print("3. correlation_heatmap.png")