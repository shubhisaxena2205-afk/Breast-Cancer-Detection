
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/breast_cancer.csv")

# Encode diagnosis
df["diagnosis"] = df["diagnosis"].map({
    "B": 0,
    "M": 1
})

# Separate original and engineered features
original_features = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
    "concave points_mean"
]

engineered_features = [
    col for col in df.columns
    if col not in original_features + ["id", "diagnosis"]
]

# Compare feature averages for both classes
print("\nCLASS-WISE FEATURE MEANS")

print(
    df.groupby("diagnosis")[original_features].mean().round(3)
)

print("\nENGINEERED FEATURE MEANS")

print(
    df.groupby("diagnosis")[engineered_features].mean().round(3)
)

# Plot original feature correlations
plt.figure(figsize=(12, 8))

correlation = df[original_features + ["diagnosis"]].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Original Features Correlation")

plt.tight_layout()

plt.savefig(
    "graphs/original_feature_correlation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\nFeature analysis completed!")