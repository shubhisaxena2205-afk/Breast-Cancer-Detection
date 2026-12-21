
import os
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("graphs", exist_ok=True)

print("1. Loading model and dataset...")

model = joblib.load("models/best_model.pkl")
features = joblib.load("models/feature_names.pkl")

df = pd.read_csv("dataset/breast_cancer.csv")

X = df[features]

# Select sample records
X_sample = X.sample(
    n=min(100, len(X)),
    random_state=42
)

print("2. Preparing model features...")

# Extract scaler and classifier
scaler = model.named_steps["scaler"]
classifier = model.named_steps["model"]

X_scaled = scaler.transform(X_sample)

# Convert to DataFrame to preserve feature names
X_scaled_df = pd.DataFrame(
    X_scaled,
    columns=features
)

print("3. Calculating SHAP values...")

# Model-agnostic explainer
explainer = shap.Explainer(
    classifier.predict_proba,
    shap.maskers.Independent(
        X_scaled_df,
        max_samples=100
    )
)

shap_values = explainer(X_scaled_df)

# Select malignant class (class 1)
if len(shap_values.shape) == 3:
    malignant_values = shap_values[:, :, 1]
else:
    malignant_values = shap_values

print("4. Creating SHAP summary plot...")

plt.figure(figsize=(10, 6))

shap.summary_plot(
    malignant_values.values,
    X_scaled_df,
    feature_names=features,
    show=False
)

plt.tight_layout()

plt.savefig(
    "graphs/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("5. Creating feature importance plot...")

importance = np.abs(
    malignant_values.values
).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.title("SHAP Feature Importance")
plt.tight_layout()

plt.savefig(
    "graphs/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSHAP ANALYSIS COMPLETED!")
print("Saved:")
print("1. graphs/shap_summary.png")
print("2. graphs/shap_feature_importance.png")

print("\nFeature Importance:")
print(importance_df.sort_values(
    by="Importance",
    ascending=False
).to_string(index=False))
