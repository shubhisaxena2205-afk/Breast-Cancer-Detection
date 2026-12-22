:::writing{variant="document" id="63821"}
# 🩺 OncoScan AI – Breast Cancer Detection

An interactive Machine Learning application that classifies breast cancer cases as **Benign** or **Malignant** using tumour measurement features. The project also incorporates model evaluation and SHAP-based explainability to make predictions easier to understand.

## 🚀 Project Overview

OncoScan AI is an educational machine learning project designed to explore how classification algorithms can be used for breast cancer data analysis.

The application allows users to:
- Explore and understand the breast cancer dataset.
- Compare multiple machine learning classification models.
- Generate benign or malignant predictions using tumour measurements.
- View prediction probabilities.
- Understand model behaviour through SHAP explainability visualizations.

> **Disclaimer:** This is an educational prototype, not a clinically validated medical diagnostic system. It must not be used to diagnose cancer or make medical decisions.

## 🎯 Objectives

- Build a machine learning classification system for breast cancer data.
- Perform data exploration and preprocessing.
- Train and compare different classification algorithms.
- Evaluate models using standard performance metrics.
- Apply SHAP to understand feature contributions.
- Develop an interactive application using Streamlit.

## 📊 Dataset Information

The project uses a breast cancer diagnostic dataset containing **5,500 records and 17 columns**.

The target variable is `diagnosis`:

| Label | Meaning |
|---|---|
| 0 | Benign |
| 1 | Malignant |

The model uses eight standard tumour measurement features:

- Radius mean
- Texture mean
- Perimeter mean
- Area mean
- Smoothness mean
- Compactness mean
- Concavity mean
- Concave points mean

The additional engineered columns are not used as model inputs.

## 🧠 Machine Learning Models

Four classification algorithms are trained and compared:

1. Logistic Regression
2. Random Forest Classifier
3. Support Vector Machine (SVM)
4. Gradient Boosting Classifier

The best model is selected using the F1-score.

## 📈 Model Evaluation

The project evaluates model performance using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC score
- Confusion Matrix
- ROC Curve

## 🔍 Model Explainability – SHAP

SHAP (SHapley Additive exPlanations) is used to interpret model predictions.

The project includes:
- SHAP Summary Plot
- SHAP Feature Importance Plot

These visualizations help explain how input features contribute to model predictions.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas & NumPy | Data processing |
| Scikit-learn | Machine learning |
| Matplotlib & Seaborn | Data visualization |
| SHAP | Model explainability |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| Git & GitHub | Version control |

## 📁 Project Structure

```text
Breast_Cancer_Detection/
│
├── dataset/
│   └── breast_cancer.csv
│
├── graphs/
│   ├── missing_values.png
│   ├── feature_distributions.png
│   ├── correlation_heatmap.png
│   ├── shap_summary.png
│   └── shap_feature_importance.png
│
├── models/
│   ├── best_model.pkl
│   └── feature_names.pkl
│
├── data_exploration.py
├── preprocessing.py
├── prepare_data.py
├── feature_analysis.py
├── train_model.py
├── evaluate_model.py
├── explainability.py
├── app.py
├── requirements.txt
├── model_comparison.csv
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/shubhisaxena2205-afk/Breast-Cancer-Detection.git
```

### 2. Navigate to the project directory

```bash
cd Breast-Cancer-Detection
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 💻 Application Features

- Interactive dashboard
- Dataset exploration
- Breast cancer classification demonstration
- Prediction probability visualization
- SHAP-based model explainability
- Model performance analysis

## 👩‍💻 Developer

**Shubhi Saxena**

B.Tech – Artificial Intelligence and Machine Learning

Graphic Era Hill University

## 🔗 Project Links

- **GitHub Repository:** https://github.com/shubhisaxena2205-afk/Breast-Cancer-Detection

---

*Developed as an educational Machine Learning project to explore breast cancer classification and explainable AI.*
:::
:::writing{variant="document" id="82531"}
## Project Highlights

- Machine Learning-based breast cancer detection.
- Data preprocessing and cleaning.
- Exploratory Data Analysis (EDA).
- Model training and evaluation.
- Classification of breast cancer cases into benign and malignant categories.
- Prediction using trained machine learning models.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook

## Project Objective

The objective of this project is to develop a machine learning-based system that analyses breast cancer diagnostic data and predicts whether a tumour is benign or malignant.

## Developer

**Shubhi Saxena**

GitHub: [@shubhisaxena2205-afk](https://github.com/shubhisaxena2205-afk)
:::