# Dry Bean Classification using Artificial Neural Network

A machine learning project focused on classifying dry bean varieties using a Multilayer Perceptron (MLP) Artificial Neural Network.

## Dataset

This project uses the [UCI Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean), consisting of 13,611 samples, 16 numerical features, and 7 bean classes.

## Repository Structure

```text
.
└── kode.ipynb    # Project implementation
```

## Current Progress

- [x] Dataset loading and exploration
- [x] Exploratory Data Analysis (EDA)
  - Class and feature distribution
  - Outlier analysis
  - Feature correlation analysis
  - Feature distribution analysis by class
- [x] Data preprocessing
  - Feature and target separation
  - Stratified train-validation-test split (70:15:15)
  - Feature standardization using StandardScaler
- [x] MLP model development and training
  - Comparison of three network architectures
  - Learning rate experiments (0.001 and 0.01)
  - L2 regularization experiments
  - Stratified 5-Fold Cross-Validation
  - Final model training
- [x] Model evaluation
  - Validation and test set evaluation
  - Accuracy and Macro-F1
  - Classification report
  - Confusion matrix
  - Training time analysis
- [ ] Feature importance and explainability (SHAP or LIME)
- [ ] Decision Tree baseline and model comparison

## Development Environment

- **Editor:** Visual Studio Code
- **Language:** Python
- **Environment:** Python virtual environment (`.venv`)

## Create a Virtual Environment

Windows :

```
python -m venv .venv
```

Linux :

```
python3 -m venv .venv
```
