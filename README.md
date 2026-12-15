# Dry Bean Classification using Artificial Neural Network

A machine learning project for classifying dry bean varieties with a Multilayer Perceptron (MLP), compared against a Decision Tree baseline. Final project for KOM1327 Artificial Intelligence (Kecerdasan Buatan), Topic 7.

## Dataset

- **Source:** [UCI Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean) (id 602), doi:[10.24432/C50S4B](https://doi.org/10.24432/C50S4B)
- **Reference:** Koklu M, Ozkan IA. 2020. Multiclass classification of dry beans using computer vision and machine learning techniques. *Comput Electron Agric*. 174:105507. doi:10.1016/j.compag.2020.105507
- **License:** CC BY 4.0
- **Contents:** 13,611 samples, 16 numerical morphological features (12 dimensions + 4 shape factors), 7 classes (BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SEKER, SIRA)
- **After cleaning:** 13,543 samples (68 duplicate rows removed, all from class HOROZ)

The notebook downloads the dataset from UCI with `ucimlrepo`. A local copy is also stored in `data/dry_bean_raw.csv`, together with the train/validation/test splits used in the experiments.

## Repository Structure

```text
.
├── data/
│   ├── dry_bean_raw.csv    # Original dataset (local copy from UCI)
│   ├── train.csv           # Training set (70%, 9,480 samples)
│   ├── val.csv             # Validation set (15%, 2,031 samples)
│   ├── test.csv            # Test set (15%, 2,032 samples)
│   └── audit_data.txt      # Data audit summary
├── persiapan_data.py       # Data audit and preparation script
├── kode.ipynb              # Main notebook: EDA, MLP experiments, evaluation, baseline
└── README.md
```

## How to Run

1. Create and activate a virtual environment.

   Windows:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```

   Linux / macOS:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the required libraries.
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn ucimlrepo shap lime
   ```

3. (Optional) Run the data audit script. It reads `data/dry_bean_raw.csv` (or downloads it from UCI if missing), removes duplicates, creates the stratified 70:15:15 split, and writes the results to `data/`.
   ```
   python persiapan_data.py
   ```

4. Open `kode.ipynb` in VS Code or Jupyter and run all cells from top to bottom (**Restart & Run All**). An internet connection is needed to download the dataset from UCI.

**Reproducibility:** all splits, models, and explainers use `random_state=42`. The split produced by the notebook is identical to the files in `data/`.

## Methodology

- **Preprocessing:** duplicate removal before splitting, stratified train-validation-test split (70:15:15), standardization with `StandardScaler` fitted on training data only (inside a `Pipeline`)
- **Model:** `MLPClassifier` (ReLU activation, Adam optimizer, softmax output for 7 classes)
- **Experiments (stratified 5-fold cross-validation on training data):**
  - Hidden layers: (16), (32, 16), (64, 32, 16)
  - Learning rate: 0.001 and 0.01
  - L2 regularization (alpha): 0.0001, 0.001, 0.01
- **Final model:** MLP (32, 16), learning rate 0.001, alpha 0.0001, retrained on training + validation data
- **Baseline:** `DecisionTreeClassifier` trained on the same data

## Results (Test Set)

| Model | Accuracy | Macro-F1 | Training Time (s)* |
|---|---|---|---|
| Decision Tree (baseline) | 0.8888 | 0.9061 | 0.34 |
| MLP (32, 16) | **0.9237** | **0.9370** | 4.93 |

\*Training time depends on the hardware used.

The MLP outperforms the Decision Tree baseline by about 3.5 accuracy points. SIRA is the hardest class for both models (lowest F1-score), and most MLP errors occur between SIRA and DERMASON.

## Progress

- [x] Dataset loading and data audit
- [x] Exploratory Data Analysis (EDA)
  - Class and feature distribution
  - Outlier analysis (per class)
  - Feature correlation analysis
- [x] Data preprocessing
  - Duplicate removal before splitting
  - Stratified train-validation-test split (70:15:15)
  - Feature standardization using `StandardScaler`
- [x] MLP model development and training
  - Comparison of three network architectures
  - Learning rate experiments (0.001 and 0.01)
  - L2 regularization experiments
  - Stratified 5-fold cross-validation
  - Final model training
- [x] Model evaluation
  - Accuracy, Macro-F1, classification report, confusion matrix
  - Training time analysis
- [x] Feature importance and explainability (SHAP and LIME)
- [x] Decision Tree baseline and model comparison
- [ ] Loss curve / learning curve and underfitting–overfitting analysis

## Development Environment

- **Editor:** Visual Studio Code
- **Language:** Python 3
- **Environment:** Python virtual environment (`.venv`)
