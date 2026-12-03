# Breast Cancer Classification

Binary classification of breast tumors as **malignant (`M`)** or **benign (`B`)** from quantitative measurements of cell nuclei. The notebook compares **Logistic Regression**, **Perceptron**, and **Support Vector Machine (SVM)** using `pandas`, `matplotlib`, `seaborn`, and `scikit-learn`.

Written for **CPCS433 - Artificial Intelligence Topics - Assignment #1**.

## Dataset

- **File**: `breast-cancer.csv`
- **Size**: 569 samples, 32 columns (`id`, `diagnosis`, and 30 numeric features)
- **Class balance**: 357 benign (`B`, 62.7%), 212 malignant (`M`, 37.3%)
- **Missing values**: 0
- **Features**: 10 quantitative measurements of cell nuclei (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension), each reported as mean, standard error (`_se`), and worst (`_worst`) values.

## Notebook Workflow

`breast-cancer-classification.ipynb` covers the following steps:

1. **Data loading & exploration**: Inspects dataset shape (`569 × 32`), column types, and class distribution with a `seaborn` countplot.
2. **Preprocessing & outlier inspection**:
   - Drops the `id` column and confirms zero missing values.
   - Identifies outliers using the IQR rule (`Q1 - 1.5 * IQR` / `Q3 + 1.5 * IQR`) and boxplots (`radius_mean`, `area_mean`, `concavity_mean`). Out of 17,070 feature values, 608 are outliers across 171 rows (114 malignant, 57 benign); these are retained as genuine tumor variation rather than data errors.
   - Encodes `diagnosis` as binary labels (`M = 1`, `B = 0`).
3. **Train/test split & scaling**:
   - Stratified 80/20 split (`random_state=42`): 455 training samples, 114 test samples.
   - Fits `StandardScaler` on the training set only and transforms both splits to prevent data leakage.
4. **Model training & hyperparameter tuning**:
   - **Logistic Regression**: `LogisticRegression(random_state=42, max_iter=1000)` (training accuracy: `0.9868`).
   - **Perceptron**: `Perceptron(random_state=42)` (training accuracy: `0.9780`).
   - **SVM**: `SVC(random_state=42)` tuned via 5-fold `GridSearchCV` across `C` (`[0.1, 1, 10, 100]`) and `kernel` (`["linear", "rbf", "poly", "sigmoid"]`). Best parameters: `C=1`, `kernel="rbf"` (5-fold CV accuracy: `0.9758`).
5. **Evaluation & visualization**:
   - Prints `classification_report` and test accuracy for all three models.
   - Plots confusion matrix heatmaps and counts true/false positives and negatives.
   - Plots combined ROC curves and computes ROC AUC (`predict_proba` for Logistic Regression; `decision_function` for Perceptron and SVM).
   - Projects scaled features to 2D via `PCA(n_components=2, random_state=42)` (capturing `63.1%` of variance: `44.6%` + `18.5%`), retrains all three models on the 2D data, and plots decision boundaries on both training and test sets.

## Results (Test Set, 114 Samples)

| Model | Test Accuracy | AUC | Malignant Precision | Malignant Recall | Mistakes (out of 114) | 2D PCA Accuracy |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9649 (96.5%) | 0.9960 | 0.97 | 0.93 | 4 (1 FP, 3 FN) | 0.9474 |
| Perceptron | 0.9737 (97.4%) | 0.9911 | 0.98 | 0.95 | 3 (1 FP, 2 FN) | 0.9825 |
| **SVM** (`C=1`, `kernel="rbf"`) | **0.9737 (97.4%)** | 0.9947 | **1.00** | 0.93 | 3 (0 FP, 3 FN) | 0.9298 |

- **Perceptron** and **SVM** tie on test accuracy (`0.9737`).
- **Perceptron** has the highest malignant recall (`0.95`, missing 2 malignant cases).
- **SVM** achieves `1.00` malignant precision (0 false positives), while **Logistic Regression** leads in ROC AUC (`0.9960`).
- The 2D PCA decision-boundary plots are illustrative only, since two principal components preserve `63.1%` of total variance.

## Project Structure

```text
breast-cancer-classification/
├── breast-cancer-classification.ipynb   # Main notebook with code, outputs, and plots
├── breast-cancer.csv                    # Dataset (569 samples, 32 columns)
├── CPCS433_JanaAlsaaq_Assignment1.pdf   # Written assignment report (8 pages)
└── README.md
```

## Tech Stack

- Python 3 (notebook executed on Python 3.12.3)
- Jupyter Notebook
- `pandas`, `numpy`
- `matplotlib`, `seaborn`
- `scikit-learn`

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/jalsaaq/breast-cancer-classification.git
cd breast-cancer-classification
```

### 2. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 3. Run the notebook

```bash
jupyter notebook breast-cancer-classification.ipynb
```

Keep `breast-cancer.csv` in the same folder as the notebook. To run in Google Colab, upload both `breast-cancer-classification.ipynb` and `breast-cancer.csv` via the Files panel before running the cells.

## Author

Jana Alsaaq
