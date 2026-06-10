# AutoML Pipeline

An automated, end-to-end machine learning pipeline that handles everything from raw data ingestion to model export — with zero manual feature engineering or model tuning required.

---

## Features

- **Auto task detection** — Automatically identifies whether the problem is regression or classification based on the target column
- **Smart feature selection** — Drops low-correlation features using Pearson correlation (numeric) and eta-squared (categorical), and removes near-zero variance / high-cardinality ID-like columns
- **Full preprocessing** — Median/mode imputation, Yeo-Johnson power transformation for skewed features, and StandardScaler normalization
- **Multi-model training with hyperparameter tuning** — Runs GridSearchCV across multiple models in parallel
- **Best model selection & export** — Picks the top performer and re-trains it on the full dataset before saving to `.pkl`
- **Predict on new data** — Built-in `predict()` method and a standalone `load_and_predict()` helper

---

## Supported File Formats

| Format | Extension |
|--------|-----------|
| CSV | `.csv` |
| Excel | `.xls`, `.xlsx` |
| JSON | `.json` |

---

## Models Trained

### Regression
| Model | Tuned Hyperparameters |
|-------|-----------------------|
| Linear Regression | `fit_intercept` |
| Decision Tree Regressor | `max_depth`, `min_samples_split` |
| Random Forest Regressor | `n_estimators`, `max_depth`, `min_samples_split` |
| K-Nearest Neighbors Regressor | `n_neighbors`, `weights` |

### Classification
| Model | Tuned Hyperparameters |
|-------|-----------------------|
| Logistic Regression | `C`, `penalty` |
| Decision Tree Classifier | `max_depth`, `min_samples_split`, `criterion` |
| Random Forest Classifier | `n_estimators`, `max_depth`, `min_samples_split` |
| Gaussian Naive Bayes | `var_smoothing` |
| Support Vector Classifier | `C`, `kernel` |
| K-Nearest Neighbors Classifier | `n_neighbors`, `weights` |

---

## Installation

```bash
pip install numpy pandas scipy scikit-learn
```

---

## Quick Start

```python
from automl_pipeline import AutoMLPipeline

pipeline = AutoMLPipeline(
    file_path="data.csv",
    target_column="Price"
)
pipeline.run()
```

---

## Configuration

All parameters are passed to the `AutoMLPipeline` constructor:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `file_path` | `str` | — | Path to the dataset file |
| `target_column` | `str` | — | Name of the target/label column |
| `correlation_threshold` | `float` | `0.05` | Minimum correlation with target to keep a feature |
| `covariance_drop` | `bool` | `True` | Drop near-zero variance and high-cardinality ID columns |
| `test_size` | `float` | `0.2` | Fraction of data used for testing |
| `random_state` | `int` | `42` | Seed for reproducibility |
| `export_path` | `str` | `best_model.pkl` | Output path for the saved model |

---

## Pipeline Steps

```
1. Load Data          →  Reads CSV / Excel / JSON; drops rows with missing target
2. Detect Task Type   →  Regression (numeric target, >20 unique values) or Classification
3. Feature Selection  →  Correlation / eta-squared filtering + variance checks
4. Preprocessing      →  Imputation → Power Transform → Scaling → Label Encoding
5. Train & Tune       →  GridSearchCV (5-fold CV) across all model candidates
6. Select Best Model  →  Highest R² (regression) or F1-weighted (classification)
7. Export             →  Re-trains best model on full data, saves to .pkl
```

---

## Evaluation Metrics

**Regression**
- R² (primary — used to select best model)
- RMSE
- MAE

**Classification**
- F1-weighted (primary — used to select best model)
- Accuracy
- Precision
- Recall

---

## Predicting on New Data

### Using the pipeline object directly

```python
import pandas as pd

new_data = pd.DataFrame({
    "age": [35],
    "bmi": [27.5],
    "children": [2],
    "smoker": ["no"],
    "region": ["northwest"]
})

predictions = pipeline.predict(new_data)
print(predictions)
```

### Loading a saved model from disk

```python
from automl_pipeline import load_and_predict
import pandas as pd

predictions = load_and_predict("best_model.pkl", new_data)
print(predictions)
```

> The `predict()` method and `load_and_predict()` automatically apply the same preprocessing steps (imputation, power transform, scaling, encoding) that were used during training.

---

## Example — Insurance Charges

```python
pipeline = AutoMLPipeline(
    file_path="insurance.csv",
    target_column="charges",
    correlation_threshold=0.05,
    export_path="best_model_for_insurance.pkl",
)
pipeline.run()
```

**Sample output:**
```
==================================================================
  FINAL RESULTS SUMMARY
==================================================================
               Model   R2     RMSE     MAE    ★ Best
  LinearRegression    0.7823  ...      ...
  DecisionTree        0.8341  ...      ...
  RandomForest        0.8712  ...      ...    ◄ BEST
  KNeighbors          0.7654  ...      ...

  ✔ Pipeline complete.  Best model: RandomForestRegressor
  ✔ Exported to: /path/to/best_model_for_insurance.pkl
```

---

## Notes

- Rows where the target column is `NaN` are dropped before any processing
- The best model is **re-trained on the full dataset** (train + test) before export, so the `.pkl` file contains a model fitted on all available data
- Label encoders, the scaler, and the power transformer are all bundled into the `.pkl` for consistent inference at prediction time
- Unseen categorical values at prediction time are encoded as `-1`