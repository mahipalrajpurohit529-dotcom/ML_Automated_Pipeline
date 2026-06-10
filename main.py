"""
AutoML Pipeline
===============
Usage:
    pipeline = AutoMLPipeline(file_path="data.csv", target_column="Price")
    pipeline.run()
"""

import os
import warnings
import pickle
import numpy as np
import pandas as pd
from scipy import stats

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, PowerTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, f1_score, precision_score, recall_score, classification_report
)

# Regression Models
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor

# Classification Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
#  UTILITY: pretty section headers in console output
# ─────────────────────────────────────────────────────────────
def _section(title: str) -> None:
    width = 65
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


# ─────────────────────────────────────────────────────────────
#  MAIN CLASS
# ─────────────────────────────────────────────────────────────
class AutoMLPipeline:
    """
    Fully automated end-to-end Machine Learning pipeline.

    Parameters
    ----------
    file_path : str
        Path to the dataset file (CSV, Excel, or JSON).
    target_column : str
        Name of the target / label column.
    correlation_threshold : float, optional
        Features whose absolute correlation with the target is below
        this value are dropped (default 0.05).
    covariance_drop : bool, optional
        Also drop features that are near-zero variance / near-constant
        (default True).
    test_size : float, optional
        Fraction of data reserved for the test set (default 0.2).
    random_state : int, optional
        Seed for reproducibility (default 42).
    export_path : str, optional
        Where to save the best model .pkl (default 'best_model.pkl').
    """

    def __init__(
        self,
        file_path: str,
        target_column: str,
        correlation_threshold: float = 0.05,
        covariance_drop: bool = True,
        test_size: float = 0.2,
        random_state: int = 42,
        export_path: str = "best_model.pkl",
    ):
        self.file_path = file_path
        self.target_column = target_column
        self.correlation_threshold = correlation_threshold
        self.covariance_drop = covariance_drop
        self.test_size = test_size
        self.random_state = random_state
        self.export_path = export_path

        # will be populated during the pipeline
        self.df_raw: pd.DataFrame | None = None
        self.df: pd.DataFrame | None = None
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.task_type: str = ""           # "regression" | "classification"
        self.results: list[dict] = []
        self.best_model = None
        self.best_model_name: str = ""
        self.label_encoders: dict = {}
        self.scaler: StandardScaler | None = None
        self.power_transformer: PowerTransformer | None = None
        self.dropped_features: list[str] = []
        self.selected_features: list[str] = []

    # ─────────────────────────────────────────
    #  PUBLIC ENTRY POINT
    # ─────────────────────────────────────────
    def run(self) -> None:
        """Execute the full pipeline from data loading to model export."""
        self._load_data()
        self._detect_task_type()
        self._feature_selection()
        self._split_features_target()
        self._preprocess()
        self._train_and_evaluate()
        self._select_best_model()
        self._export_best_model()
        self._print_summary()

    # ─────────────────────────────────────────
    #  STEP 1 – LOAD DATA
    # ─────────────────────────────────────────
    def _load_data(self) -> None:
        _section("STEP 1 : Loading Data")

        ext = os.path.splitext(self.file_path)[-1].lower()
        if ext == ".csv":
            self.df_raw = pd.read_csv(self.file_path)
        elif ext in (".xls", ".xlsx"):
            self.df_raw = pd.read_excel(self.file_path)
        elif ext == ".json":
            self.df_raw = pd.read_json(self.file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

        self.df = self.df_raw.copy()
        print(f"  Loaded  : {self.df.shape[0]} rows × {self.df.shape[1]} columns")
        print(f"  Columns : {list(self.df.columns)}")

        if self.target_column not in self.df.columns:
            raise ValueError(
                f"Target column '{self.target_column}' not found. "
                f"Available: {list(self.df.columns)}"
            )

        # ── Drop rows where the TARGET is NaN (can't train on them) ──
        before = len(self.df)
        self.df = self.df.dropna(subset=[self.target_column]).reset_index(drop=True)
        dropped_rows = before - len(self.df)
        if dropped_rows:
            print(f"  ⚠ Dropped {dropped_rows} rows with NaN in target '{self.target_column}'")
        print(f"  Usable rows : {len(self.df)}")

    # ─────────────────────────────────────────
    #  STEP 2 – DETECT TASK TYPE
    # ─────────────────────────────────────────
    def _detect_task_type(self) -> None:
        _section("STEP 2 : Detecting Task Type")

        target = self.df[self.target_column]
        n_unique = target.nunique()
        is_numeric = pd.api.types.is_numeric_dtype(target)

        # heuristic: numeric + many unique values  →  regression
        if is_numeric and n_unique > 20:
            self.task_type = "regression"
        else:
            self.task_type = "classification"

        print(f"  Target column   : '{self.target_column}'")
        print(f"  Unique values   : {n_unique}")
        print(f"  Detected task   : {self.task_type.upper()}")

    # ─────────────────────────────────────────
    #  STEP 3 – FEATURE SELECTION
    #  Uses correlation + covariance to keep only important features
    # ─────────────────────────────────────────
    def _feature_selection(self) -> None:
        _section("STEP 3 : Feature Selection (Correlation / Covariance)")

        df = self.df.copy()

        # ── encode target temporarily if categorical ─────────────
        target_series = df[self.target_column].copy()
        if not pd.api.types.is_numeric_dtype(target_series):
            le = LabelEncoder()
            target_encoded = pd.Series(
                le.fit_transform(target_series.astype(str)), name=self.target_column
            )
        else:
            target_encoded = target_series

        # ── work only on feature columns ─────────────────────────
        feature_cols = [c for c in df.columns if c != self.target_column]
        keep = []
        drop = []

        for col in feature_cols:
            col_series = df[col]

            # ── near-zero variance / constant (covariance-based) ──
            if self.covariance_drop:
                if pd.api.types.is_numeric_dtype(col_series):
                    if col_series.std() < 1e-6:
                        drop.append((col, "near-zero variance"))
                        continue
                else:
                    # high cardinality object columns with >95 % unique values
                    # are usually IDs → drop
                    frac_unique = col_series.nunique() / max(len(col_series), 1)
                    if frac_unique > 0.95:
                        drop.append((col, "high-cardinality ID-like column"))
                        continue

            # ── correlation with target ───────────────────────────
            if pd.api.types.is_numeric_dtype(col_series):
                # Pearson correlation between numeric feature and (encoded) target
                filled = col_series.fillna(col_series.median())
                corr_val = abs(filled.corr(target_encoded))
                if np.isnan(corr_val) or corr_val < self.correlation_threshold:
                    drop.append((col, f"low correlation ({corr_val:.4f} < {self.correlation_threshold})"))
                    continue
            else:
                # For categorical features use eta-squared (correlation ratio)
                # between the categorical column and the numeric target
                categories = col_series.dropna().unique()
                if len(categories) < 2:
                    drop.append((col, "single-value categorical"))
                    continue
                grand_mean = target_encoded.mean()
                ss_between = sum(
                    (target_encoded[col_series == cat].count()) *
                    (target_encoded[col_series == cat].mean() - grand_mean) ** 2
                    for cat in categories
                    if len(target_encoded[col_series == cat]) > 0
                )
                ss_total = ((target_encoded - grand_mean) ** 2).sum()
                eta_sq = ss_between / ss_total if ss_total > 0 else 0
                if eta_sq < self.correlation_threshold:
                    drop.append((col, f"low eta-squared ({eta_sq:.4f} < {self.correlation_threshold})"))
                    continue

            keep.append(col)

        self.dropped_features = [d[0] for d in drop]
        self.selected_features = keep

        print(f"  Features kept   ({len(keep)}) : {keep}")
        print(f"\n  Features dropped ({len(drop)}) :")
        for name, reason in drop:
            print(f"    ✗  {name:30s}  →  {reason}")

        # rebuild df with only important features + target
        self.df = df[keep + [self.target_column]].copy()

    # ─────────────────────────────────────────
    #  STEP 4 – SPLIT FEATURES / TARGET
    # ─────────────────────────────────────────
    def _split_features_target(self) -> None:
        self.X_raw = self.df.drop(columns=[self.target_column])
        self.y_raw = self.df[self.target_column].copy()

    # ─────────────────────────────────────────
    #  STEP 5 – PREPROCESSING
    # ─────────────────────────────────────────
    def _preprocess(self) -> None:
        _section("STEP 4 : Preprocessing")

        X = self.X_raw.copy()
        y = self.y_raw.copy()

        # ── identify column types ─────────────────────────────────
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
        print(f"  Numerical columns   ({len(num_cols)}) : {num_cols}")
        print(f"  Categorical columns ({len(cat_cols)}) : {cat_cols}")

        # ── Numerical : fill missing with median ──────────────────
        if num_cols:
            num_imputer = SimpleImputer(strategy="median")
            X[num_cols] = num_imputer.fit_transform(X[num_cols])
            missing_before = self.X_raw[num_cols].isnull().sum().sum()
            print(f"\n  Numerical missing values filled  : {missing_before}")

        # ── Numerical : convert to normal distribution ─────────────
        #    Yeo-Johnson works for zero & negative values too
        if num_cols:
            skewed = [
                c for c in num_cols
                if abs(stats.skew(X[c].dropna())) > 0.5
            ]
            if skewed:
                pt = PowerTransformer(method="yeo-johnson", standardize=False)
                transformed = pt.fit_transform(X[skewed])
                # Replace any inf / NaN the transform may produce
                transformed = np.where(np.isfinite(transformed), transformed, 0.0)
                X[skewed] = transformed
                self.power_transformer = pt
                print(f"  Yeo-Johnson applied to          : {skewed}")

        # ── Numerical : StandardScaler ─────────────────────────────
        if num_cols:
            scaler = StandardScaler()
            X[num_cols] = scaler.fit_transform(X[num_cols])
            self.scaler = scaler
            print(f"  StandardScaler applied to       : {num_cols}")

        # ── Categorical : fill missing with mode ──────────────────
        if cat_cols:
            cat_imputer = SimpleImputer(strategy="most_frequent")
            X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])
            missing_before_cat = self.X_raw[cat_cols].isnull().sum().sum()
            print(f"\n  Categorical missing values filled: {missing_before_cat}")

        # ── Categorical : Label-encode each column ────────────────
        if cat_cols:
            for col in cat_cols:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                self.label_encoders[col] = le
            print(f"  Label-encoded columns           : {cat_cols}")

        # ── Encode target if classification ───────────────────────
        if self.task_type == "classification":
            # Replace any "nan" strings that crept in, then encode
            y = y.astype(str)
            y = y.replace({"nan": np.nan, "None": np.nan, "": np.nan})
            # Fill any remaining NaN with the mode
            if y.isna().any():
                mode_val = y.mode().iloc[0]
                y = y.fillna(mode_val)
                print(f"  ⚠ Filled {y.isna().sum()} NaN in target with mode '{mode_val}'")
            le_y = LabelEncoder()
            y = pd.Series(le_y.fit_transform(y), name=self.target_column)
            self.label_encoders["__target__"] = le_y
            print(f"\n  Target classes  : {list(le_y.classes_)}")
        else:
            # Regression: fill any remaining NaN in target with median
            if y.isna().any():
                med = y.median()
                print(f"  ⚠ Filling {y.isna().sum()} NaN in numeric target with median ({med})")
                y = y.fillna(med)
            y = pd.to_numeric(y, errors="coerce").fillna(y.median())

        # ── Final safety guard : no NaN / inf anywhere in X ─────────
        X = X.replace([np.inf, -np.inf], np.nan)
        if X.isnull().any().any():
            remaining_num = X.select_dtypes(include=[np.number]).columns.tolist()
            for col in remaining_num:
                if X[col].isnull().any():
                    X[col] = X[col].fillna(X[col].median())
            remaining_cat = X.select_dtypes(exclude=[np.number]).columns.tolist()
            for col in remaining_cat:
                if X[col].isnull().any():
                    X[col] = X[col].fillna(X[col].mode().iloc[0])

        # ── Train / Test split ────────────────────────────────────
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y if self.task_type == "classification" else None,
        )
        print(f"\n  Train size : {self.X_train.shape[0]} samples")
        print(f"  Test size  : {self.X_test.shape[0]} samples")

    # ─────────────────────────────────────────
    #  STEP 6 – TRAIN & EVALUATE ALL MODELS
    # ─────────────────────────────────────────
    def _train_and_evaluate(self) -> None:
        _section("STEP 5 : Training & Hyperparameter Tuning")

        if self.task_type == "regression":
            self._run_regression_models()
        else:
            self._run_classification_models()

    # ── Regression ────────────────────────────────────────────────
    def _run_regression_models(self) -> None:
        model_configs = {
            "LinearRegression": {
                "model": LinearRegression(),
                "params": {
                    "fit_intercept": [True, False],
                },
            },
            "DecisionTreeRegressor": {
                "model": DecisionTreeRegressor(random_state=self.random_state),
                "params": {
                    "max_depth": [3, 5, 10, None],
                    "min_samples_split": [2, 5, 10],
                },
            },
            "RandomForestRegressor": {
                "model": RandomForestRegressor(random_state=self.random_state),
                "params": {
                    "n_estimators": [50, 100, 200],
                    "max_depth": [5, 10, None],
                    "min_samples_split": [2, 5],
                },
            },
            "KNeighborsRegressor": {
                "model": KNeighborsRegressor(),
                "params": {
                    "n_neighbors": [3, 5, 7, 11],
                    "weights": ["uniform", "distance"],
                },
            },
        }

        for name, cfg in model_configs.items():
            print(f"\n  ▶ {name}")
            gs = GridSearchCV(
                cfg["model"], cfg["params"],
                cv=5, scoring="r2", n_jobs=-1, verbose=0
            )
            gs.fit(self.X_train, self.y_train)
            best_est = gs.best_estimator_
            y_pred = best_est.predict(self.X_test)

            r2   = r2_score(self.y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            mae  = mean_absolute_error(self.y_test, y_pred)

            print(f"    Best params : {gs.best_params_}")
            print(f"    R²          : {r2:.4f}")
            print(f"    RMSE        : {rmse:.4f}")
            print(f"    MAE         : {mae:.4f}")

            self.results.append({
                "Model": name,
                "Best_Params": gs.best_params_,
                "R2": round(r2, 4),
                "RMSE": round(rmse, 4),
                "MAE": round(mae, 4),
                "_estimator": best_est,
            })

    # ── Classification ────────────────────────────────────────────
    def _run_classification_models(self) -> None:
        model_configs = {
            "LogisticRegression": {
                "model": LogisticRegression(
                    random_state=self.random_state,
                    max_iter=1000,
                    solver="lbfgs",
                ),
                "params": {
                    "C": [0.01, 0.1, 1, 10],
                    "penalty": ["l2"],
                },
            },
            "DecisionTreeClassifier": {
                "model": DecisionTreeClassifier(random_state=self.random_state),
                "params": {
                    "max_depth": [3, 5, 10, None],
                    "min_samples_split": [2, 5, 10],
                    "criterion": ["gini", "entropy"],
                },
            },
            "RandomForestClassifier": {
                "model": RandomForestClassifier(random_state=self.random_state),
                "params": {
                    "n_estimators": [50, 100, 200],
                    "max_depth": [5, 10, None],
                    "min_samples_split": [2, 5],
                },
            },
            "GaussianNB": {
                "model": GaussianNB(),
                "params": {
                    "var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6],
                },
            },
            "SVC": {
                "model": SVC(random_state=self.random_state, probability=True),
                "params": {
                    "C": [0.1, 1, 10],
                    "kernel": ["rbf", "linear"],
                },
            },
            "KNeighborsClassifier": {
                "model": KNeighborsClassifier(),
                "params": {
                    "n_neighbors": [3, 5, 7, 11],
                    "weights": ["uniform", "distance"],
                },
            },
        }

        n_classes = len(np.unique(self.y_train))
        avg = "binary" if n_classes == 2 else "weighted"

        for name, cfg in model_configs.items():
            print(f"\n  ▶ {name}")
            gs = GridSearchCV(
                cfg["model"], cfg["params"],
                cv=5, scoring="f1_weighted", n_jobs=-1, verbose=0
            )
            gs.fit(self.X_train, self.y_train)
            best_est = gs.best_estimator_
            y_pred = best_est.predict(self.X_test)

            acc  = accuracy_score(self.y_test, y_pred)
            f1   = f1_score(self.y_test, y_pred, average="weighted", zero_division=0)
            prec = precision_score(self.y_test, y_pred, average="weighted", zero_division=0)
            rec  = recall_score(self.y_test, y_pred, average="weighted", zero_division=0)

            print(f"    Best params : {gs.best_params_}")
            print(f"    Accuracy    : {acc:.4f}")
            print(f"    F1 (wt)     : {f1:.4f}")
            print(f"    Precision   : {prec:.4f}")
            print(f"    Recall      : {rec:.4f}")

            self.results.append({
                "Model": name,
                "Best_Params": gs.best_params_,
                "Accuracy": round(acc, 4),
                "F1_weighted": round(f1, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "_estimator": best_est,
            })

    # ─────────────────────────────────────────
    #  STEP 7 – SELECT BEST MODEL
    # ─────────────────────────────────────────
    def _select_best_model(self) -> None:
        _section("STEP 6 : Selecting Best Model")

        if self.task_type == "regression":
            metric = "R2"
            best_row = max(self.results, key=lambda r: r[metric])
        else:
            metric = "F1_weighted"
            best_row = max(self.results, key=lambda r: r[metric])

        self.best_model_name = best_row["Model"]
        self.best_model = best_row["_estimator"]
        print(f"  Best model : {self.best_model_name}")
        print(f"  {metric}      : {best_row[metric]}")

        # re-train best model on FULL dataset for final export
        X_full = pd.concat([self.X_train, self.X_test])
        y_full = pd.concat([self.y_train, self.y_test])
        self.best_model.fit(X_full, y_full)
        print(f"  Best model re-trained on full dataset ({len(X_full)} samples).")

    # ─────────────────────────────────────────
    #  STEP 8 – EXPORT BEST MODEL
    # ─────────────────────────────────────────
    def _export_best_model(self) -> None:
        _section("STEP 7 : Exporting Best Model")

        export_data = {
            "model": self.best_model,
            "model_name": self.best_model_name,
            "task_type": self.task_type,
            "selected_features": self.selected_features,
            "dropped_features": self.dropped_features,
            "label_encoders": self.label_encoders,
            "scaler": self.scaler,
            "power_transformer": self.power_transformer,
        }
        with open(self.export_path, "wb") as f:
            pickle.dump(export_data, f)

        print(f"  Model saved to : {os.path.abspath(self.export_path)}")

    # ─────────────────────────────────────────
    #  FINAL SUMMARY TABLE
    # ─────────────────────────────────────────
    def _print_summary(self) -> None:
        _section("FINAL RESULTS SUMMARY")

        display_cols = [c for c in self.results[0].keys() if not c.startswith("_")]
        rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in self.results]
        df_res = pd.DataFrame(rows, columns=display_cols)

        # highlight best row
        if self.task_type == "regression":
            best_idx = df_res["R2"].idxmax()
        else:
            best_idx = df_res["F1_weighted"].idxmax()

        df_res["★ Best"] = ""
        df_res.loc[best_idx, "★ Best"] = "  ◄ BEST"

        print(df_res.to_string(index=False))
        print(f"\n  ✔ Pipeline complete.  Best model: {self.best_model_name}")
        print(f"  ✔ Exported to        : {os.path.abspath(self.export_path)}\n")

    # ─────────────────────────────────────────
    #  HELPER : Predict on new data
    # ─────────────────────────────────────────
    def predict(self, new_data: pd.DataFrame):
        """
        Run the exact same preprocessing steps on new_data and
        return predictions from the best trained model.

        Parameters
        ----------
        new_data : pd.DataFrame
            DataFrame with the same feature columns used during training
            (target column NOT required).
        """
        X = new_data[self.selected_features].copy()

        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

        # impute numericals
        if num_cols:
            X[num_cols] = X[num_cols].fillna(X[num_cols].median())

        # power transform
        if self.power_transformer and num_cols:
            pt_cols = [
                c for c in num_cols
                if c in getattr(self.power_transformer, "feature_names_in_", num_cols)
            ]
            if pt_cols:
                X[pt_cols] = self.power_transformer.transform(X[pt_cols])

        # scale
        if self.scaler and num_cols:
            X[num_cols] = self.scaler.transform(X[num_cols])

        # encode categoricals
        for col in cat_cols:
            if col in self.label_encoders:
                le = self.label_encoders[col]
                X[col] = X[col].astype(str).map(
                    lambda v, le=le: le.transform([v])[0]
                    if v in le.classes_ else -1
                )

        preds = self.best_model.predict(X)

        # decode target if classification
        if self.task_type == "classification" and "__target__" in self.label_encoders:
            preds = self.label_encoders["__target__"].inverse_transform(preds)

        return preds


# ─────────────────────────────────────────────────────────────
#  LOADER HELPER  –  load a saved pipeline and predict
# ─────────────────────────────────────────────────────────────
def load_and_predict(pkl_path: str, new_data: pd.DataFrame):
    """
    Load a previously exported pipeline and predict on new_data.

    Parameters
    ----------
    pkl_path : str
        Path to the .pkl file exported by AutoMLPipeline.
    new_data : pd.DataFrame
        New data to predict on (must contain the same feature columns).

    Returns
    -------
    np.ndarray
        Predictions.
    """
    with open(pkl_path, "rb") as f:
        bundle = pickle.load(f)

    model      = bundle["model"]
    task_type  = bundle["task_type"]
    features   = bundle["selected_features"]
    encoders   = bundle["label_encoders"]
    scaler     = bundle["scaler"]
    pt         = bundle["power_transformer"]

    X = new_data[features].copy()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    if num_cols:
        X[num_cols] = X[num_cols].fillna(X[num_cols].median())
    if pt and num_cols:
        X[num_cols] = pt.transform(X[num_cols])
    if scaler and num_cols:
        X[num_cols] = scaler.transform(X[num_cols])
    for col in cat_cols:
        if col in encoders:
            le = encoders[col]
            X[col] = X[col].astype(str).map(
                lambda v, le=le: le.transform([v])[0] if v in le.classes_ else -1
            )

    preds = model.predict(X)
    if task_type == "classification" and "__target__" in encoders:
        preds = encoders["__target__"].inverse_transform(preds)
    return preds


if __name__ == "__main__":

    pipeline = AutoMLPipeline(
        file_path="C:\codings\datasets\insurance - insurance.csv",
        target_column="charges",
        correlation_threshold=0.05,
        export_path="best_model_for_insurance.pkl",
    )
    pipeline.run()

    
    print("AutoMLPipeline ready. Import and instantiate to use.")