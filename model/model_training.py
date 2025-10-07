"""
model_training.py

Loads data/loan_data.csv, shows basic diagnostics, encodes categorical columns,
scales numeric columns, and splits into train/test sets (80/20).

Usage: python model_training.py

This script is intentionally defensive: it checks which expected columns
actually exist in the CSV and handles the absence of a clear target column.
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from joblib import dump
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap


def _make_onehot_encoder(**kwargs):
    """Create a OneHotEncoder compatible with multiple scikit-learn versions.

    Newer scikit-learn uses `sparse_output=False`, older versions use `sparse=False`.
    This helper tries `sparse_output` first and falls back to `sparse`.
    """
    try:
        # Preferred in newer sklearn
        return OneHotEncoder(**{**kwargs, **{"sparse_output": False}})
    except TypeError:
        # Older sklearn expects `sparse`
        return OneHotEncoder(**{**kwargs, **{"sparse": False}})


def load_data(csv_path: str) -> pd.DataFrame:
    """Load CSV into a pandas DataFrame.

    Args:
        csv_path: Path to CSV file.

    Returns:
        DataFrame with loaded data.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    return df


def summarize_data(df: pd.DataFrame) -> None:
    """Print basic dataset diagnostics: head, columns, dtypes, missing counts."""
    print("\n--- First 5 rows ---")
    print(df.head())

    print("\n--- Columns ---")
    print(list(df.columns))

    print("\n--- Data types ---")
    print(df.dtypes)

    print("\n--- Missing values per column ---")
    print(df.isnull().sum())


def build_preprocessor(df: pd.DataFrame,
                       categorical_cols: list,
                       numeric_cols: list) -> ColumnTransformer:
    """Create a ColumnTransformer that imputes and encodes/scales features.

    Args:
        df: Original DataFrame (used to verify columns exist).
        categorical_cols: List of categorical column names to encode.
        numeric_cols: List of numeric column names to scale.

    Returns:
        Fitted sklearn ColumnTransformer (unfitted here; will be fitted later).
    """
    # Keep only columns that exist in the df
    categorical = [c for c in categorical_cols if c in df.columns]
    numeric = [n for n in numeric_cols if n in df.columns]

    print(f"\nUsing categorical columns for encoding: {categorical}")
    print(f"Using numeric columns for scaling: {numeric}")

    # For numeric we'll impute missing values and then scale
    # (numeric pipeline created below)

    # ColumnTransformer requires transformers as tuples (name, transformer, cols)
    transformers = []
    if categorical:
        # We include an imputer + encoder by chaining with SimpleImputer via a small pipeline
        from sklearn.pipeline import Pipeline
        ohe = _make_onehot_encoder(handle_unknown='ignore', drop='first')
        cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                             ('onehot', ohe)])
        transformers.append(('categorical', cat_pipe, categorical))

    if numeric:
        from sklearn.pipeline import Pipeline
        num_pipe = Pipeline([('imputer', SimpleImputer(strategy='mean')),
                             ('scaler', StandardScaler())])
        transformers.append(('numeric', num_pipe, numeric))

    preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
    return preprocessor


def detect_target(df: pd.DataFrame) -> str | None:
    """Attempt to detect a target column from common names.

    Returns the column name if found, otherwise None.
    """
    common_targets = ['loan_status', 'loan_approved', 'approved', 'target', 'y']
    for t in common_targets:
        if t in df.columns:
            print(f"Detected target column: {t}")
            return t
    print("No standard target column detected; the full dataframe will be processed and split.")
    return None


def main():
    # Define paths
    project_root = Path(__file__).resolve().parents[1]
    csv_path = project_root / 'data' / 'loan_data.csv'

    # Load data
    try:
        df = load_data(str(csv_path))
    except FileNotFoundError as e:
        print(str(e))
        print("Make sure the CSV exists at the above path. Exiting.")
        return

    # Summarize
    summarize_data(df)

    # Expected columns to process (per your request)
    categorical_cols = [
        'person_gender',
        'person_education',
        'person_home_ownership',
        'loan_intent',
        'previous_loan_defaults_on_file'
    ]

    numeric_cols = [
        'person_income',
        'loan_amnt',
        'loan_int_rate',
        'loan_percent_income',
        'credit_score'
    ]

    # Build the preprocessor (unfitted) and prepare for training
    preprocessor = build_preprocessor(df, categorical_cols, numeric_cols)

    # Detect target if present
    target_col = detect_target(df)

    if not target_col:
        print("No target column found. Cannot train models without a labeled target. Exiting.")
        return

    # Use raw features (preprocessor will be part of each pipeline)
    X_raw = df.drop(columns=[target_col])
    y = df[target_col]

    # Split raw data into train/test so pipelines can fit the preprocessor on train data
    print("\nSplitting into train/test (80/20)...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42
    )
    print(f"X_train shape: {X_train_raw.shape}; X_test shape: {X_test_raw.shape}")
    print(f"y_train shape: {y_train.shape}; y_test shape: {y_test.shape}")

    # Prepare models to train
    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42)
    }

    # XGBoost is optional; try to import it and add if available
    try:
        from xgboost import XGBClassifier
        models['XGBoost'] = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    except Exception:
        print("XGBoost not available (or failed to import). Skipping XGBoost. Install 'xgboost' to enable it.")

    pipelines = {}
    metrics_summary = {}

    # Train and evaluate each model using a pipeline (preprocessor + classifier)
    for name, estimator in models.items():
        print(f"\n--- Training {name} ---")
        pipeline = Pipeline([('preprocessor', preprocessor), ('classifier', estimator)])
        pipeline.fit(X_train_raw, y_train)

        # Predictions
        y_pred = pipeline.predict(X_test_raw)
        # Probabilities for ROC-AUC when available
        y_proba = None
        if hasattr(pipeline, 'predict_proba'):
            try:
                y_proba = pipeline.predict_proba(X_test_raw)[:, 1]
            except Exception:
                y_proba = None
        elif hasattr(pipeline, 'decision_function'):
            try:
                y_proba = pipeline.decision_function(X_test_raw)
            except Exception:
                y_proba = None

        # Compute metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = None
        if y_proba is not None:
            try:
                roc_auc = roc_auc_score(y_test, y_proba)
            except Exception:
                roc_auc = None

        # Print results and confusion matrix
        print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | ROC-AUC: {str(roc_auc)}")
        print("Confusion matrix:")
        print(confusion_matrix(y_test, y_pred))

        pipelines[name] = pipeline
        metrics_summary[name] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'roc_auc': roc_auc
        }

    # Choose best model by ROC-AUC (fall back to F1 if ROC-AUC not available)
    best_name = None
    best_score = float('-inf')
    for name, m in metrics_summary.items():
        score = m['roc_auc'] if m['roc_auc'] is not None else m['f1']
        if score is None:
            continue
        if score > best_score:
            best_score = score
            best_name = name

    if best_name is None:
        print("Could not determine a best model (no valid ROC-AUC or F1 scores).")
        return

    print(f"\nBest model selected: {best_name} with score {best_score}")

    # Save the best pipeline (preprocessor + classifier)
    model_dir = project_root / 'model'
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / 'loan_model.pkl'
    dump(pipelines[best_name], model_path)
    print(f"Saved best model pipeline to: {model_path}")

    # Generate SHAP explanation and save a summary bar plot
    try:
        best_pipeline = pipelines[best_name]
        preprocessor_fitted = best_pipeline.named_steps['preprocessor']
        classifier = best_pipeline.named_steps['classifier']

        # Transform a sample of training data for SHAP (use up to 1000 rows to keep it fast)
        X_train_sample = X_train_raw.sample(n=min(1000, len(X_train_raw)), random_state=42)
        X_train_trans = preprocessor_fitted.transform(X_train_sample)

        # Try to obtain feature names from the fitted preprocessor
        try:
            feature_names = preprocessor_fitted.get_feature_names_out(X_train_sample.columns)
        except Exception:
            feature_names = None

        # Choose explainer type depending on model
        if hasattr(classifier, '__class__') and ('Tree' in classifier.__class__.__name__ or 'XGB' in classifier.__class__.__name__ or 'RandomForest' in classifier.__class__.__name__):
            explainer = shap.TreeExplainer(classifier)
            shap_values = explainer.shap_values(X_train_trans)
        else:
            # Linear models (e.g., LogisticRegression)
            explainer = shap.LinearExplainer(classifier, X_train_trans, feature_perturbation='interventional')
            shap_values = explainer.shap_values(X_train_trans)

        # shap_values may be a list (multiclass). If so, pick the class 1 explanations when possible.
        if isinstance(shap_values, list):
            if len(shap_values) == 2:
                sv = shap_values[1]
            else:
                # Sum absolute shap across classes as a fallback
                sv = np.sum(np.abs(np.array(shap_values)), axis=0)
        else:
            sv = shap_values

        # Create summary bar plot
        plt.figure(figsize=(8, 6))
        shap.summary_plot(sv, features=X_train_trans, feature_names=feature_names, plot_type='bar', show=False)

        # Ensure static directory exists
        static_dir = project_root / 'static'
        static_dir.mkdir(parents=True, exist_ok=True)
        shap_path = static_dir / 'shap_summary.png'
        plt.tight_layout()
        plt.savefig(shap_path, dpi=150)
        plt.close()
        print(f"Saved SHAP summary plot to: {shap_path}")
    except Exception as e:
        print(f"Failed to generate SHAP plot: {e}")


if __name__ == '__main__':
    main()
