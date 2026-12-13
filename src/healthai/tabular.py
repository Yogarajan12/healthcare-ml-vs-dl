"""UCI Cleveland heart disease: leak-free LR and MLP pipelines.

Differences from notebooks/01 (see README audit flags A1-A3):
  * the split happens first; imputation, scaling and SMOTE are fitted on training folds only;
  * the target is never passed to the imputer;
  * the MLP architecture is chosen by cross-validation on the training split, not test F1;
  * both models use the same split and feature set, so they are directly comparable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler

UCI_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "heart-disease/processed.cleveland.data")
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
           "exang", "oldpeak", "slope", "ca", "thal", "num"]
# The 11 features kept by the correlation/VIF screen in notebooks/01.
SELECTED_FEATURES = ["age", "sex", "cp", "trestbps", "restecg", "thalach",
                     "exang", "oldpeak", "slope", "ca", "thal"]


def load_cleveland(source: str = UCI_URL) -> tuple[pd.DataFrame, pd.Series]:
    """Load processed.cleveland.data (path or URL). Returns X and binary y (num > 0)."""
    df = pd.read_csv(source, header=None, names=COLUMNS, na_values="?")
    y = (df.pop("num") > 0).astype(int).rename("heart_disease")
    return df.astype(float), y


def _preprocess_steps(seed: int):
    return [
        ("impute", KNNImputer(n_neighbors=5)),
        ("scale", MinMaxScaler()),
        ("smote", SMOTE(random_state=seed)),
    ]


def make_lr(seed: int = 42) -> GridSearchCV:
    pipe = Pipeline(_preprocess_steps(seed) + [
        ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
    ])
    grid = {"clf__C": [0.01, 0.1, 1, 10, 100]}  # L2 penalty (default)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1)


def make_mlp(seed: int = 42) -> GridSearchCV:
    pipe = Pipeline(_preprocess_steps(seed) + [
        ("clf", MLPClassifier(max_iter=1000, early_stopping=True, random_state=seed)),
    ])
    # Same candidate architectures as the notebook's tuning loop.
    grid = {
        "clf__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
        "clf__alpha": [1e-4, 1e-3, 1e-2],
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1)


def split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.25, seed: int = 42):
    """Stratified train/test split, done before any fitting."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def fit_and_predict(model: GridSearchCV, X_train, y_train, X_test) -> np.ndarray:
    """Fit (with internal CV model selection) and return test-set probabilities."""
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]
