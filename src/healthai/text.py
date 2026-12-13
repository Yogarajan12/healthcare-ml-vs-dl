"""UCI Drug Review (DrugLib.com): leak-free TF-IDF + Logistic Regression baseline.

Differences from notebooks/03 (see README audit flags C1-C2):
  * evaluation uses the official held-out file ``drugLibTest_raw.tsv``, which the
    notebook loaded but never scored;
  * minority-class augmentation, if used, draws only from the training data;
  * negation words are kept, because removing "not"/"no" flips sentiment cues.
"""
from __future__ import annotations

import random
import re

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

REVIEW_FIELDS = ["benefitsReview", "sideEffectsReview", "commentsReview"]
NEGATIONS = {"not", "no", "nor", "never", "none", "cannot"}
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS - NEGATIONS)
_NON_LETTERS = re.compile(r"[^a-z\s]")


def clean_text(text: str) -> str:
    """Lowercase, keep letters only, drop stop words but keep negations."""
    text = _NON_LETTERS.sub(" ", str(text).lower())
    return " ".join(w for w in text.split() if w not in STOP_WORDS)


def load_druglib(path: str) -> tuple[pd.Series, pd.Series]:
    """Load one DrugLib TSV file. Returns cleaned combined review text and binary label.

    Label: rating > 5 -> 1 (positive), rating <= 5 -> 0 (negative), as in the report.
    """
    df = pd.read_csv(path, sep="\t")
    combined = df[REVIEW_FIELDS].fillna("").astype(str).agg(" ".join, axis=1)
    X = combined.map(clean_text).rename("review")
    y = (df["rating"] > 5).astype(int).rename("positive")
    return X, y


def _random_swap_delete(text: str, rng: random.Random, p_delete: float = 0.1) -> str:
    words = text.split()
    if len(words) > 1:
        i, j = rng.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]
    kept = [w for w in words if rng.random() > p_delete]
    return " ".join(kept or words)


def augment_minority(X_train: pd.Series, y_train: pd.Series, n_per_sample: int = 1,
                     seed: int = 0) -> tuple[pd.Series, pd.Series]:
    """Add perturbed copies of minority-class *training* reviews.

    Takes the training split explicitly, so test reviews cannot leak in (audit flag C1).
    """
    rng = random.Random(seed)
    minority = int(y_train.value_counts().idxmin())
    source = X_train[y_train == minority]
    new = [_random_swap_delete(t, rng) for t in source for _ in range(n_per_sample)]
    X_aug = pd.concat([X_train, pd.Series(new, name=X_train.name)], ignore_index=True)
    y_aug = pd.concat([y_train, pd.Series([minority] * len(new), name=y_train.name)],
                      ignore_index=True)
    return X_aug, y_aug


def make_lr(seed: int = 42, max_features: int = 20000) -> GridSearchCV:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features,
                                  sublinear_tf=True)),
        ("smote", SMOTE(random_state=seed)),
        ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
    ])
    grid = {"clf__C": [0.1, 1, 10]}
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1)


def top_coefficients(fitted: GridSearchCV, k: int = 15) -> dict[str, list[tuple[str, float]]]:
    """Most positive and most negative TF-IDF coefficients of the fitted LR."""
    best = fitted.best_estimator_
    names = best.named_steps["tfidf"].get_feature_names_out()
    coef = best.named_steps["clf"].coef_.ravel()
    order = np.argsort(coef)
    return {
        "negative": [(names[i], float(coef[i])) for i in order[:k]],
        "positive": [(names[i], float(coef[i])) for i in order[::-1][:k]],
    }
