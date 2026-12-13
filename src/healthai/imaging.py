"""e-ophtha: dataset indexing and patient-level splitting.

Differences from notebooks/02 (see README audit flags B1-B3):
  * files under ``Annotation_*`` folders (lesion masks) are excluded, not labelled as disease;
  * each image keeps its exam/patient folder ID, and train/test splits are grouped on it,
    so no exam contributes images to both sides;
  * a validation split is carved from training for early stopping and threshold choice.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def index_eophtha(root: str | Path) -> tuple[pd.DataFrame, int]:
    """Index e_optha_MA / e_optha_EX images under ``root``.

    Expected layout: ``root/e_optha_{MA,EX}/{MA,EX,healthy}/<exam>/<image>``.
    Returns (index, n_excluded_annotations). Index columns:
    path, label (1 = lesion, 0 = healthy), lesion_type (MA/EX), group (exam folder).
    """
    root = Path(root)
    rows, n_annotations = [], 0
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        parts = path.relative_to(root).parts
        if any(p.lower().startswith("annotation") for p in parts):
            n_annotations += 1
            continue
        lesion_type = "MA" if "e_optha_MA" in parts else "EX" if "e_optha_EX" in parts else None
        if lesion_type is None:
            continue
        label = 0 if any(p.lower() == "healthy" for p in parts) else 1
        rows.append({
            "path": str(path),
            "label": label,
            "lesion_type": lesion_type,
            # Exam folder name, qualified by database so IDs cannot collide across MA/EX.
            "group": f"{lesion_type}/{path.parent.name}",
        })
    return pd.DataFrame(rows), n_annotations


def grouped_split(index: pd.DataFrame, test_size: float = 0.25, seed: int = 42):
    """Split so that no exam/patient group appears in both parts."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(index, index["label"], groups=index["group"]))
    train, test = index.iloc[train_idx], index.iloc[test_idx]
    assert not set(train["group"]) & set(test["group"]), "group leakage across split"
    return train.reset_index(drop=True), test.reset_index(drop=True)


def train_val_test_split(index: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.2,
                         seed: int = 42):
    """Grouped train/val/test. ``val_size`` is a fraction of the non-test data."""
    train_val, test = grouped_split(index, test_size, seed)
    train, val = grouped_split(train_val, val_size, seed + 1)
    return train, val, test


def handcrafted_features(gray: np.ndarray) -> np.ndarray:
    """HOG + uniform-LBP histogram + GLCM statistics for one greyscale uint8 image."""
    from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

    gray = np.array(gray, dtype=np.uint8, copy=True)  # skimage needs a writable buffer
    hog_vec = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=np.arange(11), density=True)
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    glcm_vec = [graycoprops(glcm, prop)[0, 0]
                for prop in ("contrast", "homogeneity", "energy", "correlation")]
    return np.concatenate([hog_vec, lbp_hist, glcm_vec]).astype(np.float32)
