import numpy as np
from PIL import Image

from healthai import imaging


def test_annotation_masks_are_excluded(toy):
    index, n_ann = imaging.index_eophtha(toy["eophtha"])
    assert n_ann > 0
    assert not index["path"].str.contains("Annotation").any()
    assert set(index["label"]) == {0, 1}
    healthy = index[index["path"].str.contains("/healthy/")]
    assert (healthy["label"] == 0).all()


def test_grouped_splits_share_no_exam(toy):
    index, _ = imaging.index_eophtha(toy["eophtha"])
    train, val, test = imaging.train_val_test_split(index, test_size=0.25, val_size=0.25)
    groups = [set(p["group"]) for p in (train, val, test)]
    assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]
    assert len(train) + len(val) + len(test) == len(index)


def test_handcrafted_features_shape(toy):
    index, _ = imaging.index_eophtha(toy["eophtha"])
    gray = np.asarray(Image.open(index["path"].iloc[0]).convert("L"))
    feats = imaging.handcrafted_features(gray)
    assert feats.ndim == 1 and np.isfinite(feats).all()
