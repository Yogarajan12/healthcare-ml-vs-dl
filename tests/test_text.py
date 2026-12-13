import pandas as pd

from healthai import text


def test_clean_text_keeps_negations():
    assert text.clean_text("It did NOT work, no relief!") == "did not work no relief"


def test_loader_combines_fields_and_binarises(toy):
    X, y = text.load_druglib(toy["drug_train"])
    raw = pd.read_csv(toy["drug_train"], sep="\t")
    assert len(X) == len(raw)
    assert ((raw["rating"] > 5).astype(int).values == y.values).all()


def test_augmentation_only_touches_training_minority(toy):
    X_tr, y_tr = text.load_druglib(toy["drug_train"])
    X_te, _ = text.load_druglib(toy["drug_test"])
    X_aug, y_aug = text.augment_minority(X_tr, y_tr, n_per_sample=2)
    minority = int(y_tr.value_counts().idxmin())
    n_minority = int((y_tr == minority).sum())
    assert len(X_aug) == len(X_tr) + 2 * n_minority
    assert (y_aug.iloc[len(y_tr):] == minority).all()
    # Every augmented review is built only from words of some training review.
    train_vocab = set(" ".join(X_tr).split())
    assert set(" ".join(X_aug.iloc[len(X_tr):]).split()) <= train_vocab
    assert X_te.name == X_tr.name  # same schema, separate file


def test_lr_pipeline_fits_and_predicts(toy):
    X_tr, y_tr = text.load_druglib(toy["drug_train"])
    X_te, y_te = text.load_druglib(toy["drug_test"])
    model = text.make_lr(max_features=500)
    model.fit(X_tr, y_tr)
    prob = model.predict_proba(X_te)[:, 1]
    assert prob.shape == (len(X_te),)
    top = text.top_coefficients(model, k=3)
    assert len(top["positive"]) == 3 and len(top["negative"]) == 3
