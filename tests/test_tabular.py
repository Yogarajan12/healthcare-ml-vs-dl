import numpy as np

from healthai import tabular


def test_loader_parses_missing_and_binarises_target(toy):
    X, y = tabular.load_cleveland(str(toy["heart"]))
    assert list(X.columns) == tabular.COLUMNS[:-1]
    assert X["ca"].isna().sum() == 4 and X["thal"].isna().sum() == 2
    assert set(y.unique()) <= {0, 1}
    assert "num" not in X.columns  # target never reaches the imputer


def test_split_is_disjoint_and_stratified(toy):
    X, y = tabular.load_cleveland(str(toy["heart"]))
    X_tr, X_te, y_tr, y_te = tabular.split(X, y)
    assert not set(X_tr.index) & set(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.1


def test_preprocessing_is_fitted_on_training_data_only(toy):
    X, y = tabular.load_cleveland(str(toy["heart"]))
    X = X[tabular.SELECTED_FEATURES]
    X_tr, X_te, y_tr, y_te = tabular.split(X, y)
    model = tabular.make_lr()
    prob = tabular.fit_and_predict(model, X_tr, y_tr, X_te)
    assert prob.shape == (len(X_te),) and np.all((prob >= 0) & (prob <= 1))
    scaler = model.best_estimator_.named_steps["scale"]
    # MinMaxScaler fitted on the imputed training split reproduces the training max.
    imputed = model.best_estimator_.named_steps["impute"].transform(X_tr)
    assert np.allclose(scaler.data_max_, imputed.max(axis=0))


def test_mlp_selected_by_cv_not_test(toy):
    X, y = tabular.load_cleveland(str(toy["heart"]))
    X_tr, X_te, y_tr, _ = tabular.split(X[tabular.SELECTED_FEATURES], y)
    model = tabular.make_mlp()
    model.fit(X_tr, y_tr)
    assert model.best_params_["clf__hidden_layer_sizes"] in [(32,), (64,), (64, 32), (128, 64)]
    assert 0.0 <= model.best_score_ <= 1.0
