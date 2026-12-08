"""Tests for ``inner_discretizer="multivariate"`` across SGT trees and forests."""

from __future__ import annotations

import warnings
from typing import Any

import matplotlib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sgtlearn.base as sgt_base
from sgtlearn import (
    RandomSGForestClassifier,
    RandomSGForestRegressor,
    SGTClassifier,
    SGTRegressor,
    export_graphviz,
    export_text,
    plot_tree,
    tao,
)

ALL_ESTIMATORS = [
    SGTClassifier,
    SGTRegressor,
    RandomSGForestClassifier,
    RandomSGForestRegressor,
]
FOREST_ESTIMATORS = (RandomSGForestClassifier, RandomSGForestRegressor)


def _clf_data(
    n_samples: int = 160,
    n_features: int = 4,
    n_classes: int = 2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=min(3, n_features),
        n_redundant=0,
        n_classes=n_classes,
        random_state=seed,
    )
    return X.astype(np.float32), y


def _reg_data(
    n_samples: int = 160,
    n_features: int = 4,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=min(3, n_features),
        noise=2.0,
        random_state=seed,
    )
    return X.astype(np.float32), y


def _base_kwargs(estimator_cls: type, **overrides: Any) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "max_depth": 3,
        "min_impurity_decrease": 0.0,
        "inner_max_leaf_nodes": 4,
        "inner_min_samples_leaf": 5,
        "inner_min_impurity_decrease": 0.0,
        "inner_discretizer": "multivariate",
        "random_state": 0,
    }
    if estimator_cls in FOREST_ESTIMATORS:
        kw["n_estimators"] = 3
    kw.update(overrides)
    return kw


# ---------------------------------------------------------------------------
# Parameter validation, sklearn estimator contract, and atomic refit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("estimator_cls", ALL_ESTIMATORS)
def test_clone_and_get_params_roundtrip(estimator_cls: type) -> None:
    default_params = estimator_cls().get_params()
    assert default_params["inner_discretizer"] == "multivariate"
    assert default_params["inner_max_leaf_nodes"] == 32

    for mode in ("univariate", "multivariate"):
        est = estimator_cls(inner_discretizer=mode)
        assert est.get_params()["inner_discretizer"] == mode
        cloned = clone(est)
        assert cloned.get_params()["inner_discretizer"] == mode


@pytest.mark.parametrize("estimator_cls", ALL_ESTIMATORS)
@pytest.mark.parametrize(
    "bad_value", ["adaptive", "bogus", "MULTIVARIATE", "", None, 1, True]
)
def test_invalid_inner_discretizer_raises_value_error(
    estimator_cls: type, bad_value: Any
) -> None:
    X, y = _clf_data(n_samples=40, n_features=3)
    kw: dict[str, Any] = {"inner_discretizer": bad_value, "random_state": 0}
    if estimator_cls in FOREST_ESTIMATORS:
        kw["n_estimators"] = 2
    with pytest.raises(ValueError, match="inner_discretizer"):
        estimator_cls(**kw).fit(X, y)


@pytest.mark.parametrize("estimator_cls", ALL_ESTIMATORS)
def test_invalid_inner_discretizer_refit_preserves_fitted_state(
    estimator_cls: type,
) -> None:
    X, y = _clf_data(n_samples=60, n_features=3)
    kw: dict[str, Any] = {"random_state": 0}
    if estimator_cls in FOREST_ESTIMATORS:
        kw["n_estimators"] = 2
    model = estimator_cls(**kw).fit(X, y)
    before_pred = model.predict(X)
    before_attrs = {
        k: v for k, v in vars(model).items() if k.endswith("_") or k.startswith("_")
    }

    with pytest.raises(ValueError, match="inner_discretizer"):
        model.set_params(inner_discretizer="bogus").fit(
            np.column_stack([X, X[:, 0]]), y
        )

    after_attrs = {
        k: v for k, v in vars(model).items() if k.endswith("_") or k.startswith("_")
    }
    assert after_attrs.keys() == before_attrs.keys()
    for name, value in before_attrs.items():
        assert after_attrs[name] is value, name
    np.testing.assert_array_equal(model.predict(X), before_pred)


@pytest.mark.parametrize("mode", ["univariate", "multivariate"])
@pytest.mark.parametrize(
    ("estimator_cls", "native_attr"),
    [
        (SGTClassifier, "ClassificationShapeGeneralizedTree"),
        (SGTRegressor, "RegressionShapeGeneralizedTree"),
    ],
)
def test_native_constructor_forwarding(
    monkeypatch: pytest.MonkeyPatch,
    estimator_cls: type,
    native_attr: str,
    mode: str,
) -> None:
    """Verify ``inner_discretizer`` is passed as a keyword arg to C++."""
    seen_kwargs: list[dict[str, Any]] = []

    class _StopAfterInit(RuntimeError):
        pass

    def _spy(*_args: Any, **kwargs: Any) -> Any:
        seen_kwargs.append(kwargs)
        raise _StopAfterInit

    monkeypatch.setattr(sgt_base, native_attr, _spy)
    X, y = _clf_data(n_samples=20, n_features=2)
    with pytest.raises(_StopAfterInit):
        estimator_cls(inner_discretizer=mode, random_state=0).fit(X, y)
    assert seen_kwargs == [{"inner_discretizer": mode}]


# ---------------------------------------------------------------------------
# Core criteria & arity coverage (trees + forests)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("branching_factor", [2, 3])
@pytest.mark.parametrize("estimator_cls", [SGTClassifier, RandomSGForestClassifier])
def test_adaptive_classifier_criteria_and_arity(
    criterion: str, branching_factor: int, estimator_cls: type
) -> None:
    X, y = _clf_data(n_samples=180, n_features=4, n_classes=3, seed=1)
    est = estimator_cls(
        **_base_kwargs(
            estimator_cls, criterion=criterion, branching_factor=branching_factor
        )
    ).fit(X, y)
    proba = est.predict_proba(X)
    preds = est.predict(X)
    assert proba.shape == (len(X), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert preds.shape == (len(X),)
    assert (preds == y).mean() > 0.6


@pytest.mark.parametrize("criterion", ["squared_error", "absolute_error"])
@pytest.mark.parametrize("branching_factor", [2, 3])
@pytest.mark.parametrize("estimator_cls", [SGTRegressor, RandomSGForestRegressor])
def test_adaptive_regressor_criteria_and_arity(
    criterion: str, branching_factor: int, estimator_cls: type
) -> None:
    X, y = _reg_data(n_samples=180, n_features=4, seed=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        est = estimator_cls(
            **_base_kwargs(
                estimator_cls, criterion=criterion, branching_factor=branching_factor
            )
        ).fit(X, y)
    preds = est.predict(X)
    assert preds.shape == (len(X),)
    assert np.all(np.isfinite(preds))
    assert est.score(X, y) > 0.2


# ---------------------------------------------------------------------------
# Edge cases: NaNs, sample_weight, multi-output, max_features, categorical,
# pairwise candidates, TAO refinement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("estimator_cls", ALL_ESTIMATORS)
def test_adaptive_with_nans_and_sample_weight(estimator_cls: type) -> None:
    is_clf = estimator_cls in (SGTClassifier, RandomSGForestClassifier)
    X, y = _clf_data(seed=3) if is_clf else _reg_data(seed=3)
    rng = np.random.default_rng(3)
    X = X.copy()
    X[rng.random(X.shape) < 0.1] = np.nan
    sw = rng.uniform(0.5, 2.0, size=len(X))

    est = estimator_cls(**_base_kwargs(estimator_cls)).fit(X, y, sample_weight=sw)
    preds = est.predict(X)
    assert preds.shape == (len(X),)
    assert np.all(np.isfinite(preds))


@pytest.mark.parametrize("estimator_cls", ALL_ESTIMATORS)
def test_adaptive_multioutput(estimator_cls: type) -> None:
    is_clf = estimator_cls in (SGTClassifier, RandomSGForestClassifier)
    if is_clf:
        X, y0 = _clf_data(seed=4)
        y = np.column_stack([y0, (X[:, 1] > 0).astype(int)])
    else:
        X, y0 = _reg_data(seed=4)
        y = np.column_stack([y0, -0.5 * y0 + X[:, 0]])

    est = estimator_cls(**_base_kwargs(estimator_cls)).fit(X, y)
    preds = est.predict(X)
    assert preds.shape == (len(X), 2)
    if is_clf:
        proba = est.predict_proba(X)
        assert isinstance(proba, list) and len(proba) == 2


@pytest.mark.parametrize("max_features", ["sqrt", 0.5, 2])
def test_adaptive_max_features(max_features: str | float) -> None:
    X, y = _clf_data(n_samples=140, n_features=6, seed=5)
    clf = SGTClassifier(
        **_base_kwargs(SGTClassifier, max_features=max_features)
    ).fit(X, y)
    assert clf.predict(X).shape == (len(X),)


@pytest.mark.parametrize("estimator_cls", [SGTClassifier, SGTRegressor])
def test_adaptive_mixed_categorical_and_continuous(estimator_cls: type) -> None:
    rng = np.random.default_rng(6)
    n = 160
    x_cont = rng.normal(size=(n, 2)).astype(np.float32)
    cats = rng.integers(0, 3, size=n)
    x_cat = np.eye(3, dtype=np.float32)[cats]
    X = np.hstack([x_cont, x_cat])
    signal = x_cont[:, 0] + (cats == 2).astype(np.float32) * 2.0
    y = (signal > 0.5).astype(int) if estimator_cls is SGTClassifier else signal

    est = estimator_cls(**_base_kwargs(estimator_cls)).fit(
        X, y, feature_dict={"cat": [2, 3, 4]}
    )
    assert est.predict(X).shape == (n,)
    assert est.feature_importances_.shape == (3,)


@pytest.mark.parametrize("estimator_cls", [SGTClassifier, SGTRegressor])
def test_adaptive_with_pairwise_and_tao(estimator_cls: type) -> None:
    is_clf = estimator_cls is SGTClassifier
    X, y = _clf_data(seed=7) if is_clf else _reg_data(seed=7)

    est_pair = estimator_cls(
        **_base_kwargs(estimator_cls, pairwise_candidates=2)
    ).fit(X, y)
    assert est_pair.predict(X).shape == (len(X),)

    est_tao = estimator_cls(**_base_kwargs(estimator_cls)).fit(X, y)
    tao.TAO_refine(est_tao, X, y, n_runs=1)
    assert est_tao.predict(X).shape == (len(X),)
    with pytest.raises(AttributeError):
        _ = est_tao.feature_importances_


# ---------------------------------------------------------------------------
# Downstream compatibility: export, plotting, and feature importances
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("estimator_cls", [SGTClassifier, SGTRegressor])
def test_adaptive_downstream_exports_and_importances(estimator_cls: type) -> None:
    is_clf = estimator_cls is SGTClassifier
    X, y = _clf_data(seed=8) if is_clf else _reg_data(seed=8)
    est = estimator_cls(**_base_kwargs(estimator_cls)).fit(X, y)

    tree = est.tree_export()
    assert "nodes" in tree and len(tree["nodes"]) >= 1

    text = export_text(est)
    assert isinstance(text, str) and len(text) > 0

    dot = export_graphviz(est)
    assert isinstance(dot, str) and "digraph" in dot

    ax = plot_tree(est)
    assert ax is not None
    plt.close("all")

    imp = est.feature_importances_
    assert imp.shape == (X.shape[1],)
    assert np.all(imp >= 0.0)
    if len(tree["nodes"]) > 1:
        assert np.isclose(imp.sum(), 1.0, atol=1e-6)


@pytest.mark.parametrize("estimator_cls", list(FOREST_ESTIMATORS))
def test_adaptive_forest_feature_importances(estimator_cls: type) -> None:
    is_clf = estimator_cls is RandomSGForestClassifier
    X, y = _clf_data(seed=9) if is_clf else _reg_data(seed=9)
    forest = estimator_cls(**_base_kwargs(estimator_cls)).fit(X, y)
    assert forest.mean_feature_importances_.shape == (X.shape[1],)
    assert forest.std_feature_importance_.shape == (X.shape[1],)
    assert all(t.inner_discretizer == "multivariate" for t in forest.estimators_)
