"""Tests for Literati ``inner_discretizer`` ('multivariate' vs 'univariate')."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from _literati import LeafEngine
from sklearn.datasets import make_classification, make_regression

from sgtlearn import export_text, plot_tree
from sgtlearn._export import _route_samples
from sgtlearn.optimal import LiteratiClassifier, LiteratiRegressor


def _assert_bellman_invariants(est):
    """Verify AO* Bellman invariants on history_ and final state."""
    history = est.history_
    assert history.ndim == 2 and history.shape[1] == 4
    assert history.shape[0] >= 1

    duals = history[:, 1]
    primals = history[:, 2]
    assert np.all(np.isfinite(duals))
    assert np.all(np.isfinite(primals))
    assert np.all(np.diff(duals) >= -1e-12), f"dual decreased: {duals}"
    assert np.all(np.diff(primals) <= 1e-12), f"primal increased: {primals}"
    assert np.all(duals <= primals + 1e-12), f"dual > primal: {duals} vs {primals}"

    assert est.root_dual <= est.root_primal + 1e-12
    if est.is_solved():
        assert est.root_dual == pytest.approx(est.root_primal, rel=0.0, abs=1e-12)
    else:
        assert est.root_dual < est.root_primal + 1e-12


@pytest.fixture(scope="module")
def binary_data():
    return make_classification(
        n_samples=160,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        random_state=42,
    )


@pytest.fixture(scope="module")
def multiclass_data():
    return make_classification(
        n_samples=180,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=7,
    )


@pytest.fixture(scope="module")
def regression_data():
    return make_regression(
        n_samples=160,
        n_features=5,
        n_informative=4,
        noise=2.0,
        random_state=13,
    )


def test_default_inner_discretizer_is_multivariate():
    for cls in (LiteratiClassifier, LiteratiRegressor):
        est = cls()
        assert est.inner_discretizer == "multivariate"
        assert est.lambda_ == 1e-6
        assert est.alpha_ == 1e-6


@pytest.mark.parametrize("bad_value", ["adaptive", "invalid", "", None, 0, True])
@pytest.mark.parametrize("cls", [LiteratiClassifier, LiteratiRegressor])
def test_invalid_inner_discretizer_raises(cls, bad_value, binary_data):
    X, y = binary_data
    est = cls(max_depth=2, inner_discretizer=bad_value)
    with pytest.raises(ValueError, match="inner_discretizer"):
        est.fit(X, y)


@pytest.mark.parametrize("inner_discretizer", ["multivariate", "univariate"])
@pytest.mark.parametrize("max_order", [1, 2, 3])
def test_classifier_binary_bellman_and_orders(
    binary_data, inner_discretizer, max_order
):
    X, y = binary_data
    clf = LiteratiClassifier(
        max_depth=2,
        max_order=max_order,
        lambda_=0.01,
        alpha_=0.005,
        n_candidates_list=6,
        n_jobs=1,
        inner_discretizer=inner_discretizer,
    ).fit(X, y)

    _assert_bellman_invariants(clf)
    assert clf.is_solved()
    preds = clf.predict(X)
    assert preds.shape == y.shape
    assert np.mean(preds == y) >= 0.70


@pytest.mark.parametrize("inner_discretizer", ["multivariate", "univariate"])
@pytest.mark.parametrize("max_order", [1, 2, 3])
def test_classifier_multiclass_bellman_and_orders(
    multiclass_data, inner_discretizer, max_order
):
    X, y = multiclass_data
    clf = LiteratiClassifier(
        max_depth=2,
        max_order=max_order,
        lambda_=0.01,
        alpha_=0.005,
        n_candidates_list=6,
        n_jobs=1,
        inner_discretizer=inner_discretizer,
    ).fit(X, y)

    _assert_bellman_invariants(clf)
    assert clf.is_solved()
    preds = clf.predict(X)
    assert preds.shape == y.shape
    assert set(preds).issubset(set(y))


@pytest.mark.parametrize("inner_discretizer", ["multivariate", "univariate"])
@pytest.mark.parametrize("max_order", [1, 2, 3])
def test_regressor_bellman_and_orders(regression_data, inner_discretizer, max_order):
    X, y = regression_data
    reg = LiteratiRegressor(
        max_depth=2,
        max_order=max_order,
        lambda_=50.0,
        alpha_=10.0,
        n_candidates_list=6,
        n_jobs=1,
        inner_discretizer=inner_discretizer,
    ).fit(X, y)

    _assert_bellman_invariants(reg)
    assert reg.is_solved()
    preds = reg.predict(X)
    assert preds.shape == y.shape
    assert np.all(np.isfinite(preds))
    assert np.mean((preds - y) ** 2) < np.var(y)


@pytest.mark.parametrize("dataset_name", ["binary", "multiclass", "regression"])
def test_univariate_cache_equivalence(
    dataset_name, binary_data, multiclass_data, regression_data
):
    if dataset_name == "binary":
        X, y = binary_data
        cls, lam = LiteratiClassifier, 0.02
    elif dataset_name == "multiclass":
        X, y = multiclass_data
        cls, lam = LiteratiClassifier, 0.02
    else:
        X, y = regression_data
        cls, lam = LiteratiRegressor, 100.0

    est_cached = cls(
        max_depth=2,
        max_order=2,
        lambda_=lam,
        n_candidates_list=6,
        use_cache=True,
        n_jobs=1,
        inner_discretizer="univariate",
    ).fit(X, y)
    est_uncached = cls(
        max_depth=2,
        max_order=2,
        lambda_=lam,
        n_candidates_list=6,
        use_cache=False,
        n_jobs=1,
        inner_discretizer="univariate",
    ).fit(X, y)

    _assert_bellman_invariants(est_cached)
    _assert_bellman_invariants(est_uncached)
    assert est_cached.is_solved() and est_uncached.is_solved()
    assert est_cached.root_primal == pytest.approx(
        est_uncached.root_primal, rel=1e-12, abs=1e-12
    )
    assert est_cached.root_dual == pytest.approx(
        est_uncached.root_dual, rel=1e-12, abs=1e-12
    )


@pytest.mark.parametrize("dataset_name", ["binary", "regression"])
def test_univariate_n_jobs_determinism(dataset_name):
    rng = np.random.default_rng(123)
    # Wide enough (n * F >= kParallelSplitWork) to exercise parallel_for in univariate mode.
    n_samples, n_features = 600, 32
    X = rng.normal(size=(n_samples, n_features))
    if dataset_name == "binary":
        y = ((X[:, 0] > 0.3) ^ (X[:, 1] < -0.2)).astype(int)
        cls, lam = LiteratiClassifier, 0.02
    else:
        y = 3.0 * np.sin(X[:, 0]) + 2.0 * (X[:, 1] > 0.0) + rng.normal(0, 0.2, n_samples)
        cls, lam = LiteratiRegressor, 0.2

    est_1 = cls(
        max_depth=2,
        max_order=2,
        lambda_=lam,
        n_candidates_list=4,
        n_jobs=1,
        inner_discretizer="univariate",
    ).fit(X, y)
    est_all = cls(
        max_depth=2,
        max_order=2,
        lambda_=lam,
        n_candidates_list=4,
        n_jobs=-1,
        inner_discretizer="univariate",
    ).fit(X, y)

    _assert_bellman_invariants(est_1)
    _assert_bellman_invariants(est_all)
    assert est_1.is_solved() == est_all.is_solved()
    assert est_1.iterations_run_ == est_all.iterations_run_
    assert est_1.root_primal == pytest.approx(est_all.root_primal, rel=0.0, abs=1e-12)
    assert est_1.root_dual == pytest.approx(est_all.root_dual, rel=0.0, abs=1e-12)
    np.testing.assert_array_equal(est_1.predict(X), est_all.predict(X))


def test_univariate_unsolved_max_iter_bellman(binary_data):
    X, y = binary_data
    clf = LiteratiClassifier(
        max_depth=3,
        max_order=2,
        lambda_=0.005,
        n_candidates_list=8,
        max_iter=1,
        n_jobs=1,
        inner_discretizer="univariate",
    ).fit(X, y)
    _assert_bellman_invariants(clf)
    assert clf.iterations_run_ <= 1


def test_univariate_tree_export_and_plot_tree(binary_data, regression_data):
    X_clf, y_clf = binary_data
    clf = LiteratiClassifier(
        max_depth=2,
        max_order=2,
        lambda_=0.01,
        n_candidates_list=6,
        n_jobs=1,
        inner_discretizer="univariate",
    ).fit(X_clf, y_clf)
    exported_clf = clf.tree_export()
    assert exported_clf["criterion"] == "misclassification"
    text_clf = export_text(clf)
    assert isinstance(text_clf, str) and len(text_clf) > 0
    artists_clf = plot_tree(clf, X=X_clf)
    assert len(artists_clf) > 0
    plt.close("all")

    # Verify routing parity with predict()
    routed_clf = _route_samples(exported_clf, X_clf)
    preds_clf = clf.predict(X_clf)
    for node in exported_clf["nodes"]:
        if node["is_leaf"]:
            idxs = routed_clf[node["id"]]
            assert len(idxs) == node["n_samples"]
            expected = clf.classes_[int(np.argmax(node["class_counts"][0]))]
            np.testing.assert_array_equal(preds_clf[idxs], expected)

    X_reg, y_reg = regression_data
    reg = LiteratiRegressor(
        max_depth=2,
        max_order=2,
        lambda_=50.0,
        n_candidates_list=6,
        n_jobs=1,
        inner_discretizer="univariate",
    ).fit(X_reg, y_reg)
    exported_reg = reg.tree_export()
    assert exported_reg["criterion"] == "squared_error"
    text_reg = export_text(reg)
    assert isinstance(text_reg, str) and len(text_reg) > 0
    artists_reg = plot_tree(reg, X=X_reg)
    assert len(artists_reg) > 0
    plt.close("all")

    routed_reg = _route_samples(exported_reg, X_reg)
    preds_reg = reg.predict(X_reg)
    for node in exported_reg["nodes"]:
        if node["is_leaf"]:
            idxs = routed_reg[node["id"]]
            assert len(idxs) == node["n_samples"]
            np.testing.assert_allclose(
                preds_reg[idxs], node["value"], rtol=1e-12, atol=1e-12
            )


def test_univariate_edge_cases():
    # Pure target + constant feature + depth 0 + n_candidates_list=1
    rng = np.random.default_rng(9)
    X = np.column_stack([np.ones(40), rng.normal(size=(40, 2))])
    y_pure = np.zeros(40, dtype=int)
    clf_pure = LiteratiClassifier(
        max_depth=2, n_jobs=1, inner_discretizer="univariate"
    ).fit(X, y_pure)
    _assert_bellman_invariants(clf_pure)
    assert clf_pure.get_depth() == 0
    np.testing.assert_array_equal(clf_pure.predict(X), y_pure)

    y_const = np.full(40, 3.5)
    reg_const = LiteratiRegressor(
        max_depth=2, n_jobs=1, inner_discretizer="univariate"
    ).fit(X, y_const)
    _assert_bellman_invariants(reg_const)
    assert reg_const.get_depth() == 0
    np.testing.assert_allclose(reg_const.predict(X), y_const)

    y_bin = (X[:, 1] > 0.0).astype(int)
    clf_c1 = LiteratiClassifier(
        max_depth=2,
        max_order=1,
        n_candidates_list=1,
        n_jobs=1,
        inner_discretizer="univariate",
    ).fit(X, y_bin)
    _assert_bellman_invariants(clf_c1)
    assert clf_c1.is_solved()


def test_leaf_engine_15_arg_positional_backward_compat(binary_data):
    """Existing 15-arg positional LeafEngine.fit() callers remain compatible."""
    X, y = binary_data
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    y_c = np.ascontiguousarray(y, dtype=np.float64)
    engine = LeafEngine()
    engine.fit(
        X_c,
        y_c,
        False,
        2,
        0.01 * len(y_c),
        0.0,
        1,
        [4, 4],
        30.0,
        True,
        -1,
        False,
        -1,
        [f"f{i}" for i in range(X_c.shape[1])],
        1,
    )
    assert engine.solved
    assert engine.dual == pytest.approx(engine.primal, rel=0.0, abs=1e-12)
