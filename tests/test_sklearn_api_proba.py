"""Tests for classifier probability outputs and sklearn DecisionTreeClassifier API parity."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.datasets import (
    make_classification,
    make_multilabel_classification,
    make_regression,
)
from sklearn.exceptions import NotFittedError
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import cross_val_score

from sgtlearn import (
    RandomSGForestClassifier,
    SGTClassifier,
    SGTRegressor,
)
from sgtlearn.optimal import LiteratiClassifier, LiteratiRegressor


def _route_tree_export_leaf_proba(tree_dict: dict, X: np.ndarray) -> np.ndarray:
    """Reference empirical leaf probabilities computed by routing through tree_export()."""
    nodes = tree_dict["nodes"]
    n_classes = int(tree_dict["num_classes"][0])
    out = np.zeros((X.shape[0], n_classes), dtype=np.float64)
    for i in range(X.shape[0]):
        idx = int(tree_dict["root_index"])
        while not nodes[idx]["is_leaf"]:
            node = nodes[idx]
            val = X[i, int(node["feature"])]
            thresholds = node["thresholds"]
            bin_idx = int(np.searchsorted(thresholds, val, side="left"))
            part = int(node["bin_to_partition"][bin_idx])
            idx = int(node["children"][part])
        counts = np.asarray(nodes[idx]["class_counts"][0], dtype=np.float64)
        out[i] = counts / counts.sum()
    return out


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("max_order", [1, 2])
def test_literati_predict_proba_matches_empirical_leaf_counts(n_classes, max_order):
    X, y = make_classification(
        n_samples=160,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        n_classes=n_classes,
        n_clusters_per_class=1,
        random_state=42 + n_classes,
    )
    X_train, X_test = X[:120], X[120:]
    y_train = y[:120]

    clf = LiteratiClassifier(
        max_depth=3,
        max_order=max_order,
        time_limit=5.0,
        n_jobs=1,
    ).fit(X_train, y_train)

    assert clf.n_classes_ == n_classes
    assert clf.n_outputs_ == 1

    proba = clf.predict_proba(X_test)
    expected = _route_tree_export_leaf_proba(clf.tree_export(), X_test)

    assert proba.shape == (X_test.shape[0], n_classes)
    assert proba.dtype == np.float64
    np.testing.assert_allclose(proba, expected, atol=1e-12)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(proba >= 0.0) and np.all(proba <= 1.0)
    np.testing.assert_array_equal(clf.classes_[np.argmax(proba, axis=1)], clf.predict(X_test))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        np.testing.assert_allclose(clf.predict_log_proba(X_test), np.log(proba), atol=1e-12)


def test_literati_predict_proba_depth_zero_and_ties():
    # Equal class counts (10 of each class) -> tie broken toward smallest label.
    X = np.arange(30, dtype=np.float64).reshape(-1, 1)
    y = np.array(["cat"] * 10 + ["bird"] * 10 + ["dog"] * 10)
    clf = LiteratiClassifier(max_depth=0, n_jobs=1).fit(X, y)

    assert clf.n_classes_ == 3
    assert list(clf.classes_) == ["bird", "cat", "dog"]

    proba = clf.predict_proba(X[:4])
    np.testing.assert_allclose(proba, np.full((4, 3), 1.0 / 3.0), atol=1e-12)
    np.testing.assert_array_equal(clf.predict(X[:4]), np.array(["bird"] * 4))
    np.testing.assert_array_equal(clf.classes_[np.argmax(proba, axis=1)], clf.predict(X[:4]))


def test_literati_predict_proba_non_contiguous_and_single_class():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(60, 3))
    y = np.where(X[:, 0] > 0, 42, -10)
    clf = LiteratiClassifier(max_depth=2, n_jobs=1).fit(X, y)

    assert clf.n_classes_ == 2
    np.testing.assert_array_equal(clf.classes_, np.array([-10, 42]))
    proba = clf.predict_proba(X)
    assert proba.shape == (60, 2)
    np.testing.assert_array_equal(clf.classes_[np.argmax(proba, axis=1)], clf.predict(X))

    # Single-class edge case.
    y_one = np.full(20, 7)
    clf_one = LiteratiClassifier(max_depth=2, n_jobs=1).fit(X[:20], y_one)
    assert clf_one.n_classes_ == 1
    proba_one = clf_one.predict_proba(X[:5])
    np.testing.assert_allclose(proba_one, np.ones((5, 1)))


def test_literati_predict_proba_parallel_matches_serial():
    X, y = make_classification(n_samples=120, n_features=4, n_informative=3, n_redundant=0, random_state=3)
    clf_serial = LiteratiClassifier(max_depth=3, max_order=2, time_limit=5.0, n_jobs=1).fit(X, y)
    clf_parallel = LiteratiClassifier(max_depth=3, max_order=2, time_limit=5.0, n_jobs=2).fit(X, y)

    # Exceed kParallelPredictRows (65536) to exercise the threaded chunk path.
    rng = np.random.default_rng(11)
    X_big = rng.normal(size=(70_000, 4))
    p_serial = clf_serial.predict_proba(X_big)
    p_parallel = clf_parallel.predict_proba(X_big)

    assert p_parallel.shape == (70_000, 2)
    np.testing.assert_allclose(p_parallel, p_serial, atol=1e-12)
    np.testing.assert_array_equal(
        clf_parallel.classes_[np.argmax(p_parallel, axis=1)],
        clf_parallel.predict(X_big),
    )


def test_literati_predict_proba_validation_and_sklearn_integration():
    clf = LiteratiClassifier(max_depth=2, n_jobs=1)
    with pytest.raises(NotFittedError):
        clf.predict_proba(np.zeros((4, 3)))
    with pytest.raises(NotFittedError):
        clf.predict_log_proba(np.zeros((4, 3)))

    X, y = make_classification(n_samples=100, n_features=4, n_informative=3, n_redundant=0, random_state=0)
    clf.fit(X, y)

    with pytest.raises(ValueError):
        clf.predict_proba(np.zeros((4, 5)))
    with pytest.raises(ValueError):
        bad = X[:4].copy()
        bad[0, 0] = np.nan
        clf.predict_proba(bad)

    proba = clf.predict_proba(X)
    assert roc_auc_score(y, proba[:, 1]) > 0.7
    assert np.isfinite(log_loss(y, proba))

    scores = cross_val_score(
        LiteratiClassifier(max_depth=2, time_limit=5.0, n_jobs=1),
        X,
        y,
        cv=3,
        scoring="roc_auc",
    )
    assert scores.shape == (3,)
    assert np.all(np.isfinite(scores))

    # Regressor must not expose classifier probability methods.
    X_reg, y_reg = make_regression(n_samples=60, n_features=3, random_state=0)
    reg = LiteratiRegressor(max_depth=2, n_jobs=1).fit(X_reg, y_reg)
    assert reg.n_outputs_ == 1
    assert not hasattr(reg, "predict_proba")
    assert not hasattr(reg, "predict_log_proba")
    with pytest.raises(ValueError, match="only available for classifiers"):
        reg._engine_.predict_proba(X_reg, False)


def test_sgt_and_forest_predict_log_proba_single_and_multioutput():
    X, y = make_classification(n_samples=120, n_features=4, n_informative=3, n_redundant=0, random_state=0)

    for est in (
        SGTClassifier(max_depth=3, random_state=0),
        RandomSGForestClassifier(n_estimators=5, max_depth=3, random_state=0),
    ):
        est.fit(X, y)
        proba = est.predict_proba(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            log_proba = est.predict_log_proba(X)
            np.testing.assert_allclose(log_proba, np.log(proba), atol=1e-12)

    Xm, ym = make_multilabel_classification(n_samples=120, n_features=4, n_classes=3, n_labels=1, random_state=0)
    ym2 = ym[:, :2]
    for est in (
        SGTClassifier(max_depth=3, random_state=0),
        RandomSGForestClassifier(n_estimators=5, max_depth=3, random_state=0),
    ):
        est.fit(Xm, ym2)
        probas = est.predict_proba(Xm)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            log_probas = est.predict_log_proba(Xm)
            assert isinstance(log_probas, list) and len(log_probas) == 2
            for p, lp in zip(probas, log_probas):
                np.testing.assert_allclose(lp, np.log(p), atol=1e-12)


def test_sgt_get_depth_and_get_n_leaves():
    clf = SGTClassifier(max_depth=3, random_state=0)
    with pytest.raises(NotFittedError):
        clf.get_depth()
    with pytest.raises(NotFittedError):
        clf.get_n_leaves()

    X, y = make_classification(n_samples=120, n_features=4, n_informative=3, n_redundant=0, random_state=0)
    clf.fit(X, y)
    nodes = clf.tree_export()["nodes"]
    assert clf.get_depth() == max(n["depth"] for n in nodes)
    assert clf.get_n_leaves() == sum(1 for n in nodes if n["is_leaf"])
    assert 0 <= clf.get_depth() <= 3
    assert clf.get_n_leaves() >= 1

    X_reg, y_reg = make_regression(n_samples=120, n_features=4, random_state=0)
    reg = SGTRegressor(max_depth=2, random_state=0).fit(X_reg, y_reg)
    reg_nodes = reg.tree_export()["nodes"]
    assert reg.get_depth() == max(n["depth"] for n in reg_nodes)
    assert reg.get_n_leaves() == sum(1 for n in reg_nodes if n["is_leaf"])


def test_pure_leaf_exact_unity_probability_n49():
    # IEEE-754 double has 49 * (1.0 / 49.0) != 1.0; pure leaves of size 49
    # must still yield exact 1.0 probability, exact 0.0 log-proba, and exact
    # 0.0 impurity without rounding drift.
    X = np.vstack([np.zeros((49, 2)), np.ones((49, 2))])
    y = np.concatenate([np.zeros(49, dtype=int), np.ones(49, dtype=int)])

    for criterion in ("gini", "entropy"):
        clf = SGTClassifier(
            criterion=criterion,
            max_depth=2,
            min_samples_leaf=1,
            inner_min_samples_leaf=1,
            random_state=0,
        ).fit(X, y)
        proba = clf.predict_proba(X)
        assert proba[0, 0] == 1.0
        assert proba[-1, 1] == 1.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lp = clf.predict_log_proba(X)
            assert lp[0, 0] == 0.0
            assert lp[-1, 1] == 0.0
        leaves = [n for n in clf.tree_export()["nodes"] if n["is_leaf"]]
        assert all(leaf["impurity"] == 0.0 for leaf in leaves)

    lit = LiteratiClassifier(max_depth=1, n_jobs=1).fit(X, y)
    lit_proba = lit.predict_proba(X)
    assert lit_proba[0, 0] == 1.0
    assert lit_proba[-1, 1] == 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lit_lp = lit.predict_log_proba(X)
        assert lit_lp[0, 0] == 0.0
        assert lit_lp[-1, 1] == 0.0
