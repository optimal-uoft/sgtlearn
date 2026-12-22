"""Tests for native soft-probability fitting (`y_probs`) in SGTClassifier and RandomSGForestClassifier."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import load_iris, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sgtlearn import (
    RandomSGForestClassifier,
    SGTClassifier,
    TAO_refine,
    export_text,
)
from tests.constants import algorithm_params


def _one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(y), n_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


def _upsample_for_sklearn(
    X: np.ndarray,
    y_probs: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference K-times upsampling for sklearn DecisionTreeClassifier."""
    n_samples, n_classes = y_probs.shape
    X_rep = np.repeat(X, n_classes, axis=0)
    y_rep = np.tile(np.arange(n_classes, dtype=np.int64), n_samples)
    base_w = (
        np.ones(n_samples, dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )
    w_rep = (base_w[:, None] * y_probs).ravel()
    mask = w_rep > 0.0
    return X_rep[mask], y_rep[mask], w_rep[mask]


# ---------------------------------------------------------------------------
# API validation and mutual exclusivity
# ---------------------------------------------------------------------------


def test_fit_requires_exactly_one_of_y_or_y_probs() -> None:
    from sklearn.utils.estimator_checks import check_requires_y_none

    X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0]])
    y = np.array([0, 1, 0, 1])
    y_probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])

    for est_cls in (SGTClassifier, RandomSGForestClassifier):
        est = est_cls()
        with pytest.raises(
            ValueError, match="requires y to be passed, but the target y is None"
        ):
            est.fit(X)
        with pytest.raises(
            ValueError, match="requires y to be passed, but the target y is None"
        ):
            est.fit(X, y=None, y_probs=None)
        check_requires_y_none(est_cls.__name__, est)
        with pytest.raises(ValueError, match="not both"):
            est.fit(X, y, y_probs=y_probs)
        with pytest.raises(ValueError, match="not both"):
            est.fit(X, y=y, y_probs=y_probs)


def test_fit_y_probs_rejects_invalid_inputs_and_preserves_fitted_state() -> None:
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    good_probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]])
    clf = SGTClassifier(min_samples_leaf=1, inner_min_samples_leaf=1, random_state=0)
    clf.fit(X, y=None, y_probs=good_probs)
    before_proba = clf.predict_proba(X)

    # 1-D array
    with pytest.raises(ValueError):
        clf.fit(X, y=None, y_probs=np.array([0.2, 0.8, 0.3, 0.7]))
    # Single class
    with pytest.raises(ValueError, match="at least two classes"):
        clf.fit(X, y=None, y_probs=np.ones((4, 1)))
    # Sample count mismatch
    with pytest.raises(ValueError, match="same number of samples"):
        clf.fit(X, y=None, y_probs=good_probs[:3])
    # Negative probabilities
    with pytest.raises(ValueError, match="non-negative"):
        clf.fit(X, y=None, y_probs=np.array([[-0.1, 1.1], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]))
    # Rows not summing to 1
    with pytest.raises(ValueError, match="sum to 1"):
        clf.fit(X, y=None, y_probs=np.array([[0.5, 0.2], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]))
    # NaN in y_probs
    bad_nan = good_probs.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        clf.fit(X, y=None, y_probs=bad_nan)

    # Previously fitted state remains intact after rejected refits.
    np.testing.assert_allclose(clf.predict_proba(X), before_proba)


# ---------------------------------------------------------------------------
# Exact parity with hard-label fit when y_probs is one-hot
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("criterion", ["gini", "entropy", "log_loss"])
@pytest.mark.parametrize("inner_discretizer", ["multivariate", "univariate"])
@pytest.mark.parametrize("branching_factor", [2, 3])
def test_one_hot_y_probs_matches_hard_label_fit(
    criterion: str,
    inner_discretizer: str,
    branching_factor: int,
) -> None:
    X, y = load_iris(return_X_y=True)
    rng = np.random.default_rng(12)
    sw = rng.uniform(0.5, 2.5, size=len(y)).astype(np.float32)
    y_oh = _one_hot(y, 3)

    params: dict[str, object] = {
        "criterion": criterion,
        "branching_factor": branching_factor,
        "max_depth": 4,
        "min_samples_leaf": 4,
        "inner_min_samples_leaf": 4,
        "inner_max_leaf_nodes": 8,
        "inner_min_impurity_decrease": 0.01,
        "inner_discretizer": inner_discretizer,
        "random_state": 42,
    }
    hard = SGTClassifier(**params).fit(X, y, sample_weight=sw)
    soft = SGTClassifier(**params).fit(X, y=None, sample_weight=sw, y_probs=y_oh)

    assert soft.n_classes_ == hard.n_classes_ == 3
    assert soft.n_outputs_ == hard.n_outputs_ == 1
    np.testing.assert_array_equal(soft.classes_, np.arange(3))
    assert soft.get_depth() == hard.get_depth()
    assert soft.get_n_leaves() == hard.get_n_leaves()
    np.testing.assert_array_equal(soft.predict(X), hard.predict(X))
    np.testing.assert_allclose(soft.predict_proba(X), hard.predict_proba(X), atol=1e-7)
    np.testing.assert_allclose(
        soft.feature_importances_, hard.feature_importances_, atol=1e-7
    )


def test_one_hot_y_probs_matches_hard_with_nans_categorical_and_pairs() -> None:
    rng = np.random.default_rng(7)
    n = 180
    x_num = rng.normal(size=(n, 3))
    x_num[rng.random(x_num.shape) < 0.08] = np.nan
    cats = rng.integers(0, 3, size=n)
    x_cat = np.eye(3)[cats]
    X = np.hstack([x_num, x_cat]).astype(np.float32)
    y = ((np.nan_to_num(x_num[:, 0]) * np.nan_to_num(x_num[:, 1]) > 0) ^ (cats == 2)).astype(int)
    y_oh = _one_hot(y, 2)
    feature_dict = {"x0": [0], "x1": [1], "x2": [2], "cat": [3, 4, 5]}

    params: dict[str, object] = {
        "criterion": "entropy",
        "max_depth": 3,
        "min_samples_leaf": 8,
        "inner_min_samples_leaf": 8,
        "pairwise_candidates": 0.5,
        "random_state": 11,
    }
    hard = SGTClassifier(**params).fit(X, y, feature_dict=feature_dict)
    soft = SGTClassifier(**params).fit(X, y_probs=y_oh, feature_dict=feature_dict)

    assert soft.get_n_leaves() == hard.get_n_leaves()
    np.testing.assert_array_equal(soft.predict(X), hard.predict(X))
    np.testing.assert_allclose(soft.predict_proba(X), hard.predict_proba(X), atol=1e-7)


def test_one_hot_y_probs_matches_hard_multioutput_and_class_weight() -> None:
    X, y0 = make_classification(
        n_samples=160,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=5,
    )
    y1 = (X[:, 0] + X[:, 1] > 0).astype(int)
    y = np.column_stack([y0, y1])
    y_probs = [_one_hot(y0, 3), _one_hot(y1, 2)]
    cw = [{0: 1.0, 1: 2.0, 2: 0.5}, {0: 1.5, 1: 1.0}]

    params: dict[str, object] = {
        "criterion": "gini",
        "max_depth": 3,
        "min_samples_leaf": 6,
        "inner_min_samples_leaf": 6,
        "class_weight": cw,
        "random_state": 0,
    }
    hard = SGTClassifier(**params).fit(X, y)
    soft = SGTClassifier(**params).fit(X, y=None, y_probs=y_probs)

    assert soft.n_outputs_ == 2
    assert soft.n_classes_ == [3, 2]
    np.testing.assert_array_equal(soft.predict(X), hard.predict(X))
    for p_soft, p_hard in zip(soft.predict_proba(X), hard.predict_proba(X)):
        np.testing.assert_allclose(p_soft, p_hard, atol=1e-6)


# ---------------------------------------------------------------------------
# Exact equivalence to upsampled sklearn DecisionTreeClassifier on soft probs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("use_weights", [False, True])
def test_soft_probs_inner_depth_one_matches_upsampled_sklearn(
    criterion: str,
    n_classes: int,
    use_weights: bool,
) -> None:
    X, y = make_classification(
        n_samples=200,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        n_classes=n_classes,
        n_clusters_per_class=1,
        random_state=10 + n_classes,
    )
    X = X.astype(np.float32)
    # Soft probabilities from a calibrated linear teacher (strictly in (0, 1)).
    teacher = LogisticRegression(max_iter=500).fit(X, y)
    y_probs = teacher.predict_proba(X)

    rng = np.random.default_rng(21)
    sw = rng.uniform(0.4, 2.5, size=len(X)).astype(np.float32) if use_weights else None

    X_up, y_up, w_up = _upsample_for_sklearn(X, y_probs, sample_weight=sw)
    sk = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=3,
        min_samples_leaf=1,
        random_state=42,
    ).fit(X_up, y_up, sample_weight=w_up)

    sgt = SGTClassifier(
        **algorithm_params(
            criterion=criterion,
            max_depth=3,
            inner_max_depth=1,
            min_samples_leaf=1,
            inner_min_samples_leaf=1,
            inner_min_impurity_decrease=0.0,
            min_impurity_decrease=0.0,
            random_state=42,
        )
    ).fit(X, y=None, sample_weight=sw, y_probs=y_probs)

    np.testing.assert_allclose(sgt.predict_proba(X), sk.predict_proba(X), atol=1e-6)
    np.testing.assert_array_equal(sgt.predict(X), sk.predict(X))


def test_soft_probs_class_weight_matches_upsampled_sklearn() -> None:
    X, y = make_classification(
        n_samples=160,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=99,
    )
    X = X.astype(np.float32)
    y_probs = LogisticRegression(max_iter=500).fit(X, y).predict_proba(X)
    cw = {0: 1.0, 1: 2.5, 2: 0.5}

    X_up, y_up, w_up = _upsample_for_sklearn(X, y_probs)
    sk = DecisionTreeClassifier(
        criterion="gini",
        max_depth=3,
        min_samples_leaf=1,
        class_weight=cw,
        random_state=7,
    ).fit(X_up, y_up, sample_weight=w_up)

    sgt = SGTClassifier(
        **algorithm_params(
            criterion="gini",
            max_depth=3,
            inner_max_depth=1,
            min_samples_leaf=1,
            inner_min_samples_leaf=1,
            inner_min_impurity_decrease=0.0,
            min_impurity_decrease=0.0,
            class_weight=cw,
            random_state=7,
        )
    ).fit(X, y=None, y_probs=y_probs)

    np.testing.assert_allclose(sgt.predict_proba(X), sk.predict_proba(X), atol=1e-6)
    np.testing.assert_array_equal(sgt.predict(X), sk.predict(X))


# ---------------------------------------------------------------------------
# Native non-upsampling guarantees & edge cases
# ---------------------------------------------------------------------------


def test_min_samples_leaf_and_tree_export_count_true_samples_not_upsampled() -> None:
    X = np.arange(10, dtype=np.float32).reshape(10, 1)
    y_probs = np.zeros((10, 4), dtype=np.float64)
    y_probs[:5] = [0.7, 0.1, 0.1, 0.1]
    y_probs[5:] = [0.1, 0.1, 0.1, 0.7]

    # 10 samples < 2 * 6 -> must stay a single leaf (upsampling to 40 rows would split).
    clf = SGTClassifier(
        criterion="entropy",
        min_samples_leaf=6,
        inner_min_samples_leaf=1,
        inner_min_impurity_decrease=0.0,
        random_state=0,
    ).fit(X, y=None, y_probs=y_probs)
    assert clf.get_n_leaves() == 1
    assert clf.tree_export()["nodes"][0]["n_samples"] == 10
    np.testing.assert_allclose(
        clf.predict_proba(X[:1]), np.array([[0.4, 0.1, 0.1, 0.4]]), atol=1e-6
    )

    # With min_samples_leaf=5 -> splits cleanly into two leaves of 5 samples each.
    clf_split = SGTClassifier(
        criterion="entropy",
        min_samples_leaf=5,
        inner_min_samples_leaf=5,
        inner_min_impurity_decrease=0.0,
        random_state=0,
    ).fit(X, y=None, y_probs=y_probs)
    assert clf_split.get_n_leaves() == 2
    assert clf_split.tree_export()["nodes"][0]["n_samples"] == 10
    np.testing.assert_allclose(clf_split.predict_proba(X), y_probs, atol=1e-6)
    assert len(export_text(clf_split)) > 0


def test_constant_soft_probs_stays_single_leaf_and_accepts_float32() -> None:
    X = np.linspace(0.0, 1.0, 40, dtype=np.float32).reshape(20, 2)
    y_probs = np.tile(np.array([0.3, 0.7], dtype=np.float32), (20, 1))

    clf = SGTClassifier(
        criterion="entropy",
        min_samples_leaf=1,
        inner_min_samples_leaf=1,
        inner_min_impurity_decrease=0.0,
        random_state=0,
    ).fit(X, y=None, y_probs=y_probs)

    assert clf.get_n_leaves() == 1
    assert clf.get_depth() == 0
    np.testing.assert_allclose(
        clf.predict_proba(X), np.tile([0.3, 0.7], (20, 1)), atol=1e-6
    )
    np.testing.assert_array_equal(clf.predict(X), np.ones(20, dtype=np.int64))


def test_random_sgforest_classifier_fit_y_probs_single_and_multioutput() -> None:
    X, y = load_iris(return_X_y=True)
    y_oh = _one_hot(y, 3)

    forest_hard = RandomSGForestClassifier(
        n_estimators=5,
        max_depth=3,
        min_samples_leaf=4,
        inner_min_samples_leaf=4,
        random_state=0,
    ).fit(X, y)
    forest_oh = RandomSGForestClassifier(
        n_estimators=5,
        max_depth=3,
        min_samples_leaf=4,
        inner_min_samples_leaf=4,
        random_state=0,
    ).fit(X, y=None, y_probs=y_oh)

    np.testing.assert_allclose(
        forest_oh.predict_proba(X), forest_hard.predict_proba(X), atol=1e-6
    )
    np.testing.assert_array_equal(forest_oh.predict(X), forest_hard.predict(X))

    # Genuinely soft multi-output probabilities on forest.
    teacher_0 = LogisticRegression(max_iter=500).fit(X, y)
    y_bin = (y == 2).astype(int)
    teacher_1 = LogisticRegression(max_iter=500).fit(X, y_bin)
    y_probs_multi = [teacher_0.predict_proba(X), teacher_1.predict_proba(X)]

    forest_multi = RandomSGForestClassifier(
        n_estimators=4,
        max_depth=3,
        min_samples_leaf=4,
        inner_min_samples_leaf=4,
        random_state=1,
    ).fit(X, y=None, y_probs=y_probs_multi)
    probas = forest_multi.predict_proba(X)
    assert isinstance(probas, list) and len(probas) == 2
    assert probas[0].shape == (len(X), 3)
    assert probas[1].shape == (len(X), 2)
    assert forest_multi.predict(X).shape == (len(X), 2)


def test_tao_refine_after_y_probs_rejects_invalid_labels() -> None:
    X, y = load_iris(return_X_y=True)
    y_probs = LogisticRegression(max_iter=500).fit(X, y).predict_proba(X)
    clf = SGTClassifier(max_depth=3, min_samples_leaf=4, random_state=0).fit(
        X, y=None, y_probs=y_probs
    )

    for bad_y in (
        np.full(len(X), 999, dtype=np.int64),
        np.full(len(X), -1, dtype=np.int64),
        np.full(len(X), 0.5, dtype=np.float64),
    ):
        with pytest.raises(ValueError):
            TAO_refine(clf, X, bad_y, n_runs=1)

    # Valid integer labels in [0, 3) still refine cleanly.
    TAO_refine(clf, X, y, n_runs=1)
    assert clf.predict(X).shape == (len(X),)


def test_read_only_arrays_fit_and_predict() -> None:
    X, y = load_iris(return_X_y=True)
    X_ro = np.ascontiguousarray(X, dtype=np.float32)
    X_ro.setflags(write=False)
    y_ro = np.ascontiguousarray(y, dtype=np.int64)
    y_ro.setflags(write=False)
    P_ro = np.ascontiguousarray(_one_hot(y, 3), dtype=np.float64)
    P_ro.setflags(write=False)

    clf_hard = SGTClassifier(max_depth=3, random_state=0).fit(X_ro, y_ro)
    clf_soft = SGTClassifier(max_depth=3, random_state=0).fit(
        X_ro, y=None, y_probs=P_ro
    )
    np.testing.assert_allclose(
        clf_soft.predict_proba(X_ro), clf_hard.predict_proba(X_ro), atol=1e-12
    )


def test_extreme_weight_dynamic_range_y_probs() -> None:
    X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y_probs = np.array(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float64
    )
    sw = np.array([1e12, 1.0, 1.0, 1.0], dtype=np.float32)

    clf = SGTClassifier(
        criterion="gini",
        max_depth=2,
        min_samples_leaf=1,
        inner_min_samples_leaf=1,
        inner_min_impurity_decrease=0.0,
        random_state=0,
    ).fit(X, y=None, y_probs=y_probs, sample_weight=sw)
    proba = clf.predict_proba(X)
    np.testing.assert_allclose(proba[2:], [[0.0, 1.0], [0.0, 1.0]], atol=1e-12)


def test_weight_validation_edge_cases() -> None:
    X, y = load_iris(return_X_y=True)
    P = _one_hot(y, 3)

    # float32 underflow of sample_weight to all zeros must fail cleanly.
    sw_underflow = np.full(len(X), 1e-50, dtype=np.float64)
    with pytest.raises(ValueError, match="underflows"):
        SGTClassifier(random_state=0).fit(X, y, sample_weight=sw_underflow)
    with pytest.raises(ValueError, match="underflows"):
        SGTClassifier(random_state=0).fit(
            X, y=None, y_probs=P, sample_weight=sw_underflow
        )

    # String class_weight (e.g. "balanced") must not be treated as a sequence of chars.
    with pytest.raises(TypeError, match="class_weight"):
        SGTClassifier(class_weight="balanced", random_state=0).fit(X, y)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="class_weight"):
        SGTClassifier(class_weight="balanced", random_state=0).fit(  # type: ignore[arg-type]
            X, y=None, y_probs=P
        )

    # All-zero class weights must fail cleanly for both hard and soft targets.
    zero_cw = {0: 0.0, 1: 0.0, 2: 0.0}
    with pytest.raises(ValueError, match="at least one positive"):
        SGTClassifier(class_weight=zero_cw, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="at least one positive"):
        SGTClassifier(class_weight=zero_cw, random_state=0).fit(X, y=None, y_probs=P)


def test_check_input_false_validation_guards() -> None:
    clf = SGTClassifier(random_state=0)
    clf.classes_ = np.array([0, 1])
    clf.n_classes_ = 2

    # Empty X must raise ValueError rather than hitting C++ n-1 underflow.
    with pytest.raises(ValueError, match="non-empty"):
        clf.fit(
            np.empty((0, 3), dtype=np.float32),
            y=None,
            y_probs=np.empty((0, 2), dtype=np.float64),
            check_input=False,
        )

    # Mismatched len(classes_) vs n_classes_ must raise ValueError.
    clf.classes_ = np.array([0, 1, 2])
    clf.n_classes_ = 2
    with pytest.raises(ValueError, match="must equal"):
        clf.fit(
            np.ones((4, 2), dtype=np.float32),
            y=None,
            y_probs=np.full((4, 2), 0.5, dtype=np.float64),
            check_input=False,
        )

    # 1-D preset classes_ for multi-output y_probs must raise ValueError.
    clf.classes_ = np.array([0, 1])
    clf.n_classes_ = [2, 2]
    p = np.full((4, 2), 0.5, dtype=np.float64)
    with pytest.raises(ValueError, match="entry per output"):
        clf.fit(
            np.ones((4, 2), dtype=np.float32),
            y=None,
            y_probs=[p, p],
            check_input=False,
        )
