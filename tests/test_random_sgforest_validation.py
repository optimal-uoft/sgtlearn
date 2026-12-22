"""Shared validation contracts for random SGT forests."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.utils import check_random_state

from sgtlearn import RandomSGForestClassifier, RandomSGForestRegressor, SGTRegressor
from sgtlearn.ensemble._random_sgforest import _n_samples_bootstrap


@pytest.mark.parametrize(
    ("max_samples", "expected"),
    [(None, 10), (1, 1), (10, 10), (0.01, 1), (0.5, 5), (1.0, 10)],
)
def test_bootstrap_sample_count_boundaries(
    max_samples: float | None, expected: int
) -> None:
    assert _n_samples_bootstrap(10, max_samples) == expected


@pytest.mark.parametrize("max_samples", [0, 11, 0.0, 1.01])
def test_bootstrap_sample_count_rejects_invalid_values(
    max_samples: float,
) -> None:
    with pytest.raises(ValueError, match="max_samples"):
        _n_samples_bootstrap(10, max_samples)


def test_forest_rejects_invalid_estimator_and_bootstrap_configuration() -> None:
    X = np.array([[0.0], [1.0]])
    y = np.array([0, 1])
    with pytest.raises(ValueError, match="n_estimators"):
        RandomSGForestClassifier(n_estimators=0).fit(X, y)
    with pytest.raises(ValueError, match="bootstrap"):
        RandomSGForestClassifier(bootstrap=False, max_samples=1).fit(X, y)


def test_forest_predict_rejects_feature_count_mismatch() -> None:
    X = np.array([[0.0, 0.0], [1.0, 1.0], [0.1, 0.2], [0.9, 0.8]])
    y = np.array([0, 1, 0, 1])
    forest = RandomSGForestClassifier(
        n_estimators=1,
        bootstrap=False,
        max_features=None,
        random_state=0,
    ).fit(X, y)

    with pytest.raises(ValueError, match="expecting 2 features"):
        forest.predict(X[:, :1])


@pytest.mark.parametrize(
    "estimator_cls", [RandomSGForestClassifier, RandomSGForestRegressor]
)
def test_forest_predict_accepts_list_input(estimator_cls) -> None:
    X = np.array([[0.0, 0.0], [1.0, 1.0], [0.1, 0.2], [0.9, 0.8]])
    y = np.array([0, 1, 0, 1])
    forest = estimator_cls(n_estimators=2, random_state=0).fit(X, y)

    np.testing.assert_array_equal(forest.predict(X.tolist()), forest.predict(X))


@pytest.mark.parametrize(
    "estimator_cls", [RandomSGForestClassifier, RandomSGForestRegressor]
)
def test_forest_fit_rejects_float32_overflow_in_row_bootstrap_skips(
    estimator_cls,
) -> None:
    X = np.arange(16, dtype=np.float64).reshape(8, 2)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    forest_seed = 4
    tree_seed = int(check_random_state(forest_seed).randint(np.iinfo(np.int32).max))
    sampled = check_random_state(tree_seed).randint(0, len(X), 6, dtype=np.int32)
    skipped = sorted(set(range(len(X))) - set(sampled.tolist()))
    X[skipped[0], 0] = 1e39  # the only tree never sees this row
    forest = estimator_cls(
        n_estimators=1,
        bootstrap=True,
        max_samples=6,
        random_state=forest_seed,
    )

    with pytest.raises(ValueError, match=r"too large for dtype\('float32'\)"):
        forest.fit(X, y)


def test_bootstrap_keeps_samples_targets_and_weights_aligned() -> None:
    X = np.arange(16, dtype=np.float32).reshape(8, 2)
    y = np.array([0.0, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0])
    sample_weight = np.arange(1.0, 9.0)
    forest_seed = 4
    forest = RandomSGForestRegressor(
        n_estimators=1,
        bootstrap=True,
        max_samples=6,
        random_state=forest_seed,
        max_depth=2,
        inner_max_depth=1,
        max_features=None,
    ).fit(X, y, sample_weight=sample_weight)

    tree_seed = int(check_random_state(forest_seed).randint(np.iinfo(np.int32).max))
    probs = sample_weight.astype(np.float64) / sample_weight.sum()
    indices = check_random_state(tree_seed).choice(
        len(X), 6, replace=True, p=probs
    ).astype(np.int32)
    manual = SGTRegressor(
        random_state=tree_seed,
        max_depth=2,
        inner_max_depth=1,
        max_features=None,
    ).fit(X[indices], y[indices])

    np.testing.assert_allclose(forest.estimators_[0].predict(X), manual.predict(X))


def test_weighted_bootstrap_handles_sparse_positive_weights() -> None:
    """Zero-weight rows are never sampled by weighted bootstrap (matches sklearn)."""
    X = np.arange(40, dtype=np.float32).reshape(20, 2)
    y_cls = np.array([0] * 19 + [1])
    y_probs = np.tile(np.array([[0.9, 0.1]], dtype=np.float64), (20, 1))
    y_probs[-1] = [0.0, 1.0]
    y_reg = np.arange(20, dtype=np.float64)
    sw = np.zeros(20, dtype=np.float64)
    sw[-1] = 1.0

    clf = RandomSGForestClassifier(
        n_estimators=10, bootstrap=True, random_state=0
    ).fit(X, y_cls, sample_weight=sw)
    np.testing.assert_allclose(clf.predict_proba(X), np.tile([0.0, 1.0], (20, 1)))

    clf_probs = RandomSGForestClassifier(
        n_estimators=10, bootstrap=True, random_state=0
    ).fit(X, y=None, y_probs=y_probs, sample_weight=sw)
    np.testing.assert_allclose(
        clf_probs.predict_proba(X), np.tile([0.0, 1.0], (20, 1))
    )

    # class_weight zeroing out the majority class also yields valid trees.
    clf_cw = RandomSGForestClassifier(
        n_estimators=10,
        bootstrap=True,
        class_weight={0: 0.0, 1: 1.0},
        random_state=0,
    ).fit(X, y_cls)
    np.testing.assert_allclose(clf_cw.predict_proba(X), np.tile([0.0, 1.0], (20, 1)))

    reg = RandomSGForestRegressor(
        n_estimators=10, bootstrap=True, random_state=0
    ).fit(X, y_reg, sample_weight=sw)
    np.testing.assert_allclose(reg.predict(X), np.full(20, 19.0))


def test_classifier_probabilities_are_the_mean_in_shared_label_space() -> None:
    X = np.arange(40, dtype=np.float32).reshape(20, 2)
    forest_seed = 2
    seed_rng = check_random_state(forest_seed)
    tree_seeds = [
        int(seed_rng.randint(np.iinfo(np.int32).max)) for _ in range(3)
    ]
    bootstrap_rows = [
        check_random_state(seed).randint(0, len(X), 3, dtype=np.int32)
        for seed in tree_seeds
    ]
    rare_row = next(
        row
        for row in range(len(X))
        if any(row in rows for rows in bootstrap_rows)
        and any(row not in rows for rows in bootstrap_rows)
    )
    y = np.full(len(X), "common")
    y[rare_row] = "rare"
    forest = RandomSGForestClassifier(
        n_estimators=3,
        bootstrap=True,
        max_samples=3,
        max_features=None,
        random_state=forest_seed,
    ).fit(X, y)

    expected = np.mean([tree.predict_proba(X) for tree in forest.estimators_], axis=0)

    assert any(rare_row not in rows for rows in bootstrap_rows)
    np.testing.assert_array_equal(forest.classes_, ["common", "rare"])
    assert all(tree.predict_proba(X).shape == (len(X), 2) for tree in forest.estimators_)
    np.testing.assert_allclose(forest.predict_proba(X), expected)


def test_regression_forest_preserves_multioutput_shape() -> None:
    X = np.arange(24, dtype=np.float32).reshape(12, 2)
    y = np.column_stack([X[:, 0], 10.0 + X[:, 1]])
    forest = RandomSGForestRegressor(
        n_estimators=2,
        bootstrap=False,
        max_features=None,
        random_state=0,
    ).fit(X, y)

    assert forest.predict(X).shape == (12, 2)


@pytest.mark.parametrize(
    "estimator_cls",
    [SGTRegressor, RandomSGForestClassifier, RandomSGForestRegressor],
)
def test_init_stores_params_unchanged(estimator_cls) -> None:
    from sklearn.base import clone

    est = estimator_cls(min_samples_leaf=np.int64(2), min_impurity_decrease=0)
    params = est.get_params()
    assert type(params["min_samples_leaf"]) is np.int64
    assert type(params["min_impurity_decrease"]) is int
    assert clone(est).get_params()["min_samples_leaf"] == 2


@pytest.mark.parametrize("mf", [0.1, 0.5, 1.0, np.float64(0.3)])
def test_float_max_features_fits(mf) -> None:
    rng = np.random.default_rng(0)
    X = rng.random((120, 20))
    y = (X[:, 0] > 0.5).astype(int)
    model = RandomSGForestClassifier(
        n_estimators=3, max_features=mf, random_state=0
    )
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == (120,)
    assert set(np.unique(preds)) <= {0, 1}
