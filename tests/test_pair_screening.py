"""Pair eligibility depends on raw improvement, independently of growth costs."""

import numpy as np
import pytest

from sgtlearn import SGTClassifier, SGTRegressor
from tests.constants import algorithm_params


def test_or_pair_survives_unprofitable_univariate_growth():
    X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = np.array([0, 1, 1, 1])
    # Each feature improves normalized Gini by 0.125; the pair improves it by 0.375.
    model = SGTClassifier(
        **algorithm_params(criterion="gini", max_depth=1, inner_max_depth=2, inner_max_leaf_nodes=4,
        min_impurity_decrease=0.2, pairwise_candidates=1,
    )).fit(X, y)
    assert model.tree_export()["nodes"][0]["features"] == [0, 1]
    np.testing.assert_array_equal(model.predict(X), y)


@pytest.mark.parametrize("estimator,criterion,alpha", [
    (SGTClassifier, "gini", 0.8 / 6.0),
    (SGTClassifier, "entropy", 1.5 / 6.0),
    (SGTRegressor, "squared_error", 0.5 / 6.0),
    (SGTRegressor, "absolute_error", 1.5 / 6.0),
])
@pytest.mark.parametrize("outputs", [1, 2])
def test_weighted_pair_screening_is_independent_of_growth_costs(
    estimator, criterion, alpha, outputs, monkeypatch,
):
    monkeypatch.setenv("SGTLEARN_MAE_CD", "1")
    X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = np.array([0, 1, 2, 0] if criterion == "absolute_error" else [0, 1, 1, 1])
    if outputs == 2:
        y = np.column_stack([y, y.max() - y])
    weights = np.array([1., 2., 2., 1.])
    if estimator is SGTRegressor:
        target = y[:, 0] if outputs == 2 else y
        variance = np.average((target - np.average(target, weights=weights)) ** 2, weights=weights)
        alpha /= variance if criterion == "squared_error" else np.sqrt(variance)
    kwargs = dict(
        criterion=criterion, branching_factor=3, max_leaf_nodes=3, max_depth=1,
        inner_max_depth=2, inner_max_leaf_nodes=4, min_impurity_decrease=alpha,
        pairwise_candidates=1,
    )
    model = estimator(**algorithm_params(**kwargs)).fit(X, y, sample_weight=weights)
    assert model.tree_export()["nodes"][0]["features"] == [0, 1]
    np.testing.assert_allclose(model.predict(X), y, atol=1e-6)
    # Admission does not authorize growth: gamma still must be paid afterward.
    penalized = estimator(**algorithm_params(**kwargs, pairwise_penalty=100.)).fit(X, y, sample_weight=weights)
    assert penalized.tree_export()["nodes"][0]["is_leaf"]


@pytest.mark.parametrize("minimum_leaf", [1, 3])
def test_raw_zero_gain_or_infeasible_features_do_not_create_pairs(minimum_leaf):
    X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    # XOR has zero univariate gain. In the OR case, each feature isolates only
    # two samples, although the pair could separate four negatives/four positives.
    y = np.array([0, 1, 1, 0] if minimum_leaf == 1 else [0, 1, 1, 1])
    if minimum_leaf == 3:
        X, y = np.repeat(X, [4, 2, 2, 0], axis=0), np.repeat(y, [4, 2, 2, 0])
    model = SGTClassifier(
        **algorithm_params(max_depth=1, min_samples_leaf=minimum_leaf, pairwise_candidates=1,
        inner_max_depth=2, inner_max_leaf_nodes=4,
    )).fit(X, y)
    assert model.tree_export()["nodes"][0]["is_leaf"]
