"""Observable consequences of root-weight-normalized outer split scoring and penalties."""

import numpy as np
import pytest
from sklearn.base import clone

from sgtlearn import (
    RandomSGForestClassifier,
    RandomSGForestRegressor,
    SGTClassifier,
    SGTRegressor,
)
from tests.constants import algorithm_params


@pytest.mark.parametrize(
    "criterion", ["gini", "entropy", "squared_error", "absolute_error"]
)
def test_outer_growth_cost_is_invariant_to_uniform_sample_weight_scaling(criterion, monkeypatch):
    monkeypatch.setenv("SGTLEARN_MAE_CD", "1")
    X = np.array([[0.0], [0.0], [1.0], [1.0]])
    y = np.array([0, 0, 1, 1])
    estimator = SGTClassifier if criterion in {"gini", "entropy"} else SGTRegressor
    # Normalized root gain is independent of uniform sample_weight scaling.
    gain = {"gini": 0.5, "entropy": 1.0, "squared_error": 1.0, "absolute_error": 1.0}[
        criterion
    ]
    for mass in (1.0, 4.0, 1000.0):
        for factor, expected_nodes in [(0.5, 3), (1.5, 1)]:
            model = estimator(
                **algorithm_params(criterion=criterion,
                max_depth=1,
                min_impurity_decrease=factor * gain,
                inner_max_depth=1,
                inner_max_leaf_nodes=2,
            )).fit(X, y, sample_weight=np.full(4, mass))
            assert model.tree_export()["num_nodes"] == expected_nodes


@pytest.mark.parametrize("estimator", [SGTClassifier, SGTRegressor])
@pytest.mark.parametrize("weighted", [False, True])
def test_leaf_budget_expands_larger_total_gain_instead_of_larger_local_gain(
    estimator, weighted
):
    # Root splits feature 0. Left child: 60 samples, p=0.2; its feature-1
    # split gains .08 Gini (total 4.8). Right: 20 samples, p=.75; its split
    # gains .125 Gini (total 2.5). MSE gains are exactly half these values.
    cells = [[0, 0], [0, 1], [0, 1], [1, 0], [1, 0], [1, 1]]
    counts = [30, 18, 12, 5, 5, 10]
    X = np.repeat(cells, counts, axis=0).astype(float)
    y = np.repeat([0, 0, 1, 0, 1, 1], counts)
    weights = np.ones(len(y))
    if weighted:
        X, y = np.repeat(X, 2, axis=0), np.repeat(y, 2)
        weights = np.tile([0.25, 1.75], len(y) // 2)
    model = estimator(
        **algorithm_params(max_depth=2,
        max_leaf_nodes=3,
        inner_max_depth=1,
        inner_max_leaf_nodes=2,
    )).fit(X, y, sample_weight=weights)
    nodes = model.tree_export()["nodes"]
    assert nodes[0]["features"] == [0]
    expanded = [node for node in nodes[1:] if not node["is_leaf"]]
    assert len(expanded) == 1
    assert expanded[0]["n_samples"] == 60 * (2 if weighted else 1)


@pytest.mark.parametrize("estimator", [SGTClassifier, SGTRegressor])
def test_unlimited_outer_growth_is_also_best_first(estimator):
    cells = [[0, 0], [0, 1], [0, 1], [1, 0], [1, 0], [1, 1]]
    counts = [30, 18, 12, 5, 5, 10]
    X = np.repeat(cells, counts, axis=0).astype(float)
    y = np.repeat([0, 0, 1, 0, 1, 1], counts)
    model = estimator(
        **algorithm_params(max_depth=2,
        inner_max_depth=1,
        inner_max_leaf_nodes=2,
    )).fit(X, y)
    nodes = model.tree_export()["nodes"]
    # Children receive IDs when their parent is committed. The larger-gain
    # 60-sample branch must be expanded first even without a finite leaf cap.
    assert len(nodes) == 7
    assert nodes[3]["n_samples"] == 30


@pytest.mark.parametrize(
    "criterion", ["gini", "entropy", "squared_error", "absolute_error"]
)
def test_outer_scores_average_outputs_and_preserve_uniform_output_replication(
    criterion, monkeypatch
):
    monkeypatch.setenv("SGTLEARN_MAE_CD", "1")
    X = np.array([[0.0], [0.0], [1.0], [1.0]])
    y = np.array([0, 0, 1, 1])
    # Feature 0 perfectly predicts y but gives no gain on the second target.
    two_targets = np.column_stack([y, [0, 1, 0, 1]])
    weights = np.array([1.0, 2.0, 1.0, 2.0])
    gain = {"gini": 0.5, "entropy": 1.0, "squared_error": 1.0, "absolute_error": 1.0}[
        criterion
    ]
    second_entropy = -(np.log2(1 / 3) / 3 + 2 * np.log2(2 / 3) / 3)
    mean_impurity = {
        "gini": (0.5 + 4 / 9) / 2,
        "entropy": (1 + second_entropy) / 2,
        "squared_error": 1.0,
        "absolute_error": (1 + 1 / np.sqrt(2)) / 2,
    }[criterion]
    estimator = SGTClassifier if criterion in {"gini", "entropy"} else SGTRegressor
    for targets in [two_targets, np.tile(two_targets, (1, 2))]:
        model = estimator(
            **algorithm_params(criterion=criterion,
            max_depth=1,
            inner_max_depth=1,
            min_impurity_decrease=0.75 * gain,
        )).fit(X, targets, sample_weight=weights)
        tree = model.tree_export()
        assert tree["num_nodes"] == 1
        assert tree["nodes"][0]["impurity"] == pytest.approx(mean_impurity)
    single = estimator(
        **algorithm_params(criterion=criterion,
        max_depth=1,
        inner_max_depth=1,
        min_impurity_decrease=0.75 * gain,
    )).fit(X, y, sample_weight=weights)
    assert single.tree_export()["num_nodes"] == 3


@pytest.mark.parametrize(
    "estimator,low_gamma,high_gamma",
    [
        (SGTClassifier, 0.2, 0.3),
        (SGTRegressor, 0.5, 0.8),
    ],
)
def test_pair_cost_is_normalized_and_weight_scale_invariant(
    estimator, low_gamma, high_gamma
):
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 1, 1, 1])
    # OR gives normalized Gini gain 0.125 univariately and 0.375 as a pair (diff 0.25).
    criterion = "gini" if estimator is SGTClassifier else "squared_error"
    for weight in (1.0, 4.0):
        for gamma, pair_expected in [(low_gamma, True), (high_gamma, False)]:
            model = estimator(
                **algorithm_params(criterion=criterion, max_depth=1,
                pairwise_candidates=1,
                pairwise_penalty=gamma,
                inner_max_depth=2,
                inner_max_leaf_nodes=4,
            )).fit(X, y, sample_weight=np.full(4, weight))
            assert (
                model.tree_export()["nodes"][0].get("routing_kind") == "pair"
            ) == pair_expected


@pytest.mark.parametrize(
    "estimator",
    [
        SGTClassifier,
        SGTRegressor,
        RandomSGForestClassifier,
        RandomSGForestRegressor,
    ],
)
@pytest.mark.parametrize(
    "parameter", ["min_impurity_decrease", "pairwise_penalty", "branching_penalty"]
)
@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf, -np.inf])
def test_invalid_outer_cost_rejected(estimator, parameter, value):
    kwargs = {parameter: value}
    if estimator in (RandomSGForestClassifier, RandomSGForestRegressor):
        kwargs.update(n_estimators=1, n_jobs=1, bootstrap=False)
    model = estimator(**kwargs)
    with pytest.raises(ValueError, match=parameter):
        model.fit(np.array([[0.0], [1.0]]), np.array([0, 1]))


@pytest.mark.parametrize(
    "estimator",
    [SGTClassifier, SGTRegressor, RandomSGForestClassifier, RandomSGForestRegressor],
)
def test_branching_penalty_is_cloneable(estimator):
    model = estimator(**algorithm_params(branching_penalty=1.25))
    assert model.get_params()["branching_penalty"] == 1.25
    assert clone(model).get_params()["branching_penalty"] == 1.25


@pytest.mark.parametrize(
    "estimator", [RandomSGForestClassifier, RandomSGForestRegressor]
)
def test_forest_forwards_branching_penalty(estimator):
    y = (
        np.array([0, 0, 1, 1])
        if estimator is RandomSGForestClassifier
        else np.array([0.0, 0.0, 1.0, 1.0])
    )
    forest = estimator(
        **algorithm_params(
            branching_penalty=1.25,
            n_estimators=2,
            bootstrap=False,
            max_depth=1,
            n_jobs=1,
        )
    ).fit(np.array([[0.0], [0.0], [1.0], [1.0]]), y)
    assert forest.branching_penalty == 1.25
    assert all(tree.branching_penalty == 1.25 for tree in forest.estimators_)


@pytest.mark.parametrize("estimator", [SGTClassifier, SGTRegressor])
def test_branching_penalty_charges_only_extra_ternary_child(estimator):
    y = (
        np.array([0, 0, 1, 1, 2, 2])
        if estimator is SGTClassifier
        else np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
    )
    X = np.array([[0.0], [0.0], [1.0], [1.0], [2.0], [2.0]])
    common = {
        "branching_factor": 3,
        "max_depth": 1,
        "inner_max_depth": 2,
        "inner_max_leaf_nodes": 3,
    }
    binary = (
        estimator(**algorithm_params(**common, branching_penalty=0.0))
        .fit(X, y)
        .tree_export()
    )
    penalized = (
        estimator(**algorithm_params(**common, branching_penalty=10.0))
        .fit(X, y)
        .tree_export()
    )
    assert binary["num_nodes"] == 4
    assert len(binary["nodes"][0]["children"]) == 3
    assert penalized["num_nodes"] == 3
    assert len(penalized["nodes"][0]["children"]) == 2


def _inner_default_root(**kw):
    # Staircase with geometric steps: best-first growth peels the top step each
    # time, so the inner tree is a chain whose depth equals its split count.
    X = np.repeat(np.arange(12.0), 20).reshape(-1, 1)
    y = 4.0 ** X[:, 0]
    est = SGTRegressor(
        **algorithm_params(
            max_depth=1, branching_factor=12, random_state=0, **kw
        )
    ).fit(X, y)
    tree = est.tree_export()
    return tree["nodes"][tree["root_index"]]


def test_unlimited_inner_depth_grows_past_three_with_explicit_leaf_cap():
    root = _inner_default_root(inner_max_leaf_nodes=8)
    # Eight bins from peeling the seven top steps form a depth-seven chain.
    assert root["thresholds"] == [k + 0.5 for k in range(4, 11)]
    assert len(root["bin_to_partition"]) == 8


def test_explicit_depth_three_still_binds():
    assert len(_inner_default_root(inner_max_depth=3)["bin_to_partition"]) == 4
