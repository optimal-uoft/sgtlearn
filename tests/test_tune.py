"""Default fitting, sklearn search spaces, and Optuna tuning contracts."""

import subprocess
import sys
import warnings

import numpy as np
import pytest
from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV

from sgtlearn import (
    RandomSGForestClassifier,
    RandomSGForestRegressor,
    SGTClassifier,
    SGTRegressor,
)
from sgtlearn.optimal import LiteratiClassifier, LiteratiRegressor
from sgtlearn.tune import (
    suggest_literati_params,
    suggest_params,
    suggested_literati_params,
    suggested_params,
)


@pytest.fixture
def optuna():
    return pytest.importorskip("optuna")


def test_default_trees_fit_both_tasks_and_return_original_regression_units():
    X = np.arange(300.0)[:, None]
    labels = np.where(X[:, 0] < 150, "low", "high")
    classifier = SGTClassifier().fit(X, labels)
    assert classifier.score(X, labels) > 0.9
    targets = 1000 + 3 * X[:, 0]
    regressor = SGTRegressor().fit(X, targets)
    prediction = regressor.predict(X)
    assert prediction.shape == targets.shape
    assert regressor.score(X, targets) > 0.9
    assert prediction.min() > 900


def test_regular_import_does_not_require_or_load_optuna():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import sgtlearn; import sgtlearn.tune; "
                "sgtlearn.tune.suggested_params(); "
                "sgtlearn.tune.suggested_literati_params(); "
                "assert 'optuna' not in sys.modules"
            ),
        ],
        check=True,
    )


@pytest.mark.parametrize("randomized", [False, True])
@pytest.mark.parametrize("regression", [False, True])
@pytest.mark.parametrize("use_bivariate", [False, True])
def test_sklearn_search_fits_and_refits(randomized, regression, use_bivariate):
    space = suggested_params(use_bivariate=use_bivariate)
    binary, ternary = space
    assert binary["branching_factor"] == [2]
    assert "branching_penalty" not in binary
    assert ternary["branching_factor"] == [3]
    assert len(ternary["branching_penalty"]) > 1
    for grid in space:
        assert grid["max_depth"] == [2, 4, 6, 8, 10]
        assert grid["inner_max_leaf_nodes"] == [2, 3, 4, 8, 16]
        assert grid["min_samples_leaf"] == [1, 4, 16, 32, 64]
        assert grid["inner_min_samples_leaf"] == [2, 8, 16, 32, 64]
        assert grid["min_impurity_decrease"] == [0.0, 1e-4, 1e-3, 5e-3, 1e-2]
        assert grid["inner_min_impurity_decrease"] == [0.0, 0.01, 0.05, 0.1, 0.25]
        assert grid["inner_discretizer"] == ["multivariate", "univariate"]
        assert "num_partitions" not in grid
        assert not any(key.startswith("tao_") for key in grid)
    X = np.arange(240.0).reshape(120, 2)
    y = np.sin(X[:, 0]) if regression else (X[:, 0] > 120).astype(int)
    model = SGTRegressor() if regression else SGTClassifier()
    if randomized:
        search = RandomizedSearchCV(
            model, space, n_iter=2, cv=2, random_state=1, error_score="raise"
        )
    else:
        # Exercise exhaustive search on a small slice, not the whole product.
        small_grids = [
            {name: values[:1] for name, values in grid.items()} for grid in space
        ]
        search = GridSearchCV(model, small_grids, cv=2, error_score="raise")
    search.fit(X, y)
    assert np.isfinite(search.predict(X)).all()
    assert (search.best_estimator_.pairwise_candidates > 0) == use_bivariate


@pytest.mark.parametrize("use_bivariate", [False, True])
def test_suggestions_reconstruct_from_stored_trial_params(
    optuna, use_bivariate
):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=42))
    trial = study.ask()
    flags = {"use_bivariate": use_bivariate}
    params = suggest_params(trial, **flags)
    assert params == suggest_params(optuna.trial.FixedTrial(trial.params), **flags)
    assert set(params) == set(trial.params)
    assert params["branching_factor"] in (2, 3)
    assert params["inner_discretizer"] in ("multivariate", "univariate")
    assert "num_partitions" not in params
    assert not any(key.startswith("tao_") for key in params)
    assert ("pairwise_candidates" in trial.params) == use_bivariate
    assert ("pairwise_penalty" in trial.params) == use_bivariate
    assert 2 <= params["max_depth"] <= 10
    assert 2 <= params["inner_max_leaf_nodes"] <= 16
    assert 1 <= params["min_samples_leaf"] <= 64
    assert 2 <= params["inner_min_samples_leaf"] <= 64
    assert "max_features" not in params
    assert "criterion" not in params


@pytest.mark.parametrize("regression", [False, True])
@pytest.mark.parametrize("use_bivariate", [False, True])
def test_parameter_dict_fits_single_tree_and_forest(
    optuna, regression, use_bivariate
):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=5))
    flags = {"use_bivariate": use_bivariate}
    params = suggest_params(study.ask(), **flags)
    X = np.arange(240.0).reshape(120, 2)
    y = np.sin(X[:, 0]) if regression else (X[:, 0] > 120).astype(int)
    tree_type = SGTRegressor if regression else SGTClassifier
    forest_type = RandomSGForestRegressor if regression else RandomSGForestClassifier
    tree = tree_type(**params).fit(X, y)
    forest = forest_type(**params, n_estimators=2, random_state=42).fit(X, y)
    assert tree.predict(X).shape == forest.predict(X).shape == y.shape
    assert np.isfinite(tree.predict(X)).all()
    assert np.isfinite(forest.predict(X)).all()
    assert tree.feature_importances_.shape == (X.shape[1],)
    assert forest.mean_feature_importances_.shape == (X.shape[1],)


def test_tune_rejects_removed_use_tao_flag(optuna):
    with pytest.raises(TypeError):
        suggested_params(use_tao=True)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=42))
    with pytest.raises(TypeError):
        suggest_params(study.ask(), use_tao=True)


def test_invalid_fixed_parameter_is_rejected_instead_of_silently_clipped(optuna):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=42))
    trial = study.ask()
    suggest_params(trial)
    with pytest.raises(ValueError):
        suggest_params(optuna.trial.FixedTrial(trial.params | {"max_depth": "deep"}))


def test_inactive_costs_are_not_suggested_for_binary_univariate_tree(optuna):
    study = optuna.create_study()
    study.enqueue_trial({"branching_factor": 2, "pairwise_candidates": 0.0})
    trial = study.ask()
    params = suggest_params(trial)
    assert "branching_penalty" not in params
    assert "pairwise_penalty" not in params
    assert "branching_penalty" not in trial.params
    assert "pairwise_penalty" not in trial.params
    assert params == suggest_params(optuna.trial.FixedTrial(trial.params))


_LITERATI_RESOURCE_KEYS = {
    "time_limit",
    "max_iter",
    "use_cache",
    "memory_limit",
    "n_jobs",
}


_LITERATI_LAMBDA_VALUES = [
    0.0,
    1e-6,
    5e-5,
    2.5e-4,
    5e-4,
    1e-3,
    2.5e-3,
    5e-3,
    1e-2,
]
_LITERATI_N_CANDIDATES_TUPLES = [(4, 4), (8, 8), (16, 8), (16, 16)]


@pytest.mark.parametrize("randomized", [False, True])
@pytest.mark.parametrize("regression", [False, True])
def test_literati_sklearn_search_fits_and_refits(randomized, regression):
    space = suggested_literati_params()
    assert len(space) == len(_LITERATI_LAMBDA_VALUES)
    for grid, lam in zip(space, _LITERATI_LAMBDA_VALUES, strict=True):
        assert grid["max_depth"] == [2, 3, 4, 5, 6]
        assert grid["max_order"] == [2, 3]
        assert grid["lambda_"] == [lam]
        assert grid["alpha_"] == ([0.0] if lam == 0.0 else [0.0, lam])
        assert grid["n_candidates_list"] == _LITERATI_N_CANDIDATES_TUPLES
        assert grid["inner_discretizer"] == ["multivariate"]
        assert _LITERATI_RESOURCE_KEYS.isdisjoint(grid)
    for combo in ParameterGrid(space):
        assert 0.0 <= combo["alpha_"] <= combo["lambda_"] <= 1e-2
    default_lit = LiteratiClassifier()
    assert default_lit.lambda_ in _LITERATI_LAMBDA_VALUES
    assert any(
        c["lambda_"] == default_lit.lambda_ and c["alpha_"] == default_lit.alpha_
        for c in ParameterGrid(space)
    )
    X = np.arange(80.0).reshape(40, 2)
    y = np.sin(X[:, 0]) if regression else (X[:, 0] > 40).astype(int)
    model_type = LiteratiRegressor if regression else LiteratiClassifier
    model = model_type(time_limit=5.0, n_jobs=1)
    if randomized:
        search = RandomizedSearchCV(
            model, space, n_iter=2, cv=2, random_state=1, error_score="raise"
        )
    else:
        small_grids = [
            {name: values[:1] for name, values in grid.items()} for grid in space[:2]
        ]
        search = GridSearchCV(model, small_grids, cv=2, error_score="raise")
    search.fit(X, y)
    assert np.isfinite(search.predict(X)).all()


def test_literati_suggestions_reconstruct_and_emit_no_warnings(optuna):
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
    seen_orders: set[int] = set()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for i in range(16):
            trial = study.ask()
            params = suggest_literati_params(trial)
            assert params == suggest_literati_params(
                optuna.trial.FixedTrial(trial.params)
            )
            assert 2 <= params["max_depth"] <= 6
            assert params["max_order"] in (2, 3)
            assert 1e-6 <= params["lambda_"] <= 1e-2
            assert 1e-6 <= params["alpha_"] <= params["lambda_"]
            assert params["n_candidates_list"] in _LITERATI_N_CANDIDATES_TUPLES
            assert isinstance(trial.params["n_candidates_list"], str)
            assert params["inner_discretizer"] == "multivariate"
            active_ratio = f"alpha_ratio_order_{params['max_order']}"
            inactive_ratio = f"alpha_ratio_order_{5 - params['max_order']}"
            assert active_ratio in trial.params
            assert inactive_ratio not in trial.params
            assert _LITERATI_RESOURCE_KEYS.isdisjoint(params)
            seen_orders.add(params["max_order"])
            study.tell(trial, float(i % 3))
    assert seen_orders == {2, 3}


@pytest.mark.parametrize("regression", [False, True])
def test_literati_parameter_dict_fits_classifier_and_regressor(optuna, regression):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=5))
    params = suggest_literati_params(study.ask())
    X = np.arange(80.0).reshape(40, 2)
    y = np.sin(X[:, 0]) if regression else (X[:, 0] > 40).astype(int)
    model_type = LiteratiRegressor if regression else LiteratiClassifier
    model = model_type(**params, time_limit=5.0, n_jobs=1).fit(X, y)
    prediction = model.predict(X)
    assert prediction.shape == y.shape
    assert np.isfinite(prediction).all()


@pytest.mark.parametrize("max_order", [2, 3])
def test_literati_per_order_alpha_ratio_sampling(optuna, max_order):
    study = optuna.create_study()
    study.enqueue_trial({"max_order": max_order})
    trial = study.ask()
    params = suggest_literati_params(trial)
    assert params["max_order"] == max_order
    assert f"alpha_ratio_order_{max_order}" in trial.params
    assert f"alpha_ratio_order_{5 - max_order}" not in trial.params
    assert 1e-6 <= params["alpha_"] <= params["lambda_"] <= 1e-2
    assert params == suggest_literati_params(optuna.trial.FixedTrial(trial.params))
