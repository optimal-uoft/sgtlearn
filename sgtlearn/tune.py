"""Search spaces for single trees and their forest base estimators.

Install ``sgtlearn[tune]`` for Optuna. This module does not import Optuna during
ordinary estimator use. Users own the objective, data splits, and trial budget.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from optuna.trial import FixedTrial, Trial

__all__ = ["suggest_params", "suggested_params"]

_MAX_DEPTH_GRID = [4, 6, 8, 10]
_INNER_MAX_LEAF_NODES_GRID = [2, 4, 8, 16, 32, 64]
_MIN_SAMPLES_LEAF_GRID = [1, 2, 4, 8, 16, 32]
_MIN_IMPURITY_DECREASE_GRID = [0.0, 0.01, 0.1, 1.0, 10.0]
_INNER_MIN_IMPURITY_DECREASE_GRID = [0.0, 0.001, 0.01, 0.1]
_PAIRWISE_CANDIDATES_GRID = [0.25, 0.5, 1.0, 2.0]
_PENALTY_GRID = [0.0, 0.01, 0.1, 1.0]


def suggested_params(
    *, use_bivariate: bool = False
) -> list[dict[str, list[Any]]]:
    """Return a finite search space for sklearn grid or randomized search.

    Pass the list of dictionaries as ``GridSearchCV(param_grid=...)`` or
    ``RandomizedSearchCV(param_distributions=...)``. Only tunable parameters
    are included. The binary and ternary grids are separate so only ternary
    trees search ``branching_penalty``. Optuna is not required here.
    """
    params: dict[str, list[Any]] = {
        "max_depth": list(_MAX_DEPTH_GRID),
        "inner_max_leaf_nodes": list(_INNER_MAX_LEAF_NODES_GRID),
        "min_samples_leaf": list(_MIN_SAMPLES_LEAF_GRID),
        "inner_min_samples_leaf": list(_MIN_SAMPLES_LEAF_GRID),
        "min_impurity_decrease": list(_MIN_IMPURITY_DECREASE_GRID),
        "inner_min_impurity_decrease": list(_INNER_MIN_IMPURITY_DECREASE_GRID),
    }
    if use_bivariate:
        params.update(
            pairwise_candidates=list(_PAIRWISE_CANDIDATES_GRID),
            pairwise_penalty=list(_PENALTY_GRID),
        )
    return [
        {**params, "branching_factor": [2]},
        {
            **params,
            "branching_factor": [3],
            "branching_penalty": list(_PENALTY_GRID),
        },
    ]


def suggest_params(
    trial: Trial | FixedTrial, *, use_bivariate: bool = False
) -> dict[str, Any]:
    """Return suggested keyword arguments for an SGT classifier or regressor.

    Accepts an Optuna ``Trial`` or ``FixedTrial``. Reconstruct using
    ``FixedTrial(best_trial.params)`` with the same feature flags.
    """
    branching_factor = trial.suggest_int("branching_factor", 2, 3)
    params: dict[str, Any] = {
        "max_depth": trial.suggest_int(
            "max_depth", _MAX_DEPTH_GRID[0], _MAX_DEPTH_GRID[-1]
        ),
        "inner_max_leaf_nodes": trial.suggest_int(
            "inner_max_leaf_nodes",
            _INNER_MAX_LEAF_NODES_GRID[0],
            _INNER_MAX_LEAF_NODES_GRID[-1],
            log=True,
        ),
        "branching_factor": branching_factor,
        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf",
            _MIN_SAMPLES_LEAF_GRID[0],
            _MIN_SAMPLES_LEAF_GRID[-1],
            log=True,
        ),
        "inner_min_samples_leaf": trial.suggest_int(
            "inner_min_samples_leaf",
            _MIN_SAMPLES_LEAF_GRID[0],
            _MIN_SAMPLES_LEAF_GRID[-1],
            log=True,
        ),
        "min_impurity_decrease": trial.suggest_categorical(
            "min_impurity_decrease", _MIN_IMPURITY_DECREASE_GRID
        ),
        "inner_min_impurity_decrease": trial.suggest_categorical(
            "inner_min_impurity_decrease", _INNER_MIN_IMPURITY_DECREASE_GRID
        ),
    }
    if use_bivariate:
        params["pairwise_candidates"] = trial.suggest_categorical(
            "pairwise_candidates", _PAIRWISE_CANDIDATES_GRID
        )
        params["pairwise_penalty"] = trial.suggest_categorical(
            "pairwise_penalty", _PENALTY_GRID
        )
    if branching_factor > 2:
        params["branching_penalty"] = trial.suggest_categorical(
            "branching_penalty", _PENALTY_GRID
        )
    return params
