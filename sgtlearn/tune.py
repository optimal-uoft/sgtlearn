"""Search spaces for SGT, forest, and Literati estimators.

Install ``sgtlearn[tune]`` for Optuna. This module does not import Optuna during
ordinary estimator use. Users own the objective, data splits, and trial budget.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from optuna.trial import FixedTrial, Trial

__all__ = [
    "suggest_literati_params",
    "suggest_params",
    "suggested_literati_params",
    "suggested_params",
]

_MAX_DEPTH_GRID = [2, 4, 6, 8, 10]
_INNER_MAX_LEAF_NODES_GRID = [2, 3, 4, 8, 16]
_MIN_SAMPLES_LEAF_GRID = [1, 4, 16, 32, 64]
_INNER_MIN_SAMPLES_LEAF_GRID = [2, 8, 16, 32, 64]
_MIN_IMPURITY_DECREASE_GRID = [0.0, 1e-4, 1e-3, 5e-3, 1e-2]
_INNER_MIN_IMPURITY_DECREASE_GRID = [0.0, 0.01, 0.05, 0.1, 0.25]
_INNER_DISCRETIZER_GRID = ["multivariate", "univariate"]
_PAIRWISE_CANDIDATES_GRID = [0.25, 0.5, 1.0, 2.0]
_PENALTY_GRID = [0.0, 1e-3, 1e-2]

_LITERATI_MAX_DEPTH_GRID = [2, 3, 4, 5, 6]
_LITERATI_MAX_ORDER_GRID = [2, 3]
_LITERATI_LAMBDA_GRID = [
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
_LITERATI_N_CANDIDATES_GRID: list[tuple[int, int]] = [
    (4, 4),
    (8, 8),
    (16, 8),
    (16, 16),
]
_LITERATI_N_CANDIDATES_CHOICES: dict[str, tuple[int, int]] = {
    f"{a}x{b}": (a, b) for a, b in _LITERATI_N_CANDIDATES_GRID
}


def suggested_params(*, use_bivariate: bool = False) -> list[dict[str, list[Any]]]:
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
        "inner_min_samples_leaf": list(_INNER_MIN_SAMPLES_LEAF_GRID),
        "min_impurity_decrease": list(_MIN_IMPURITY_DECREASE_GRID),
        "inner_min_impurity_decrease": list(_INNER_MIN_IMPURITY_DECREASE_GRID),
        "inner_discretizer": list(_INNER_DISCRETIZER_GRID),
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
            _INNER_MIN_SAMPLES_LEAF_GRID[0],
            _INNER_MIN_SAMPLES_LEAF_GRID[-1],
            log=True,
        ),
        "min_impurity_decrease": trial.suggest_categorical(
            "min_impurity_decrease", _MIN_IMPURITY_DECREASE_GRID
        ),
        "inner_min_impurity_decrease": trial.suggest_categorical(
            "inner_min_impurity_decrease", _INNER_MIN_IMPURITY_DECREASE_GRID
        ),
        "inner_discretizer": trial.suggest_categorical(
            "inner_discretizer", _INNER_DISCRETIZER_GRID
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


def suggested_literati_params() -> list[dict[str, list[Any]]]:
    """Return a finite search space for Literati grid or randomized search.

    Pass the list of dictionaries as ``GridSearchCV(param_grid=...)`` or
    ``RandomizedSearchCV(param_distributions=...)``. Sub-grids are split by
    ``lambda_`` so every configuration satisfies ``alpha_ <= lambda_``.
    Resource and solver controls (``time_limit``, ``max_iter``, ``use_cache``,
    ``memory_limit``, ``n_jobs``) are omitted. Optuna is not required here.
    """
    base: dict[str, list[Any]] = {
        "max_depth": list(_LITERATI_MAX_DEPTH_GRID),
        "max_order": list(_LITERATI_MAX_ORDER_GRID),
        "n_candidates_list": list(_LITERATI_N_CANDIDATES_GRID),
        "inner_discretizer": ["multivariate"],
    }
    return [
        {
            **base,
            "lambda_": [lam],
            "alpha_": [0.0] if lam == 0.0 else [0.0, lam],
        }
        for lam in _LITERATI_LAMBDA_GRID
    ]


def suggest_literati_params(trial: Trial | FixedTrial) -> dict[str, Any]:
    """Return suggested keyword arguments for a Literati classifier or regressor.

    Accepts an Optuna ``Trial`` or ``FixedTrial``. Reconstruct using
    ``FixedTrial(best_trial.params)``. Enforces ``1e-6 <= alpha_ <= lambda_``
    via a per-order ratio ``alpha_ratio_order_{2|3}`` and maps categorical
    string keys to ``n_candidates_list`` tuples.
    """
    max_order = trial.suggest_int(
        "max_order", _LITERATI_MAX_ORDER_GRID[0], _LITERATI_MAX_ORDER_GRID[-1]
    )
    lam_low = _LITERATI_LAMBDA_GRID[1]
    lam_high = _LITERATI_LAMBDA_GRID[-1]
    lambda_ = trial.suggest_float(
        "lambda_",
        lam_low,
        lam_high,
        log=True,
    )
    alpha_ratio = trial.suggest_float(
        f"alpha_ratio_order_{max_order}", 1e-3, 1.0, log=True
    )
    alpha_ = max(lam_low, lambda_ * alpha_ratio)
    n_candidates_key = trial.suggest_categorical(
        "n_candidates_list", list(_LITERATI_N_CANDIDATES_CHOICES)
    )
    return {
        "max_depth": trial.suggest_int(
            "max_depth",
            _LITERATI_MAX_DEPTH_GRID[0],
            _LITERATI_MAX_DEPTH_GRID[-1],
        ),
        "max_order": max_order,
        "lambda_": lambda_,
        "alpha_": alpha_,
        "n_candidates_list": _LITERATI_N_CANDIDATES_CHOICES[n_candidates_key],
        "inner_discretizer": "multivariate",
    }
