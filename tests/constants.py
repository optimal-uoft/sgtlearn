"""Shared constants for unit tests."""

from __future__ import annotations


def algorithm_params(**overrides):
    """Explicit pre-tuning setup for tests of growth, routing, and CART fidelity.

    Those tests need unrestricted tiny-data fits; empirical production defaults
    intentionally regularize them. Tests of defaults use the constructors directly.
    """
    return {
        "branching_factor": 2,
        "max_depth": None,
        "min_samples_leaf": 1,
        "min_impurity_decrease": 0.0,
        "inner_max_leaf_nodes": 8,
        "inner_min_samples_leaf": 1,
        "inner_min_impurity_decrease": 0.0,
        "coordinate_descent_max_iters": 20,
        "pairwise_candidates": 0,
    } | overrides
