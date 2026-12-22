"""Shared bootstrap forest logic for shape-generalized tree ensembles."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any, Literal

import numpy as np
from joblib import Parallel, delayed, effective_n_jobs
from sklearn.base import BaseEstimator
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted

from sgtlearn._features import ProcessedFeatures
from sgtlearn.base import (
    _column_names_from_X,
    _configure_processed_features,
    _restore_on_error,
    _suppress_mae_cd_warning,
    _validate_inner_discretizer,
    _validate_int,
    _validate_predict_X,
    _warn_if_mae_cd_disabled,
)


def _n_samples_bootstrap(n_samples: int, max_samples: float | None) -> int:
    if max_samples is None:
        return n_samples
    if isinstance(max_samples, Integral) and not isinstance(max_samples, bool):
        n = int(max_samples)
        if n <= 0:
            raise ValueError("max_samples as int must be positive.")
        if n > n_samples:
            raise ValueError(f"max_samples={n} cannot exceed n_samples={n_samples}.")
        return n
    m = float(max_samples)
    if not (0.0 < m <= 1.0):
        raise ValueError("max_samples as float must be in (0.0, 1.0].")
    return max(1, round(m * n_samples))


def _parallel_fit_tree(
    tree_seed: int,
    bootstrap: bool,
    n_samples: int,
    n_bootstrap: int,
    X: np.ndarray,
    y: Any,
    sample_weight: np.ndarray | None,
    sampling_probs: np.ndarray | None,
    tree_kw: dict[str, Any],
    tree_factory: Any,
    processed_features: ProcessedFeatures | None,
    *,
    is_probs: bool = False,
) -> Any:
    """Fit one bootstrapped (or full) base tree; module-level for ``joblib`` workers."""
    if bootstrap:
        boot_rng = check_random_state(tree_seed)
        if sampling_probs is None:
            indices = boot_rng.randint(0, n_samples, n_bootstrap, dtype=np.int32)
        else:
            indices = boot_rng.choice(
                n_samples, n_bootstrap, replace=True, p=sampling_probs
            ).astype(np.int32)
        X_b = X[indices]
        if is_probs and isinstance(y, list):
            y_b = [p[indices] for p in y]
        else:
            y_b = y[indices]
        sw_b = None
    else:
        X_b, y_b = X, y
        sw_b = sample_weight

    est = tree_factory(tree_seed, tree_kw)
    token = _suppress_mae_cd_warning.set(True)
    try:
        if is_probs:
            est.fit(
                X_b,
                y=None,
                y_probs=y_b,
                sample_weight=sw_b,
                processed_features=processed_features,
                check_input=False,
            )
        else:
            est.fit(
                X_b,
                y_b,
                sample_weight=sw_b,
                processed_features=processed_features,
                check_input=False,
            )
    finally:
        _suppress_mae_cd_warning.reset(token)
    return est


_TREE_PARAM_NAMES = (
    "criterion",
    "branching_factor",
    "max_depth",
    "max_leaf_nodes",
    "min_samples_leaf",
    "min_impurity_decrease",
    "inner_max_depth",
    "inner_max_leaf_nodes",
    "inner_min_samples_leaf",
    "inner_min_impurity_decrease",
    "inner_discretizer",
    "coordinate_descent_max_iters",
    "coordinate_descent_patience",
    "max_features",
    "pairwise_candidates",
    "pairwise_penalty",
    "branching_penalty",
)


class RandomSGForest(BaseEstimator, ABC):
    """
    Bootstrap ensemble of shape-generalized trees.

    Subclasses supply the base estimator type, target preparation, and aggregation
    for :meth:`predict`.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        criterion: str,
        branching_factor: int = 2,
        max_depth: int | None = 6,
        max_leaf_nodes: int | None = None,
        min_samples_leaf: int = 16,
        min_impurity_decrease: float = 0.0,
        inner_max_depth: int | None = None,
        inner_max_leaf_nodes: int = 8,
        inner_min_samples_leaf: int = 16,
        inner_min_impurity_decrease: float = 0.05,
        inner_discretizer: Literal["univariate", "multivariate"] = "multivariate",
        coordinate_descent_max_iters: int = 10,
        coordinate_descent_patience: int = 5,
        max_features: float | str | None = None,
        bootstrap: bool = True,
        max_samples: float | None = None,
        random_state: int | np.random.RandomState | None = None,
        pairwise_candidates: float = 0,
        pairwise_penalty: float = 0.0,
        branching_penalty: float = 0.0,
        n_jobs: int | None = None,
        verbose: int = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.branching_factor = branching_factor
        self.max_depth = max_depth
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.inner_max_depth = inner_max_depth
        self.inner_max_leaf_nodes = inner_max_leaf_nodes
        self.inner_min_samples_leaf = inner_min_samples_leaf
        self.inner_min_impurity_decrease = inner_min_impurity_decrease
        self.inner_discretizer = inner_discretizer
        self.coordinate_descent_max_iters = coordinate_descent_max_iters
        self.coordinate_descent_patience = coordinate_descent_patience
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.random_state = random_state
        self.pairwise_candidates = pairwise_candidates
        self.pairwise_penalty = pairwise_penalty
        self.branching_penalty = branching_penalty
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _tree_kwargs(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in _TREE_PARAM_NAMES}

    @abstractmethod
    def _check_X_y(
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Validate ``X``, ``y``, ``sample_weight`` before changing any state;
        return float32 ``X`` (via ``_as_native_X``), targets and per-sample
        weights (subclasses may apply class weights) ready for tree fitting."""

    @abstractmethod
    def _make_tree(self, tree_seed: int, tree_kw: dict[str, Any]) -> Any:
        """Construct an unfitted base estimator for one forest tree."""

    def _fit_validated(
        self,
        *,
        X32: np.ndarray,
        y_target: Any,
        sw: np.ndarray | None,
        n_outputs: int,
        column_names: list[str] | None,
        feature_dict: Mapping[int | str, Sequence[int | str]] | None,
        processed_features: ProcessedFeatures | None,
        is_probs: bool = False,
    ) -> None:
        self.n_outputs_ = n_outputs
        self.n_features_in_ = X32.shape[1]
        self.feature_names_in_ = (
            np.asarray(column_names, dtype=object) if column_names is not None else None
        )

        self.processed_features_ = _configure_processed_features(
            self.n_features_in_,
            feature_dict=feature_dict,
            processed_features=processed_features,
            column_names=column_names,
        )

        n_samples = X32.shape[0]
        n_bootstrap = _n_samples_bootstrap(n_samples, self.max_samples)
        rng = check_random_state(self.random_state)

        tree_kw = self._tree_kwargs()
        _warn_if_mae_cd_disabled(self.criterion)
        tree_seeds = [
            int(rng.randint(np.iinfo(np.int32).max))
            for _ in range(int(self.n_estimators))
        ]

        sampling_probs: np.ndarray | None = None
        if self.bootstrap and sw is not None:
            sw64 = np.asarray(sw, dtype=np.float64)
            sampling_probs = sw64 / sw64.sum()

        fit_args = (
            bool(self.bootstrap),
            n_samples,
            n_bootstrap,
            X32,
            y_target,
            sw,
            sampling_probs,
            tree_kw,
            self._make_tree,
            self.processed_features_,
        )

        n_jobs_req = 1 if self.n_jobs is None else self.n_jobs
        n_jobs = effective_n_jobs(n_jobs_req)
        if n_jobs == 1:
            self.estimators_ = [
                _parallel_fit_tree(ts, *fit_args, is_probs=is_probs)
                for ts in tree_seeds
            ]
        else:
            self.estimators_ = Parallel(
                n_jobs=n_jobs,
                verbose=int(self.verbose),
                prefer="threads",
            )(
                delayed(_parallel_fit_tree)(ts, *fit_args, is_probs=is_probs)
                for ts in tree_seeds
            )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        *,
        feature_dict: Mapping[int | str, Sequence[int | str]] | None = None,
        processed_features: ProcessedFeatures | None = None,
    ) -> RandomSGForest:
        """Fit the forest on ``X`` and targets ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features. A pandas ``DataFrame`` lets ``feature_dict``
            reference columns by name.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Targets.
        sample_weight : array-like of shape (n_samples,), optional
            Per-sample weights.
        feature_dict : mapping, optional
            ``{logical_name: [columns]}`` grouping of columns into logical
            features; multi-column groups are categorical, singletons
            continuous. Resolved once and shared across all trees. See
            :func:`~sgtlearn.configure_feature_dict`.
        processed_features : ProcessedFeatures, optional
            Pre-resolved features from :func:`~sgtlearn.configure_feature_dict`,
            used instead of resolving ``feature_dict``.

        Returns
        -------
        self : object
            The fitted forest.
        """
        _validate_int("n_estimators", self.n_estimators, 1)
        _validate_inner_discretizer(self.inner_discretizer)
        if not self.bootstrap and self.max_samples is not None:
            raise ValueError("max_samples can only be set when bootstrap=True.")

        # A failed refit (bad data, weights or base-tree hyperparameters)
        # restores the previous fit instead of leaving it half-updated.
        with _restore_on_error(self):
            column_names = _column_names_from_X(X)
            # Checks every row up front: bootstrap samples may skip some.
            X32, y_checked, sw = self._check_X_y(X, y, sample_weight)
            y_arr = np.asarray(y_checked)
            n_outputs = 1 if y_arr.ndim == 1 else y_arr.shape[1]
            self._fit_validated(
                X32=X32,
                y_target=y_checked,
                sw=sw,
                n_outputs=n_outputs,
                column_names=column_names,
                feature_dict=feature_dict,
                processed_features=processed_features,
                is_probs=False,
            )

        return self

    def _tree_feature_importances_matrix(self) -> np.ndarray:
        check_is_fitted(self, attributes=("estimators_",))
        if any(getattr(est, "_tao_refined_", False) for est in self.estimators_):
            raise AttributeError(
                "feature importances are unavailable after TAO refinement; "
                "use permutation importance on held-out data instead."
            )
        has_pair_nodes = any(
            getattr(getattr(est, "_est", None), "has_pair_nodes", False)
            for est in self.estimators_
        )
        if has_pair_nodes:
            warnings.warn(
                "Pair-node impurity gain is attributed equally to both features.",
                UserWarning,
                stacklevel=2,
            )
        return np.stack([est._raw_feature_importances() for est in self.estimators_])

    @property
    def mean_feature_importances_(self) -> np.ndarray:
        """Mean per-logical-feature importances across fitted base trees.

        Aligned with :attr:`processed_features_` (same order as each tree's
        ``feature_importances_``). Available after :meth:`fit` unless refined
        with :func:`~sgtlearn.tao.TAO_refine`; otherwise raises
        ``AttributeError``.
        """
        return self._tree_feature_importances_matrix().mean(axis=0)

    @property
    def std_feature_importance_(self) -> np.ndarray:
        """Per-logical-feature standard deviation of importances across trees.

        Population std (``ddof=0``) over base estimators; aligned with
        :attr:`mean_feature_importances_`. Available after :meth:`fit` unless
        refined with :func:`~sgtlearn.tao.TAO_refine`.
        """
        return self._tree_feature_importances_matrix().std(axis=0)

    def _check_predict_X(self, X: np.ndarray) -> np.ndarray:
        return _validate_predict_X(self, X, attributes=("estimators_",))

    def _predict_n_jobs(self, n_samples: int) -> int:
        if len(self.estimators_) <= 1 or n_samples < 256:
            return 1
        n_jobs_req = 1 if self.n_jobs is None else self.n_jobs
        return min(effective_n_jobs(n_jobs_req), len(self.estimators_))


__all__ = ["RandomSGForest", "_n_samples_bootstrap"]
