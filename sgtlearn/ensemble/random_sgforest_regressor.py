"""Bootstrap ensemble of :class:`sgtlearn.base.SGTRegressor` estimators."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import RegressorMixin

from sgtlearn._multioutput import as_native_float32, squeeze_outputs
from sgtlearn._weights import normalize_sample_weight
from sgtlearn.base import SGTRegressor, _as_native_X, _check_regression_X_y
from sgtlearn.ensemble._random_sgforest import RandomSGForest


def _accumulate_reg_chunk(
    estimators: Sequence[SGTRegressor], X32: np.ndarray, n_outputs: int
) -> np.ndarray:
    acc = np.zeros((X32.shape[0], n_outputs), dtype=np.float64)
    for est in estimators:
        acc += est._predict_native_2d(X32)
    return acc


class RandomSGForestRegressor(RegressorMixin, RandomSGForest):
    """Random forest of Shape Generalized Trees for regression.

    Bootstrap ensemble of :class:`sgtlearn.SGTRegressor` base estimators.
    Prediction semantics match :class:`sklearn.ensemble.RandomForestRegressor`:
    :meth:`predict` returns the mean of the per-tree :meth:`predict` outputs.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees in the forest.
    criterion : {"squared_error", "mse", "absolute_error", "mae"}, default="squared_error"
        Loss forwarded to each base tree, which uses it for its inner
        shape-function trees and outer splits. With ``"absolute_error"`` /
        ``"mae"``, coordinate descent is disabled unless
        ``SGTLEARN_MAE_CD=1`` is set; while it is disabled, :meth:`fit` warns
        once.
    num_partitions : int, default=2
        Maximum number of children per outer split (a split may have fewer).
        See :class:`sgtlearn.SGTRegressor`.
    max_depth, max_leaf_nodes, min_samples_leaf, min_impurity_decrease : \
        see :class:`sgtlearn.SGTRegressor`
        Outer-tree stopping criteria forwarded to each base estimator.
    inner_max_depth, inner_max_leaf_nodes, inner_min_samples_leaf, \
    inner_min_impurity_decrease, inner_discretizer : see :class:`sgtlearn.SGTRegressor`
        Inner-tree (shape function) controls forwarded to each base estimator.
    coordinate_descent_max_iters, coordinate_descent_patience : \
        see :class:`sgtlearn.SGTRegressor`
        Coordinate-descent controls forwarded to each base estimator.
    max_features : int, float, {"sqrt", "log2"} or None, default=1.0
        Per-split feature subsampling for each base tree. Defaults to
        ``1.0``, matching ``RandomForestRegressor``. See
        :class:`sgtlearn.SGTRegressor` for the full semantics.
    pairwise_candidates : int or float, default=0
        Maximum retained feature pairs fitted per node. An integer is an
        absolute limit; a float resolves to ``ceil(value * n_logical_features)``.
        Zero (default) disables bivariate splits. ``0.5`` is the recommended
        opt-in starting point from the single-tree default-selection study;
        forest performance was not benchmarked.
    pairwise_penalty : float, default=0.0
        Constant nonnegative cost subtracted from a fitted pair's total
        sample-weighted, output-averaged impurity improvement.
    branching_penalty : float, default=0.0
        Constant cost per additional occupied child beyond two.
    tao_n_runs : int, default=0
        Maximum number of bottom-up TAO sweeps run on each base tree at the
        end of its ``fit`` (stopping early once a sweep changes nothing), on
        that tree's bootstrap sample (or the full training set when
        ``bootstrap=False``). ``0`` disables TAO; any positive value makes
        :attr:`mean_feature_importances_` and :attr:`std_feature_importance_`
        unavailable.
    tao_lambda : float, default=0.0001
        Per-sample complexity rate for TAO: at each internal node, a
        non-constant routing rule must beat the constant dummy rule by more
        than ``tao_lambda`` times the node's sample count, in weighted reward
        units. See :func:`~sgtlearn.tao.TAO_refine`.
    tao_pair_scale : float, default=2.0
        Multiplier applied to ``tao_lambda`` for pair routers during TAO.
    bootstrap : bool, default=True
        If ``True``, each tree is fit on a bootstrap resample (with
        replacement) of the training set. If ``False``, every tree is fit on
        the full training set — diversity then comes only from
        ``random_state`` and ``max_features``.
    max_samples : int or float, optional
        Size of each bootstrap sample. ``int`` gives an absolute count;
        ``float`` in ``(0, 1]`` gives a fraction of ``n_samples``. ``None``
        (default) uses ``n_samples``. Only valid when ``bootstrap=True``.
    random_state : int, RandomState, optional
        Controls bootstrap resampling and the per-tree seeds.
    n_jobs : int, optional
        Number of joblib workers used to fit trees. ``None`` means one job
        (sequential); ``-1`` uses all processors. Joblib's threading backend
        is used.
    verbose : int, default=0
        Verbosity of the joblib ``Parallel`` driver.

    Attributes
    ----------
    estimators_ : list of SGTRegressor
        The collection of fitted base estimators.
    n_features_in_ : int
        Number of features seen during :meth:`fit`.
    n_outputs_ : int
        Number of target columns (``1`` for a 1-D ``y``).
    feature_names_in_ : ndarray of shape (n_features,) or None
        Column names, converted to ``str``, of an ``X`` with a ``columns``
        attribute (e.g. a pandas ``DataFrame``) seen during :meth:`fit`;
        ``None`` otherwise.
    mean_feature_importances_ : ndarray of shape (n_logical_features,)
        Mean of per-tree :attr:`~sgtlearn.SGTRegressor.feature_importances_`,
        aligned with :attr:`processed_features_`. Accessing it raises
        ``AttributeError`` if any base tree was TAO-refined. Ordinary fitting
        leaves TAO disabled and makes this attribute available.
    std_feature_importance_ : ndarray of shape (n_logical_features,)
        Population standard deviation of per-tree importances across the
        forest (same alignment and TAO restriction as
        :attr:`mean_feature_importances_`).
    processed_features_ : ProcessedFeatures
        Logical features resolved once and shared by every base tree.

    See Also
    --------
    sgtlearn.SGTRegressor : Single-tree base estimator.
    sgtlearn.RandomSGForestClassifier : Classification counterpart.
    sklearn.ensemble.RandomForestRegressor : Standard CART forest with the
        same prediction semantics.

    Examples
    --------
    >>> from sklearn.datasets import make_regression
    >>> from sgtlearn.ensemble import RandomSGForestRegressor
    >>> X, y = make_regression(n_samples=500, random_state=0)
    >>> reg = RandomSGForestRegressor(n_estimators=20, random_state=0).fit(X, y)
    >>> reg.predict(X[:5]).shape
    (5,)
    """

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        criterion: str = "squared_error",
        num_partitions: int = 2,
        max_depth: int | None = 4,
        max_leaf_nodes: int | None = None,
        min_samples_leaf: int = 4,
        min_impurity_decrease: float = 1.0,
        inner_max_depth: int | None = None,
        inner_max_leaf_nodes: int = 32,
        inner_min_samples_leaf: int = 13,
        inner_min_impurity_decrease: float = 0.01,
        inner_discretizer: Literal["univariate", "multivariate"] = "multivariate",
        coordinate_descent_max_iters: int = 10,
        coordinate_descent_patience: int = 5,
        max_features: float | str | None = 1.0,
        bootstrap: bool = True,
        max_samples: float | None = None,
        random_state: int | np.random.RandomState | None = None,
        pairwise_candidates: float = 0,
        pairwise_penalty: float = 0.0,
        branching_penalty: float = 0.0,
        tao_n_runs: int = 0,
        tao_lambda: float = 0.0001,
        tao_pair_scale: float = 2.0,
        n_jobs: int | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            criterion=criterion,
            num_partitions=num_partitions,
            max_depth=max_depth,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            min_impurity_decrease=min_impurity_decrease,
            inner_max_depth=inner_max_depth,
            inner_max_leaf_nodes=inner_max_leaf_nodes,
            inner_min_samples_leaf=inner_min_samples_leaf,
            inner_min_impurity_decrease=inner_min_impurity_decrease,
            inner_discretizer=inner_discretizer,
            coordinate_descent_max_iters=coordinate_descent_max_iters,
            coordinate_descent_patience=coordinate_descent_patience,
            max_features=max_features,
            bootstrap=bootstrap,
            max_samples=max_samples,
            random_state=random_state,
            pairwise_candidates=pairwise_candidates,
            pairwise_penalty=pairwise_penalty,
            branching_penalty=branching_penalty,
            tao_n_runs=tao_n_runs,
            tao_lambda=tao_lambda,
            tao_pair_scale=tao_pair_scale,
            n_jobs=n_jobs,
            verbose=verbose,
        )

    def _check_X_y(
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        X, y = _check_regression_X_y(X, y)
        as_native_float32(y, "y")  # Validate without rounding before target scaling.
        return (
            _as_native_X(X),
            np.ascontiguousarray(y, dtype=np.float64),
            normalize_sample_weight(sample_weight, X.shape[0]),
        )

    def _make_tree(self, tree_seed: int, tree_kw: dict[str, Any]) -> SGTRegressor:
        return SGTRegressor(**tree_kw, random_state=tree_seed)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the mean of the per-tree predictions.

        Returns shape ``(n_samples,)`` for a single output and
        ``(n_samples, n_outputs)`` for multi-output ``y``.
        """
        X32 = self._check_predict_X(X)
        n_outputs = self.n_outputs_
        n_jobs = self._predict_n_jobs(X32.shape[0])
        if n_jobs == 1:
            acc = _accumulate_reg_chunk(self.estimators_, X32, n_outputs)
        else:
            chunks = [self.estimators_[i::n_jobs] for i in range(n_jobs)]
            parts = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_accumulate_reg_chunk)(chunk, X32, n_outputs)
                for chunk in chunks
            )
            acc = parts[0]
            for part in parts[1:]:
                acc += part
        acc /= float(len(self.estimators_))
        return squeeze_outputs(acc, n_outputs)


__all__ = ["RandomSGForestRegressor"]
