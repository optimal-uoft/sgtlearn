"""Scikit-learn estimators for the native Literati solver."""

from numbers import Integral, Real

import numpy as np
from _literati import LeafEngine
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


class _BaseLiterati(BaseEstimator):
    def __init__(
        self,
        max_depth=5,
        lambda_=1e-6,
        alpha_=1e-6,
        max_order=2,
        time_limit=300.0,
        max_iter=-1,
        n_candidates_list=(8, 8),
        use_cache=True,
        memory_limit=-1.0,
        n_jobs=-1,
        inner_discretizer="multivariate",
    ):
        self.max_depth = max_depth
        self.lambda_ = lambda_
        self.alpha_ = alpha_
        self.max_order = max_order
        self.time_limit = time_limit
        self.max_iter = max_iter
        self.n_candidates_list = n_candidates_list
        self.use_cache = use_cache
        self.memory_limit = memory_limit
        self.n_jobs = n_jobs
        self.inner_discretizer = inner_discretizer

    def _candidate_counts(self):
        values = self.n_candidates_list
        levels = max(self.max_depth, 1)
        if values is None:
            values = 16
        if isinstance(values, Integral):
            values = [values] * levels
        else:
            try:
                values = list(values)
            except TypeError as exc:
                raise ValueError(
                    "n_candidates_list must be an integer or a sequence"
                ) from exc
        if not values or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value < 1
            for value in values
        ):
            raise ValueError("n_candidates_list must contain positive integers")
        schedule = [max(int(value), self.max_order) for value in values[:levels]]
        return schedule + [self.max_order] * (levels - len(schedule))

    def _validate_search_params(self):
        for name, minimum in (("max_depth", 0), ("max_order", 1), ("max_iter", -1)):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("lambda_", "alpha_", "time_limit", "memory_limit"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite real number")
        if self.lambda_ < 0 or self.alpha_ < 0 or self.time_limit <= 0:
            raise ValueError(
                "lambda_ and alpha_ must be nonnegative and time_limit positive"
            )
        if not isinstance(self.use_cache, bool):
            raise TypeError("use_cache must be a Boolean")
        if self.n_jobs is not None and (
            isinstance(self.n_jobs, bool)
            or not isinstance(self.n_jobs, Integral)
            or self.n_jobs < -1
            or self.n_jobs == 0
        ):
            raise ValueError("n_jobs must be None, -1, or a positive integer")
        if self.inner_discretizer not in ("multivariate", "univariate"):
            raise ValueError("inner_discretizer must be 'multivariate' or 'univariate'")

    def _fit(self, X, y, *, regression):
        self._validate_search_params()
        candidates = self._candidate_counts()
        X, y = validate_data(
            self, X, y, dtype=np.float64, order="C", y_numeric=regression
        )
        if not regression:
            check_classification_targets(y)
            classes, y = np.unique(y, return_inverse=True)
        targets = np.ascontiguousarray(y, dtype=np.float64)
        feature_names = getattr(
            self, "feature_names_in_", [f"f{i}" for i in range(self.n_features_in_)]
        )
        n_samples = X.shape[0]
        memory_bytes = -1
        if self.memory_limit > 0:
            memory_mib = min(float(self.memory_limit), 2**43)
            memory_bytes = max(1, min(int(memory_mib * 2**20), 2**63 - 1))
        engine = LeafEngine()
        engine.fit(
            X,
            targets,
            regression,
            int(self.max_depth),
            float(self.lambda_) * n_samples,
            float(self.alpha_) * n_samples,
            int(self.max_order),
            candidates,
            float(self.time_limit),
            self.use_cache,
            int(self.max_iter),
            False,
            memory_bytes,
            list(feature_names),
            1 if self.n_jobs is None else int(self.n_jobs),
            self.inner_discretizer == "univariate",
        )
        self.n_samples_ = n_samples
        self.n_outputs_ = 1
        if not regression:
            self.classes_ = classes
            self.n_classes_ = len(classes)
        history = engine.history_array
        history[:, 1:3] /= n_samples
        self.history_ = history
        self.iterations_run_ = engine.iterations_run
        self.fit_time_ = engine.fit_time
        self.terminated_by_memory_ = engine.terminated_by_memory
        self._engine_ = engine
        return self

    def __sklearn_is_fitted__(self):
        return hasattr(self, "_engine_")

    def _predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64, order="C")
        return self._engine_.predict(X, False)

    def get_depth(self):
        """Return the depth of the incumbent tree.

        Returns
        -------
        int
            Maximum depth of the fitted tree.
        """
        check_is_fitted(self)
        return self._engine_.depth

    def get_n_leaves(self):
        """Return the number of leaves in the incumbent tree.

        Returns
        -------
        int
            Leaf count of the fitted tree.
        """
        check_is_fitted(self)
        return self._engine_.n_leaves

    def is_solved(self):
        """Return whether the incumbent is certified optimal over generated candidates.

        Returns
        -------
        bool
            ``True`` when the root primal and dual bounds match over the
            adaptive candidate space.
        """
        check_is_fitted(self)
        return self._engine_.solved

    @property
    def root_primal(self):
        """float: Incumbent regularized training objective (normalized per sample)."""
        check_is_fitted(self)
        return self._engine_.primal / self.n_samples_

    @property
    def root_dual(self):
        """float: Current lower bound on the regularized training objective (per sample)."""
        check_is_fitted(self)
        return self._engine_.dual / self.n_samples_

    def export_tree(self):
        """Return a list of node dictionaries in preorder.

        Returns
        -------
        list of dict
            Preorder node dictionaries describing the incumbent tree.
        """
        check_is_fitted(self)
        return self._engine_.export_tree()

    def tree_export(self) -> dict:
        """Return a tree dictionary compatible with SGT export and plotting.

        Returns
        -------
        dict
            Tree representation accepted by :func:`~sgtlearn.plot_tree`,
            :func:`~sgtlearn.export_text`, and :func:`~sgtlearn.export_graphviz`.
        """
        check_is_fitted(self)
        return self._engine_.tree_export()


class LiteratiClassifier(ClassifierMixin, _BaseLiterati):
    """Anytime optimal shape-generalized tree classifier using misclassification rate.

    Uses AO* best-first search over adaptive CART candidate splits. Each split
    incurs a per-sample penalty of ``lambda_``, plus ``alpha_`` for each change
    point beyond the first when ``max_order > 1``.

    Parameters
    ----------
    max_depth : int, default=5
        Maximum depth of the tree.
    lambda_ : float, default=1e-6
        Nonnegative per-split complexity penalty, normalized per sample.
    alpha_ : float, default=1e-6
        Nonnegative penalty per extra change point beyond the first
        (active when ``max_order > 1``), normalized per sample.
    max_order : int, default=2
        Maximum number of change points per split (``>= 1``).
    time_limit : float, default=300.0
        Search time budget in seconds (must be positive).
    max_iter : int, default=-1
        Maximum AO* node expansions. ``-1`` removes the expansion limit.
    n_candidates_list : int or sequence of int, default=(8, 8)
        Adaptive CART candidate budget per depth level from the root down, or
        a single integer reused at every level. ``None`` falls back to ``16``
        per level; shorter sequences pad deeper levels with ``max_order``.
    use_cache : bool, default=True
        Whether to cache solved subproblems during AO* search.
    memory_limit : float, default=-1.0
        Peak RSS memory limit in MiB. Nonpositive values disable the limit.
    n_jobs : int or None, default=-1
        Number of worker threads. ``-1`` uses all available threads; ``None``
        runs single-threaded.
    inner_discretizer : {"multivariate", "univariate"}, default="multivariate"
        Candidate threshold generator: ``"multivariate"`` runs joint best-first
        CART across all features; ``"univariate"`` runs independent 1D CART per
        feature.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Unique class labels observed during ``fit``.
    n_classes_ : int
        Number of classes observed during ``fit``.
    n_outputs_ : int
        Number of outputs (always ``1``).
    n_samples_ : int
        Number of training samples.
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray of shape (n_features,)
        Feature names seen during ``fit`` (defined only when ``X`` has string
        feature names).
    history_ : ndarray of shape (n_records, 4)
        Search trace with columns ``(iteration, dual_bound, primal_objective,
        elapsed_seconds)``. Objectives are normalized per sample.
    iterations_run_ : int
        Total AO* iterations completed.
    fit_time_ : float
        Wall-clock search time in seconds.
    terminated_by_memory_ : bool
        ``True`` if search stopped because ``memory_limit`` was reached.

    Notes
    -----
    Optimality bounds (:attr:`root_primal`, :attr:`root_dual`, and
    :meth:`is_solved`) apply to the adaptive candidate space generated by CART.

    See Also
    --------
    LiteratiRegressor : Anytime optimal shape-generalized tree regressor.
    sgtlearn.SGTClassifier : Greedy ShapeCART classifier.
    sgtlearn.plot_tree : Plot fitted ShapeCART or Literati trees.
    """

    def fit(self, X, y):
        """Fit the classifier to finite numeric features and class labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric training feature matrix.
        y : array-like of shape (n_samples,)
            Target class labels.

        Returns
        -------
        self : LiteratiClassifier
            Fitted estimator.
        """
        return self._fit(X, y, regression=False)

    def predict(self, X):
        """Predict class labels for samples in ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric feature matrix.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels in the original label space.
        """
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64, order="C")
        encoded = self._engine_.predict_class_indices(X, False)
        return self.classes_[encoded]

    def predict_proba(self, X):
        """Predict class probabilities for samples in ``X``.

        The predicted class probability is the fraction of training samples of
        each class in the leaf reached by each sample, aligned with
        :attr:`classes_`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric feature matrix.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            Class probabilities in the order of :attr:`classes_`.
        """
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64, order="C")
        return self._engine_.predict_proba(X, False)

    def predict_log_proba(self, X):
        """Predict class log-probabilities for samples in ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric feature matrix.

        Returns
        -------
        log_proba : ndarray of shape (n_samples, n_classes)
            Class log-probabilities in the order of :attr:`classes_`.
        """
        return np.log(self.predict_proba(X))

    def export_tree(self):
        """Return preorder node dictionaries with original class labels.

        Returns
        -------
        list of dict
            Preorder node dictionaries with ``pred_class`` mapped back to
            :attr:`classes_`.
        """
        nodes = super().export_tree()
        labels = self.classes_.tolist()
        for node in nodes:
            node["pred_class"] = labels[node["pred_class"]]
        return nodes


class LiteratiRegressor(RegressorMixin, _BaseLiterati):
    """Anytime optimal shape-generalized tree regressor using mean squared error.

    Uses AO* best-first search over adaptive CART candidate splits generated by
    variance reduction. Leaves predict the mean of their training targets.

    Parameters
    ----------
    max_depth : int, default=5
        Maximum depth of the tree.
    lambda_ : float, default=1e-6
        Nonnegative per-split complexity penalty, normalized per sample.
    alpha_ : float, default=1e-6
        Nonnegative penalty per extra change point beyond the first
        (active when ``max_order > 1``), normalized per sample.
    max_order : int, default=2
        Maximum number of change points per split (``>= 1``).
    time_limit : float, default=300.0
        Search time budget in seconds (must be positive).
    max_iter : int, default=-1
        Maximum AO* node expansions. ``-1`` removes the expansion limit.
    n_candidates_list : int or sequence of int, default=(8, 8)
        Adaptive CART candidate budget per depth level from the root down, or
        a single integer reused at every level. ``None`` falls back to ``16``
        per level; shorter sequences pad deeper levels with ``max_order``.
    use_cache : bool, default=True
        Whether to cache solved subproblems during AO* search.
    memory_limit : float, default=-1.0
        Peak RSS memory limit in MiB. Nonpositive values disable the limit.
    n_jobs : int or None, default=-1
        Number of worker threads. ``-1`` uses all available threads; ``None``
        runs single-threaded.
    inner_discretizer : {"multivariate", "univariate"}, default="multivariate"
        Candidate threshold generator: ``"multivariate"`` runs joint best-first
        CART across all features; ``"univariate"`` runs independent 1D CART per
        feature.

    Attributes
    ----------
    n_outputs_ : int
        Number of outputs (always ``1``).
    n_samples_ : int
        Number of training samples.
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray of shape (n_features,)
        Feature names seen during ``fit`` (defined only when ``X`` has string
        feature names).
    history_ : ndarray of shape (n_records, 4)
        Search trace with columns ``(iteration, dual_bound, primal_objective,
        elapsed_seconds)``. Objectives are normalized per sample.
    iterations_run_ : int
        Total AO* iterations completed.
    fit_time_ : float
        Wall-clock search time in seconds.
    terminated_by_memory_ : bool
        ``True`` if search stopped because ``memory_limit`` was reached.

    Notes
    -----
    Optimality bounds (:attr:`root_primal`, :attr:`root_dual`, and
    :meth:`is_solved`) apply to the adaptive candidate space generated by CART.

    See Also
    --------
    LiteratiClassifier : Anytime optimal shape-generalized tree classifier.
    sgtlearn.SGTRegressor : Greedy ShapeCART regressor.
    sgtlearn.plot_tree : Plot fitted ShapeCART or Literati trees.
    """

    def fit(self, X, y):
        """Fit the regressor to finite numeric features and targets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric training feature matrix.
        y : array-like of shape (n_samples,)
            Numeric target values.

        Returns
        -------
        self : LiteratiRegressor
            Fitted estimator.
        """
        return self._fit(X, y, regression=True)

    def predict(self, X):
        """Predict numeric targets for samples in ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric feature matrix.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted target values.
        """
        return self._predict(X)
