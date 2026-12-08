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
        max_depth=4,
        lambda_=0.0,
        alpha_=0.0,
        max_order=1,
        time_limit=300.0,
        max_iter=-1,
        n_candidates_list=None,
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
            raise ValueError(
                "inner_discretizer must be 'multivariate' or 'univariate'"
            )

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
        if not regression:
            self.classes_ = classes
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
        """Return the depth of the incumbent tree."""
        check_is_fitted(self)
        return self._engine_.depth

    def get_n_leaves(self):
        """Return the number of leaves in the incumbent tree."""
        check_is_fitted(self)
        return self._engine_.n_leaves

    def is_solved(self):
        """Return whether the incumbent is certified over the generated candidates."""
        check_is_fitted(self)
        return self._engine_.solved

    @property
    def root_primal(self):
        """Return the incumbent's regularized training objective."""
        check_is_fitted(self)
        return self._engine_.primal / self.n_samples_

    @property
    def root_dual(self):
        """Return the current lower bound on the regularized training objective."""
        check_is_fitted(self)
        return self._engine_.dual / self.n_samples_

    def export_tree(self):
        """Return a list of node dictionaries in preorder."""
        check_is_fitted(self)
        return self._engine_.export_tree()

    def tree_export(self) -> dict:
        """Return a tree dictionary compatible with SGT export and plotting."""
        check_is_fitted(self)
        return self._engine_.tree_export()


class LiteratiClassifier(ClassifierMixin, _BaseLiterati):
    """Fit an anytime shape-generalized tree using misclassification rate.

    Each split costs `lambda_` plus `alpha_` per change point beyond the
    first. `max_depth` bounds tree depth, and `max_order` bounds the number
    of change points per split. `n_candidates_list` sets the adaptive CART
    candidate budget from the root down, or uses one budget at every level
    when given an integer. The default budget is at least 16 per level.

    `time_limit` is the search time in seconds. `max_iter=-1` removes the
    expansion limit. `memory_limit` is peak RSS in MiB and is disabled for
    nonpositive values. `n_jobs=-1` uses all available threads.
    `inner_discretizer` selects `"multivariate"` (joint best-first CART across
    features, default) or `"univariate"` (independent per-feature 1D CART).
    `history_` records iteration, lower bound, incumbent objective and
    elapsed search time. Bounds apply to the adaptive candidate space.
    """

    def fit(self, X, y):
        """Fit the classifier to finite numeric features and class labels."""
        return self._fit(X, y, regression=False)

    def predict(self, X):
        """Predict class labels."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float64, order="C")
        encoded = self._engine_.predict_class_indices(X, False)
        return self.classes_[encoded]

    def export_tree(self):
        """Return nodes with predictions in the original class label space."""
        nodes = super().export_tree()
        labels = self.classes_.tolist()
        for node in nodes:
            node["pred_class"] = labels[node["pred_class"]]
        return nodes


class LiteratiRegressor(RegressorMixin, _BaseLiterati):
    """Fit an anytime shape-generalized tree using mean squared error.

    Leaves predict the mean of their training targets. CART generates
    candidate change points by variance reduction. Search parameters and
    diagnostics match those of :class:`LiteratiClassifier`.
    """

    def fit(self, X, y):
        """Fit the regressor to finite numeric features and targets."""
        return self._fit(X, y, regression=True)

    def predict(self, X):
        """Predict numeric targets."""
        return self._predict(X)
