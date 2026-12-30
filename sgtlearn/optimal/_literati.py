"""Scikit-learn estimators for the native Literati solver."""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
from _literati import LeafEngine
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from sgtlearn._multioutput import (
    as_output_matrix,
    encode_classification_targets,
    native_y_array,
    unwrap_classifier_public_attrs,
)
from sgtlearn.base import (
    _pack_native_y_probs,
    _restore_on_error,
    _validate_y_probs_outputs,
)

_CLF_CRITERIA: dict[str, str] = {
    "misclassification": "misclassification",
    "accuracy": "misclassification",
    "entropy": "log_loss",
    "log_loss": "log_loss",
    "cross_entropy": "log_loss",
    "brier": "brier",
    "brier_score": "brier",
}


def _resolve_clf_criterion(criterion) -> str:
    if not isinstance(criterion, str) or criterion not in _CLF_CRITERIA:
        supported = ", ".join(repr(k) for k in _CLF_CRITERIA)
        raise ValueError(
            f"criterion must be one of {supported}; got {criterion!r}"
        )
    return _CLF_CRITERIA[criterion]


def _brier_layout(
    n_classes_list: list[int],
) -> list[tuple[int, int, int, float, bool]]:
    """Return slice metadata for Brier collinear binary reduction.

    For binary outputs (``K_o == 2``), ``y_0 = 1 - y_1`` identically, so only
    column ``1`` is passed to the squared-error engine. Multi-class outputs
    (``K_o >= 3``) keep all ``K_o`` columns; single-class outputs (``K_o == 1``)
    keep their constant column. Each output ``o`` is scaled so that its weight
    in the average MSE across reduced columns is exactly ``1 / M``.
    """
    n_outputs = len(n_classes_list)
    widths = [1 if k == 2 else k for k in n_classes_list]
    red_total_k = sum(widths)
    slices: list[tuple[int, int, int, float, bool]] = []
    start = 0
    for k_o, width in zip(n_classes_list, widths):
        denom = n_outputs * width
        scale = 1.0 if red_total_k == denom else float(np.sqrt(red_total_k / denom))
        slices.append((start, start + width, k_o, scale, k_o == 2))
        start += width
    return slices


def _safe_log_proba(proba: np.ndarray) -> np.ndarray:
    """Compute ``np.log(proba)``, clamping tiny negative rounding noise only if present."""
    if proba.size and float(proba.min()) < 0.0:
        return np.log(np.maximum(proba, 0.0))
    return np.log(proba)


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

    def _memory_bytes(self) -> int:
        if self.memory_limit > 0:
            memory_mib = min(float(self.memory_limit), 2**43)
            return max(1, min(int(memory_mib * 2**20), 2**63 - 1))
        return -1

    def _fit_engine(
        self,
        X: np.ndarray,
        targets: np.ndarray,
        *,
        regression: bool,
        criterion: str,
        n_classes_per_output: list[int],
        y_is_probs: bool,
        feature_names: list[str],
        candidates: list[int],
    ) -> LeafEngine:
        n_samples = X.shape[0]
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
            self._memory_bytes(),
            list(feature_names),
            1 if self.n_jobs is None else int(self.n_jobs),
            self.inner_discretizer == "univariate",
            criterion,
            list(n_classes_per_output),
            bool(y_is_probs),
        )
        return engine

    def _commit_engine_attrs(self, engine: LeafEngine, n_samples: int, n_outputs: int) -> None:
        history = engine.history_array
        history[:, 1:3] /= n_samples
        self.n_samples_ = n_samples
        self.n_outputs_ = n_outputs
        self.history_ = history
        self.iterations_run_ = engine.iterations_run
        self.fit_time_ = engine.fit_time
        self.terminated_by_memory_ = engine.terminated_by_memory
        self._engine_ = engine

    def _default_feature_names(self) -> list[str]:
        names_in = getattr(self, "feature_names_in_", None)
        if names_in is not None:
            return list(names_in)
        return [f"f{i}" for i in range(self.n_features_in_)]

    def __sklearn_is_fitted__(self):
        return hasattr(self, "_engine_")

    def _validate_predict_X(self, X) -> np.ndarray:
        check_is_fitted(self)
        return validate_data(
            self,
            X,
            reset=False,
            accept_sparse=False,
            dtype=np.float64,
            order="C",
            ensure_all_finite=True,
        )

    def _predict(self, X):
        return self._engine_.predict(self._validate_predict_X(X), False)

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
    """Anytime optimal shape-generalized tree classifier.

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
    criterion : {"misclassification", "accuracy", "entropy", "log_loss", \
            "cross_entropy", "brier", "brier_score"}, default="misclassification"
        Splitting and leaf loss criterion:

        - ``"misclassification"`` (alias ``"accuracy"``): average
          misclassification rate across outputs (hard labels only).
        - ``"log_loss"`` (aliases ``"entropy"``, ``"cross_entropy"``):
          average natural-log cross-entropy across outputs. Supports both hard
          labels ``y`` and soft probability targets ``y_probs``.
        - ``"brier"`` (alias ``"brier_score"``): solves the equivalent
          multi-target squared-error regression objective over one-hot (or soft
          ``y_probs``) columns, minimizing the output-averaged mean squared
          error across class columns:
          ``(1 / M) * sum_o (1 / K_o) * sum_c (p_oc - y_oc) ** 2``.
          For a single binary output (``M == 1``, ``K_0 == 2``), this equals
          :func:`sklearn.metrics.brier_score_loss`. Binary outputs drop the
          redundant complementary column (``y_0 = 1 - y_1``) before fitting
          and reconstruct ``[1 - p_1, p_1]`` at prediction and export time.
          When reduced column counts differ across outputs, output ``o``'s
          columns are scaled so every output has equal weight ``1 / M``, then
          unscaled for predictions and tree exports. Supports both hard labels
          ``y`` and soft ``y_probs``.

        ``"f1"`` is not currently supported.

    Attributes
    ----------
    classes_ : ndarray or list of ndarray
        Unique class labels observed during ``fit``. A 1-D array for single
        output, or a list of per-output arrays for multi-output targets. For
        ``y_probs``, defaults to ``np.arange(n_classes)`` per output.
    n_classes_ : int or list of int
        Number of classes observed during ``fit`` (scalar for single output,
        list for multi-output).
    n_outputs_ : int
        Number of target outputs.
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
        criterion="misclassification",
    ):
        super().__init__(
            max_depth=max_depth,
            lambda_=lambda_,
            alpha_=alpha_,
            max_order=max_order,
            time_limit=time_limit,
            max_iter=max_iter,
            n_candidates_list=n_candidates_list,
            use_cache=use_cache,
            memory_limit=memory_limit,
            n_jobs=n_jobs,
            inner_discretizer=inner_discretizer,
        )
        self.criterion = criterion

    def _validate_search_params(self) -> str:
        super()._validate_search_params()
        return _resolve_clf_criterion(self.criterion)

    def fit(self, X, y=None, *, y_probs=None):
        """Fit the classifier to finite numeric features and hard or soft targets.

        Exactly one of ``y`` or ``y_probs`` must be provided.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric training feature matrix.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs), optional
            Target class labels. Multi-output ``y`` trains one joint tree with
            loss averaged across outputs. Must be ``None`` when ``y_probs`` is
            provided.
        y_probs : array-like of shape (n_samples, n_classes) or sequence of \
                such arrays, optional
            Soft target probability matrices (one 2-D array per output for
            multi-output targets). Rows must be finite, non-negative, have at
            least two classes, and sum to ``1``. Requires a probabilistic
            criterion (``"entropy"``, ``"log_loss"``, ``"cross_entropy"``,
            ``"brier"``, or ``"brier_score"``). Must be ``None`` when ``y`` is
            provided.

        Returns
        -------
        self : LiteratiClassifier
            Fitted estimator.
        """
        if (y is None) == (y_probs is None):
            if y is None:
                raise ValueError(
                    "LiteratiClassifier requires y to be passed, but the "
                    "target y is None (pass either y or y_probs)."
                )
            raise ValueError("Specify exactly one of y or y_probs, not both.")

        with _restore_on_error(self):
            canonical_criterion = self._validate_search_params()
            candidates = self._candidate_counts()
            use_probs = y_probs is not None

            if use_probs:
                if canonical_criterion == "misclassification":
                    raise ValueError(
                        "y_probs requires a probabilistic criterion "
                        "('entropy', 'log_loss', 'cross_entropy', 'brier', or "
                        f"'brier_score'); got criterion={self.criterion!r}."
                    )
                X_arr = validate_data(
                    self,
                    X,
                    accept_sparse=False,
                    dtype=np.float64,
                    order="C",
                    ensure_all_finite=True,
                )
                n_samples = X_arr.shape[0]
                probs_list = _validate_y_probs_outputs(
                    y_probs, n_samples, estimator_name="LiteratiClassifier"
                )
                n_outputs = len(probs_list)
                n_classes_list = [int(p.shape[1]) for p in probs_list]
                classes_list = [np.arange(k, dtype=np.int64) for k in n_classes_list]
                encoders = [None] * n_outputs
                y_enc = None
            else:
                X_arr, y_out = validate_data(
                    self,
                    X,
                    y,
                    accept_sparse=False,
                    dtype=np.float64,
                    order="C",
                    ensure_all_finite=True,
                    multi_output=True,
                )
                n_samples = X_arr.shape[0]
                y2, n_outputs = as_output_matrix(y_out)
                for o in range(n_outputs):
                    check_classification_targets(y2[:, o])
                y_enc, encoders, classes_list, n_classes_list = (
                    encode_classification_targets(y2)
                )
                probs_list = None

            _, classes_pub, n_classes_pub = unwrap_classifier_public_attrs(
                encoders, classes_list, n_classes_list, n_outputs
            )
            feature_names = self._default_feature_names()

            slices: list[tuple[int, int, int, float, bool]] | None = None
            if canonical_criterion == "brier":
                slices = _brier_layout(n_classes_list)
                scaled_blocks: list[np.ndarray] = []
                row_idx = None if use_probs else np.arange(n_samples)
                for o, (_start, _stop, k_o, scale, is_bin) in enumerate(slices):
                    if use_probs:
                        assert probs_list is not None
                        block = probs_list[o][:, 1:2] if is_bin else probs_list[o]
                    elif is_bin:
                        assert y_enc is not None
                        block = (y_enc[:, o] == 1).astype(np.float64).reshape(-1, 1)
                    else:
                        assert y_enc is not None and row_idx is not None
                        block = np.zeros((n_samples, k_o), dtype=np.float64)
                        block[row_idx, y_enc[:, o]] = 1.0
                    scaled_blocks.append(block if scale == 1.0 else block * scale)
                targets = _pack_native_y_probs(scaled_blocks)
                engine_regression = True
                engine_criterion = "squared_error"
                native_n_classes: list[int] = []
                engine_y_is_probs = False
            elif use_probs:
                assert probs_list is not None
                targets = _pack_native_y_probs(probs_list)
                engine_regression = False
                engine_criterion = canonical_criterion
                native_n_classes = [int(k) for k in n_classes_list]
                engine_y_is_probs = True
            else:
                assert y_enc is not None
                targets = native_y_array(y_enc, dtype=np.float64)
                engine_regression = False
                engine_criterion = canonical_criterion
                native_n_classes = []
                engine_y_is_probs = False

            engine = self._fit_engine(
                X_arr,
                targets,
                regression=engine_regression,
                criterion=engine_criterion,
                n_classes_per_output=native_n_classes,
                y_is_probs=engine_y_is_probs,
                feature_names=feature_names,
                candidates=candidates,
            )
            if slices is not None:
                self._brier_slices_ = slices
            else:
                self.__dict__.pop("_brier_slices_", None)
            self.classes_ = classes_pub
            self.n_classes_ = n_classes_pub
            self._commit_engine_attrs(engine, n_samples, n_outputs)
        return self

    def _brier_predict_proba_validated(
        self, X: np.ndarray, slices: list[tuple[int, int, int, float, bool]]
    ):
        raw = np.asarray(self._engine_.predict(X, False), dtype=np.float64)
        if self.n_outputs_ == 1:
            if slices[0][2] == 2:
                p1 = raw.ravel() if raw.ndim > 1 else raw
                out = np.empty((p1.shape[0], 2), dtype=np.float64)
                out[:, 0] = 1.0 - p1
                out[:, 1] = p1
                return out
            if raw.ndim == 1:
                return raw.reshape(-1, 1)
            return raw
        if raw.ndim == 1:
            raw = raw.reshape(-1, 1)
        probas = []
        for start, stop, _k_o, scale, is_bin in slices:
            if is_bin:
                p1 = raw[:, start] if scale == 1.0 else raw[:, start] / scale
                p = np.empty((raw.shape[0], 2), dtype=np.float64)
                p[:, 0] = 1.0 - p1
                p[:, 1] = p1
                probas.append(p)
            elif scale == 1.0:
                probas.append(np.ascontiguousarray(raw[:, start:stop], dtype=np.float64))
            else:
                probas.append(raw[:, start:stop] / scale)
        return probas

    def predict(self, X):
        """Predict class labels for samples in ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric feature matrix.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,) or (n_samples, n_outputs)
            Predicted class labels in the original label space.
        """
        X_arr = self._validate_predict_X(X)
        slices = getattr(self, "_brier_slices_", None)
        if slices is not None:
            raw = np.asarray(self._engine_.predict(X_arr, False), dtype=np.float64)
            if self.n_outputs_ == 1:
                k_0 = slices[0][2]
                if k_0 == 2:
                    p1 = raw.ravel() if raw.ndim > 1 else raw
                    return self.classes_[(p1 > 0.5).astype(np.intp)]
                if k_0 == 1:
                    return np.full(
                        raw.shape[0], self.classes_[0], dtype=self.classes_.dtype
                    )
                return self.classes_[np.argmax(raw, axis=1)]
            if raw.ndim == 1:
                raw = raw.reshape(-1, 1)
            cols = []
            for o, (start, stop, k_o, scale, is_bin) in enumerate(slices):
                if is_bin:
                    idx = (raw[:, start] > 0.5 * scale).astype(np.intp)
                    cols.append(self.classes_[o][idx])
                elif k_o == 1:
                    cls_o = self.classes_[o]
                    cols.append(np.full(raw.shape[0], cls_o[0], dtype=cls_o.dtype))
                else:
                    cols.append(self.classes_[o][np.argmax(raw[:, start:stop], axis=1)])
            return np.column_stack(cols)
        encoded = np.asarray(
            self._engine_.predict_class_indices(X_arr, False), dtype=np.intp
        )
        if self.n_outputs_ == 1:
            return self.classes_[encoded.ravel()]
        return np.column_stack(
            [self.classes_[o][encoded[:, o]] for o in range(self.n_outputs_)]
        )

    def predict_proba(self, X):
        """Predict class probabilities for samples in ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric feature matrix.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes) or list of ndarray
            Class probabilities in the order of :attr:`classes_`. Returns a
            2-D array for single output, or a list of 2-D arrays (one per
            output) for multi-output targets.
        """
        X_arr = self._validate_predict_X(X)
        slices = getattr(self, "_brier_slices_", None)
        if slices is not None:
            return self._brier_predict_proba_validated(X_arr, slices)
        return self._engine_.predict_proba(X_arr, False)

    def predict_log_proba(self, X):
        """Predict class log-probabilities for samples in ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric feature matrix.

        Returns
        -------
        log_proba : ndarray of shape (n_samples, n_classes) or list of ndarray
            Class log-probabilities in the order of :attr:`classes_`. Returns a
            2-D array for single output, or a list of 2-D arrays (one per
            output) for multi-output targets.
        """
        proba = self.predict_proba(X)
        with np.errstate(divide="ignore"):
            if self.n_outputs_ == 1:
                return _safe_log_proba(proba)
            return [_safe_log_proba(p) for p in proba]

    def export_tree(self):
        """Return preorder node dictionaries with original class labels.

        Returns
        -------
        list of dict
            Preorder node dictionaries with ``pred_class`` mapped back to
            :attr:`classes_`.
        """
        check_is_fitted(self)
        slices = getattr(self, "_brier_slices_", None)
        if slices is not None:
            red_total_k = slices[-1][1]
            classes_list = [self.classes_] if self.n_outputs_ == 1 else self.classes_
            labels_per_output = [c.tolist() for c in classes_list]
            out_nodes = []
            for raw_node in self._engine_.export_tree():
                node = dict(raw_node)
                pred = node.pop("prediction", None)
                if pred is not None:
                    if red_total_k == 1:
                        _start, _stop, _k_o, scale, is_bin = slices[0]
                        idx = 1 if (is_bin and pred > 0.5 * scale) else 0
                        node["pred_class"] = labels_per_output[0][idx]
                    else:
                        mapped = []
                        for o, (start, stop, _k_o, scale, is_bin) in enumerate(slices):
                            if is_bin:
                                idx = 1 if pred[start] > 0.5 * scale else 0
                            else:
                                best_idx = 0
                                best_val = pred[start]
                                for c in range(start + 1, stop):
                                    val = pred[c]
                                    if val > best_val:
                                        best_val = val
                                        best_idx = c - start
                                idx = best_idx
                            mapped.append(labels_per_output[o][idx])
                        node["pred_class"] = (
                            mapped[0] if self.n_outputs_ == 1 else mapped
                        )
                out_nodes.append(node)
            return out_nodes

        nodes = self._engine_.export_tree()
        if self.n_outputs_ == 1:
            labels = self.classes_.tolist()
            for node in nodes:
                pred = node.get("pred_class")
                if pred is not None:
                    node["pred_class"] = labels[int(pred)]
        else:
            labels_per_output = [c.tolist() for c in self.classes_]
            for node in nodes:
                pred = node.get("pred_class")
                if pred is not None:
                    node["pred_class"] = [
                        labels_per_output[o][int(idx)]
                        for o, idx in enumerate(pred)
                    ]
        return nodes

    def tree_export(self) -> dict:
        """Return a tree dictionary compatible with SGT export and plotting.

        Returns
        -------
        dict
            Tree representation accepted by :func:`~sgtlearn.plot_tree`,
            :func:`~sgtlearn.export_text`, and :func:`~sgtlearn.export_graphviz`.
        """
        check_is_fitted(self)
        slices = getattr(self, "_brier_slices_", None)
        if slices is None:
            return self._engine_.tree_export()

        reg_tree = self._engine_.tree_export()
        n_classes_list = [s[2] for s in slices]
        red_total_k = slices[-1][1]

        nodes: list[dict] = []
        for raw_node in reg_tree["nodes"]:
            node = dict(raw_node)
            val = node.pop("value", None)
            if node["is_leaf"]:
                vals = [float(val)] if red_total_k == 1 else [float(v) for v in val]
                n_s = float(node["n_samples"])
                leaf_cc: list[list[float]] = []
                for start, stop, _k_o, scale, is_bin in slices:
                    if is_bin:
                        p1 = vals[start] / scale
                        leaf_cc.append([n_s * (1.0 - p1), n_s * p1])
                    else:
                        factor = n_s / scale
                        leaf_cc.append([vals[c] * factor for c in range(start, stop)])
                node["class_counts"] = leaf_cc
                node["bin_counts"] = []
            else:
                reg_bc = node.get("bin_counts") or []
                bin_totals = (
                    node.get("bin_sample_counts") or node.get("bin_weights") or []
                )
                clf_bc: list[list[list[float]]] = []
                for b, bin_out in enumerate(reg_bc):
                    n_b = float(bin_totals[b]) if b < len(bin_totals) else 0.0
                    out_rows: list[list[float]] = []
                    for start, stop, _k_o, scale, is_bin in slices:
                        if is_bin:
                            s1 = float(bin_out[start][0]) / scale
                            out_rows.append([n_b - s1, s1])
                        else:
                            out_rows.append(
                                [
                                    float(bin_out[c][0]) / scale
                                    for c in range(start, stop)
                                ]
                            )
                    clf_bc.append(out_rows)
                node["bin_counts"] = clf_bc
            nodes.append(node)

        nodes_by_id = {n["id"]: n for n in nodes}

        def _populate_counts(nid: int) -> list[list[float]]:
            node = nodes_by_id[nid]
            if node["is_leaf"]:
                return node["class_counts"]
            acc = [[0.0] * k for k in n_classes_list]
            for cid in node["children"]:
                child_cc = _populate_counts(cid)
                for o, k in enumerate(n_classes_list):
                    for c in range(k):
                        acc[o][c] += child_cc[o][c]
            node["class_counts"] = acc
            return acc

        root_index = reg_tree["root_index"]
        _populate_counts(root_index)

        return {
            "num_partitions": reg_tree["num_partitions"],
            "num_nodes": reg_tree["num_nodes"],
            "root_index": root_index,
            "num_outputs": self.n_outputs_,
            "criterion": "brier",
            "input_dtype": reg_tree.get("input_dtype", "float64"),
            "num_classes": list(n_classes_list),
            "classes_per_output": list(n_classes_list),
            "nodes": nodes,
        }


class LiteratiRegressor(RegressorMixin, _BaseLiterati):
    """Anytime optimal shape-generalized tree regressor using mean squared error.

    Uses AO* best-first search over adaptive CART candidate splits generated by
    variance reduction. Leaves predict the mean of their training targets. For
    multi-output ``y`` of shape ``(n_samples, n_outputs)``, the objective is
    the mean squared error averaged across outputs.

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
        Number of target outputs.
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
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Numeric target values.

        Returns
        -------
        self : LiteratiRegressor
            Fitted estimator.
        """
        with _restore_on_error(self):
            self._validate_search_params()
            candidates = self._candidate_counts()
            X_arr, y_out = validate_data(
                self,
                X,
                y,
                accept_sparse=False,
                dtype=np.float64,
                order="C",
                ensure_all_finite=True,
                y_numeric=True,
                multi_output=True,
            )
            y2, n_outputs = as_output_matrix(y_out)
            targets = native_y_array(y2, dtype=np.float64)
            feature_names = self._default_feature_names()
            engine = self._fit_engine(
                X_arr,
                targets,
                regression=True,
                criterion="squared_error",
                n_classes_per_output=[],
                y_is_probs=False,
                feature_names=feature_names,
                candidates=candidates,
            )
            self._commit_engine_attrs(engine, X_arr.shape[0], n_outputs)
        return self

    def predict(self, X):
        """Predict numeric targets for samples in ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric feature matrix.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,) or (n_samples, n_outputs)
            Predicted target values.
        """
        return self._predict(X)
