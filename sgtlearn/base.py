"""sklearn-style estimators backed by native Shape Generalized Tree code."""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from math import ceil, isfinite
from numbers import Integral, Real
from typing import Any, Literal

import numpy as np
from ShapeGeneralizedTrees import (
    ClassificationShapeGeneralizedTree,
    RegressionShapeGeneralizedTree,
)
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from sgtlearn._features import ProcessedFeatures, configure_feature_dict
from sgtlearn._multioutput import (
    as_native_float32,
    as_output_matrix,
    encode_classification_targets,
    native_y_array,
    unwrap_classifier_public_attrs,
)
from sgtlearn._weights import (
    apply_class_weight_to_probs,
    effective_sample_weight_classification,
    normalize_sample_weight,
)

__all__ = [
    "BaseShapeCART",
    "ProcessedFeatures",
    "SGTClassifier",
    "SGTRegressor",
    "configure_feature_dict",
]


_MAE_CD_WARNING = (
    "Coordinate descent is disabled for the MAE objective. "
    "Set SGTLEARN_MAE_CD=1 to enable it."
)
_suppress_mae_cd_warning: ContextVar[bool] = ContextVar(
    "suppress_mae_cd_warning", default=False
)


def _warn_if_mae_cd_disabled(criterion: str) -> None:
    if (
        not _suppress_mae_cd_warning.get()
        and str(criterion).strip().lower() in {"absolute_error", "mae"}
        and os.environ.get("SGTLEARN_MAE_CD", "").strip().lower()
        not in {"1", "true", "yes"}
    ):
        warnings.warn(_MAE_CD_WARNING, UserWarning, stacklevel=3)


def _column_names_from_X(X: Any) -> list[str] | None:
    columns = getattr(X, "columns", None)
    if columns is None:
        return None
    return [str(c) for c in columns]


def _as_native_X(X: Any) -> np.ndarray:
    """C-contiguous ``float32`` ``X`` for the native code; rejects infinity.

    A finite value beyond the ``float32`` range passes ``check_array`` but
    becomes ``inf`` here, which the native router would treat like NaN.
    ``fit`` calls it before changing any state, so a rejected refit leaves a
    fitted model intact.
    """
    return as_native_float32(X, "X")


def _as_native_y(y: Any) -> np.ndarray:
    """``float32`` regression targets for the native code; rejects infinity.

    The ``y`` counterpart of :func:`_as_native_X`.
    """
    return native_y_array(as_native_float32(y, "y"), dtype=np.float32)


def _validate_predict_X(est: Any, X: Any, *, attributes: tuple[str, ...]) -> np.ndarray:
    """Validate fitted state and ``X`` in a single ``float32`` C-order pass."""
    check_is_fitted(est, attributes=attributes)
    with np.errstate(over="ignore"):
        X32 = check_array(
            X,
            accept_sparse=False,
            dtype=np.float32,
            order="C",
            ensure_all_finite="allow-nan",
        )
    if X32.shape[1] != est.n_features_in_:
        raise ValueError(
            f"X has {X32.shape[1]} features, but {type(est).__name__} is "
            f"expecting {est.n_features_in_} features as in fit."
        )
    return X32


def _resolve_classification_sample_weight(
    sample_weight: Any,
    y_enc: np.ndarray,
    class_weight: Any,
    classes: Any,
    n_samples: int,
) -> np.ndarray | None:
    if class_weight is not None:
        return effective_sample_weight_classification(
            sample_weight, y_enc, class_weight, classes
        )
    return normalize_sample_weight(sample_weight, n_samples)


def _validate_classification_X_y(
    X: Any,
    y: Any,
    sample_weight: Any,
    *,
    class_weight: Any,
    estimator_name: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[Any],
    list[np.ndarray],
    list[int],
    np.ndarray | None,
]:
    with np.errstate(over="ignore"):
        X32, y_out = check_X_y(
            X,
            y,
            accept_sparse=False,
            dtype=np.float32,
            order="C",
            ensure_all_finite="allow-nan",
            multi_output=True,
        )
    y_enc, encoders, classes_list, n_classes_list = encode_classification_targets(y_out)
    if any(k < 2 for k in n_classes_list):
        raise ValueError(f"{estimator_name} requires at least two classes per output.")
    sw = _resolve_classification_sample_weight(
        sample_weight, y_enc, class_weight, classes_list, X32.shape[0]
    )
    return X32, y_out, y_enc, encoders, classes_list, n_classes_list, sw


def _split_y_probs_outputs(y_probs: Any) -> list[Any]:
    """Normalize ``y_probs`` to a list of per-output 2-D array-likes."""
    if isinstance(y_probs, (list, tuple)) and len(y_probs) > 0:
        first = y_probs[0]
        if isinstance(first, np.ndarray):
            if first.ndim >= 2:
                return list(y_probs)
            return [y_probs]
        if (
            isinstance(first, (list, tuple))
            and len(first) > 0
            and isinstance(first[0], (list, tuple, np.ndarray))
        ):
            return list(y_probs)
        try:
            if np.ndim(first) >= 2:
                return list(y_probs)
        except ValueError:
            return list(y_probs)
    return [y_probs]


def _pack_native_y_probs(probs_list: Sequence[np.ndarray]) -> np.ndarray:
    """Return C-contiguous float64 ``(n_samples, sum(n_classes))`` (zero-copy if 1 output)."""
    if len(probs_list) == 1:
        return np.ascontiguousarray(probs_list[0], dtype=np.float64)
    return np.ascontiguousarray(np.hstack(probs_list), dtype=np.float64)


def _validate_y_probs_outputs(
    y_probs: Any,
    n_samples: int,
    *,
    estimator_name: str,
) -> list[np.ndarray]:
    """Validate soft probability matrices for single- or multi-output targets."""
    raw_list = _split_y_probs_outputs(y_probs)
    probs_list: list[np.ndarray] = []
    for raw_p in raw_list:
        p = check_array(
            raw_p,
            accept_sparse=False,
            dtype=np.float64,
            order="C",
            ensure_all_finite=True,
        )
        if p.shape[0] != n_samples:
            raise ValueError(
                "X and y_probs must have the same number of samples "
                f"(got {n_samples} and {p.shape[0]})."
            )
        if p.shape[1] < 2:
            raise ValueError(
                f"{estimator_name} requires at least two classes per output."
            )
        if float(p.min()) < 0.0:
            raise ValueError("y_probs must be non-negative.")
        row_sums = p.sum(axis=1)
        max_dev = max(
            abs(float(row_sums.min()) - 1.0), abs(float(row_sums.max()) - 1.0)
        )
        if max_dev > 2e-5:
            raise ValueError("Each row of y_probs must sum to 1.")
        if max_dev > 1e-12:
            p = np.ascontiguousarray(p / row_sums[:, None], dtype=np.float64)
        probs_list.append(p)
    return probs_list


def _validate_classification_X_y_probs(
    X: Any,
    y_probs: Any,
    sample_weight: Any,
    *,
    class_weight: Any,
    estimator_name: str,
) -> tuple[
    np.ndarray,
    list[np.ndarray],
    list[Any],
    list[np.ndarray],
    list[int],
    np.ndarray | None,
]:
    with np.errstate(over="ignore"):
        X32 = check_array(
            X,
            accept_sparse=False,
            dtype=np.float32,
            order="C",
            ensure_all_finite="allow-nan",
        )
    n_samples = X32.shape[0]
    probs_list = _validate_y_probs_outputs(
        y_probs, n_samples, estimator_name=estimator_name
    )

    n_classes_list = [int(p.shape[1]) for p in probs_list]
    classes_list = [np.arange(k, dtype=np.int64) for k in n_classes_list]
    encoders: list[Any] = [_IdentityLabelEncoder(c) for c in classes_list]

    sw: np.ndarray | None
    if class_weight is not None:
        probs_list, sw = apply_class_weight_to_probs(
            sample_weight, probs_list, class_weight, classes_list
        )
    else:
        sw = normalize_sample_weight(sample_weight, n_samples)

    return X32, probs_list, encoders, classes_list, n_classes_list, sw


def _check_regression_X_y(X: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    X_arr, y_arr = check_X_y(
        X,
        y,
        accept_sparse=False,
        dtype=np.float64,
        ensure_all_finite="allow-nan",
        y_numeric=True,
        multi_output=True,
    )
    if np.isnan(np.asarray(y_arr, dtype=np.float64)).any():
        raise ValueError("Input y contains NaN.")
    return X_arr, y_arr


def _configure_processed_features(
    n_features: int,
    *,
    feature_dict: Mapping[int | str, Sequence[int | str]] | None,
    processed_features: ProcessedFeatures | None,
    column_names: list[str] | None,
) -> ProcessedFeatures:
    if processed_features is not None:
        if not isinstance(processed_features, ProcessedFeatures):
            raise TypeError(
                "processed_features must be a ProcessedFeatures from "
                f"configure_feature_dict; got {type(processed_features).__name__}"
            )
        return processed_features
    return configure_feature_dict(
        n_features,
        feature_dict=feature_dict,
        column_names=column_names,
    )


def _resolve_pairwise_candidates(value: float, n_features: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(  # noqa: TRY004 - sklearn parameters use ValueError
            "pairwise_candidates must be a non-negative int or float"
        )
    if not isfinite(float(value)) or value < 0:
        raise ValueError("pairwise_candidates must be finite and non-negative")
    if isinstance(value, Integral):
        return int(value)
    return ceil(float(value) * n_features)


def _validate_int(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}")
    return int(value)


def _validate_inner_discretizer(value: Any) -> Literal["univariate", "multivariate"]:
    if isinstance(value, str):
        if value == "univariate":
            return "univariate"
        if value == "multivariate":
            return "multivariate"
    raise ValueError(
        f"inner_discretizer must be 'univariate' or 'multivariate'; got {value!r}"
    )


@contextmanager
def _restore_on_error(est: Any) -> Iterator[None]:
    """Put ``est``'s attributes back if the block raises."""
    state = est.__dict__.copy()
    try:
        yield
    except BaseException:
        est.__dict__ = state
        raise


class _IdentityLabelEncoder(LabelEncoder):
    """``LabelEncoder`` for targets already encoded as ``0 .. n_classes - 1``.

    Meta-estimators (e.g. :class:`~sgtlearn.ensemble.RandomSGForestClassifier`)
    fit a full :class:`~sklearn.preprocessing.LabelEncoder` once and train base
    trees on integer ``y``. Each base tree holds the meta-estimator's original
    ``classes_``, so :meth:`transform` passes the integer codes through and
    :meth:`inverse_transform` maps them back to the original labels.
    """

    def __init__(self, classes_: np.ndarray) -> None:
        self.classes_ = np.asarray(classes_)

    def fit(self, y: np.ndarray) -> _IdentityLabelEncoder:
        raise NotImplementedError(
            "_IdentityLabelEncoder is built with preset classes_; "
            "fit the enclosing meta-estimator instead."
        )

    def transform(self, y: np.ndarray) -> np.ndarray:
        arr = np.asarray(y).ravel()
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(
                f"y contains non-integer labels (dtype={arr.dtype}) for "
                f"classes {self.classes_.tolist()}."
            )
        codes = arr.astype(np.int64, copy=False)
        n_classes = len(self.classes_)
        if codes.size and (int(codes.min()) < 0 or int(codes.max()) >= n_classes):
            raise ValueError(
                f"y contains labels outside [0, {n_classes}); "
                f"got range [{int(codes.min())}, {int(codes.max())}]."
            )
        return codes


class BaseShapeCART(BaseEstimator):
    """Shared sklearn ``BaseEstimator`` base for shape-generalized trees."""

    _tao_refined_: bool = False

    def __init__(
        self,
        *,
        criterion: str,
        branching_factor: int,
        max_depth: int | None,
        max_leaf_nodes: int | None,
        min_samples_leaf: int,
        min_impurity_decrease: float,
        inner_max_depth: int | None,
        inner_max_leaf_nodes: int = 8,
        inner_min_samples_leaf: int,
        inner_min_impurity_decrease: float,
        inner_discretizer: Literal["univariate", "multivariate"] = "multivariate",
        coordinate_descent_max_iters: int,
        coordinate_descent_patience: int,
        random_state: int | None,
        max_features: float | str | None,
        pairwise_candidates: float,
        pairwise_penalty: float,
        branching_penalty: float,
    ) -> None:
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
        self.random_state = random_state
        self.max_features = max_features
        self.pairwise_candidates = pairwise_candidates
        self.pairwise_penalty = pairwise_penalty
        self.branching_penalty = branching_penalty

    def _prepare_fit_config(
        self,
        n_features: int,
        *,
        feature_dict: Mapping[int | str, Sequence[int | str]] | None,
        processed_features: ProcessedFeatures | None,
        column_names: list[str] | None,
    ) -> tuple[ProcessedFeatures, tuple[Any, ...], dict[str, Any]]:
        """Validate shared hyperparameters and build native constructor tail args."""
        inner_discretizer = _validate_inner_discretizer(self.inner_discretizer)
        branching_factor = _validate_int("branching_factor", self.branching_factor, 2)
        resolved_features = _configure_processed_features(
            n_features,
            feature_dict=feature_dict,
            processed_features=processed_features,
            column_names=column_names,
        )
        resolved_pairwise = _resolve_pairwise_candidates(
            self.pairwise_candidates, len(resolved_features.features)
        )
        for name in ("min_impurity_decrease", "pairwise_penalty", "branching_penalty"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(float(value))
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative")

        outer_depth = 0 if self.max_depth is None else int(self.max_depth)
        outer_leaves = 0 if self.max_leaf_nodes is None else int(self.max_leaf_nodes)
        inner_depth = 0 if self.inner_max_depth is None else int(self.inner_max_depth)
        inner_leaves = (
            0 if self.inner_max_leaf_nodes is None else int(self.inner_max_leaf_nodes)
        )
        native_args = (
            branching_factor,
            int(self.min_samples_leaf),
            float(self.min_impurity_decrease),
            outer_depth,
            outer_leaves,
            int(self.inner_min_samples_leaf),
            float(self.inner_min_impurity_decrease),
            inner_depth,
            inner_leaves,
            int(self.coordinate_descent_max_iters),
            int(self.coordinate_descent_patience),
            int(42 if self.random_state is None else self.random_state),
            self.max_features,
            resolved_pairwise,
            float(self.pairwise_penalty),
            float(self.branching_penalty),
        )
        native_kwargs: dict[str, Any] = {"inner_discretizer": inner_discretizer}
        return (
            resolved_features,
            native_args,
            native_kwargs,
        )

    def _commit_fit(
        self,
        *,
        est: Any,
        n_outputs: int,
        n_features: int,
        column_names: list[str] | None,
        processed_features: ProcessedFeatures,
        extra_attrs: Mapping[str, Any],
    ) -> None:
        """Atomically assign fitted state."""
        with _restore_on_error(self):
            self.n_outputs_ = n_outputs
            for attr, val in extra_attrs.items():
                setattr(self, attr, val)
            self.n_features_in_ = n_features
            self.feature_names_in_ = (
                np.asarray(column_names, dtype=object)
                if column_names is not None
                else None
            )
            self._processed_features = processed_features
            self._est = est
            self._tao_refined_ = False

    def _validate_predict_X(
        self, X: np.ndarray, *, attributes: tuple[str, ...] = ("_est",)
    ) -> np.ndarray:
        return _validate_predict_X(self, X, attributes=attributes)

    def _raw_feature_importances(self) -> np.ndarray:
        return np.asarray(self._est.feature_importance, dtype=np.float64).ravel()

    @property
    def feature_importances_(self) -> np.ndarray:
        """Normalized per-feature importances from the fitted tree.

        Length matches the number of logical features passed to ``fit``
        (one-to-one with :attr:`processed_features_`). Available after
        ordinary ``fit`` unless refined with :func:`~sgtlearn.tao.TAO_refine`;
        otherwise raises ``AttributeError``. Warns
        when the tree has pair nodes, whose gain is split equally between both
        features.
        """
        check_is_fitted(self, attributes=("_est",))
        if getattr(self, "_tao_refined_", False):
            raise AttributeError(
                "feature_importances_ is unavailable after TAO refinement; "
                "use permutation importance on held-out data instead."
            )
        if getattr(self._est, "has_pair_nodes", False):
            warnings.warn(
                "Pair-node impurity gain is split equally between both features; "
                "this attribution is only a bookkeeping convention.",
                UserWarning,
                stacklevel=2,
            )
        return self._raw_feature_importances()

    @property
    def processed_features_(self) -> ProcessedFeatures:
        """Resolved logical features used at fit, aligned with importances.

        ``features[i]`` and ``logical_names[i]`` correspond to
        ``feature_importances_[i]``. ``logical_names`` are the ``feature_dict``
        keys (stringified); each omitted column ``i`` is named ``str(i)``.
        """
        check_is_fitted(self, attributes=("_processed_features",))
        return self._processed_features

    def get_depth(self) -> int:
        """Return the depth of the fitted outer tree."""
        check_is_fitted(self, attributes=("_est",))
        return int(self._est.depth)

    def get_n_leaves(self) -> int:
        """Return the number of leaves in the fitted outer tree."""
        check_is_fitted(self, attributes=("_est",))
        return int(self._est.num_leaves)

    def tree_export(self) -> dict:
        """Return a flat dict snapshot of the fitted tree."""
        check_is_fitted(self, attributes=("_est",))
        return _normalize_tree_export(self._est.tree_export())


def _strip_trailing_nan_bin(node: dict, b2p: list[Any], *, categorical: bool) -> None:
    node["nan_prediction_partition"] = b2p[-1]
    node["bin_to_partition"] = b2p[:-1]
    keys = (
        ("bin_categories", "bin_sample_counts", "bin_counts", "bin_weights")
        if categorical
        else ("bin_sample_counts", "bin_counts", "bin_weights")
    )
    for key in keys:
        vals = node.get(key)
        if vals is not None and len(vals) == len(b2p):
            node[key] = vals[:-1]


def _normalize_tree_export(tree: dict) -> dict:
    """Normalize native ``tree_export`` payloads for Python consumers.

    Internal nodes may include a trailing ``+inf`` threshold sentinel and/or a
    trailing NaN routing bin in ``bin_to_partition``. Plotting and introspection
    expect finite numeric bins only (``len(thresholds) + 1`` entries); NaN
    routing is exposed separately via ``nan_prediction_partition``.
    """
    for node in tree.get("nodes", []):
        if node.get("is_leaf", True) or node.get("routing_kind") == "pair":
            continue
        if node.get("is_categorical"):
            b2p = node.get("bin_to_partition")
            if b2p:
                _strip_trailing_nan_bin(node, b2p, categorical=True)
            continue
        thresholds = node.get("thresholds")
        if thresholds is not None:
            while thresholds and thresholds[-1] == np.inf:
                thresholds.pop()
        b2p = node.get("bin_to_partition")
        th = thresholds or []
        if b2p and len(b2p) == len(th) + 2:
            _strip_trailing_nan_bin(node, b2p, categorical=False)
    return tree


def _resolve_preset_classes(
    est: Any, n_outputs: int, *, target_name: str
) -> tuple[list[np.ndarray], list[int]]:
    """Validate and unpack preset ``classes_`` / ``n_classes_`` for ``check_input=False``."""
    preset_classes = getattr(est, "classes_", None)
    preset_n_classes = getattr(est, "n_classes_", None)
    if preset_classes is None or preset_n_classes is None:
        raise ValueError(
            "SGTClassifier.fit(check_input=False) requires classes_ and "
            "n_classes_ to be set by the caller before fit."
        )
    if n_outputs == 1 and not isinstance(preset_classes, (list, tuple)):
        classes_list = [np.asarray(preset_classes)]
        n_arr = np.atleast_1d(preset_n_classes)
        if n_arr.size != 1:
            raise ValueError(
                "SGTClassifier.fit(check_input=False) requires a single "
                f"n_classes_ entry for 1 output; got {n_arr.size}."
            )
        n_classes_list = [int(n_arr[0])]
    else:
        if not isinstance(preset_classes, (list, tuple)):
            raise ValueError(
                "SGTClassifier.fit(check_input=False) requires one "
                f"classes_ and n_classes_ entry per output (a sequence of "
                f"{n_outputs} arrays); {target_name} has {n_outputs} outputs."
            )
        classes_list = [np.asarray(c) for c in preset_classes]
        n_classes_list = [int(k) for k in np.atleast_1d(preset_n_classes)]
        if len(classes_list) != n_outputs or len(n_classes_list) != n_outputs:
            raise ValueError(
                "SGTClassifier.fit(check_input=False) requires one "
                f"classes_ and n_classes_ entry per output; {target_name} has "
                f"{n_outputs} outputs."
            )
    if any(k < 2 for k in n_classes_list):
        raise ValueError("SGTClassifier requires at least two classes per output.")
    for o, (c_arr, k) in enumerate(zip(classes_list, n_classes_list)):
        if c_arr.ndim != 1 or len(c_arr) != k:
            raise ValueError(
                f"classes_[{o}] length ({len(c_arr) if c_arr.ndim == 1 else c_arr.shape}) "
                f"must equal n_classes_[{o}] ({k})."
            )
    return classes_list, n_classes_list


class SGTClassifier(ClassifierMixin, BaseShapeCART):
    """Shape Generalized Tree classifier.

    A decision tree where each internal node applies a learnable, axis-aligned
    *shape function*. By default the shape function is a depth-limited inner
    tree over one logical feature; ``pairwise_candidates > 0`` also lets it use
    an ordinary axis-aligned CART over two logical features. The outer tree
    routes those bins into at most ``branching_factor`` children. Training is
    performed by the native ShapeCART C++ trainer exposed through
    ``ClassificationShapeGeneralizedTree``.

    The estimator follows the ``scikit-learn`` ``ClassifierMixin`` contract and
    is compatible with sklearn pipelines, cross-validators, and metaestimators.

    Parameters
    ----------
    criterion : {"gini", "entropy", "log_loss"}, default="entropy"
        Impurity criterion used both to grow each node's inner shape-function
        tree and to score outer-tree splits (``"log_loss"`` is an alias of
        ``"entropy"``).
    branching_factor : int, default=2
        Maximum number of branches each outer split fans out into; a split may
        have fewer children. Must be at least ``2``. ``2`` reproduces a
        standard binary tree; larger values yield the ``SGT_K`` multi-way
        variant.
    max_depth : int or None, default=6
        Maximum depth of the *outer* tree. ``None`` means grow until
        another stopping criterion fires.
    max_leaf_nodes : int, optional
        Maximum number of leaves in the outer tree. ``None`` means unlimited.
    min_samples_leaf : int, default=16
        Minimum number of training samples required at an outer leaf.
    min_impurity_decrease : float, default=0.0
        Minimum root-weight-normalized, output-averaged impurity decrease
        required to accept an outer split (matching ``scikit-learn``:
        ``(W_node / W_root) * ΔH``). An outer split must have finite
        improvement after all costs strictly greater than double epsilon.
    inner_max_depth : int or None, default=None
        Maximum depth of the *inner* tree that defines the shape function on
        each feature. ``1`` corresponds to a standard CART threshold split;
        larger values produce richer shapes. ``None`` means unlimited depth,
        so ``inner_max_leaf_nodes`` alone controls the inner tree size.
    inner_max_leaf_nodes : int, default=8
        Maximum number of bins (leaves) the inner tree may form on a feature.
        The inner tree grows best-first until this limit. Both limits apply
        together: depth ``d`` allows at most ``2**d`` leaves, so setting
        ``inner_max_depth`` with ``2**d <= inner_max_leaf_nodes`` makes the
        leaf limit ineffective.
    inner_min_samples_leaf : int, default=16
        Minimum samples per inner-tree leaf.
    inner_min_impurity_decrease : float, default=0.05
        Minimum normalized impurity decrease required to accept an inner split.
    inner_discretizer : {"univariate", "multivariate"}, default="multivariate"
        Strategy used to discretize continuous features into shape-function
        bins at each node: ``"univariate"`` grows an independent best-first
        1D inner tree per feature; ``"multivariate"`` selects candidate
        thresholds jointly via a DPDT/Literati-style best-first CART
        discretizer using the same ``inner_*`` bounds.
    coordinate_descent_max_iters : int, default=10
        Maximum coordinate-descent iterations used to refine the bin-to-branch
        assignment after the inner tree is built.
    coordinate_descent_patience : int, default=5
        Number of non-improving iterations tolerated before coordinate descent
        terminates early.
    random_state : int, optional, default=42
        Seed forwarded to the native trainer. ``None`` is treated as ``42``.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Number of logical features sampled (without replacement) when
        searching for a split:

        - ``None``: use all ``n_logical_features`` features.
        - ``int k >= 1``: use ``min(k, n_logical_features)`` features.
        - ``float c in (0, 1]``: use ``max(1, int(c * n_logical_features))`` features.
        - ``"sqrt"``: use ``max(1, int(sqrt(n_logical_features)))`` features.
        - ``"log2"``: use ``max(1, int(log2(n_logical_features)))`` features.

        String values are case-insensitive in the native binding.
    pairwise_candidates : int or float, default=0
        Maximum retained feature pairs fitted per node. An integer is an
        absolute limit; a float resolves to ``ceil(value * n_logical_features)``.
        Zero (default) disables bivariate splits. ``0.5`` is the recommended
        opt-in starting point from the default-selection study.
    pairwise_penalty : float, default=0.0
        Nonnegative cost subtracted from a fitted pair's root-weight-normalized,
        output-averaged impurity improvement.
    branching_penalty : float, default=0.0
        Nonnegative cost (in normalized impurity units) per additional occupied
        child beyond two.
    class_weight : dict, list of dict, or None, default=None
        Per-class multipliers. A single mapping applies to every output; for
        multi-output ``y`` of shape ``(n_samples, n_outputs)``, pass a list of
        mappings (one per output). Combined with ``sample_weight`` into one
        weight vector (product across outputs), matching sklearn.

    Attributes
    ----------
    classes_ : ndarray or list of ndarray
        Class labels. For a single target this is a 1-D array; for multi-output
        ``y`` it is a list of per-output class arrays (``predict_proba`` returns
        a matching list of probability matrices).
    n_classes_ : int or list of int
        Number of classes (scalar or one entry per output).
    n_outputs_ : int
        Number of target columns (``1`` for a 1-D ``y``).
    n_features_in_ : int
        Number of features in ``X`` passed to :meth:`fit`.
    feature_names_in_ : ndarray of shape (n_features,) or None
        Column names, converted to ``str``, of an ``X`` with a ``columns``
        attribute (e.g. a pandas ``DataFrame``) seen during :meth:`fit`;
        ``None`` otherwise.
    feature_importances_ : ndarray of shape (n_logical_features,)
        Normalized impurity-based importances from the fitted tree. Index
        ``i`` corresponds to :attr:`processed_features_` entry ``i`` (same
        order as the logical features passed to the native trainer). Raises
        ``AttributeError`` after refinement with
        :func:`~sgtlearn.tao.TAO_refine`.
    processed_features_ : ProcessedFeatures
        Resolved logical features used at :meth:`fit`. ``features[i]`` and
        ``logical_names[i]`` align with ``feature_importances_[i]``.
        ``logical_names`` are stringified ``feature_dict`` keys (an
        auto-filled column ``i`` is named ``str(i)``).

    Notes
    -----
    Internally, single- and multi-output training share one path: ``y`` is
    always handled as ``(n_samples, n_outputs)`` (with ``n_outputs=1`` for a
    vector target). Outer impurity averages across outputs. ``X`` is cast to
    C-contiguous ``float32`` and ``y`` to ``uint64`` before the native trainer.
    Sparse input is not supported. NaN in ``X`` is handled by the native
    trainer: shape functions are fit on finite values, and each univariate
    outer node learns a ``nan_prediction_partition``, the child that best fits
    its training NaNs (or the child with the most training samples when the
    node saw none). At inference, missing values go to that child regardless
    of where the largest finite values go. Pair nodes route missing values
    through their pair router: a pair-tree split sends values missing on its
    axis to a dedicated branch when its training samples had any, otherwise
    to the larger finite child. Infinity in ``X`` and ``sample_weight`` is
    rejected, as are finite values that overflow ``float32`` (e.g. ``1e39``),
    including ``sample_weight * class_weight``.

    References
    ----------
    Upadhya, N. and Cohen, E. "Empowering Decision Trees via Shape Function
    Branching." NeurIPS, 2025.

    McTavish, H., Kerrigan, D., Barr, B., Sharpe, S., and Nguyen, N. H.
    "Distilling Tabular Foundation Models to Simple Decision Trees."
    NeurIPS, 2026. https://neurips.cc/virtual/2026/loc/atlanta/171760
    (adapted for native ``y_probs`` distillation).

    See Also
    --------
    SGTRegressor : Regression counterpart.
    sgtlearn.RandomSGForestClassifier : Bootstrap ensemble over
        :class:`SGTClassifier`.

    Examples
    --------
    >>> from sklearn.datasets import make_classification, make_multilabel_classification
    >>> from sgtlearn import SGTClassifier
    >>> X, y = make_classification(n_samples=500, random_state=0)
    >>> clf = SGTClassifier(max_depth=4, random_state=42).fit(X, y)
    >>> clf.predict(X[:5]).shape
    (5,)
    >>> Xm, ym = make_multilabel_classification(
    ...     n_samples=200, n_classes=3, n_labels=1, random_state=0
    ... )
    >>> # Multi-output integer labels also work (one tree, joint impurity).
    >>> clf_m = SGTClassifier(inner_max_depth=1, random_state=0)
    >>> clf_m.fit(Xm, ym[:, :2]).predict(Xm[:3]).shape
    (3, 2)
    """

    def __init__(
        self,
        *,
        criterion: str = "entropy",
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
        random_state: int | None = 42,
        max_features: float | str | None = None,
        pairwise_candidates: float = 0,
        pairwise_penalty: float = 0.0,
        branching_penalty: float = 0.0,
        class_weight: Mapping[Any, float] | Sequence[Mapping[Any, float]] | None = None,
    ) -> None:
        """Store hyperparameters; training happens in :meth:`fit`."""
        self.class_weight = class_weight
        super().__init__(
            criterion=criterion,
            branching_factor=branching_factor,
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
            random_state=random_state,
            max_features=max_features,
            pairwise_candidates=pairwise_candidates,
            pairwise_penalty=pairwise_penalty,
            branching_penalty=branching_penalty,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        *,
        y_probs: np.ndarray | Sequence[np.ndarray] | None = None,
        feature_dict: Mapping[int | str, Sequence[int | str]] | None = None,
        processed_features: ProcessedFeatures | None = None,
        check_input: bool = True,
    ) -> SGTClassifier:
        """Fit the tree on ``X`` and either hard labels ``y`` or soft ``y_probs``.

        Exactly one of ``y`` or ``y_probs`` must be provided.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs), optional
            Target class labels. Multi-output ``y`` trains one joint tree;
            outer impurity is averaged across outputs. Must be ``None`` when
            ``y_probs`` is provided.
        sample_weight : array-like of shape (n_samples,), optional
            Per-sample weights.
        y_probs : array-like of shape (n_samples, n_classes) or sequence of \
                such arrays, optional
            Soft target class probability distributions used directly in
            Gini/entropy calculations without sample duplication. Rows must be
            finite, non-negative, and sum to ``1``. Pass a sequence of 2-D
            arrays for multi-output targets. Must be ``None`` when ``y`` is
            provided.
        feature_dict : mapping, optional
            ``{logical_name: [columns]}`` grouping of columns into logical
            features. Keys are ``int`` or ``str`` logical names. Values are
            column indices (``int``) or column names (``str``); names require a
            pandas ``DataFrame`` ``X``. A group of more than one column is
            treated as a single **categorical** feature (routed through the
            one-hot inner discretizer); singletons are **continuous**. Columns not mentioned default to continuous
            singletons. See :func:`~sgtlearn.configure_feature_dict` for the
            full resolution rules.
        processed_features : ProcessedFeatures, optional
            Pre-resolved features from :func:`configure_feature_dict` (for
            ensembles that should resolve features once).
        check_input : bool, default=True
            If ``False``, ``X`` and targets are not validated (for callers that
            already ran validation). The caller must then pass integer codes
            ``0 .. n_classes - 1`` (or validated float64 probability matrices)
            and preset ``classes_`` and ``n_classes_``.
        """
        if (y is None) == (y_probs is None):
            if y is None:
                raise ValueError(
                    f"{type(self).__name__} requires y to be passed, but the "
                    "target y is None (pass either y or y_probs)."
                )
            raise ValueError("Specify exactly one of y or y_probs, not both.")

        column_names = _column_names_from_X(X)
        use_probs = y_probs is not None

        # Validate and fit into locals; ``self`` changes only once the new
        # tree is trained, so a rejected refit leaves a fitted model intact.
        y_enc: np.ndarray | None = None
        probs_list: list[np.ndarray] | None = None
        if use_probs:
            if check_input:
                X32, probs_list, encoders, classes_list, n_classes_list, sw = (
                    _validate_classification_X_y_probs(
                        X,
                        y_probs,
                        sample_weight,
                        class_weight=self.class_weight,
                        estimator_name="SGTClassifier",
                    )
                )
                n_outputs = len(probs_list)
            else:
                X32 = _as_native_X(np.asarray(X))
                if X32.ndim != 2 or X32.shape[0] == 0:
                    raise ValueError(
                        f"X must be a non-empty 2-D array; got shape {X32.shape}."
                    )
                probs_list = [
                    np.ascontiguousarray(p, dtype=np.float64)
                    for p in _split_y_probs_outputs(y_probs)
                ]
                n_outputs = len(probs_list)
                classes_list, n_classes_list = _resolve_preset_classes(
                    self, n_outputs, target_name="y_probs"
                )
                for o, p in enumerate(probs_list):
                    if p.ndim != 2:
                        raise ValueError(
                            f"y_probs output {o} must be 2-D; got {p.ndim}-D."
                        )
                    if p.shape[0] != X32.shape[0]:
                        raise ValueError(
                            "X and y_probs must have the same number of samples."
                        )
                    if p.shape[1] != n_classes_list[o]:
                        raise ValueError(
                            f"y_probs output {o} has {p.shape[1]} columns, "
                            f"expected {n_classes_list[o]}."
                        )
                encoders = [_IdentityLabelEncoder(c) for c in classes_list]
                if self.class_weight is not None:
                    probs_list, sw = apply_class_weight_to_probs(
                        sample_weight, probs_list, self.class_weight, classes_list
                    )
                else:
                    sw = normalize_sample_weight(sample_weight, X32.shape[0])
        elif check_input:
            X32, y, y_enc, encoders, classes_list, n_classes_list, sw = (
                _validate_classification_X_y(
                    X,
                    y,
                    sample_weight,
                    class_weight=self.class_weight,
                    estimator_name="SGTClassifier",
                )
            )
            n_outputs = y_enc.shape[1]
        else:
            X32 = _as_native_X(np.asarray(X))
            if X32.ndim != 2 or X32.shape[0] == 0:
                raise ValueError(
                    f"X must be a non-empty 2-D array; got shape {X32.shape}."
                )
            y2, n_outputs = as_output_matrix(y)
            classes_list, n_classes_list = _resolve_preset_classes(
                self, n_outputs, target_name="y"
            )
            preset = [_IdentityLabelEncoder(c) for c in classes_list]
            y_enc, encoders, classes_list, n_classes_list = (
                encode_classification_targets(y2, encoders=preset)
            )
            if y_enc.shape[0] != X32.shape[0]:
                raise ValueError("X and y must have the same number of samples.")
            sw = _resolve_classification_sample_weight(
                sample_weight, y_enc, self.class_weight, classes_list, X32.shape[0]
            )
        le, classes, n_classes = unwrap_classifier_public_attrs(
            encoders, classes_list, n_classes_list, n_outputs
        )

        n_features = X32.shape[1]
        (
            resolved_features,
            native_args,
            native_kwargs,
        ) = self._prepare_fit_config(
            n_features,
            feature_dict=feature_dict,
            processed_features=processed_features,
            column_names=column_names,
        )

        est = ClassificationShapeGeneralizedTree(
            str(self.criterion),
            n_classes,
            *native_args,
            **native_kwargs,
        )

        if use_probs:
            assert probs_list is not None
            y_probs_native = _pack_native_y_probs(probs_list)
            est.fit_probs(
                X32,
                y_probs_native,
                sample_weight=sw,
                features=resolved_features.to_native(),
            )
        else:
            assert y_enc is not None
            y_u = native_y_array(y_enc, dtype=np.uint64)
            est.fit(X32, y_u, sample_weight=sw, features=resolved_features.to_native())

        self._commit_fit(
            est=est,
            n_outputs=n_outputs,
            n_features=n_features,
            column_names=column_names,
            processed_features=resolved_features,
            extra_attrs={"_le": le, "classes_": classes, "n_classes_": n_classes},
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels (via the fitted label encoder)."""
        X32 = self._validate_predict_X(X, attributes=("_est", "_le"))
        preds = np.asarray(self._est.predict(X32), dtype=np.intp)
        if self.n_outputs_ == 1:
            return self.classes_[preds.ravel()]
        return np.column_stack(
            [self.classes_[o][preds[:, o]] for o in range(self.n_outputs_)]
        )

    def _predict_proba_native(self, X32: np.ndarray) -> Any:
        return self._est.predict_proba(X32)

    def predict_proba(self, X: np.ndarray) -> Any:
        """Class probabilities aligned with :attr:`classes_`.

        Single output: an array of shape ``(n_samples, n_classes)``.
        Multi-output: a list of such arrays, one per output (sklearn
        convention).
        """
        X32 = self._validate_predict_X(X, attributes=("_est", "_le"))
        return self._predict_proba_native(X32)

    def predict_log_proba(self, X: np.ndarray) -> Any:
        """Class log-probabilities aligned with :attr:`classes_`.

        Single output: an array of shape ``(n_samples, n_classes)``.
        Multi-output: a list of such arrays, one per output (sklearn
        convention).
        """
        proba = self.predict_proba(X)
        if self.n_outputs_ == 1:
            return np.log(proba)
        return [np.log(p) for p in proba]


class SGTRegressor(RegressorMixin, BaseShapeCART):
    """Shape Generalized Tree regressor.

    Regression analogue of :class:`SGTClassifier`. Each internal node applies a
    learnable shape function: an inner univariate tree, or an
    ordinary axis-aligned two-feature CART when bivariate branching is enabled.
    The outer tree routes samples through the resulting bins. Training is
    performed by the native ShapeCART C++ trainer exposed through
    ``RegressionShapeGeneralizedTree``.

    Compatible with the ``scikit-learn`` ``RegressorMixin`` contract.

    Parameters
    ----------
    criterion : {"squared_error", "mse", "absolute_error", "mae"}, default="squared_error"
        Loss used both to grow each node's inner shape-function tree and to
        score outer-tree splits. ``"mse"`` and ``"mae"`` are accepted as
        aliases.
    branching_factor : int, default=2
        Maximum number of branches each outer split fans out into; a split may
        have fewer children. Must be at least ``2``. ``2`` reproduces a
        standard binary tree; larger values yield the ``SGT_K`` multi-way
        variant.
    max_depth : int or None, default=6
        Maximum depth of the outer tree. ``None`` means grow until another
        stopping criterion fires.
    max_leaf_nodes : int, optional
        Maximum number of leaves in the outer tree. ``None`` means unlimited.
    min_samples_leaf : int, default=16
        Minimum number of samples required at an outer leaf.
    min_impurity_decrease : float, default=0.0
        Minimum root-weight-normalized, output-averaged impurity decrease
        required to accept an outer split (matching ``scikit-learn``:
        ``(W_node / W_root) * ΔH``). An outer split must have finite
        improvement after all costs strictly greater than double epsilon.
    inner_max_depth : int or None, default=None
        Maximum depth of the *inner* tree that defines the shape function on
        each feature. ``1`` corresponds to a standard CART threshold split;
        larger values produce richer shapes. ``None`` means unlimited depth,
        so ``inner_max_leaf_nodes`` alone controls the inner tree size.
    inner_max_leaf_nodes : int, default=8
        Maximum number of bins (leaves) the inner tree may form on a feature.
        The inner tree grows best-first until this limit. Both limits apply
        together: depth ``d`` allows at most ``2**d`` leaves, so setting
        ``inner_max_depth`` with ``2**d <= inner_max_leaf_nodes`` makes the
        leaf limit ineffective.
    inner_min_samples_leaf : int, default=16
        Minimum samples per inner-tree leaf.
    inner_min_impurity_decrease : float, default=0.05
        Minimum normalized impurity decrease required to accept an inner split.
    inner_discretizer : {"univariate", "multivariate"}, default="multivariate"
        Strategy used to discretize continuous features into shape-function
        bins at each node: ``"univariate"`` grows an independent best-first
        1D inner tree per feature; ``"multivariate"`` selects candidate
        thresholds jointly via a DPDT/Literati-style best-first CART
        discretizer using the same ``inner_*`` bounds.
    coordinate_descent_max_iters : int, default=10
        Maximum coordinate-descent iterations used to refine the bin-to-branch
        assignment after the inner tree is built.
    coordinate_descent_patience : int, default=5
        Number of non-improving iterations tolerated before coordinate descent
        terminates early.
    random_state : int, optional, default=42
        Seed forwarded to the native trainer. ``None`` is treated as ``42``.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Per-split feature subsampling. Same semantics as
        :class:`SGTClassifier`.
    pairwise_candidates : int or float, default=0
        Maximum retained feature pairs fitted per node. An integer is an
        absolute limit; a float resolves to ``ceil(value * n_logical_features)``.
        Zero (default) disables bivariate splits. ``0.5`` is the recommended
        opt-in starting point from the default-selection study.
    pairwise_penalty : float, default=0.0
        Nonnegative cost subtracted from a fitted pair's root-weight-normalized,
        output-averaged impurity improvement.
    branching_penalty : float, default=0.0
        Nonnegative cost (in normalized impurity units) per additional occupied
        child beyond two.

    Attributes
    ----------
    n_outputs_ : int
        Number of target columns (``1`` for a 1-D ``y``).
    n_features_in_ : int
        Number of features seen during :meth:`fit`.
    feature_names_in_ : ndarray of shape (n_features,) or None
        Column names, converted to ``str``, of an ``X`` with a ``columns``
        attribute (e.g. a pandas ``DataFrame``) seen during :meth:`fit`;
        ``None`` otherwise.
    feature_importances_ : ndarray of shape (n_logical_features,)
        Normalized impurity-based importances from the fitted tree. Index
        ``i`` corresponds to :attr:`processed_features_` entry ``i`` (same
        order as the logical features passed to the native trainer). Raises
        ``AttributeError`` after refinement with
        :func:`~sgtlearn.tao.TAO_refine`.
    processed_features_ : ProcessedFeatures
        Resolved logical features used at :meth:`fit`. ``features[i]`` and
        ``logical_names[i]`` align with ``feature_importances_[i]``.
        ``logical_names`` are stringified ``feature_dict`` keys (an
        auto-filled column ``i`` is named ``str(i)``).

    Notes
    -----
    Internally, single- and multi-output training share one path: ``y`` is
    always handled as ``(n_samples, n_outputs)``. Each target column is
    standardized using its sample-weighted training mean and variance. Outer
    impurity and regression penalties use standardized units and average across
    outputs. Predictions and exported leaf values use original target units;
    later TAO reuses the fitted transformation. ``X`` and standardized ``y``
    are cast to C-contiguous ``float32`` before the
    native trainer. Sparse input is not supported. NaN in ``X`` is handled by
    the native trainer: shape functions are fit on finite values, and each
    univariate outer node learns a ``nan_prediction_partition``, the child
    that best fits its training NaNs (or the child with the most training
    samples when the node saw none). At inference, missing values go to that
    child regardless of where the largest finite values go. Pair nodes route
    missing values through their pair router: a pair-tree split sends values
    missing on its axis to a dedicated branch when its training samples had
    any, otherwise to the larger finite child. Infinity in ``X``, ``y`` and
    ``sample_weight`` is rejected, as are finite values that overflow
    ``float32`` (e.g. ``1e39``).

    For each candidate branch count, ``squared_error``/``mse`` starts coordinate
    descent from a weighted k-means clustering of the bin means, or from the
    inner tree's root split when the root split's impurity is no higher.
    ``absolute_error``/``mae`` scores the root split and round-robin seeds
    without coordinate descent unless the ``SGTLEARN_MAE_CD`` environment
    variable is set to ``1``; :meth:`fit` warns while it is unset.
    Across all scored trials, the lowest-impurity feasible assignment is kept
    for each number of occupied branches.

    References
    ----------
    Upadhya, N. and Cohen, E. "Empowering Decision Trees via Shape Function
    Branching." NeurIPS, 2025.

    See Also
    --------
    SGTClassifier : Classification counterpart.
    sgtlearn.RandomSGForestRegressor : Bootstrap ensemble over
        :class:`SGTRegressor`.

    Examples
    --------
    >>> from sklearn.datasets import make_regression
    >>> from sgtlearn import SGTRegressor
    >>> X, y = make_regression(n_samples=500, random_state=0)
    >>> reg = SGTRegressor(max_depth=4, random_state=42).fit(X, y)
    >>> reg.predict(X[:5]).shape
    (5,)
    """

    def __init__(
        self,
        *,
        criterion: str = "squared_error",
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
        random_state: int | None = 42,
        max_features: float | str | None = None,
        pairwise_candidates: float = 0,
        pairwise_penalty: float = 0.0,
        branching_penalty: float = 0.0,
    ) -> None:
        super().__init__(
            criterion=criterion,
            branching_factor=branching_factor,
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
            random_state=random_state,
            max_features=max_features,
            pairwise_candidates=pairwise_candidates,
            pairwise_penalty=pairwise_penalty,
            branching_penalty=branching_penalty,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        *,
        feature_dict: Mapping[int | str, Sequence[int | str]] | None = None,
        processed_features: ProcessedFeatures | None = None,
        check_input: bool = True,
    ) -> SGTRegressor:
        """Fit the tree on ``X`` and continuous targets ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Target values. Multi-output ``y`` trains one joint tree; outer loss
            is averaged across outputs.
        sample_weight : array-like of shape (n_samples,), optional
            Per-sample weights.
        feature_dict : mapping, optional
            ``{logical_name: [columns]}`` grouping of columns into logical
            features. Keys are ``int`` or ``str`` logical names. Values are
            column indices (``int``) or column names (``str``); names require a
            pandas ``DataFrame`` ``X``. A group of more than one column is
            treated as a single **categorical** feature (routed through the
            one-hot inner discretizer); singletons are **continuous**. Columns not mentioned default to continuous
            singletons. See :func:`~sgtlearn.configure_feature_dict` for the
            full resolution rules.
        processed_features : ProcessedFeatures, optional
            Pre-resolved features from :func:`configure_feature_dict`.
        check_input : bool, default=True
            If ``False``, ``X`` and ``y`` are not validated (for callers that
            already ran :func:`~sklearn.utils.check_X_y`).
        """
        column_names = _column_names_from_X(X)

        # Validate and fit into locals; ``self`` changes only once the new
        # tree is trained, so a rejected refit leaves a fitted model intact.
        if check_input:
            X, y = _check_regression_X_y(X, y)
        X32 = _as_native_X(X)
        y2, n_outputs = as_output_matrix(np.asarray(y))
        _as_native_y(y2)  # Preserve native-range validation before scaling.
        sw = normalize_sample_weight(sample_weight, X32.shape[0])
        target_scaler = StandardScaler().fit(y2, sample_weight=sw)
        y32 = _as_native_y(target_scaler.transform(y2))
        n_features = X32.shape[1]
        (
            resolved_features,
            native_args,
            native_kwargs,
        ) = self._prepare_fit_config(
            n_features,
            feature_dict=feature_dict,
            processed_features=processed_features,
            column_names=column_names,
        )

        est = RegressionShapeGeneralizedTree(
            str(self.criterion), *native_args, **native_kwargs
        )

        _warn_if_mae_cd_disabled(self.criterion)
        est.fit(X32, y32, sample_weight=sw, features=resolved_features.to_native())

        self._commit_fit(
            est=est,
            n_outputs=n_outputs,
            n_features=n_features,
            column_names=column_names,
            processed_features=resolved_features,
            extra_attrs={"_target_scaler": target_scaler},
        )
        return self

    def _predict_native_2d(self, X32: np.ndarray) -> np.ndarray:
        preds = np.array(self._est.predict(X32), dtype=np.float64, copy=True)
        if preds.ndim == 1:
            preds = preds.reshape(-1, self.n_outputs_)
        scaler = getattr(self, "_target_scaler", None)
        if scaler is not None:
            if scaler.scale_ is not None:
                preds *= scaler.scale_
            if scaler.mean_ is not None:
                preds += scaler.mean_
        return preds

    def _predict_native(self, X32: np.ndarray) -> np.ndarray:
        preds = self._predict_native_2d(X32)
        return preds.reshape(-1) if self.n_outputs_ == 1 else preds

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict regression targets for ``X``.

        Returns an array of shape ``(n_samples,)`` for a single output or
        ``(n_samples, n_outputs)`` for multi-output ``y``.
        """
        X32 = self._validate_predict_X(X)
        return self._predict_native(X32)

    def tree_export(self) -> dict:
        """Return a flat dict snapshot of the fitted tree.

        Consumed by :func:`~sgtlearn.plot_tree` and :func:`~sgtlearn.export_text`.
        Keys: ``num_partitions``, ``num_nodes``, ``root_index``, ``num_outputs``,
        ``criterion``, ``nodes`` (list of per-node dicts). Regression has no
        ``num_classes``.
        """
        tree = super().tree_export()
        if hasattr(self, "_target_scaler"):
            for node in tree["nodes"]:
                if node["value"] is not None:
                    value = self._target_scaler.inverse_transform(
                        np.asarray(node["value"]).reshape(1, -1)
                    )[0]
                    node["value"] = (
                        value.item() if self.n_outputs_ == 1 else value.tolist()
                    )
        return tree
