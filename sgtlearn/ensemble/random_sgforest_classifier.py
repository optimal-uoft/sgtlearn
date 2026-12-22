"""Bootstrap ensemble of :class:`sgtlearn.base.SGTClassifier` estimators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import ClassifierMixin

from sgtlearn._features import ProcessedFeatures
from sgtlearn._multioutput import unwrap_classifier_public_attrs
from sgtlearn.base import (
    SGTClassifier,
    _column_names_from_X,
    _restore_on_error,
    _validate_classification_X_y,
    _validate_classification_X_y_probs,
    _validate_inner_discretizer,
    _validate_int,
)
from sgtlearn.ensemble._random_sgforest import RandomSGForest


def _accumulate_proba_chunk(
    estimators: Sequence[SGTClassifier],
    X32: np.ndarray,
    n_outputs: int,
    n_classes_list: list[int],
) -> tuple[list[np.ndarray], list[int], list[np.ndarray | None]]:
    """Accumulate raw float32 probabilities for a slice of trees into float64."""
    n_samples = X32.shape[0]
    accs = [
        np.zeros((n_samples, n_classes_list[o]), dtype=np.float64)
        for o in range(n_outputs)
    ]
    nonzero_trees = [0] * n_outputs
    nonzero_rows: list[np.ndarray | None] = [None] * n_outputs

    for est in estimators:
        raw = est._est.predict_proba(X32)
        probas = (raw,) if n_outputs == 1 else raw
        for o in range(n_outputs):
            p = np.asarray(probas[o])
            accs[o] += p
            sums = p.sum(axis=1)
            if sums.all():
                nonzero_trees[o] += 1
            else:
                nz = nonzero_rows[o]
                if nz is None:
                    nz = np.zeros((n_samples, 1), dtype=np.int64)
                    nonzero_rows[o] = nz
                nz += (sums > 0)[:, None]
    return accs, nonzero_trees, nonzero_rows


class RandomSGForestClassifier(ClassifierMixin, RandomSGForest):
    """Random forest of Shape Generalized Trees for classification.

    Bootstrap ensemble of :class:`sgtlearn.SGTClassifier` base estimators.
    Prediction semantics match
    :class:`sklearn.ensemble.RandomForestClassifier`: class probabilities are
    the mean of per-tree :meth:`predict_proba`, and :meth:`predict` returns the
    argmax class label.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees in the forest.
    criterion : {"gini", "entropy", "log_loss"}, default="entropy"
        Impurity criterion forwarded to each base tree, which uses it for its
        inner shape-function trees and outer splits (``"log_loss"`` is an
        alias of ``"entropy"``).
    branching_factor : int, default=2
        Maximum number of children per outer split (a split may have fewer).
        See :class:`sgtlearn.SGTClassifier`.
    max_depth, max_leaf_nodes, min_samples_leaf, min_impurity_decrease : \
        see :class:`sgtlearn.SGTClassifier`
        Outer-tree stopping criteria forwarded to each base estimator.
    inner_max_depth, inner_max_leaf_nodes, inner_min_samples_leaf, \
    inner_min_impurity_decrease, inner_discretizer : see :class:`sgtlearn.SGTClassifier`
        Inner-tree (shape function) controls forwarded to each base estimator.
    coordinate_descent_max_iters, coordinate_descent_patience : \
        see :class:`sgtlearn.SGTClassifier`
        Coordinate-descent controls forwarded to each base estimator.
    max_features : int, float, {"sqrt", "log2"} or None, default="sqrt"
        Per-split feature subsampling for each base tree. Defaults to
        ``"sqrt"`` to follow ``RandomForestClassifier`` convention. See
        :class:`sgtlearn.SGTClassifier` for the full semantics.
    pairwise_candidates : int or float, default=0
        Maximum retained feature pairs fitted per node. An integer is an
        absolute limit; a float resolves to ``ceil(value * n_logical_features)``.
        Zero (default) disables bivariate splits. ``0.5`` is the recommended
        opt-in starting point from the single-tree default-selection study;
        forest performance was not benchmarked.
    pairwise_penalty : float, default=0.0
        Nonnegative cost subtracted from a fitted pair's root-weight-normalized,
        output-averaged impurity improvement.
    branching_penalty : float, default=0.0
        Nonnegative cost (in normalized impurity units) per additional occupied
        child beyond two.
    bootstrap : bool, default=True
        If ``True``, each tree is fit on a bootstrap resample (with
        replacement) of the training set, sampled proportionally to effective
        sample weights when ``sample_weight`` or ``class_weight`` is given
        (matching :class:`sklearn.ensemble.RandomForestClassifier`). If
        ``False``, every tree is fit on the full training set — diversity then
        comes only from ``random_state`` and ``max_features``.
    max_samples : int or float, optional
        Size of each bootstrap sample. ``int`` gives an absolute count;
        ``float`` in ``(0, 1]`` gives a fraction of ``n_samples``. ``None``
        (default) uses ``n_samples``. Only valid when ``bootstrap=True``.
    random_state : int, RandomState, optional
        Controls bootstrap resampling and the per-tree seeds.
    class_weight : dict, list of dict, or None, default=None
        Per-class multipliers (same contract as :class:`~sgtlearn.SGTClassifier`).
        Applied once on the forest training set before trees are fit.
    n_jobs : int, optional
        Number of joblib workers used to fit trees. ``None`` means one job
        (sequential); ``-1`` uses all processors. Joblib's threading backend
        is used (the per-tree work is dominated by the native C++ trainer,
        same rationale as ``RandomForestClassifier``).
    verbose : int, default=0
        Verbosity of the joblib ``Parallel`` driver.

    Attributes
    ----------
    estimators_ : list of SGTClassifier
        The collection of fitted base estimators.
    classes_ : ndarray of shape (n_classes,) or list of ndarray
        Class labels in original training label space; for multi-output
        ``y``, a list with one array per output.
    n_classes_ : int or list of int
        Number of classes seen during :meth:`fit` (one entry per output for
        multi-output ``y``).
    n_features_in_ : int
        Number of features seen during :meth:`fit`.
    n_outputs_ : int
        Number of target columns (``1`` for a 1-D ``y``).
    feature_names_in_ : ndarray of shape (n_features,) or None
        Column names, converted to ``str``, of an ``X`` with a ``columns``
        attribute (e.g. a pandas ``DataFrame``) seen during :meth:`fit`;
        ``None`` otherwise.
    mean_feature_importances_ : ndarray of shape (n_logical_features,)
        Mean of per-tree :attr:`~sgtlearn.SGTClassifier.feature_importances_`,
        aligned with :attr:`processed_features_`. Accessing it raises
        ``AttributeError`` if any base tree was refined with
        :func:`~sgtlearn.tao.TAO_refine`.
    std_feature_importance_ : ndarray of shape (n_logical_features,)
        Population standard deviation of per-tree importances across the
        forest (same alignment and TAO restriction as
        :attr:`mean_feature_importances_`).
    processed_features_ : ProcessedFeatures
        Logical features resolved once and shared by every base tree.

    See Also
    --------
    sgtlearn.SGTClassifier : Single-tree base estimator.
    sgtlearn.RandomSGForestRegressor : Regression counterpart.
    sklearn.ensemble.RandomForestClassifier : Standard CART forest with the
        same prediction semantics.

    Examples
    --------
    >>> from sklearn.datasets import make_classification
    >>> from sgtlearn.ensemble import RandomSGForestClassifier
    >>> X, y = make_classification(n_samples=500, random_state=0)
    >>> clf = RandomSGForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    >>> clf.predict(X[:5]).shape
    (5,)
    """

    def __init__(
        self,
        n_estimators: int = 100,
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
        max_features: float | str | None = "sqrt",
        bootstrap: bool = True,
        max_samples: float | None = None,
        random_state: int | np.random.RandomState | None = None,
        class_weight: Mapping[Any, float] | Sequence[Mapping[Any, float]] | None = None,
        pairwise_candidates: float = 0,
        pairwise_penalty: float = 0.0,
        branching_penalty: float = 0.0,
        n_jobs: int | None = None,
        verbose: int = 0,
    ) -> None:
        self.class_weight = class_weight
        super().__init__(
            n_estimators=n_estimators,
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
            max_features=max_features,
            bootstrap=bootstrap,
            max_samples=max_samples,
            random_state=random_state,
            pairwise_candidates=pairwise_candidates,
            pairwise_penalty=pairwise_penalty,
            branching_penalty=branching_penalty,
            n_jobs=n_jobs,
            verbose=verbose,
        )

    def _check_X_y(
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        X32, _, y_enc, encoders, classes_list, n_classes_list, sw = (
            _validate_classification_X_y(
                X,
                y,
                sample_weight,
                class_weight=self.class_weight,
                estimator_name="RandomSGForestClassifier",
            )
        )
        _, self.classes_, self.n_classes_ = unwrap_classifier_public_attrs(
            encoders, classes_list, n_classes_list, y_enc.shape[1]
        )
        self._label_encoders_ = list(encoders)
        return X32, y_enc, sw

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        *,
        y_probs: np.ndarray | Sequence[np.ndarray] | None = None,
        feature_dict: Mapping[int | str, Sequence[int | str]] | None = None,
        processed_features: ProcessedFeatures | None = None,
    ) -> RandomSGForestClassifier:
        """Fit the forest on ``X`` and either hard labels ``y`` or soft ``y_probs``.

        Exactly one of ``y`` or ``y_probs`` must be provided.
        """
        if (y is None) == (y_probs is None):
            if y is None:
                raise ValueError(
                    f"{type(self).__name__} requires y to be passed, but the "
                    "target y is None (pass either y or y_probs)."
                )
            raise ValueError("Specify exactly one of y or y_probs, not both.")
        if y_probs is None:
            assert y is not None
            super().fit(
                X,
                y,
                sample_weight=sample_weight,
                feature_dict=feature_dict,
                processed_features=processed_features,
            )
            return self

        _validate_int("n_estimators", self.n_estimators, 1)
        _validate_inner_discretizer(self.inner_discretizer)
        if not self.bootstrap and self.max_samples is not None:
            raise ValueError("max_samples can only be set when bootstrap=True.")

        with _restore_on_error(self):
            column_names = _column_names_from_X(X)
            X32, probs_list, encoders, classes_list, n_classes_list, sw = (
                _validate_classification_X_y_probs(
                    X,
                    y_probs,
                    sample_weight,
                    class_weight=self.class_weight,
                    estimator_name="RandomSGForestClassifier",
                )
            )
            n_outputs = len(probs_list)
            _, self.classes_, self.n_classes_ = unwrap_classifier_public_attrs(
                encoders, classes_list, n_classes_list, n_outputs
            )
            self._label_encoders_ = list(encoders)
            y_target: Any = probs_list[0] if n_outputs == 1 else probs_list
            self._fit_validated(
                X32=X32,
                y_target=y_target,
                sw=sw,
                n_outputs=n_outputs,
                column_names=column_names,
                feature_dict=feature_dict,
                processed_features=processed_features,
                is_probs=True,
            )

        return self

    def _make_tree(self, tree_seed: int, tree_kw: dict[str, Any]) -> SGTClassifier:
        tree = SGTClassifier(**tree_kw, random_state=tree_seed)
        tree.classes_ = self.classes_
        tree.n_classes_ = self.n_classes_
        tree.n_outputs_ = self.n_outputs_
        return tree

    def predict_proba(self, X: np.ndarray) -> Any:
        """Class probabilities averaged over trees, aligned with :attr:`classes_`.

        Single output: an array of shape ``(n_samples, n_classes)``.
        Multi-output: a list of such arrays, one per output (sklearn
        convention).
        """
        X32 = self._check_predict_X(X)
        n_outputs = self.n_outputs_
        n_trees = float(len(self.estimators_))
        n_classes_list = (
            [int(self.n_classes_)]
            if n_outputs == 1
            else [int(k) for k in self.n_classes_]
        )
        n_jobs = self._predict_n_jobs(X32.shape[0])
        if n_jobs == 1:
            accs, nonzero_trees, nonzero_rows = _accumulate_proba_chunk(
                self.estimators_, X32, n_outputs, n_classes_list
            )
        else:
            chunks = [self.estimators_[i::n_jobs] for i in range(n_jobs)]
            results = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_accumulate_proba_chunk)(chunk, X32, n_outputs, n_classes_list)
                for chunk in chunks
            )
            accs, nonzero_trees, nonzero_rows = results[0]
            for c_accs, c_nz_trees, c_nz_rows in results[1:]:
                for o in range(n_outputs):
                    accs[o] += c_accs[o]
                    nonzero_trees[o] += c_nz_trees[o]
                    if c_nz_rows[o] is not None:
                        if nonzero_rows[o] is None:
                            nonzero_rows[o] = c_nz_rows[o]
                        else:
                            nonzero_rows[o] += c_nz_rows[o]

        for o in range(n_outputs):
            acc = accs[o]
            row_sums = acc.sum(axis=1, keepdims=True)
            nz_rows = nonzero_rows[o]
            if nz_rows is None:
                if row_sums.all():
                    acc /= row_sums
                else:
                    np.divide(acc, row_sums, out=acc, where=row_sums > 0)
            else:
                nz_rows += nonzero_trees[o]
                mask = row_sums > 0
                scale = np.zeros_like(row_sums)
                scale[mask] = nz_rows[mask] / (n_trees * row_sums[mask])
                acc *= scale
        return accs[0] if n_outputs == 1 else accs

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

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the class with the highest mean probability for each output.

        Returns shape ``(n_samples,)`` for a single output and
        ``(n_samples, n_outputs)`` for multi-output ``y``.
        """
        proba = self.predict_proba(X)
        n_outputs = self.n_outputs_
        classes_list = (
            [np.asarray(self.classes_)]
            if n_outputs == 1
            else [np.asarray(c) for c in self.classes_]
        )
        if n_outputs == 1:
            idx = np.argmax(proba, axis=1)
            return classes_list[0].take(idx, axis=0)
        cols = [
            classes_list[o].take(np.argmax(proba[o], axis=1), axis=0)
            for o in range(n_outputs)
        ]
        return np.column_stack(cols)


__all__ = ["RandomSGForestClassifier"]
