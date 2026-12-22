Estimators
==========

.. currentmodule:: sgtlearn

Single Shape Generalized Tree estimators following the scikit-learn API.

:meth:`SGTClassifier.fit` and :meth:`SGTRegressor.fit` run ShapeCART induction
only. Apply Tree-Alternating Optimization (TAO) explicitly after fitting with
:func:`~sgtlearn.tao.TAO_refine` (see :doc:`tao`).

After ``fit()``, :attr:`~sgtlearn.BaseShapeCART.feature_importances_` exposes
normalized impurity importances over logical features, aligned with
:attr:`~sgtlearn.BaseShapeCART.processed_features_`. Impurity importances are
unavailable after any positive-run :func:`~sgtlearn.tao.TAO_refine` call; use
permutation importance instead (see :doc:`../tutorials/feature-importance`).

Inner discretization
--------------------

Each continuous feature is discretized into shape-function bins at each node
according to ``inner_discretizer`` (default ``"multivariate"``) and
``inner_max_leaf_nodes`` (default ``8``), along with ``inner_max_depth``,
``inner_min_samples_leaf``, and ``inner_min_impurity_decrease``:

* ``"multivariate"`` (default) — selects candidate thresholds jointly across
  features via a best-first CART discretizer (DPDT/Literati style) under the
  same ``inner_*`` bounds.
* ``"univariate"`` — grows an independent best-first 1D inner tree per feature.

Multi-output targets
--------------------

``y`` may be 1-D ``(n_samples,)`` or 2-D ``(n_samples, n_outputs)``. Outer
split impurity is the arithmetic mean across outputs, so duplicating target
columns does not scale the data term. Return shapes match scikit-learn:

* **Regressor** — :meth:`~SGTRegressor.predict` returns ``(n_samples,)`` or
  ``(n_samples, n_outputs)`` in original target units (targets are standardized
  internally using training-only sample-weighted statistics; impurities and
  penalties use standardized units).
* **Classifier** — :meth:`~SGTClassifier.predict` returns ``(n_samples,)`` for
  one output (including single-column 2-D ``y``) or ``(n_samples, n_outputs)``.
  :attr:`~SGTClassifier.classes_` and :attr:`~SGTClassifier.n_classes_` are a
  1-D array / int for one output, or a per-output list for multi-output;
  :meth:`~SGTClassifier.predict_proba` returns an array or a list of arrays.
* **class_weight** — pass one dict for all outputs or a list of dicts (one per
  output). Weights combine multiplicatively into a single ``sample_weight``
  vector.

Soft-probability fitting (``y_probs``)
--------------------------------------

:class:`~sgtlearn.SGTClassifier` and
:class:`~sgtlearn.RandomSGForestClassifier` natively fit on soft class
probability matrices via ``fit(X, y=None, y_probs=...)`` without sample
duplication. ``y_probs`` accepts a single 2-D array of shape
``(n_samples, n_classes)`` or a list of per-output 2-D arrays (for multi-output
classification) with non-negative rows summing to 1. Impurity calculations use
the soft class masses directly in C++ while keeping unweighted sample counts
for ``min_samples_leaf`` and ``inner_min_samples_leaf``. See
:doc:`../tutorials/distilling-tabular-foundation-models` for a teacher-agnostic
distillation walkthrough.

Regularized outer growth
------------------------

Outer growth is always best-first and ranks candidates by root-weight-normalized,
output-averaged impurity improvement (matching ``scikit-learn``). For an actual
``k``-child split with total root weight ``W_root``, node weight sum ``W_p``,
and child weight sums ``W_c``:

.. math::

   \frac{W_p H_p - \sum_c W_c H_c}{W_{\text{root}}} - \alpha - \lambda(k - 2) - \gamma I_{\text{pair}}

where ``alpha`` is ``min_impurity_decrease``, ``lambda`` is
``branching_penalty`` (default ``0.0``; distinct from TAO's ``lambda_``), and
``gamma`` is ``pairwise_penalty``. Because the gain is normalized by
``W_root``, all three outer penalties are invariant to dataset size and uniform
rescaling of ``sample_weight``. Only finite scores strictly greater than double
machine epsilon are accepted.

``max_leaf_nodes`` is a strict leaf budget: an actual ``k``-child split
consumes ``k - 1`` additional leaves. Candidates are retained by actual
occupied arity so a tightening budget can select a feasible split without
re-searching.

SGTClassifier
-------------

.. autoclass:: SGTClassifier
   :members:
   :inherited-members:
   :show-inheritance:
   :exclude-members: feature_importances_, processed_features_

SGTRegressor
------------

.. autoclass:: SGTRegressor
   :members:
   :inherited-members:
   :show-inheritance:
   :exclude-members: feature_importances_, processed_features_

BaseShapeCART
-------------

.. autoclass:: BaseShapeCART
   :members:
   :show-inheritance:

Feature configuration
---------------------

Group columns into logical features (such as one-hot categorical blocks) by
passing ``feature_dict`` to ``fit()``, or pre-resolve once with
:func:`configure_feature_dict` and pass ``processed_features``.

.. autofunction:: configure_feature_dict

.. autoclass:: sgtlearn._features.ProcessedFeatures
   :members:

Bivariate branching (Shape²CART)
---------------------------------

All four tree and forest estimators support opt-in bivariate splits via
``pairwise_candidates`` (default ``0``, disabled). Set ``pairwise_candidates``
to a positive integer (absolute pair count) or float (fraction of logical
features, rounded up; ``0.5`` is a practical starting point). Pairs are formed
within the node's ``max_features`` logical-feature subset, screened by lowest
raw weighted impurity per eligible feature, and penalized by
``pairwise_penalty`` (default ``0.0``).

Each retained pair fits an axis-aligned CART over the two logical features
(continuous or grouped categorical), supporting multi-way outer branching and
joint missing-value routing. Without TAO, pair impurity gains are split equally
between the two features, and accessing ``feature_importances_`` emits a
warning. Pair-aware TAO is controlled by ``tao_pair_scale`` on
:func:`~sgtlearn.tao.TAO_refine`. See :doc:`../tutorials/bivariate-branching`
for worked examples and routing heatmaps.
