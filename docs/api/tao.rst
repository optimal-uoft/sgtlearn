TAO refinement
==============

Tree-Alternating Optimization (TAO) refines an already fitted ShapeCART tree or
random forest **in place**. It traverses internal nodes bottom-up and replaces
a node's routing rule when doing so improves its penalized training objective
(weighted reward minus the ``lambda_`` complexity cost). Tree topology is
preserved while leaf statistics refresh as routing changes.

Univariate candidates are fit on one input column at a time across all columns
(ignoring ``max_features`` and ``feature_dict`` grouping, with one-hot columns
treated as numeric). Bivariate candidates are restricted to the node's retained
pairs from initial screening.

Starting in v1.0.0, estimator ``fit()`` runs ShapeCART only. Call
:func:`~sgtlearn.tao.TAO_refine` explicitly after fitting:

.. code-block:: python

   from sgtlearn import TAO_refine  # or: from sgtlearn import tao

TAO parameters
--------------

``n_runs`` : int, default=1
    Maximum number of bottom-up passes (stops early if a pass makes no change).

``lambda_`` : float, default=1e-4
    Per-sample complexity rate. At each internal node, a non-constant routing
    rule must beat the constant dummy rule by more than ``lambda_ * n_node`` in
    weighted reward units (``n_node`` is the unweighted count of training
    samples reaching the node). With ``lambda_=0.0``, weighted training loss
    does not increase for regression (in standardized target units), and
    weighted training accuracy (mean over outputs) does not decrease for
    classifiers.

``tao_pair_scale`` : float, default=2.0
    Finite, non-negative multiplier for the TAO complexity penalty of a
    retained bivariate candidate. Independent of ``pairwise_penalty``. See
    :doc:`../tutorials/bivariate-branching` for tuning guidance.

``sample_weight`` : array-like of shape (n_samples,), optional
    Per-sample weights for refinement.

``n_jobs`` : int, optional
    Parallelism across base trees when refining a random forest (defaults to
    ``forest.n_jobs``).

.. warning::

   Impurity-based feature importances are unavailable after any
   :func:`~sgtlearn.tao.TAO_refine` call with ``n_runs > 0``. Use held-out
   permutation importance instead.

Usage
-----

Single tree
~~~~~~~~~~~

.. code-block:: python

   from sklearn.datasets import load_breast_cancer
   from sgtlearn import SGTClassifier, TAO_refine

   X, y = load_breast_cancer(return_X_y=True)
   tree = SGTClassifier(max_depth=4, random_state=42).fit(X, y)

   # Refine in place; returns the estimator for chaining.
   TAO_refine(tree, X, y, n_runs=10)

   # With explicit knobs:
   TAO_refine(tree, X, y, n_runs=15, lambda_=0.0, tao_pair_scale=2.0)

Pass the same ``(X, y)`` used in :meth:`~sgtlearn.SGTClassifier.fit` (in the
original label/target space; regressors reuse their fitted target
standardization). Multi-output ``y`` is supported: single-output classification
keeps only the best children in the care set, while multi-output classification
and regression use an all-but-worst care set.

Random forest
~~~~~~~~~~~~~

:func:`~sgtlearn.tao.TAO_refine` refines each base tree in ``estimators_``,
parallelizing across trees using ``n_jobs`` (defaulting to ``forest.n_jobs``):

.. code-block:: python

   from sgtlearn import RandomSGForestClassifier, TAO_refine

   forest = RandomSGForestClassifier(
       n_estimators=20, max_depth=4, random_state=42, n_jobs=-1
   ).fit(X, y)

   TAO_refine(forest, X, y, n_runs=10)
   TAO_refine(forest, X, y, n_runs=10, n_jobs=4)

:class:`~sgtlearn.SGTRegressor` and :class:`~sgtlearn.RandomSGForestRegressor`
use the same interface.

Migrating from v0.x
-------------------

In v1.0.0 (`issue #93 <https://github.com/optimal-uoft/sgtlearn/issues/93>`_),
``tao_n_runs``, ``tao_lambda``, and ``tao_pair_scale`` were removed from
estimator constructors. Fit the ShapeCART estimator first, then call
:func:`~sgtlearn.tao.TAO_refine` explicitly.

API reference
-------------

.. autofunction:: sgtlearn.tao.TAO_refine
