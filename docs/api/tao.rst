TAO refinement
================

Tree-Alternating Optimization (TAO) refines an *already fitted* shape-generalized
tree or random forest **in place**. It walks internal nodes bottom-up and replaces
routing rules when doing so does not lower the node's penalized training
objective (weighted reward minus the ``lambda_`` complexity cost).
Tree topology (node structure) is preserved; leaf statistics are refreshed as
routing changes. Univariate candidates are shape functions fit on one input
column at a time, over every column regardless of ``max_features`` or
``feature_dict`` grouping (each one-hot column is treated as numeric);
bivariate candidates are limited to the node's retained pairs.

Starting in v1.0.0, estimator ``fit()`` runs ShapeCART induction only. Apply
TAO explicitly after fitting by calling :func:`~sgtlearn.tao.TAO_refine`
(re-exported at the package root as ``sgtlearn.TAO_refine`` and on
``sgtlearn.tao``):

.. code-block:: python

   from sgtlearn import TAO_refine  # or: from sgtlearn import tao

TAO parameters
--------------

:func:`~sgtlearn.tao.TAO_refine` accepts the following refinement controls:

``n_runs`` : int, default=1
    Maximum number of bottom-up TAO passes to run (TAO stops early once a pass
    makes no change).

``lambda_`` : float, default=1e-4
    Per-sample complexity rate (cost-complexity style). At each internal node, a
    non-constant routing rule must beat the constant dummy rule by more than
    ``lambda_ * n_node`` in weighted reward units to be accepted
    (``n_node``: unweighted count of training samples reaching the node).
    With an explicit ``0.0``, weighted training loss does not increase for
    regression in standardized target units, and weighted training accuracy
    (mean over outputs) does not decrease for classifiers.

``tao_pair_scale`` : float, default=2.0
    Finite, non-negative multiplier for the TAO complexity penalty of a
    retained bivariate candidate. It applies only to that TAO penalty and
    never reuses ``pairwise_penalty``. TAO only reconsiders pairs retained by
    the node's initial pair screening; it does not search new pairs. See
    :doc:`../tutorials/bivariate-branching` for tuning guidance.

``sample_weight`` : array-like of shape (n_samples,), optional
    Per-sample weights for refinement.

``n_jobs`` : int, optional
    Parallelism across base trees when refining a random forest (defaults to
    ``forest.n_jobs``).

.. warning::

   Impurity-based feature importances are unavailable after any TAO call with
   ``n_runs > 0``. Use held-out permutation importance instead.

Usage
-----

Single tree
~~~~~~~~~~~

.. code-block:: python

   from sklearn.datasets import load_breast_cancer
   from sgtlearn import SGTClassifier, TAO_refine

   X, y = load_breast_cancer(return_X_y=True)
   tree = SGTClassifier(max_depth=4, random_state=42).fit(X, y)

   # Refine in place; returns the same estimator for chaining.
   TAO_refine(tree, X, y, n_runs=10)

   # Optional knobs:
   TAO_refine(tree, X, y, n_runs=15, lambda_=0.0, tao_pair_scale=2.0, sample_weight=None)

``y`` must be in the same label space used for :meth:`~sgtlearn.SGTClassifier.fit`.
Pass the **same** ``(X, y)`` used to fit the model (per-sample partitions are not
stored after fit). With an explicit ``lambda_=0``, weighted training loss does not
increase for regression in standardized target units, and weighted training accuracy (mean over outputs)
does not decrease for classifiers. When ``lambda_ > 0``, non-constant routing
rules must improve weighted training reward by more than ``lambda_ * n_node``
to beat the constant dummy rule at each node (``n_node``: unweighted count of
training samples reaching that node).

Multi-output ``y`` is supported with the same shapes as the estimators
(``(n_samples,)`` or ``(n_samples, n_outputs)``). Classification TAO uses an
all-but-worst care set when ``n_outputs > 1`` (matching regression); single-output
classification keeps only the correct (best) children in the care set.

Random forest
~~~~~~~~~~~~~

:func:`~sgtlearn.tao.TAO_refine` dispatches to each fitted base tree in
``estimators_``. Independent refinements can run in parallel:

.. code-block:: python

   from sgtlearn import RandomSGForestClassifier, TAO_refine

   forest = RandomSGForestClassifier(
       n_estimators=20, max_depth=4, random_state=42, n_jobs=-1
   ).fit(X, y)

   # Uses forest.n_jobs by default for parallel TAO across trees.
   TAO_refine(forest, X, y, n_runs=10)

   # Or set parallelism explicitly:
   TAO_refine(forest, X, y, n_runs=10, n_jobs=4)

Regression forests and single :class:`~sgtlearn.SGTRegressor` instances follow the
same API.

Migrating from v0.x
-------------------

In v1.0.0 (`issue #93 <https://github.com/optimal-uoft/sgtlearn/issues/93>`_),
``tao_n_runs``, ``tao_lambda``, and ``tao_pair_scale`` were removed from
estimator constructors. Fit the ShapeCART estimator first and then call
:func:`~sgtlearn.tao.TAO_refine` explicitly with ``n_runs``, ``lambda_``, and
``tao_pair_scale``.

API reference
-------------

.. autofunction:: sgtlearn.tao.TAO_refine
