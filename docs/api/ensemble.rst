Ensembles
=========

.. currentmodule:: sgtlearn

Bootstrap-aggregated random forests over Shape Generalized Trees.

Forest ``fit()`` runs ShapeCART induction on each base tree. Apply TAO
refinement after fitting with :func:`~sgtlearn.tao.TAO_refine` (see :doc:`tao`).

Forests forward ``inner_discretizer`` (default ``"multivariate"``),
``inner_max_leaf_nodes`` (default ``32``), ``branching_factor``,
``branching_penalty``, ``pairwise_candidates``, and ``pairwise_penalty`` to
every base tree. Multi-output targets, outer-growth scoring, leaf budgets,
pair screening, and missing-value routing follow the same rules as single
trees; see :doc:`estimators` for the full specification and
:doc:`../tutorials/bivariate-branching` for a worked bivariate example.

:attr:`~sgtlearn.RandomSGForestClassifier.mean_feature_importances_` and
:attr:`~sgtlearn.RandomSGForestClassifier.std_feature_importance_` (and the
regressor counterparts) aggregate per-tree ``feature_importances_`` across the
forest, aligned with
:attr:`~sgtlearn.RandomSGForestClassifier.processed_features_`. They are
unavailable if any base tree has undergone positive-run TAO refinement.

RandomSGForestClassifier
------------------------

.. autoclass:: RandomSGForestClassifier
   :members:
   :inherited-members:
   :show-inheritance:
   :exclude-members: mean_feature_importances_, std_feature_importance_

RandomSGForestRegressor
-----------------------

.. autoclass:: RandomSGForestRegressor
   :members:
   :inherited-members:
   :show-inheritance:
   :exclude-members: mean_feature_importances_, std_feature_importance_
