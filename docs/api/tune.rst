Hyperparameter Tuning
=====================

.. currentmodule:: sgtlearn.tune

``sgtlearn.tune`` provides recommended search spaces for ShapeCART estimators
(:class:`~sgtlearn.SGTClassifier`, :class:`~sgtlearn.SGTRegressor`,
:class:`~sgtlearn.RandomSGForestClassifier`,
:class:`~sgtlearn.RandomSGForestRegressor`) and Literati optimal trees
(:class:`~sgtlearn.optimal.LiteratiClassifier`,
:class:`~sgtlearn.optimal.LiteratiRegressor`).

- :func:`suggested_params` and :func:`suggested_literati_params` return finite
  parameter grids for scikit-learn ``GridSearchCV`` and ``RandomizedSearchCV``
  without requiring Optuna.
- :func:`suggest_params` and :func:`suggest_literati_params` sample from an
  Optuna ``Trial`` or ``FixedTrial`` (install ``pip install "sgtlearn[tune]"``).

See :doc:`../tutorials/hyperparameter-tuning` for worked examples.

ShapeCART & Forests
-------------------

.. autofunction:: suggested_params

.. autofunction:: suggest_params

Literati Optimal Trees
----------------------

.. autofunction:: suggested_literati_params

.. autofunction:: suggest_literati_params
