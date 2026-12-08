API Reference
=============

Core estimators, TAO refinement, plotting/export, and datasets are re-exported
from the top-level ``sgtlearn`` package. Optimal trees and hyperparameter
tuning helpers live in ``sgtlearn.optimal`` and ``sgtlearn.tune``.

.. currentmodule:: sgtlearn

.. autosummary::
   :nosignatures:

   SGTClassifier
   SGTRegressor
   RandomSGForestClassifier
   RandomSGForestRegressor
   plot_tree
   configure_feature_dict
   export_text
   export_graphviz
   make_plus
   tao.TAO_refine

.. toctree::
   :maxdepth: 2

   estimators
   ensemble
   optimal
   tao
   tune
   plotting
   datasets
