"""Shape-generalized trees, forests, TAO refinement, plotting, and export.

Native C++/pybind11 extensions (``ShapeGeneralizedTrees``,
``TreeAlternatingOptimization``, ``_literati``) back the scikit-learn
estimators. Import core ShapeCART estimators, forests, TAO, and export helpers
from this package; import anytime optimal trees from ``sgtlearn.optimal`` and
tuning search spaces from ``sgtlearn.tune``.
"""

from sgtlearn import tao
from sgtlearn._export import export_graphviz, export_text, plot_tree
from sgtlearn.base import (
    BaseShapeCART,
    ProcessedFeatures,
    SGTClassifier,
    SGTRegressor,
    configure_feature_dict,
)
from sgtlearn.datasets import make_plus
from sgtlearn.ensemble import RandomSGForestClassifier, RandomSGForestRegressor
from sgtlearn.tao import TAO_refine

__all__ = [
    "BaseShapeCART",
    "ProcessedFeatures",
    "RandomSGForestClassifier",
    "RandomSGForestRegressor",
    "SGTClassifier",
    "SGTRegressor",
    "TAO_refine",
    "configure_feature_dict",
    "export_graphviz",
    "export_text",
    "make_plus",
    "plot_tree",
    "tao",
]
