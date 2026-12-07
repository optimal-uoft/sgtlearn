"""Tests for Literati visualization (``export_text``, ``export_graphviz``, ``plot_tree``)."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_regression
from sklearn.exceptions import NotFittedError

from sgtlearn import export_graphviz, export_text, plot_tree
from sgtlearn._export import (
    _DEFAULT_PALETTE_COLORS,
    _child_regions,
    _darken_for_text,
    _route_samples,
    _thin_tick_labels,
)
from sgtlearn.optimal import LiteratiClassifier, LiteratiRegressor

_HAS_LITERATI_TREE_EXPORT = hasattr(LiteratiClassifier, "tree_export")
requires_literati_export = pytest.mark.skipif(
    not _HAS_LITERATI_TREE_EXPORT,
    reason="Requires Literati.tree_export() native binding",
)


class _StubLiteratiClassifier(LiteratiClassifier):
    """Minimal fitted LiteratiClassifier stub for unit-testing _export.py."""

    def __init__(self, tree_dict: dict, n_features: int, classes: list):
        self._engine_ = object()
        self._tree = tree_dict
        self.n_features_in_ = n_features
        self.classes_ = np.asarray(classes)

    def tree_export(self) -> dict:
        return self._tree


class _StubLiteratiRegressor(LiteratiRegressor):
    """Minimal fitted LiteratiRegressor stub for unit-testing _export.py."""

    def __init__(self, tree_dict: dict, n_features: int):
        self._engine_ = object()
        self._tree = tree_dict
        self.n_features_in_ = n_features

    def tree_export(self) -> dict:
        return self._tree


def _sample_literati_clf_tree() -> dict:
    return {
        "num_partitions": 2,
        "num_nodes": 5,
        "root_index": 0,
        "num_outputs": 1,
        "criterion": "misclassification",
        "input_dtype": "float64",
        "num_classes": [3],
        "classes_per_output": [3],
        "nodes": [
            {
                "id": 0,
                "depth": 0,
                "is_leaf": False,
                "impurity": 0.60,
                "n_samples": 100,
                "class_counts": [[40, 35, 25]],
                "feature": 0,
                "features": [0],
                "is_categorical": False,
                "thresholds": [-0.5, 0.25, 0.30, 1.0],
                "bin_to_partition": [0, 1, 0, 1, 0],
                "nan_prediction_partition": None,
                "children": [1, 2],
            },
            {
                "id": 1,
                "depth": 1,
                "is_leaf": False,
                "impurity": 0.30,
                "n_samples": 60,
                "class_counts": [[35, 20, 5]],
                "feature": 1,
                "features": [1],
                "is_categorical": False,
                "thresholds": [0.0],
                "bin_to_partition": [0, 1],
                "nan_prediction_partition": None,
                "children": [3, 4],
            },
            {
                "id": 2,
                "depth": 1,
                "is_leaf": True,
                "impurity": 0.25,
                "n_samples": 40,
                "class_counts": [[5, 15, 20]],
                "feature": None,
                "features": [],
                "thresholds": [],
                "bin_to_partition": [],
                "children": [],
            },
            {
                "id": 3,
                "depth": 2,
                "is_leaf": True,
                "impurity": 0.10,
                "n_samples": 35,
                "class_counts": [[32, 3, 0]],
                "feature": None,
                "features": [],
                "thresholds": [],
                "bin_to_partition": [],
                "children": [],
            },
            {
                "id": 4,
                "depth": 2,
                "is_leaf": True,
                "impurity": 0.20,
                "n_samples": 25,
                "class_counts": [[3, 17, 5]],
                "feature": None,
                "features": [],
                "thresholds": [],
                "bin_to_partition": [],
                "children": [],
            },
        ],
    }


def _sample_literati_reg_tree() -> dict:
    return {
        "num_partitions": 2,
        "num_nodes": 3,
        "root_index": 0,
        "num_outputs": 1,
        "criterion": "squared_error",
        "input_dtype": "float64",
        "nodes": [
            {
                "id": 0,
                "depth": 0,
                "is_leaf": False,
                "impurity": 1.25,
                "n_samples": 40,
                "value": None,
                "feature": 0,
                "features": [0],
                "is_categorical": False,
                "thresholds": [1.0, 2.0],
                "bin_to_partition": [0, 1, 0],
                "nan_prediction_partition": None,
                "children": [1, 2],
            },
            {
                "id": 1,
                "depth": 1,
                "is_leaf": True,
                "impurity": 0.10,
                "n_samples": 25,
                "value": -1.5,
                "feature": None,
                "features": [],
                "thresholds": [],
                "bin_to_partition": [],
                "children": [],
            },
            {
                "id": 2,
                "depth": 1,
                "is_leaf": True,
                "impurity": 0.05,
                "n_samples": 15,
                "value": 2.75,
                "feature": None,
                "features": [],
                "thresholds": [],
                "bin_to_partition": [],
                "children": [],
            },
        ],
    }


# ---------------------------------------------------------------------------
# Unit tests for Literati support & visual legibility helpers in _export.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", [export_text, export_graphviz, plot_tree])
@pytest.mark.parametrize("cls", [LiteratiClassifier, LiteratiRegressor])
def test_unfitted_literati_raises_not_fitted(fn, cls):
    with pytest.raises(NotFittedError):
        fn(cls())


def test_literati_child_regions_omit_missing_when_nan_partition_is_none():
    tree = _sample_literati_clf_tree()
    regions = _child_regions(tree["nodes"][0])
    for region in regions:
        for box in region:
            for cond in box:
                assert cond[0] not in ("nan", "none")


def test_literati_stub_export_text_graphviz_and_plot_tree_no_missing():
    est = _StubLiteratiClassifier(_sample_literati_clf_tree(), 2, ["a", "b", "c"])
    assert not hasattr(est, "feature_names_in_")  # ndarray-fit Literati omits it

    txt = export_text(est)
    assert "X[0]" in txt
    assert "missing" not in txt.lower()
    assert "class: a" in txt
    assert "class: b" in txt
    assert "class: c" in txt

    dot = export_graphviz(est, feature_names=["f0", "f1"], class_names=["A", "B", "C"])
    assert dot is not None
    assert "digraph Tree" in dot
    assert "missing" not in dot.lower()
    assert "f0" in dot

    X = np.random.default_rng(0).normal(size=(100, 2))
    artists_no_x = plot_tree(est)
    plt.close("all")
    artists_with_x = plot_tree(est, X=X, class_names=True, label="all", impurity=True)
    plt.close("all")
    assert artists_no_x and artists_with_x

    def patch_count(artists):
        return sum(len(a.patches) for a in artists if hasattr(a, "patches"))

    assert patch_count(artists_with_x) > patch_count(artists_no_x)


def test_literati_stub_regressor_export_and_plot():
    est = _StubLiteratiRegressor(_sample_literati_reg_tree(), 1)
    txt = export_text(est, feature_names=["x"])
    assert "missing" not in txt.lower()
    assert "value: -1.50" in txt
    assert "value: 2.75" in txt

    dot = export_graphviz(est, filled=True)
    assert dot is not None and "missing" not in dot.lower()

    X = np.linspace(0.0, 3.0, 40)[:, None]
    artists = plot_tree(est, X=X, max_depth=1, label="all", impurity=True)
    plt.close("all")
    assert artists


def test_route_samples_preserves_float64_precision():
    t = 1.0 + 1e-11
    tree = {
        "root_index": 0,
        "input_dtype": "float64",
        "nodes": [
            {
                "id": 0,
                "is_leaf": False,
                "feature": 0,
                "features": [0],
                "is_categorical": False,
                "thresholds": [t],
                "bin_to_partition": [0, 1],
                "nan_prediction_partition": None,
                "children": [1, 2],
            },
            {"id": 1, "is_leaf": True, "children": []},
            {"id": 2, "is_leaf": True, "children": []},
        ],
    }
    # Both values collapse to float32(1.0), but float64 routing distinguishes them.
    X = np.array([[1.0], [1.0 + 2e-11]], dtype=np.float64)
    reach = _route_samples(tree, X)
    assert reach[1].tolist() == [0]
    assert reach[2].tolist() == [1]


def test_darken_for_text_guarantees_legible_contrast():
    for color in _DEFAULT_PALETTE_COLORS:
        r, g, b = _darken_for_text(color)
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        assert lum <= 0.35, f"{color} remained too light (lum={lum:.3f})"


def test_thin_tick_labels_avoids_collisions_and_keeps_nan():
    ticks = [0.0, 0.02, 0.5, 0.98, 1.0]
    labels = ["0.00", "0.02", "0.50", "0.98", "NaN"]
    thinned = _thin_tick_labels(
        ticks, labels, x_span=1.0, panel_width_pts=100.0, fontsize=8, keep_last=True
    )
    assert len(thinned) == len(ticks)
    assert thinned[0] == "0.00"
    assert thinned[1] == ""  # too close to 0.00
    assert thinned[2] == "0.50"
    assert thinned[3] == ""  # dropped in favor of pinned NaN
    assert thinned[4] == "NaN"


# ---------------------------------------------------------------------------
# End-to-end integration tests with fitted LiteratiClassifier / LiteratiRegressor
# ---------------------------------------------------------------------------


@requires_literati_export
@pytest.mark.parametrize("max_order", [1, 2, 3])
def test_literati_classifier_binary_exports_and_plots(max_order):
    X, y = make_classification(
        n_samples=160,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        random_state=0,
    )
    clf = LiteratiClassifier(
        max_depth=2,
        max_order=max_order,
        n_candidates_list=8,
        time_limit=5.0,
        n_jobs=1,
    ).fit(X, y)

    txt = export_text(clf, feature_names=["a", "b", "c", "d"], class_names=["neg", "pos"])
    assert "missing" not in txt.lower()
    assert "class: neg" in txt or "class: pos" in txt

    dot = export_graphviz(clf, X=X, filled=True)
    assert dot is not None
    assert "digraph Tree" in dot
    assert "missing" not in dot.lower()

    artists_no_x = plot_tree(clf, class_names=True)
    plt.close("all")
    artists_with_x = plot_tree(
        clf, X=X, max_depth=1, class_names=["neg", "pos"], label="all", impurity=True
    )
    plt.close("all")
    assert artists_no_x and artists_with_x

    # Verify _route_samples matches predict() on every training sample.
    tree = clf.tree_export()
    reach = _route_samples(tree, X)
    nodes = {n["id"]: n for n in tree["nodes"]}
    preds = clf.predict(X)
    for nid, rows in reach.items():
        if nodes[nid]["is_leaf"] and len(rows):
            leaf_cls = clf.classes_[int(np.argmax(nodes[nid]["class_counts"][0]))]
            assert np.all(preds[rows] == leaf_cls)


@requires_literati_export
def test_literati_classifier_multiclass_dataframe_and_labels():
    rng = np.random.default_rng(1)
    X_np = rng.normal(size=(150, 3))
    y_idx = np.where(X_np[:, 0] < -0.5, 0, np.where(X_np[:, 0] > 0.5, 2, 1))
    y = np.array(["alpha", "beta", "gamma"])[y_idx]
    df = pd.DataFrame(X_np, columns=["feat_x", "feat_y", "feat_z"])

    clf = LiteratiClassifier(
        max_depth=2, max_order=2, n_candidates_list=8, time_limit=5.0, n_jobs=1
    ).fit(df, y)

    txt = export_text(clf, show_weights=True)
    assert "feat_x" in txt
    assert "missing" not in txt.lower()
    assert "weights:" in txt

    artists = plot_tree(clf, X=df, class_names=True, label="all", impurity=True)
    plt.close("all")
    texts = " ".join(a.get_text() for a in artists if hasattr(a, "get_text"))
    assert "misclassification =" in texts


@requires_literati_export
@pytest.mark.parametrize("max_order", [1, 2, 3])
def test_literati_regressor_exports_and_plots(max_order):
    X, y = make_regression(n_samples=140, n_features=3, noise=0.1, random_state=2)
    reg = LiteratiRegressor(
        max_depth=2,
        max_order=max_order,
        n_candidates_list=8,
        time_limit=5.0,
        n_jobs=1,
    ).fit(X, y)

    txt = export_text(reg)
    assert "missing" not in txt.lower()
    assert "value:" in txt

    dot = export_graphviz(reg, X=X, filled=True)
    assert dot is not None
    assert "missing" not in dot.lower()

    artists = plot_tree(reg, X=X, label="all", impurity=True)
    plt.close("all")
    texts = " ".join(a.get_text() for a in artists if hasattr(a, "get_text"))
    assert "squared_error =" in texts

    # Verify _route_samples matches predict() on every training sample.
    tree = reg.tree_export()
    reach = _route_samples(tree, X)
    nodes = {n["id"]: n for n in tree["nodes"]}
    preds = reg.predict(X)
    for nid, rows in reach.items():
        if nodes[nid]["is_leaf"] and len(rows):
            np.testing.assert_allclose(preds[rows], nodes[nid]["value"], rtol=1e-12)


@requires_literati_export
def test_literati_depth_zero_leaf_only():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    clf = LiteratiClassifier(max_depth=0, n_jobs=1).fit(X, [0, 0, 1, 1])
    reg = LiteratiRegressor(max_depth=0, n_jobs=1).fit(X, [1.0, 2.0, 3.0, 4.0])

    assert "class:" in export_text(clf)
    assert "value:" in export_text(reg)
    assert export_graphviz(clf) is not None
    assert export_graphviz(reg) is not None
    assert plot_tree(clf, X=X)
    plt.close("all")
    assert plot_tree(reg, X=X)
    plt.close("all")
