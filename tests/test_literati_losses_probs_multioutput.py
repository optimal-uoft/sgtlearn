"""Tests for Literati cross-entropy, Brier, soft y_probs, and multi-output targets."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from _literati import LeafEngine
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.utils.estimator_checks import check_requires_y_none

from sgtlearn import export_graphviz, export_text, plot_tree
from sgtlearn._export import _route_samples
from sgtlearn.optimal import LiteratiClassifier, LiteratiRegressor

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_bellman_invariants(est) -> None:
    """Verify AO* Bellman invariants on history_ and final bounds."""
    history = est.history_
    assert history.ndim == 2 and history.shape[1] == 4
    assert history.shape[0] >= 1

    duals = history[:, 1]
    primals = history[:, 2]
    assert np.all(np.isfinite(duals))
    assert np.all(np.isfinite(primals))
    assert np.all(np.diff(duals) >= -1e-11), f"dual decreased: {duals}"
    assert np.all(np.diff(primals) <= 1e-11), f"primal increased: {primals}"
    assert np.all(duals <= primals + 1e-11), f"dual > primal: {duals} vs {primals}"

    assert est.root_dual <= est.root_primal + 1e-11
    if est.is_solved():
        assert est.root_dual == pytest.approx(est.root_primal, rel=1e-11, abs=1e-11)
    else:
        assert est.root_dual < est.root_primal + 1e-11


def _one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(y), n_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


def _soft_cross_entropy(p_true: np.ndarray, q_pred: np.ndarray) -> float:
    """Mean natural-log cross-entropy: -mean(sum_c p_c * ln(q_c))."""
    mask = p_true > 0.0
    safe_q = np.where(mask, q_pred, 1.0)
    return float(-np.sum(np.where(mask, p_true * np.log(safe_q), 0.0)) / p_true.shape[0])


def _brier_avg_mse(p_true: np.ndarray, q_pred: np.ndarray) -> float:
    """Mean squared error averaged across samples and classes."""
    return float(np.mean((q_pred - p_true) ** 2))


def _multioutput_brier_mse(
    p_true_list: list[np.ndarray], q_pred_list: list[np.ndarray]
) -> float:
    """Equal-weight average across outputs of per-output average MSE."""
    return float(np.mean([_brier_avg_mse(p, q) for p, q in zip(p_true_list, q_pred_list)]))


def _multioutput_soft_ce(
    p_true_list: list[np.ndarray], q_pred_list: list[np.ndarray]
) -> float:
    """Equal-weight average across outputs of per-output soft cross-entropy."""
    return float(
        np.mean([_soft_cross_entropy(p, q) for p, q in zip(p_true_list, q_pred_list)])
    )


def _assert_routing_parity_reg(reg: LiteratiRegressor, X: np.ndarray) -> None:
    tree = reg.tree_export()
    reach = _route_samples(tree, X)
    preds = reg.predict(X)
    for node in tree["nodes"]:
        if node["is_leaf"]:
            idxs = reach[node["id"]]
            assert len(idxs) == node["n_samples"]
            if len(idxs) > 0:
                expected = np.asarray(node["value"], dtype=np.float64)
                if reg.n_outputs_ == 1:
                    np.testing.assert_allclose(
                        preds[idxs], expected, rtol=1e-11, atol=1e-11
                    )
                else:
                    np.testing.assert_allclose(
                        preds[idxs],
                        np.broadcast_to(expected, (len(idxs), reg.n_outputs_)),
                        rtol=1e-11,
                        atol=1e-11,
                    )


_SEARCH_PARAMS = {
    "max_depth": 2,
    "max_order": 2,
    "n_candidates_list": 6,
    "n_jobs": 1,
}


def _assert_export_and_plot(est, X: np.ndarray) -> None:
    txt = export_text(est)
    assert isinstance(txt, str) and len(txt) > 0
    dot = export_graphviz(est, X=X)
    assert dot is not None and "digraph Tree" in dot
    artists = plot_tree(est, X=X, label="all", impurity=True)
    assert len(artists) > 0
    plt.close("all")


def _assert_routing_parity_clf(clf: LiteratiClassifier, X: np.ndarray) -> None:
    tree = clf.tree_export()
    reach = _route_samples(tree, X)
    preds = clf.predict(X)
    probas = clf.predict_proba(X)
    classes_list = [clf.classes_] if clf.n_outputs_ == 1 else clf.classes_
    proba_list = [probas] if clf.n_outputs_ == 1 else probas
    pred_cols = (
        [preds] if clf.n_outputs_ == 1 else [preds[:, o] for o in range(clf.n_outputs_)]
    )
    for node in tree["nodes"]:
        if not node["is_leaf"]:
            continue
        idxs = reach[node["id"]]
        assert len(idxs) == node["n_samples"]
        if len(idxs) == 0:
            continue
        counts_per_out = node["class_counts"]
        assert len(counts_per_out) == clf.n_outputs_
        for o in range(clf.n_outputs_):
            counts = np.asarray(counts_per_out[o], dtype=np.float64)
            expected_cls = classes_list[o][int(np.argmax(counts))]
            np.testing.assert_array_equal(pred_cols[o][idxs], expected_cls)
            expected_p = counts / counts.sum()
            np.testing.assert_allclose(
                proba_list[o][idxs],
                np.broadcast_to(expected_p, (len(idxs), len(expected_p))),
                rtol=1e-11,
                atol=1e-11,
            )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def binary_data():
    return make_classification(
        n_samples=120,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        random_state=42,
    )


@pytest.fixture(scope="module")
def multiclass_data():
    return make_classification(
        n_samples=135,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=7,
    )


@pytest.fixture(scope="module")
def multioutput_reg_data():
    return make_regression(
        n_samples=120,
        n_features=5,
        n_informative=4,
        n_targets=3,
        noise=1.5,
        random_state=19,
    )


@pytest.fixture(scope="module")
def hetero_multioutput_clf_data():
    """2-output dataset: output 0 has 2 classes, output 1 has 3 classes (string labels)."""
    X, y1 = make_classification(
        n_samples=135,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=23,
    )
    y0 = (X[:, 0] + 0.5 * X[:, 1] > 0.0).astype(int)
    y_int = np.column_stack([y0, y1])
    y_str = np.column_stack(
        [
            np.array(["neg", "pos"])[y0],
            np.array(["red", "green", "blue"])[y1],
        ]
    )
    return X, y_int, y_str


# ---------------------------------------------------------------------------
# 1. Multi-target LiteratiRegressor (#121)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_targets", [2, 3])
@pytest.mark.parametrize("inner_discretizer", ["multivariate", "univariate"])
def test_multioutput_regressor_bellman_and_shapes(
    multioutput_reg_data, n_targets, inner_discretizer
):
    X, Y_all = multioutput_reg_data
    Y = Y_all[:, :n_targets]

    reg = LiteratiRegressor(
        lambda_=20.0,
        alpha_=5.0,
        inner_discretizer=inner_discretizer,
        **_SEARCH_PARAMS,
    ).fit(X, Y)

    _assert_bellman_invariants(reg)
    assert reg.is_solved()
    assert reg.n_outputs_ == n_targets

    preds = reg.predict(X)
    assert preds.shape == (X.shape[0], n_targets)
    assert np.all(np.isfinite(preds))
    mse_pred = float(np.mean((preds - Y) ** 2))
    mse_const = float(np.mean((Y - Y.mean(axis=0)) ** 2))
    assert mse_pred < mse_const


def test_multioutput_regressor_depth1_exactness_vs_bruteforce():
    """Depth-1 max_order=1 multi-target MSE matches brute-force optimal split."""
    rng = np.random.default_rng(101)
    n = 40
    X = rng.normal(size=(n, 2))
    y0 = np.where(X[:, 0] < 0.1, -2.0, 3.0) + rng.normal(0.0, 0.2, n)
    y1 = np.where(X[:, 0] < 0.1, 4.0, -1.0) + rng.normal(0.0, 0.2, n)
    Y = np.column_stack([y0, y1])

    # Brute-force best single-feature axis-aligned split minimizing average MSE.
    best_mse = float(np.mean((Y - Y.mean(axis=0)) ** 2))
    for f in range(X.shape[1]):
        vals = np.unique(X[:, f])
        for t in 0.5 * (vals[:-1] + vals[1:]):
            left = X[:, f] <= t
            right = ~left
            if not (left.any() and right.any()):
                continue
            sse_l = float(np.sum((Y[left] - Y[left].mean(axis=0)) ** 2))
            sse_r = float(np.sum((Y[right] - Y[right].mean(axis=0)) ** 2))
            mse = (sse_l + sse_r) / (n * Y.shape[1])
            best_mse = min(best_mse, mse)

    reg = LiteratiRegressor(
        max_depth=1,
        max_order=1,
        lambda_=0.0,
        alpha_=0.0,
        n_candidates_list=n,
        n_jobs=1,
        inner_discretizer="multivariate",
    ).fit(X, Y)

    _assert_bellman_invariants(reg)
    assert reg.is_solved()
    actual_mse = float(np.mean((reg.predict(X) - Y) ** 2))
    assert reg.root_primal == pytest.approx(actual_mse, rel=1e-11, abs=1e-11)
    assert actual_mse == pytest.approx(best_mse, rel=1e-11, abs=1e-11)


def test_multioutput_regressor_target_duplication_invariance(multioutput_reg_data):
    """Duplicating a regression target keeps objective and tree identical."""
    X, Y_all = multioutput_reg_data
    y = Y_all[:, 0]
    Y_dup2 = np.column_stack([y, y])
    Y_dup3 = np.column_stack([y, y, y])

    params = {**_SEARCH_PARAMS, "lambda_": 50.0, "alpha_": 10.0}
    single = LiteratiRegressor(**params).fit(X, y)
    dup2 = LiteratiRegressor(**params).fit(X, Y_dup2)
    dup3 = LiteratiRegressor(**params).fit(X, Y_dup3)

    assert dup2.n_outputs_ == 2
    assert dup3.n_outputs_ == 3
    for dup, m in ((dup2, 2), (dup3, 3)):
        _assert_bellman_invariants(dup)
        assert dup.is_solved() == single.is_solved()
        assert dup.get_depth() == single.get_depth()
        assert dup.get_n_leaves() == single.get_n_leaves()
        assert dup.root_primal == pytest.approx(
            single.root_primal, rel=1e-10, abs=1e-10
        )
        assert dup.root_dual == pytest.approx(single.root_dual, rel=1e-10, abs=1e-10)
        p_single = single.predict(X)
        p_dup = dup.predict(X)
        for o in range(m):
            np.testing.assert_allclose(p_dup[:, o], p_single, rtol=1e-10, atol=1e-10)


def test_multioutput_regressor_cache_equivalence(multioutput_reg_data):
    X, Y_all = multioutput_reg_data
    Y = Y_all[:, :2]
    params = {**_SEARCH_PARAMS, "lambda_": 50.0, "alpha_": 10.0}
    cached = LiteratiRegressor(use_cache=True, **params).fit(X, Y)
    uncached = LiteratiRegressor(use_cache=False, **params).fit(X, Y)

    _assert_bellman_invariants(cached)
    _assert_bellman_invariants(uncached)
    assert cached.is_solved() and uncached.is_solved()
    assert cached.root_primal == pytest.approx(
        uncached.root_primal, rel=1e-11, abs=1e-11
    )
    assert cached.root_dual == pytest.approx(uncached.root_dual, rel=1e-11, abs=1e-11)
    np.testing.assert_allclose(cached.predict(X), uncached.predict(X), atol=1e-11)


def test_multioutput_regressor_n_jobs_determinism():
    rng = np.random.default_rng(77)
    n_samples, n_features = 600, 32
    X = rng.normal(size=(n_samples, n_features))
    Y = np.column_stack(
        [
            2.0 * (X[:, 0] > 0.2) + rng.normal(0.0, 0.2, n_samples),
            -3.0 * (X[:, 1] < -0.1) + rng.normal(0.0, 0.2, n_samples),
        ]
    )
    params = {
        "max_depth": 2,
        "max_order": 2,
        "lambda_": 0.2,
        "n_candidates_list": 4,
    }
    r1 = LiteratiRegressor(n_jobs=1, **params).fit(X, Y)
    r_all = LiteratiRegressor(n_jobs=-1, **params).fit(X, Y)

    _assert_bellman_invariants(r1)
    _assert_bellman_invariants(r_all)
    assert r1.is_solved() == r_all.is_solved()
    assert r1.iterations_run_ == r_all.iterations_run_
    assert r1.root_primal == pytest.approx(r_all.root_primal, rel=0.0, abs=1e-11)
    assert r1.root_dual == pytest.approx(r_all.root_dual, rel=0.0, abs=1e-11)
    np.testing.assert_allclose(r1.predict(X), r_all.predict(X), atol=1e-11)


def test_multioutput_regressor_export_and_plot(multioutput_reg_data):
    X, Y_all = multioutput_reg_data
    Y = Y_all[:, :2]
    reg = LiteratiRegressor(lambda_=50.0, alpha_=10.0, **_SEARCH_PARAMS).fit(X, Y)

    raw_nodes = reg.export_tree()
    assert len(raw_nodes) >= 1
    for node in raw_nodes:
        if node.get("is_leaf", False):
            assert isinstance(node["prediction"], list)
            assert len(node["prediction"]) == 2

    exported = reg.tree_export()
    assert exported["criterion"] == "squared_error"
    assert exported["num_outputs"] == 2
    for node in exported["nodes"]:
        if node["is_leaf"]:
            assert isinstance(node["value"], list) and len(node["value"]) == 2
        elif "bin_counts" in node:
            assert len(node["bin_counts"]) >= 1
            for bin_row in node["bin_counts"]:
                assert len(bin_row) == 2
                assert len(bin_row[0]) == 2  # [sum_y, sum_y_sq]

    _assert_routing_parity_reg(reg, X)
    _assert_export_and_plot(reg, X)


# ---------------------------------------------------------------------------
# 2. Multi-target LiteratiClassifier (#121)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("criterion", ["misclassification", "log_loss", "brier"])
@pytest.mark.parametrize("use_string_labels", [False, True])
def test_multioutput_classifier_criteria_and_string_labels(
    hetero_multioutput_clf_data, criterion, use_string_labels
):
    X, y_int, y_str = hetero_multioutput_clf_data
    Y = y_str if use_string_labels else y_int

    clf = LiteratiClassifier(
        criterion=criterion,
        lambda_=0.02,
        alpha_=0.005,
        **_SEARCH_PARAMS,
    ).fit(X, Y)

    _assert_bellman_invariants(clf)
    assert clf.is_solved()
    assert clf.n_outputs_ == 2
    assert clf.n_classes_ == [2, 3]
    assert isinstance(clf.classes_, list) and len(clf.classes_) == 2

    preds = clf.predict(X)
    assert preds.shape == (X.shape[0], 2)
    for o in range(2):
        assert set(preds[:, o]).issubset(set(clf.classes_[o]))

    probas = clf.predict_proba(X)
    assert isinstance(probas, list) and len(probas) == 2
    assert probas[0].shape == (X.shape[0], 2)
    assert probas[1].shape == (X.shape[0], 3)
    for o, p in enumerate(probas):
        assert np.all(p >= -1e-12)
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-11)
        expected_cls = clf.classes_[o][np.argmax(p, axis=1)]
        np.testing.assert_array_equal(preds[:, o], expected_cls)

    with np.errstate(divide="ignore"):
        log_probas = clf.predict_log_proba(X)
        assert isinstance(log_probas, list) and len(log_probas) == 2
        for o in range(2):
            np.testing.assert_allclose(
                log_probas[o], np.log(probas[o]), rtol=1e-12, atol=1e-12
            )


@pytest.mark.parametrize("criterion", ["misclassification", "log_loss", "brier"])
def test_multioutput_classifier_target_duplication_invariance(
    multiclass_data, criterion
):
    """Duplicating a classification target keeps objective and tree identical."""
    X, y = multiclass_data
    Y_dup = np.column_stack([y, y])

    params = {
        **_SEARCH_PARAMS,
        "criterion": criterion,
        "lambda_": 0.02,
        "alpha_": 0.005,
    }
    single = LiteratiClassifier(**params).fit(X, y)
    dup = LiteratiClassifier(**params).fit(X, Y_dup)

    _assert_bellman_invariants(single)
    _assert_bellman_invariants(dup)
    assert dup.n_outputs_ == 2
    assert dup.n_classes_ == [3, 3]
    assert dup.is_solved() == single.is_solved()
    assert dup.get_depth() == single.get_depth()
    assert dup.get_n_leaves() == single.get_n_leaves()
    assert dup.root_primal == pytest.approx(single.root_primal, rel=1e-10, abs=1e-10)
    assert dup.root_dual == pytest.approx(single.root_dual, rel=1e-10, abs=1e-10)

    p_single = single.predict(X)
    p_dup = dup.predict(X)
    proba_single = single.predict_proba(X)
    proba_dup = dup.predict_proba(X)
    for o in range(2):
        np.testing.assert_array_equal(p_dup[:, o], p_single)
        np.testing.assert_allclose(proba_dup[o], proba_single, atol=1e-10)


@pytest.mark.parametrize("criterion", ["misclassification", "log_loss", "brier"])
def test_multioutput_classifier_export_and_plot(hetero_multioutput_clf_data, criterion):
    X, _, y_str = hetero_multioutput_clf_data
    clf = LiteratiClassifier(
        criterion=criterion,
        lambda_=0.02,
        alpha_=0.005,
        **_SEARCH_PARAMS,
    ).fit(X, y_str)

    raw_nodes = clf.export_tree()
    assert len(raw_nodes) >= 1
    for node in raw_nodes:
        if node.get("is_leaf", False):
            assert isinstance(node["pred_class"], list)
            assert len(node["pred_class"]) == 2
            assert node["pred_class"][0] in {"neg", "pos"}
            assert node["pred_class"][1] in {"red", "green", "blue"}

    exported = clf.tree_export()
    assert exported["criterion"] == criterion
    assert exported["num_outputs"] == 2
    assert exported["num_classes"] == [2, 3]
    assert exported["classes_per_output"] == [2, 3]

    _assert_routing_parity_clf(clf, X)
    _assert_export_and_plot(clf, X)


# ---------------------------------------------------------------------------
# 3. Cross-entropy (#119)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("canonical", "aliases", "lambda_", "alpha_"),
    [
        ("log_loss", ("entropy", "log_loss", "cross_entropy"), 0.02, 0.005),
        ("brier", ("brier", "brier_score"), 0.01, 0.002),
    ],
)
def test_criterion_aliases_identical(
    multiclass_data, canonical, aliases, lambda_, alpha_
):
    X, y = multiclass_data
    params = {**_SEARCH_PARAMS, "lambda_": lambda_, "alpha_": alpha_}
    models = [LiteratiClassifier(criterion=name, **params).fit(X, y) for name in aliases]
    ref = models[0]
    assert ref.tree_export()["criterion"] == canonical
    for m in models[1:]:
        assert m.tree_export()["criterion"] == canonical
        assert m.root_primal == pytest.approx(ref.root_primal, rel=0.0, abs=1e-12)
        assert m.root_dual == pytest.approx(ref.root_dual, rel=0.0, abs=1e-12)
        assert m.get_depth() == ref.get_depth()
        assert m.get_n_leaves() == ref.get_n_leaves()
        np.testing.assert_array_equal(m.predict(X), ref.predict(X))
        np.testing.assert_allclose(m.predict_proba(X), ref.predict_proba(X), atol=1e-12)


@pytest.mark.parametrize("dataset_name", ["binary", "multiclass"])
@pytest.mark.parametrize("inner_discretizer", ["multivariate", "univariate"])
def test_cross_entropy_bellman_and_exact_log_loss(
    binary_data, multiclass_data, dataset_name, inner_discretizer
):
    X, y = binary_data if dataset_name == "binary" else multiclass_data

    clf = LiteratiClassifier(
        criterion="log_loss",
        lambda_=0.0,
        alpha_=0.0,
        inner_discretizer=inner_discretizer,
        **_SEARCH_PARAMS,
    ).fit(X, y)

    _assert_bellman_invariants(clf)
    assert clf.is_solved()
    proba = clf.predict_proba(X)
    expected_ll = log_loss(y, proba, labels=clf.classes_)
    assert clf.root_primal == pytest.approx(expected_ll, rel=1e-10, abs=1e-10)
    _assert_routing_parity_clf(clf, X)


@pytest.mark.parametrize("inner_discretizer", ["multivariate", "univariate"])
def test_cross_entropy_cache_equivalence(multiclass_data, inner_discretizer):
    X, y = multiclass_data
    params = {
        **_SEARCH_PARAMS,
        "criterion": "log_loss",
        "lambda_": 0.02,
        "alpha_": 0.005,
        "inner_discretizer": inner_discretizer,
    }
    cached = LiteratiClassifier(use_cache=True, **params).fit(X, y)
    uncached = LiteratiClassifier(use_cache=False, **params).fit(X, y)

    _assert_bellman_invariants(cached)
    _assert_bellman_invariants(uncached)
    assert cached.is_solved() and uncached.is_solved()
    assert cached.root_primal == pytest.approx(
        uncached.root_primal, rel=1e-11, abs=1e-11
    )
    assert cached.root_dual == pytest.approx(uncached.root_dual, rel=1e-11, abs=1e-11)
    np.testing.assert_allclose(cached.predict_proba(X), uncached.predict_proba(X), atol=1e-11)


def test_cross_entropy_n_jobs_determinism():
    rng = np.random.default_rng(55)
    n_samples, n_features = 600, 32
    X = rng.normal(size=(n_samples, n_features))
    y = ((X[:, 0] > 0.3) ^ (X[:, 1] < -0.2)).astype(int)

    params = {
        "criterion": "log_loss",
        "max_depth": 2,
        "max_order": 2,
        "lambda_": 0.03,
        "n_candidates_list": 4,
    }
    c1 = LiteratiClassifier(n_jobs=1, **params).fit(X, y)
    c_all = LiteratiClassifier(n_jobs=-1, **params).fit(X, y)

    _assert_bellman_invariants(c1)
    _assert_bellman_invariants(c_all)
    assert c1.is_solved() == c_all.is_solved()
    assert c1.iterations_run_ == c_all.iterations_run_
    assert c1.root_primal == pytest.approx(c_all.root_primal, rel=0.0, abs=1e-11)
    assert c1.root_dual == pytest.approx(c_all.root_dual, rel=0.0, abs=1e-11)
    np.testing.assert_array_equal(c1.predict(X), c_all.predict(X))


def test_cross_entropy_and_brier_single_class_edge_case():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(40, 3))
    y = np.full(40, 7, dtype=int)

    for criterion in ("log_loss", "brier"):
        clf = LiteratiClassifier(
            criterion=criterion, max_depth=2, n_jobs=1
        ).fit(X, y)
        _assert_bellman_invariants(clf)
        assert clf.is_solved()
        assert clf.get_depth() == 0
        assert clf.get_n_leaves() == 1
        assert clf.n_classes_ == 1
        assert clf.root_primal == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_array_equal(clf.predict(X), y)
        np.testing.assert_allclose(clf.predict_proba(X), np.ones((40, 1)), atol=1e-12)
        with np.errstate(divide="ignore"):
            np.testing.assert_allclose(
                clf.predict_log_proba(X), np.zeros((40, 1)), atol=1e-12
            )


# ---------------------------------------------------------------------------
# 4. Brier score (#119)
# ---------------------------------------------------------------------------


def test_brier_binary_matches_sklearn_brier_score_loss_and_regressor(binary_data):
    X, y = binary_data
    params = {**_SEARCH_PARAMS, "lambda_": 0.0, "alpha_": 0.0}
    clf = LiteratiClassifier(criterion="brier", **params).fit(X, y)
    reg = LiteratiRegressor(**params).fit(X, _one_hot(y, 2))

    _assert_bellman_invariants(clf)
    _assert_bellman_invariants(reg)
    assert clf.is_solved() and reg.is_solved()

    proba = clf.predict_proba(X)
    expected_brier = brier_score_loss(y, proba[:, 1])
    assert clf.root_primal == pytest.approx(expected_brier, rel=1e-10, abs=1e-10)
    assert clf.root_primal == pytest.approx(reg.root_primal, rel=1e-10, abs=1e-10)
    assert clf.root_dual == pytest.approx(reg.root_dual, rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(proba, reg.predict(X), atol=1e-10)


def test_brier_hetero_multioutput_matches_scaled_regressor(hetero_multioutput_clf_data):
    """Multi-output Brier matches multi-target LiteratiRegressor with sqrt(sum(K)/(M*K_o)) scaling."""
    X, y_int, _ = hetero_multioutput_clf_data
    y0_oh = _one_hot(y_int[:, 0], 2)
    y1_oh = _one_hot(y_int[:, 1], 3)
    scales = [np.sqrt(5.0 / (2.0 * 2.0)), np.sqrt(5.0 / (2.0 * 3.0))]
    Y_scaled = np.hstack([y0_oh * scales[0], y1_oh * scales[1]])

    params = {**_SEARCH_PARAMS, "lambda_": 0.01, "alpha_": 0.002}
    clf = LiteratiClassifier(criterion="brier", **params).fit(X, y_int)
    reg = LiteratiRegressor(**params).fit(X, Y_scaled)

    _assert_bellman_invariants(clf)
    _assert_bellman_invariants(reg)
    assert clf.root_primal == pytest.approx(reg.root_primal, rel=1e-10, abs=1e-10)
    assert clf.root_dual == pytest.approx(reg.root_dual, rel=1e-10, abs=1e-10)

    p_reg = reg.predict(X)
    probas = clf.predict_proba(X)
    np.testing.assert_allclose(probas[0], p_reg[:, :2] / scales[0], atol=1e-10)
    np.testing.assert_allclose(probas[1], p_reg[:, 2:] / scales[1], atol=1e-10)


def test_brier_single_output_export_and_plot(multiclass_data):
    X, y = multiclass_data
    clf = LiteratiClassifier(criterion="brier", lambda_=0.01, **_SEARCH_PARAMS).fit(
        X, y
    )

    exported = clf.tree_export()
    assert exported["criterion"] == "brier"
    assert exported["num_outputs"] == 1
    assert exported["num_classes"] == [3]
    _assert_routing_parity_clf(clf, X)
    _assert_export_and_plot(clf, X)


# ---------------------------------------------------------------------------
# 5. Soft probabilities y_probs (#120)
# ---------------------------------------------------------------------------


def test_literati_y_probs_mutual_exclusivity_and_requires_y_none():
    X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0]])
    y = np.array([0, 1, 0, 1])
    y_probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])

    est = LiteratiClassifier(criterion="log_loss")
    with pytest.raises(
        ValueError, match="requires y to be passed, but the target y is None"
    ):
        est.fit(X)
    with pytest.raises(
        ValueError, match="requires y to be passed, but the target y is None"
    ):
        est.fit(X, y=None, y_probs=None)
    check_requires_y_none("LiteratiClassifier", est)

    with pytest.raises(ValueError, match="not both"):
        est.fit(X, y, y_probs=y_probs)
    with pytest.raises(ValueError, match="not both"):
        est.fit(X, y=y, y_probs=y_probs)


@pytest.mark.parametrize("criterion", ["misclassification", "accuracy"])
def test_literati_y_probs_rejects_misclassification(criterion):
    X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0]])
    y_probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])
    est = LiteratiClassifier(criterion=criterion, max_depth=1, n_jobs=1)
    with pytest.raises(ValueError, match="y_probs"):
        est.fit(X, y=None, y_probs=y_probs)


def test_literati_invalid_y_probs_and_criterion_preserve_fitted_state():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    good_probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]])
    clf = LiteratiClassifier(criterion="log_loss", max_depth=1, n_jobs=1)
    clf.fit(X, y=None, y_probs=good_probs)
    before_proba = clf.predict_proba(X).copy()
    before_primal = clf.root_primal

    # Invalid y_probs cases
    bad_nan = good_probs.copy()
    bad_nan[0, 0] = np.nan
    bad_inf = good_probs.copy()
    bad_inf[0, 0] = np.inf
    for bad in (
        np.array([0.2, 0.8, 0.3, 0.7]),  # 1-D
        np.ones((4, 1)),  # 1 class
        good_probs[:3],  # sample mismatch
        np.array([[-0.1, 1.1], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]),  # negative
        np.array([[0.5, 0.2], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]),  # row sum != 1
        bad_nan,  # NaN
        bad_inf,  # inf
    ):
        with pytest.raises(ValueError):
            clf.fit(X, y=None, y_probs=bad)

    # Invalid criterion (including deferred "f1")
    for bad_criterion in ("f1", "gini", "unknown", ""):
        clf.criterion = bad_criterion
        with pytest.raises(ValueError, match="criterion"):
            clf.fit(X, y=None, y_probs=good_probs)

    # Restore valid criterion and confirm previously fitted state is preserved.
    clf.criterion = "log_loss"
    np.testing.assert_allclose(clf.predict_proba(X), before_proba, atol=1e-12)
    assert clf.root_primal == pytest.approx(before_primal, rel=0.0, abs=1e-12)


@pytest.mark.parametrize("criterion", ["log_loss", "brier"])
@pytest.mark.parametrize("dataset_name", ["binary", "multiclass"])
def test_literati_one_hot_y_probs_matches_hard_labels(
    binary_data, multiclass_data, criterion, dataset_name
):
    X, y = binary_data if dataset_name == "binary" else multiclass_data
    n_classes = int(np.max(y)) + 1
    y_oh = _one_hot(y, n_classes)

    params = {
        **_SEARCH_PARAMS,
        "criterion": criterion,
        "lambda_": 0.01,
        "alpha_": 0.002,
    }
    hard = LiteratiClassifier(**params).fit(X, y)
    soft = LiteratiClassifier(**params).fit(X, y=None, y_probs=y_oh)

    _assert_bellman_invariants(hard)
    _assert_bellman_invariants(soft)
    assert soft.root_primal == pytest.approx(hard.root_primal, rel=1e-10, abs=1e-10)
    assert soft.root_dual == pytest.approx(hard.root_dual, rel=1e-10, abs=1e-10)
    assert soft.get_depth() == hard.get_depth()
    assert soft.get_n_leaves() == hard.get_n_leaves()
    np.testing.assert_array_equal(soft.predict(X), hard.predict(X))
    np.testing.assert_allclose(soft.predict_proba(X), hard.predict_proba(X), atol=1e-10)


@pytest.mark.parametrize("criterion", ["log_loss", "brier"])
@pytest.mark.parametrize("inner_discretizer", ["multivariate", "univariate"])
def test_literati_soft_teacher_probs_exact_objective(
    multiclass_data, criterion, inner_discretizer
):
    X, y = multiclass_data
    teacher_probs = LogisticRegression(max_iter=500).fit(X, y).predict_proba(X)

    clf = LiteratiClassifier(
        criterion=criterion,
        lambda_=0.0,
        alpha_=0.0,
        inner_discretizer=inner_discretizer,
        **_SEARCH_PARAMS,
    ).fit(X, y=None, y_probs=teacher_probs)

    _assert_bellman_invariants(clf)
    assert clf.is_solved()
    q = clf.predict_proba(X)
    if criterion == "log_loss":
        expected = _soft_cross_entropy(teacher_probs, q)
    else:
        expected = _brier_avg_mse(teacher_probs, q)
    assert clf.root_primal == pytest.approx(expected, rel=1e-10, abs=1e-10)


@pytest.mark.parametrize("criterion", ["log_loss", "brier"])
def test_literati_constant_soft_probs_stays_single_leaf(criterion):
    rng = np.random.default_rng(31)
    X = rng.normal(size=(40, 3))
    p_const = np.tile(np.array([0.2, 0.5, 0.3], dtype=np.float64), (40, 1))

    clf = LiteratiClassifier(
        criterion=criterion,
        max_depth=3,
        max_order=2,
        lambda_=0.0,
        alpha_=0.0,
        n_jobs=1,
    ).fit(X, y=None, y_probs=p_const)

    _assert_bellman_invariants(clf)
    assert clf.is_solved()
    assert clf.get_depth() == 0
    assert clf.get_n_leaves() == 1
    np.testing.assert_allclose(clf.predict_proba(X), p_const, atol=1e-10)
    expected = (
        _soft_cross_entropy(p_const, p_const)
        if criterion == "log_loss"
        else 0.0
    )
    assert clf.root_primal == pytest.approx(expected, rel=1e-10, abs=1e-10)


@pytest.mark.parametrize("criterion", ["log_loss", "brier"])
def test_literati_multioutput_soft_y_probs_hetero(
    hetero_multioutput_clf_data, criterion
):
    X, y_int, _ = hetero_multioutput_clf_data
    p0 = LogisticRegression(max_iter=500).fit(X, y_int[:, 0]).predict_proba(X)
    p1 = LogisticRegression(max_iter=500).fit(X, y_int[:, 1]).predict_proba(X)
    assert p0.shape[1] == 2 and p1.shape[1] == 3

    clf = LiteratiClassifier(
        criterion=criterion,
        lambda_=0.0,
        alpha_=0.0,
        **_SEARCH_PARAMS,
    ).fit(X, y=None, y_probs=[p0, p1])

    _assert_bellman_invariants(clf)
    assert clf.is_solved()
    assert clf.n_outputs_ == 2
    assert clf.n_classes_ == [2, 3]
    probas = clf.predict_proba(X)
    assert isinstance(probas, list) and len(probas) == 2
    assert probas[0].shape == (X.shape[0], 2)
    assert probas[1].shape == (X.shape[0], 3)

    if criterion == "log_loss":
        expected = _multioutput_soft_ce([p0, p1], probas)
    else:
        expected = _multioutput_brier_mse([p0, p1], probas)
    assert clf.root_primal == pytest.approx(expected, rel=1e-10, abs=1e-10)


def test_literati_rejects_nan_in_X():
    X = np.array([[0.0, 1.0], [np.nan, 0.0], [2.0, 1.0], [3.0, 0.0]])
    y = np.array([0, 1, 0, 1])
    y_probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])

    with pytest.raises(ValueError, match="NaN"):
        LiteratiClassifier(criterion="log_loss").fit(X, y)
    with pytest.raises(ValueError, match="NaN"):
        LiteratiClassifier(criterion="log_loss").fit(X, y=None, y_probs=y_probs)
    with pytest.raises(ValueError, match="NaN"):
        LiteratiRegressor().fit(X, y.astype(float))


# ---------------------------------------------------------------------------
# 6. Native LeafEngine.fit 16-arg positional backward compatibility
# ---------------------------------------------------------------------------


def test_leaf_engine_16_arg_positional_backward_compat(binary_data):
    """Existing 16-arg positional LeafEngine.fit() callers remain compatible."""
    X, y = binary_data
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    y_c = np.ascontiguousarray(y, dtype=np.float64)
    engine = LeafEngine()
    engine.fit(
        X_c,
        y_c,
        False,
        2,
        0.01 * len(y_c),
        0.0,
        1,
        [4, 4],
        30.0,
        True,
        -1,
        False,
        -1,
        [f"f{i}" for i in range(X_c.shape[1])],
        1,
        False,
    )
    assert engine.solved
    assert engine.dual == pytest.approx(engine.primal, rel=0.0, abs=1e-11)
