"""Tree visualization for fitted SGT and Literati estimators.

``plot_tree`` renders a fitted ``SGTClassifier``, ``SGTRegressor``,
``LiteratiClassifier``, or ``LiteratiRegressor`` with matplotlib: every
internal node is drawn as a small panel of its routing bins colored by the
destination child partition (a two-feature heatmap for pair nodes) plus
histograms of ``X`` when it is supplied, and every leaf is drawn as colored
text with the predicted class / value.
``export_text`` returns the same tree as indented routing rules, and
``export_graphviz`` as Graphviz DOT source with the same panels.
"""

from __future__ import annotations

import colorsys
import html
from collections import deque
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from sklearn.utils.validation import check_is_fitted

from sgtlearn.base import SGTClassifier, SGTRegressor
from sgtlearn.optimal import LiteratiClassifier, LiteratiRegressor

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["export_graphviz", "export_text", "plot_tree"]

_CLASSIFIER_TYPES = (SGTClassifier, LiteratiClassifier)
_REGRESSOR_TYPES = (SGTRegressor, LiteratiRegressor)
_SUPPORTED_ESTIMATORS = _CLASSIFIER_TYPES + _REGRESSOR_TYPES


def _is_classifier(estimator: Any) -> bool:
    return isinstance(estimator, _CLASSIFIER_TYPES)


def _check_fitted_estimator(estimator: Any, caller: str) -> None:
    if not isinstance(estimator, _SUPPORTED_ESTIMATORS):
        raise TypeError(
            f"{caller} expects an SGTClassifier, SGTRegressor, "
            f"LiteratiClassifier, or LiteratiRegressor; got "
            f"{type(estimator).__name__}"
        )
    if isinstance(estimator, (SGTClassifier, SGTRegressor)):
        check_is_fitted(estimator, attributes=("_est",))
    else:
        check_is_fitted(estimator)


def _is_drawn_leaf(node: dict, max_depth: int | None) -> bool:
    return bool(
        node["is_leaf"] or (max_depth is not None and node["depth"] >= max_depth)
    )


def _sub_fontsize(fontsize: int | None, delta: int) -> int | None:
    return max(fontsize - delta, 1) if isinstance(fontsize, int) else None


def _nan_partition(node: dict) -> int:
    part = node.get("nan_prediction_partition")
    return 0 if part is None else int(part)


def export_text(
    estimator: Any,
    *,
    feature_names: Sequence[str] | None = None,
    class_names: Sequence[Any] | None = None,
    decimals: int = 2,
    show_weights: bool = False,
) -> str:
    """Return the fitted tree as indented routing rules.

    Each internal node prints one line per child: the inputs routed to that
    child, as merged threshold intervals (univariate nodes), category sets
    (categorical nodes) or the boxes of the pair router (pair nodes). The
    child that receives missing values is marked ``is missing``. As in
    ``predict``, thresholds are compared with ``X`` rounded to float32, and a
    value on a threshold takes the lower side (``<=``).

    Parameters
    ----------
    estimator : SGTClassifier, SGTRegressor, LiteratiClassifier, or LiteratiRegressor
        Fitted estimator to export.
    feature_names : sequence of str, optional
        Names for the input columns. Defaults to ``feature_names_in_`` when
        available, else ``X[i]``. When omitted, multi-column categorical
        features use their ``feature_dict`` names.
    class_names : sequence, optional
        Classifier only: class names, defaulting to ``classes_``. For a
        multi-output classifier, pass one sequence per output.
    decimals : int, default=2
        Digits shown for thresholds, leaf values and weights.
    show_weights : bool, default=False
        Classifier only: also print each leaf's weighted class counts.

    Returns
    -------
    str
        One line per child and leaf, indented by depth.
    """
    tree, feat_names, group_label, names_per_output = _prepare_export(
        estimator, feature_names, class_names, "export_text"
    )
    nodes = {n["id"]: n for n in tree["nodes"]}

    def leaf_text(node: dict) -> str:
        if not _is_classifier(estimator):
            return f"value: {_format_regression_value(node['value'], decimals)}"
        counts = node["class_counts"]
        text = "class: " + _majority_class(counts, names_per_output)
        if show_weights:
            fmt = [_fmt_list(c, decimals) for c in counts]
            text = f"weights: {_per_output(fmt)} {text}"
        return text

    lines: list[str] = []

    def walk(nid: int, depth: int) -> None:
        node = nodes[nid]
        prefix = "|   " * depth + "|--- "
        if node["is_leaf"]:
            lines.append(prefix + leaf_text(node))
            return
        for region, cid in zip(_child_regions(node), node["children"]):
            lines.append(
                prefix + _format_region(region, feat_names, group_label, decimals)
            )
            walk(cid, depth + 1)

    walk(tree["root_index"], 0)
    return "\n".join(lines) + "\n"


def export_graphviz(
    estimator: Any,
    out_file: Any = None,
    *,
    X: Any = None,
    feature_names: Sequence[str] | None = None,
    class_names: Sequence[Any] | None = None,
    filled: bool = False,
    decimals: int = 2,
) -> str | None:
    """Export the fitted tree in Graphviz DOT format, with ``plot_tree`` panels.

    Each internal node is drawn as a panel of its shape function, like
    ``plot_tree``: the routing bins are shaded by the child they route to
    (a heatmap for pair nodes). When ``X`` is given, the panel also shows a
    histogram of the samples that reach the node, with each bar colored by
    its child (marginal histograms for pair nodes), plus a ``NaN`` column
    when any of them are missing. Edges are colored by child. Each edge's
    tooltip holds the inputs routed to that child, using the same rules as
    ``export_text``.

    Panels are drawn with Graphviz HTML-like labels, so the DOT source is
    self-contained and needs no extra package. To render it, install the
    ``graphviz`` Python package and binaries and use ``graphviz.Source(dot)``.

    Parameters
    ----------
    estimator : SGTClassifier, SGTRegressor, LiteratiClassifier, or LiteratiRegressor
        Fitted estimator to export.
    out_file : str, path-like or file object, optional
        Where to write the DOT source. When omitted, it is returned instead.
    X : array-like of shape (n_samples, n_features), optional
        Samples to histogram in each internal node, as in ``plot_tree``.
    feature_names : sequence of str, optional
        Names for the input columns, as in ``export_text``.
    class_names : sequence, optional
        Classifier only: class names, as in ``export_text``.
    filled : bool, default=False
        Fill leaves by majority class (classifier, shaded by purity) or by
        value (regressor, shaded from the smallest to the largest value).
    decimals : int, default=2
        Digits shown for thresholds and values.

    Returns
    -------
    str or None
        The DOT source when ``out_file`` is None, else None.
    """
    tree, feat_names, group_label, names_per_output = _prepare_export(
        estimator, feature_names, class_names, "export_graphviz"
    )
    X_arr = _validate_X(estimator, X)
    reach = _route_samples(tree, X_arr) if X_arr is not None else {}
    is_classifier = _is_classifier(estimator)
    values = [v for n in tree["nodes"] if (v := _first_value(n)) is not None]
    v_lo, v_hi = (min(values), max(values)) if values else (0.0, 0.0)

    def fill(node: dict) -> str:
        """sklearn-style shading; multi-output trees use the first output."""
        if is_classifier:
            counts = np.asarray(node["class_counts"][0], dtype=float)
            if counts.sum() <= 0:
                return "#ffffff"
            p = np.sort(counts / counts.sum())[::-1]
            second = p[1] if len(p) > 1 else 0.0
            return _blend_white(
                _partition_color(int(np.argmax(counts))), (p[0] - second) / (1 - second)
            )
        value = _first_value(node)
        if value is None:
            return "#ffffff"
        alpha = 1.0 if v_hi == v_lo else (value - v_lo) / (v_hi - v_lo)
        return _blend_white(_partition_color(0), alpha)

    def stats(node: dict) -> list[str]:
        lines = [f"samples = {node['n_samples']}"]
        if is_classifier:
            counts = node["class_counts"]
            lines.append(
                "value = " + _per_output([_fmt_list(c, decimals) for c in counts])
            )
            lines.append("class = " + _majority_class(counts, names_per_output))
        elif node["value"] is not None:
            lines.append(f"value = {_format_regression_value(node['value'], decimals)}")
        return lines

    leaf_style = '"filled, rounded"' if filled else '"rounded"'
    lines = [
        "digraph Tree {",
        'node [fontname="helvetica"] ;',
        "edge [penwidth=2] ;",
    ]
    for node in tree["nodes"]:
        nid = node["id"]
        if node["is_leaf"]:
            attrs = f'shape=box, style={leaf_style}, label="{_dot_escape(chr(10).join(stats(node)))}"'
            if filled:
                attrs += f', fillcolor="{fill(node)}"'
            lines.append(f"{nid} [{attrs}] ;")
            continue
        rows = X_arr[reach[nid]] if X_arr is not None else None
        label = _panel_label(node, rows, feat_names, group_label, stats(node), decimals)
        lines.append(f"{nid} [shape=plain, label=<{label}>] ;")
        for k, (region, cid) in enumerate(zip(_child_regions(node), node["children"])):
            tip = _dot_escape(_format_region(region, feat_names, group_label, decimals))
            lines.append(
                f'{nid} -> {cid} [color="{_partition_color(k)}", tooltip="{tip}"] ;'
            )
    lines.append("}")
    dot = "\n".join(lines) + "\n"
    if out_file is None:
        return dot
    if hasattr(out_file, "write"):
        out_file.write(dot)
    else:
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(dot)
    return None


#: Panel geometry for ``export_graphviz`` (pixels and cell counts).
_PANEL_BAR_ROWS = 10  # vertical resolution of a histogram; bars use 8, 2 are headroom
_PANEL_ROW_PX = 5
_PANEL_FINE_COLS = 80  # columns across a continuous axis
_PANEL_FINE_PX = 2
_PANEL_HIST_BINS = 20  # histogram bars across a continuous axis
_PANEL_CAT_PX = 16  # one categorical column or row
_PANEL_PAIR_CELLS = 24  # cells across a continuous pair axis
_PANEL_PAIR_PX = 4
_PANEL_MARGIN_CELLS = 6  # depth of a pair node's marginal histogram
_PANEL_NAN_PX = 18  # fits an 8pt "NaN" label
_PANEL_GAP_PX = 4
_PANEL_TINT = 0.4  # shading strength of the routing background
_PANEL_MARGIN_COLOR = "#9e9e9e"
_PANEL_TICK_COLOR = "#555555"

#: One panel cell: (width px, height px, fill color or None, text or None).
#: Text ``""`` continues the text cell to its left, which then spans it.
_Cell = tuple[int, int, "str | None", "str | None"]


def _partition_color(k: int) -> str:
    return _DEFAULT_PALETTE_COLORS[int(k) % len(_DEFAULT_PALETTE_COLORS)]


def _panel_label(
    node: dict,
    rows: np.ndarray | None,
    feat_names: list[str],
    group_label: Callable[[Sequence[int]], str],
    stats: list[str],
    decimals: int,
) -> str:
    """HTML-like label: feature name, node stats, shape-function panel, captions."""
    if _is_pair_node(node):
        chart, captions = _pair_panel(node, rows, group_label, decimals)
    elif _is_categorical_node(node):
        chart, captions = _categorical_panel(node, rows, feat_names)
    else:
        chart, captions = _univariate_panel(node, rows, decimals)
    title = html.escape(_node_feature_label(node, feat_names, group_label))
    parts = [f"<TR><TD><B>{title}</B></TD></TR>"]
    parts += [_html_text_row(s, 10) for s in stats]
    parts.append(f"<TR><TD>{chart}</TD></TR>")
    parts += [_html_text_row(c, 9) for c in captions]
    return (
        '<TABLE BORDER="1" CELLBORDER="0" CELLSPACING="0" CELLPADDING="2" '
        'STYLE="ROUNDED" BGCOLOR="white">' + "".join(parts) + "</TABLE>"
    )


def _html_text_row(text: str, size: int) -> str:
    return f'<TR><TD><FONT POINT-SIZE="{size}">{html.escape(text)}</FONT></TD></TR>'


def _html_grid(grid: list[list[_Cell]]) -> str:
    """Render rows of cells as a borderless Graphviz table.

    Every row must have the same column widths. Runs of same-colored cells
    become one spanning cell; a 1px ruler row pins each column's width, since
    Graphviz otherwise spreads spanning cells unevenly.
    """
    width = sum(w for w, *_ in grid[0])
    height = sum(row[0][1] for row in grid) + 1
    out = [
        (
            '<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="0" '
            f'FIXEDSIZE="TRUE" WIDTH="{width}" HEIGHT="{height}">'
        )
    ]
    for row in grid:
        out.append("<TR>")
        j = 0
        while j < len(row):
            w, h, color, text = row[j]
            if text is not None:
                span = 1
                while j + span < len(row) and row[j + span][3] == "":
                    w += row[j + span][0]
                    span += 1
                lines = "<BR/>".join(html.escape(t) for t in text.split("\n"))
                body = f'<FONT POINT-SIZE="8">{lines}</FONT>' if text else ""
                out.append(f'<TD COLSPAN="{span}" WIDTH="{w}" HEIGHT="{h}">{body}</TD>')
                j += span
                continue
            # Merge a run of same-colored cells into one spanning cell.
            span = 1
            while j + span < len(row) and row[j + span][2:] == (color, None):
                w += row[j + span][0]
                span += 1
            bg = f' BGCOLOR="{color}"' if color else ""
            out.append(f'<TD COLSPAN="{span}" WIDTH="{w}" HEIGHT="{h}"{bg}></TD>')
            j += span
        out.append("</TR>")
    ruler = "".join(f'<TD WIDTH="{w}" HEIGHT="1"></TD>' for w, *_ in grid[0])
    out.append(f"<TR>{ruler}</TR></TABLE>")
    return "".join(out)


def _bar_rows(
    widths: list[int], parts: list[int | None], counts: list[int] | None
) -> list[list[_Cell]]:
    """Histogram over a shaded routing background, one column per entry.

    ``parts[j]`` is the child of column ``j`` (None leaves a blank gap). With
    ``counts`` None, only the background is drawn.
    """
    top = max(counts or [0]) or 1
    heights = [int(np.ceil(c / top * (_PANEL_BAR_ROWS - 2))) for c in counts or []]
    if counts is None:  # background only: one row of full panel height
        h = _PANEL_BAR_ROWS * _PANEL_ROW_PX
        return [[(w, h, _tint(k), None) for w, k in zip(widths, parts)]]
    grid = []
    for r in range(_PANEL_BAR_ROWS, 0, -1):
        row: list[_Cell] = []
        for w, k, n in zip(widths, parts, heights):
            color = _partition_color(k) if k is not None and n >= r else _tint(k)
            row.append((w, _PANEL_ROW_PX, color, None))
        grid.append(row)
    return grid


def _tint(k: int | None) -> str | None:
    """Light routing-background shade of child ``k`` (None for a gap)."""
    return None if k is None else _blend_white(_partition_color(k), _PANEL_TINT)


def _axis_extent(finite: np.ndarray, thresholds: list[float]) -> tuple[float, float]:
    """Data range when available, else the thresholds padded by one step."""
    if finite.size:
        lo, hi = float(finite.min()), float(finite.max())
    elif thresholds:
        step = (thresholds[-1] - thresholds[0]) / max(len(thresholds) - 1, 1) or 1.0
        lo, hi = thresholds[0] - step, thresholds[-1] + step
    else:
        lo, hi = 0.0, 1.0
    return (lo, hi) if hi > lo else (lo - 0.5, lo + 0.5)


def _univariate_panel(
    node: dict, rows: np.ndarray | None, decimals: int
) -> tuple[str, list[str]]:
    thresholds = list(node["thresholds"])
    b2p = _finite_routing_bins(thresholds, list(node["bin_to_partition"]))
    values = rows[:, int(node["feature"])] if rows is not None else np.empty(0)
    finite = values[np.isfinite(values)]
    lo, hi = _axis_extent(finite, thresholds)
    edges = np.linspace(lo, hi, _PANEL_FINE_COLS + 1)
    parts: list[int | None] = [
        int(b2p[int(np.searchsorted(thresholds, m, side="left"))])
        for m in (edges[:-1] + edges[1:]) / 2
    ]
    widths = [_PANEL_FINE_PX] * _PANEL_FINE_COLS
    counts: list[int] | None = None
    n_missing = values.size - finite.size
    if rows is not None:
        hist, _ = np.histogram(finite, bins=_PANEL_HIST_BINS, range=(lo, hi))
        per_bar = _PANEL_FINE_COLS // _PANEL_HIST_BINS
        counts = [int(hist[j // per_bar]) for j in range(_PANEL_FINE_COLS)]
        if n_missing:
            parts += [None, _nan_partition(node)]
            widths += [_PANEL_GAP_PX, _PANEL_NAN_PX]
            counts += [0, int(n_missing)]
    # Tick and label each visible color switch, with the threshold that
    # causes it (the one closest to the column boundary).
    breaks = [t for t, a, b in zip(thresholds, b2p[:-1], b2p[1:]) if a != b]
    cols = [j for j in range(1, _PANEL_FINE_COLS) if parts[j] != parts[j - 1]]
    labels = [
        (j, f"{min(breaks, key=lambda t: abs(t - edges[j])):.{decimals}f}")
        for j in cols
    ]
    rows_out = _axis_rows(
        labels,
        f"{lo:.{decimals}f}",
        f"{hi:.{decimals}f}",
        _PANEL_FINE_COLS,
        _PANEL_FINE_PX,
    )
    tick: list[_Cell] = [
        (_PANEL_FINE_PX, 3, _PANEL_TICK_COLOR if j in cols else None, None)
        for j in range(_PANEL_FINE_COLS)
    ]
    grid = _bar_rows(widths, parts, counts) + [tick] + rows_out
    if len(widths) > _PANEL_FINE_COLS:  # NaN column: blank tick, label under it
        tick += [(_PANEL_GAP_PX, 3, None, None), (_PANEL_NAN_PX, 3, None, None)]
        for i, row in enumerate(rows_out):
            nan = "NaN" if i == 0 else None
            row += [
                (_PANEL_GAP_PX, row[0][1], None, None),
                (_PANEL_NAN_PX, row[0][1], None, nan),
            ]
    return _html_grid(grid), []


def _axis_rows(
    labels: list[tuple[int, str]], lo: str, hi: str, n: int, col_px: int
) -> list[list[_Cell]]:
    """Label rows under ``n`` axis columns, each label centered on its column.

    Labels that would overlap move to a further row. The axis ends ``lo`` and
    ``hi`` are added at the edges only where they fit in an existing row.
    """

    def width(text: str) -> int:  # columns needed by an 8pt label
        return min(n, -(-_label_px(text) // col_px))

    placed: list[list[tuple[int, int, str]]] = []  # per row: (start, stop, text)

    def place(start: int, text: str, new_row: bool) -> None:
        stop = start + width(text)
        for row in placed:
            if all(stop + 1 <= a or start >= b + 1 for a, b, _ in row):
                row.append((start, stop, text))
                return
        if new_row:
            placed.append([(start, stop, text)])

    for col, text in labels:
        start = min(max(col - width(text) // 2, 0), n - width(text))
        place(start, text, new_row=True)
    if not placed:
        placed.append([])
    place(0, lo, new_row=False)
    place(n - width(hi), hi, new_row=False)

    out = []
    for row in placed:
        cells: list[_Cell] = [(col_px, 12, None, None)] * n
        for start, stop, text in row:
            cells[start] = (col_px, 12, None, text)
            cells[start + 1 : stop] = [(col_px, 12, None, "")] * (stop - start - 1)
        out.append(cells)
    return out


def _categorical_panel(
    node: dict, rows: np.ndarray | None, feat_names: list[str]
) -> tuple[str, list[str]]:
    """One column per category bin, plus a NaN column when ``rows`` has missing.

    A bin with no categories is the missing-value bin; it is drawn as the NaN
    column instead.
    """
    bins = _bin_categories_for_node(node)
    keep = [b for b, cats in enumerate(bins) if cats]
    b2p = [int(node["bin_to_partition"][b]) for b in keep]
    all_labels = _bin_labels_for_categorical_node(node, feat_names)
    labels: list[str | None] = [all_labels[b] for b in keep]
    parts: list[int | None] = list(b2p)
    widths = [_PANEL_CAT_PX] * len(b2p)
    counts: list[int] | None = None
    if rows is not None:
        cols = [int(c) for c in node.get("features") or []]
        counts = [0] * len(b2p)
        n_missing = 0
        for row in rows:
            active = _active_onehot_column(row, cols)
            if active is None:
                n_missing += 1
            else:
                counts[keep.index(_categorical_bin_index(active, bins))] += 1
        if n_missing:
            parts += [None, _nan_partition(node)]
            widths += [_PANEL_GAP_PX, _PANEL_NAN_PX]
            counts += [0, n_missing]
            labels += [None, "NaN"]
    # Widen columns to fit their 8pt labels (~5px per character).
    widths = [max(w, _label_px(t)) for w, t in zip(widths, labels)]
    grid = _bar_rows(widths, parts, counts)
    grid.append([(w, 12, None, text) for w, text in zip(widths, labels)])
    return _html_grid(grid), []


def _pair_axis_layout(
    node: dict, a: int, values: np.ndarray | None, rows: np.ndarray | None
) -> tuple[list[object], list[int], tuple[float, float] | None]:
    """Cell values along one pair axis, then ``"gap"`` and ``None`` (missing) if shown."""
    axis = node["pair_axes"][a]
    if axis["kind"] == "categorical":
        cells: list[object] = [int(c) for c in axis["categories"]]
        sizes = [_PANEL_CAT_PX] * len(cells)
        extent = None
    else:
        cuts = _pair_axis_cells(node, a, axis, values, include_missing=False)
        extent = (cuts[0][0], cuts[-1][1])
        edges = np.linspace(*extent, _PANEL_PAIR_CELLS + 1)
        cells = list((edges[:-1] + edges[1:]) / 2)
        sizes = [_PANEL_PAIR_PX] * len(cells)
    has_missing = rows is None or any(_pair_axis_missing(r, axis) for r in rows)
    if has_missing:
        cells += ["gap", None]
        sizes += [_PANEL_GAP_PX, _PANEL_NAN_PX]
    return cells, sizes, extent


def _pair_cell_index(
    row: np.ndarray,
    axis: dict,
    cells: list[object],
    *,
    mids: np.ndarray | None = None,
    cols: list[int] | None = None,
) -> int:
    """Index in ``cells`` of the cell that ``row`` falls in along ``axis``."""
    if _pair_axis_missing(row, axis):
        return cells.index(None)
    if cols is None:
        cols = [int(c) for c in axis["columns"]]
    if axis["kind"] == "categorical":
        return cells.index(_active_onehot_column(row, cols))
    if mids is None:
        mids = np.array([c for c in cells if c not in ("gap", None)], dtype=float)
    return int(np.argmin(np.abs(mids - row[cols[0]])))


def _pair_panel(
    node: dict,
    rows: np.ndarray | None,
    group_label: Callable[[Sequence[int]], str],
    decimals: int,
) -> tuple[str, list[str]]:
    """Routing heatmap (x = first axis, y = second, high values on top).

    Cells holding samples are drawn in full color; with ``rows``, gray
    marginal histograms sit above (x) and to the right (y). Continuous axes
    get a tick at each color switch with its threshold label (x below, y to
    the left); categorical axes label each category.
    """
    x_axis, y_axis = node["pair_axes"]
    n = _PANEL_PAIR_CELLS

    def axis_values(axis: dict) -> np.ndarray | None:
        if rows is None or axis["kind"] != "continuous":
            return None
        return rows[:, int(axis["columns"][0])]

    xs, x_px, x_ext = _pair_axis_layout(node, 0, axis_values(x_axis), rows)
    ys, y_px, y_ext = _pair_axis_layout(node, 1, axis_values(y_axis), rows)
    if y_ext is not None:  # high values on top, missing row last
        ys[:n], y_px[:n] = ys[:n][::-1], y_px[:n][::-1]

    def cell_label(value: object) -> str | None:
        if value is None:
            return "NaN"
        return group_label([value]) if isinstance(value, int) else None

    if x_ext is None:  # widen category columns to fit their labels
        x_px = [max(w, _label_px(cell_label(v))) for w, v in zip(x_px, xs)]

    inner = {
        int(node_entry["id"]): node_entry for node_entry in node["pair_inner_tree"]
    }
    part = [
        [
            (
                None
                if "gap" in (xv, yv)
                else _route_pair_partition(
                    node, _pair_cell_row(node, x_axis, xv, y_axis, yv), inner=inner
                )
            )
            for xv in xs
        ]
        for yv in ys
    ]
    x_counts, y_counts = [0] * len(xs), [0] * len(ys)
    occupied = set()
    if rows is not None and len(rows) > 0:
        x_cols = [int(c) for c in x_axis["columns"]]
        y_cols = [int(c) for c in y_axis["columns"]]
        x_mids = (
            np.array([c for c in xs if c not in ("gap", None)], dtype=float)
            if x_axis["kind"] == "continuous"
            else None
        )
        y_mids = (
            np.array([c for c in ys if c not in ("gap", None)], dtype=float)
            if y_axis["kind"] == "continuous"
            else None
        )
        for row in rows:
            i = _pair_cell_index(row, x_axis, xs, mids=x_mids, cols=x_cols)
            j = _pair_cell_index(row, y_axis, ys, mids=y_mids, cols=y_cols)
            x_counts[i] += 1
            y_counts[j] += 1
            occupied.add((i, j))

    def switches(lines: list[list[int | None]]) -> list[int]:
        """Cells ``i`` (of the first ``n``) whose color differs from ``i - 1``."""
        return [i for i in range(1, n) if any(ln[i] != ln[i - 1] for ln in lines)]

    def boundary_label(a: int, cells: list[object], i: int) -> str:
        edge = (float(cast(float, cells[i - 1])) + float(cast(float, cells[i]))) / 2
        cuts = _pair_axis_thresholds(node, a) or [edge]
        return f"{min(cuts, key=lambda t: abs(t - edge)):.{decimals}f}"

    real_rows = [part[j] for j, yv in enumerate(ys) if yv != "gap"]
    x_sw = switches(real_rows) if x_ext is not None else []
    real_cols = [
        [part[j][i] for j in range(len(ys))] for i, xv in enumerate(xs) if xv != "gap"
    ]
    y_sw = switches(real_cols) if y_ext is not None else []

    margin = rows is not None and len(rows) > 0
    x_bars = _margin_lengths(x_counts)
    y_bars = _margin_lengths(y_counts)

    def right(h: int) -> list[_Cell]:  # blank cells under/over the y margin
        return (
            [(_PANEL_PAIR_PX, h, None, None)] * (_PANEL_MARGIN_CELLS + 1)
            if margin
            else []
        )

    tick_w = 3
    grid: list[list[_Cell]] = []
    if margin:
        for r in range(_PANEL_MARGIN_CELLS, 0, -1):
            cells: list[_Cell] = [(tick_w, _PANEL_PAIR_PX, None, None)]
            cells += [
                (w, _PANEL_PAIR_PX, _PANEL_MARGIN_COLOR if b >= r else None, None)
                for w, b in zip(x_px, x_bars)
            ]
            grid.append(cells + right(_PANEL_PAIR_PX))
    for j, h in enumerate(y_px):
        cells = [(tick_w, h, _PANEL_TICK_COLOR if j in y_sw else None, None)]
        for i, w in enumerate(x_px):
            k = part[j][i]
            color = None
            if k is not None:
                color = _partition_color(k) if (i, j) in occupied else _tint(k)
            cells.append((w, h, color, None))
        if margin:
            cells.append((_PANEL_PAIR_PX, h, None, None))
            cells += [
                (
                    _PANEL_PAIR_PX,
                    h,
                    _PANEL_MARGIN_COLOR if m < y_bars[j] else None,
                    None,
                )
                for m in range(_PANEL_MARGIN_CELLS)
            ]
        grid.append(cells)

    # x labels under the heatmap.
    tail = list(zip(x_px[n:], xs[n:])) if x_ext is not None else []
    if x_ext is not None:
        tick = [(tick_w, 3, None, None)] + [
            (w, 3, _PANEL_TICK_COLOR if i in x_sw else None, None)
            for i, w in enumerate(x_px)
        ]
        grid.append(tick + right(3))
        labels = [(i, boundary_label(0, xs, i)) for i in x_sw]
        lo, hi = (f"{v:.{decimals}f}" for v in x_ext)
        for r, label_row in enumerate(_axis_rows(labels, lo, hi, n, _PANEL_PAIR_PX)):
            extra = [(w, 12, None, cell_label(v) if r == 0 else None) for w, v in tail]
            grid.append([(tick_w, 12, None, None)] + label_row + extra + right(12))
    else:
        cats = [(w, 12, None, cell_label(v)) for w, v in zip(x_px, xs)]
        grid.append([(tick_w, 12, None, None)] + cats + right(12))

    # y labels to the left, centered on their row boundary or row.
    top = _PANEL_MARGIN_CELLS * _PANEL_PAIR_PX if margin else 0
    starts = [top + sum(y_px[:j]) for j in range(len(ys) + 1)]
    marks: list[tuple[float, str]] = []
    ends: list[tuple[float, str]] = []
    if y_ext is not None:
        marks = [(starts[j], boundary_label(1, ys, j)) for j in y_sw]
        ends = [
            (starts[0] + 6, f"{y_ext[1]:.{decimals}f}"),
            (starts[n] - 6, f"{y_ext[0]:.{decimals}f}"),
        ]
    for j, yv in enumerate(ys):
        text = cell_label(yv)
        if text is not None:
            marks.append(((starts[j] + starts[j + 1]) / 2, text))
    height = sum(row[0][1] for row in grid) + 1
    side, side_px = _side_labels(marks, ends, height)
    width = side_px + sum(w for w, *_ in grid[0])
    chart = (
        '<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="0" '
        f'FIXEDSIZE="TRUE" WIDTH="{width}" HEIGHT="{height}"><TR>'
        f"{side}<TD>{_html_grid(grid)}</TD></TR></TABLE>"
    )
    names = [
        f"{s}-axis: {group_label(a['columns'])}" for s, a in zip("xy", (x_axis, y_axis))
    ]
    return chart, names


def _pair_axis_thresholds(node: dict, a: int) -> list[float]:
    return sorted(
        {
            float(s["threshold"])
            for s in node["pair_inner_tree"]
            if not s["is_leaf"] and int(s["axis"]) == a and s["kind"] == "continuous"
        }
    )


def _label_px(text: str | None) -> int:
    """Width of an 8pt label (~5px per character)."""
    return 5 * len(text or "") + 4


def _side_labels(
    marks: list[tuple[float, str]], ends: list[tuple[float, str]], height: int
) -> tuple[str, int]:
    """Columns of right-aligned 12px labels, each centered on its pixel row.

    Returns the cells' HTML and their total width.

    Overlapping ``marks`` move to a further column (further left); ``ends``
    are added only where they fit in an existing column.
    """
    columns: list[list[tuple[int, int, str]]] = []

    def place(center: float, text: str, new_column: bool) -> None:
        start = min(max(round(center - 6), 0), height - 12)
        stop = start + 12
        for col in columns:
            if all(stop + 1 <= a or start >= b + 1 for a, b, _ in col):
                col.append((start, stop, text))
                return
        if new_column:
            columns.append([(start, stop, text)])

    for center, text in marks:
        place(center, text, new_column=True)
    for center, text in ends:
        place(center, text, new_column=False)
    out, total = [], 0
    for col in reversed(columns):  # the first column sits next to the heatmap
        width = max(_label_px(t) for *_, t in col)
        total += width
        cells, cursor = [], 0
        for start, stop, text in sorted(col):
            if start > cursor:
                cells.append(
                    f'<TR><TD WIDTH="{width}" HEIGHT="{start - cursor}"></TD></TR>'
                )
            body = f'<FONT POINT-SIZE="8">{html.escape(text)}</FONT>'
            cells.append(
                f'<TR><TD WIDTH="{width}" HEIGHT="12" FIXEDSIZE="TRUE" ALIGN="RIGHT">'
                f"{body}</TD></TR>"
            )
            cursor = stop
        if cursor < height:
            cells.append(
                f'<TR><TD WIDTH="{width}" HEIGHT="{height - cursor}"></TD></TR>'
            )
        out.append(
            '<TD><TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="0" '
            f'FIXEDSIZE="TRUE" WIDTH="{width}" HEIGHT="{height}">'
            + "".join(cells)
            + "</TABLE></TD>"
        )
    return "".join(out), total


def _margin_lengths(counts: list[int]) -> list[int]:
    """Marginal bar lengths in cells; any nonzero count gets at least one."""
    top = max(counts, default=0) or 1
    return [int(np.ceil(c / top * _PANEL_MARGIN_CELLS)) for c in counts]


def _validate_X(estimator: Any, X: Any) -> np.ndarray | None:
    if X is None:
        return None
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(
            f"X must be 2-D (n_samples, n_features); got shape {X_arr.shape}"
        )
    n_features = estimator.n_features_in_ or 0
    if X_arr.shape[1] != n_features:
        raise ValueError(
            f"X has {X_arr.shape[1]} features, but estimator was fit on "
            f"{n_features}"
        )
    return X_arr


def _prepare_export(
    estimator: Any,
    feature_names: Sequence[str] | None,
    class_names: Any,
    caller: str,
    *,
    default_class_indices: bool = False,
    validate_feature_names: bool = True,
) -> tuple[dict, list[str], Callable[[Sequence[int]], str], list[Any]]:
    """Validate inputs shared by the exporters and resolve display names."""
    _check_fitted_estimator(estimator, caller)
    n_features = estimator.n_features_in_ or 0
    if (
        validate_feature_names
        and feature_names is not None
        and len(feature_names) != n_features
    ):
        raise ValueError(
            f"feature_names has {len(feature_names)} entries, but the estimator "
            f"was fit on {n_features} features"
        )
    feat_names = _resolve_feature_names(estimator, feature_names)
    tree = estimator.tree_export()

    def group_label(cols: Sequence[int]) -> str:
        if len(cols) == 1:
            return _column_label(int(cols[0]), feat_names)
        return _logical_feature_label(
            estimator,
            {"features": list(cols)},
            feat_names,
            prefer_logical_name=feature_names is None,
        )

    if default_class_indices:
        if not _is_classifier(estimator):
            names_per_output: list[Any] = []
        elif class_names is None or class_names is False:
            names_per_output = [[str(c) for c in range(k)] for k in tree["num_classes"]]
        else:
            names: Any = estimator.classes_ if class_names is True else class_names
            raw_per_output = [names] if tree["num_outputs"] == 1 else names
            names_per_output = [[str(c) for c in n] for n in raw_per_output]
    else:
        names = class_names
        if names is None:
            names = getattr(estimator, "classes_", None)
        names_per_output = [names] if tree["num_outputs"] == 1 else names
    return tree, feat_names, group_label, names_per_output


def _format_regression_value(value: Any, decimals: int, *, none_text: str = "") -> str:
    if value is None:
        return none_text
    if isinstance(value, np.ndarray) and value.ndim > 0:
        return _fmt_list(value.tolist(), decimals)
    if isinstance(value, (list, tuple)):
        return _fmt_list(value, decimals)
    return f"{float(value):z.{decimals}f}"


def _majority_class(counts: Sequence[Sequence[float]], names_per_output: list) -> str:
    return _per_output(
        [str(names_per_output[o][int(np.argmax(c))]) for o, c in enumerate(counts)]
    )


def _node_feature_label(
    node: dict,
    feat_names: list[str],
    group_label: Callable[[Sequence[int]], str],
    *,
    pair_sep: str = " & ",
) -> str:
    if _is_pair_node(node):
        return pair_sep.join(group_label(a["columns"]) for a in node["pair_axes"])
    if _is_categorical_node(node):
        return group_label(node["features"])
    return _column_label(int(node["feature"]), feat_names)


def _first_value(node: dict) -> float | None:
    value = node.get("value")
    if isinstance(value, (list, tuple)) or (
        isinstance(value, np.ndarray) and value.ndim > 0
    ):
        return float(value[0])
    return None if value is None else float(value)


def _blend_white(color: str, alpha: float) -> str:
    """Mix a ``#rrggbb`` color with white; ``alpha=1`` keeps the color."""
    rgb = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(alpha * c + (1 - alpha) * 255):02x}" for c in rgb)


def _dot_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _per_output(items: Sequence[str]) -> str:
    """One item as-is; several (one per output) as ``[a, b]``."""
    return items[0] if len(items) == 1 else "[" + ", ".join(items) + "]"


def _fmt_list(values: Sequence[float], decimals: int) -> str:
    return "[" + ", ".join(f"{v:.{decimals}f}" for v in values) + "]"


def _resolve_feature_names(
    estimator: Any, feature_names: Sequence[str] | None
) -> list[str]:
    if feature_names is not None:
        return list(feature_names)
    names_in = getattr(estimator, "feature_names_in_", None)
    if names_in is not None:
        return [str(n) for n in names_in]
    return [f"X[{i}]" for i in range(estimator.n_features_in_ or 0)]


def _child_regions(node: dict) -> list[list[list[tuple]]]:
    """Inputs routed to each child of an internal node, as unions of boxes.

    ``regions[k]`` lists the boxes (any may match) that reach
    ``node["children"][k]``; a box lists conditions that must all hold:

    - ``("range", col, lo, hi)``: ``lo < X[col] <= hi`` (``±inf`` for an open
      end, so ``(-inf, inf)`` means "not missing")
    - ``("nan", col)``: ``X[col]`` is NaN
    - ``("in", cols, cats)``: the active one-hot column of ``cols`` is in ``cats``
    - ``("none", cols)``: no column of ``cols`` is active (missing category)

    The rules replay the native router, so ``export_text`` and
    ``export_graphviz`` describe exactly what ``predict`` does.
    """
    regions: list[list[list[tuple]]] = [[] for _ in node["children"]]
    if _is_pair_node(node):
        _add_pair_regions(node, regions)
        return regions
    has_nan_route = (
        "nan_prediction_partition" not in node
        or node["nan_prediction_partition"] is not None
    )
    nan_child = _nan_partition(node) if has_nan_route else None
    if _is_categorical_node(node):
        cols = tuple(int(c) for c in node["features"])
        cats: list[set[int]] = [set() for _ in regions]
        bins = _bin_categories_for_node(node)
        for bin_cats, k in zip(bins, node["bin_to_partition"]):
            cats[int(k)].update(int(c) for c in bin_cats)
        for region, child_cats in zip(regions, cats):
            if child_cats:
                region.append([("in", cols, tuple(sorted(child_cats)))])
        if nan_child is not None:
            regions[nan_child].append([("none", cols)])
        return regions
    col = int(node["feature"])
    for lo, hi, k in _merge_routing_regions(
        list(node["thresholds"]), list(node["bin_to_partition"]), -np.inf, np.inf
    ):
        regions[int(k)].append([("range", col, lo, hi)])
    if nan_child is not None:
        regions[nan_child].append([("nan", col)])
    return regions


def _add_pair_regions(node: dict, regions: list[list[list[tuple]]]) -> None:
    """Append one box per pair-router bin to its outer child's region."""
    inner = {int(n["id"]): n for n in node["pair_inner_tree"]}
    axes = node["pair_axes"]
    b2p = node["bin_to_partition"]

    def visit(nid: int, state: tuple[dict, ...]) -> None:
        split = inner[nid]
        if split["is_leaf"]:
            regions[int(b2p[int(split["bin"])])].append(_pair_box(axes, state))
            return
        a = int(split["axis"])
        axis_state = state[a]

        def with_axis(**changes: Any) -> tuple[dict, ...]:
            return tuple({**s, **changes} if i == a else s for i, s in enumerate(state))

        if axis_state.get("missing") is not False:
            visit(int(split["missing"]), with_axis(missing=True))
        if axis_state.get("missing"):
            return
        if split["kind"] == "categorical":
            cats = axis_state.get("cats")
            if cats is None:
                cats = frozenset(int(c) for c in axes[a]["categories"])
            c = int(split["feature"])
            for child, kept in (
                (split["left"], cats - {c}),
                (split["right"], cats & {c}),
            ):
                if kept:
                    visit(int(child), with_axis(missing=False, cats=kept))
            return
        t = float(split["threshold"])
        lo, hi = axis_state.get("lo", -np.inf), axis_state.get("hi", np.inf)
        if lo < t:
            visit(int(split["left"]), with_axis(missing=False, hi=min(hi, t)))
        if t < hi:
            visit(int(split["right"]), with_axis(missing=False, lo=max(lo, t)))

    visit(0, ({}, {}))


def _pair_box(axes: list[dict], state: tuple[dict, ...]) -> list[tuple]:
    box: list[tuple] = []
    for axis, axis_state in zip(axes, state):
        cols = tuple(int(c) for c in axis["columns"])
        continuous = axis["kind"] == "continuous"
        if axis_state.get("missing"):
            box.append(("nan", cols[0]) if continuous else ("none", cols))
        elif continuous and axis_state:
            lo, hi = axis_state.get("lo", -np.inf), axis_state.get("hi", np.inf)
            box.append(("range", cols[0], lo, hi))
        elif axis_state.get("cats") is not None:
            box.append(("in", cols, tuple(sorted(axis_state["cats"]))))
    return box


def _format_condition(
    cond: tuple,
    feat_names: list[str],
    group_label: Callable[[Sequence[int]], str],
    decimals: int,
) -> str:
    op = cond[0]
    if op == "in":
        cats = ", ".join(_column_label(c, feat_names) for c in cond[2])
        return f"{group_label(cond[1])} in {{{cats}}}"
    if op == "none":
        return f"{group_label(cond[1])} is missing"
    name = _column_label(int(cond[1]), feat_names)
    if op == "nan":
        return f"{name} is missing"
    lo, hi = cond[2], cond[3]
    if np.isinf(lo) and np.isinf(hi):
        return f"{name} is not missing"
    if np.isinf(lo):
        return f"{name} <= {hi:.{decimals}f}"
    if np.isinf(hi):
        return f"{name} > {lo:.{decimals}f}"
    return f"{lo:.{decimals}f} < {name} <= {hi:.{decimals}f}"


def _format_region(
    region: list[list[tuple]],
    feat_names: list[str],
    group_label: Callable[[Sequence[int]], str],
    decimals: int,
) -> str:
    """Render ``_child_regions`` output as ``a or (b and c)`` text."""
    if not region:
        return "(empty)"
    texts = []
    for box in region:
        parts = [_format_condition(c, feat_names, group_label, decimals) for c in box]
        texts.append((" and ".join(parts) or "always", len(parts)))
    if len(texts) == 1:
        return texts[0][0]
    return " or ".join(f"({t})" if n > 1 else t for t, n in texts)


#: Hand-picked pastel sequence used as the default ``cmap`` for ``plot_tree``.
#: The first two colors are pink and peach; the remaining colors come from
#: matplotlib's Pastel1 palette in a deterministic order.
_DEFAULT_PALETTE_COLORS = (
    "#E8A0BF",  # pink
    "#FAC898",  # peach
    "#B3CDE3",  # light blue
    "#CCEBC5",  # light green
    "#DECBE4",  # light purple
    "#FED9A6",  # cream
    "#FFFFCC",  # light yellow
    "#E5D8BD",  # tan
)


def _build_palette(cmap: Any, num_partitions: int):
    """Sample `num_partitions` colors from a matplotlib colormap or a list.

    When ``cmap`` is a list / tuple of color specs, the first
    ``num_partitions`` entries are returned (cycling if there aren't enough).
    When ``cmap`` is a matplotlib Colormap (or its registered name),
    ``num_partitions`` colors are sampled evenly along its domain.
    """

    if isinstance(cmap, (list, tuple)):
        if num_partitions <= len(cmap):
            return [cmap[i] for i in range(num_partitions)]
        return [cmap[i % len(cmap)] for i in range(num_partitions)]
    if isinstance(cmap, str):
        import matplotlib.pyplot as plt

        cm = plt.get_cmap(cmap)
    else:
        cm = cmap
    if num_partitions <= 1:
        return [cm(0.0)]
    points = np.linspace(0.0, 1.0, num_partitions)
    return [cm(p) for p in points]


def _is_categorical_node(node: dict) -> bool:
    if node.get("is_categorical") is not None:
        return bool(node["is_categorical"])
    return len(node.get("features") or []) > 1


def _bin_categories_for_node(node: dict) -> list[list[int]]:
    bc = node.get("bin_categories")
    if bc:
        return [list(cats) for cats in bc]
    if _is_categorical_node(node):
        return [[int(c)] for c in node.get("features") or []]
    return []


def _column_label(col: int, feat_names: list[str]) -> str:
    if 0 <= col < len(feat_names):
        return feat_names[col]
    return f"X[{col}]"


def _category_label_for_columns(cols: Sequence[int], feat_names: list[str]) -> str:
    names = [_column_label(int(c), feat_names) for c in cols]
    if len(names) == 1:
        return names[0]
    return "[" + ", ".join(names) + "]"


def _bin_labels_for_categorical_node(node: dict, feat_names: list[str]) -> list[str]:
    labels: list[str] = []
    for cats in _bin_categories_for_node(node):
        if not cats:
            labels.append("NaN")
        else:
            labels.append(_category_label_for_columns(cats, feat_names))
    return labels


def _logical_feature_label(
    estimator: Any,
    node: dict,
    feat_names: list[str],
    *,
    prefer_logical_name: bool = True,
) -> str:
    routing_cols = [int(c) for c in node.get("features") or []]
    processed = getattr(estimator, "processed_features_", None)
    if prefer_logical_name and processed is not None:
        for i, feat in enumerate(processed.features):
            if set(feat["indices"]) == set(routing_cols):
                if processed.logical_names and i < len(processed.logical_names):
                    return processed.logical_names[i]
                break
    if len(routing_cols) == 1:
        return _column_label(routing_cols[0], feat_names)
    return _category_label_for_columns(routing_cols, feat_names)


def _active_onehot_column(row: np.ndarray, feature_cols: Sequence[int]) -> int | None:
    active_cols = [
        int(c) for c in feature_cols if np.isfinite(row[c]) and row[c] >= 0.5
    ]
    if not active_cols:
        return None
    if len(active_cols) == 1:
        return active_cols[0]
    return max(active_cols, key=lambda c: row[c])


def _categorical_bin_index(
    active_col: int, bin_categories: Sequence[Sequence[int]]
) -> int:
    for b, cats in enumerate(bin_categories):
        if active_col in cats:
            return b
    return max(len(bin_categories) - 1, 0)


def _finite_routing_bins(
    thresholds: list[float], bin_to_partition: list[int]
) -> list[int]:
    """Drop the trailing NaN routing bin when present."""
    n_finite = len(thresholds) + 1
    if len(bin_to_partition) > n_finite:
        return bin_to_partition[:n_finite]
    return bin_to_partition


def _is_pair_node(node: dict) -> bool:
    return node.get("routing_kind") == "pair"


def _pair_axis_missing(row: np.ndarray, axis: dict) -> bool:
    columns = [int(c) for c in axis["columns"]]
    if axis["kind"] == "continuous":
        return not np.isfinite(row[columns[0]])
    return _active_onehot_column(row, columns) is None


def _route_pair_bin(
    node: dict, row: np.ndarray, *, inner: dict[int, dict] | None = None
) -> int:
    """Replay one exported pair router exactly."""
    if inner is None:
        inner = {int(n["id"]): n for n in node["pair_inner_tree"]}
    axes = node["pair_axes"]
    current = 0
    while not inner[current]["is_leaf"]:
        split = inner[current]
        if _pair_axis_missing(row, axes[int(split["axis"])]):
            current = int(split["missing"])
        elif split["kind"] == "categorical":
            current = int(
                split["right"] if row[int(split["feature"])] >= 0.5 else split["left"]
            )
        else:
            current = int(
                split["left"]
                if row[int(split["feature"])] <= float(split["threshold"])
                else split["right"]
            )
    return int(inner[current]["bin"])


def _route_pair_partition(
    node: dict, row: np.ndarray, *, inner: dict[int, dict] | None = None
) -> int:
    return int(node["bin_to_partition"][_route_pair_bin(node, row, inner=inner)])


def _merge_routing_regions(
    thresholds: list[float],
    bin_to_partition: list[int],
    x_min: float,
    x_max: float,
) -> list[tuple[float, float, int]]:
    """Collapse consecutive same-partition bins into contiguous slabs.

    Given the inner-tree thresholds and the bin-to-partition map, return a
    list of ``(x0, x1, partition_id)`` slabs spanning ``[x_min, x_max]``.
    Non-contiguous bins with the same partition stay as separate slabs.

    The leftmost slab starts at ``x_min`` (clamped from -inf), the rightmost
    ends at ``x_max`` (clamped from +inf); interior boundaries are the
    thresholds where the destination partition changes between adjacent
    bins. Thresholds inside a run of same-partition bins are dropped.
    """
    if not bin_to_partition:
        return []

    bin_to_partition = _finite_routing_bins(thresholds, bin_to_partition)
    n_bins = len(bin_to_partition)
    edges = [float("-inf")] + list(thresholds) + [float("inf")]
    assert len(edges) == n_bins + 1

    regions: list[tuple[float, float, int]] = []
    i = 0
    while i < n_bins:
        partition = bin_to_partition[i]
        j = i + 1
        while j < n_bins and bin_to_partition[j] == partition:
            j += 1
        x0 = max(x_min, edges[i])
        x1 = min(x_max, edges[j])
        if x1 > x0:
            regions.append((x0, x1, partition))
        i = j
    return regions


def _route_samples(tree: dict, X) -> dict[int, Any]:
    """Route ``X`` through the tree; return ``{node_id: row-indices}``.

    The returned array for each node lists the row indices of ``X`` that
    reach that node. Leaves' sample sets partition the root's sample set.

    Routing rule (matches the native router): ``X`` is rounded to float32
    as in ``predict``. At a univariate node, look up the routing feature
    column. Non-finite values use ``nan_prediction_partition``; finite values
    use ``bin = np.searchsorted(thresholds, value, side='left')`` (a value on
    a threshold takes the lower bin, like ``std::lower_bound``) and
    ``children[bin_to_partition[bin]]``. A categorical node maps the active
    one-hot column to its ``bin_categories`` bin (no active column uses
    ``nan_prediction_partition``); a pair node replays ``pair_inner_tree``.
    """

    if tree.get("input_dtype") == "float64":
        X_arr = np.asarray(X, dtype=np.float64)
    else:
        X_arr = np.asarray(X, dtype=np.float32).astype(np.float64)
    nodes_by_id = {n["id"]: n for n in tree["nodes"]}
    root = tree["root_index"]
    n = X_arr.shape[0]

    reach: dict[int, np.ndarray] = {root: np.arange(n, dtype=np.int64)}
    queue = deque([root])
    while queue:
        nid = queue.popleft()
        node = nodes_by_id[nid]
        if node["is_leaf"]:
            continue
        rows = reach[nid]
        if rows.size == 0:
            for cid in node["children"]:
                reach.setdefault(cid, np.empty(0, dtype=np.int64))
                queue.append(cid)
            continue
        feature = node.get("feature")
        if _is_pair_node(node):
            inner = {int(n["id"]): n for n in node["pair_inner_tree"]}
            part_idx = np.fromiter(
                (
                    _route_pair_partition(node, X_arr[int(row_i)], inner=inner)
                    for row_i in rows
                ),
                dtype=np.int64,
                count=rows.size,
            )
            children = list(node["children"])
        elif _is_categorical_node(node):
            feature_cols = [int(c) for c in node["features"]]
            bin_categories = _bin_categories_for_node(node)
            b2p = np.asarray(list(node["bin_to_partition"]), dtype=np.int64)
            children = list(node["children"])
            nan_part = _nan_partition(node)
            part_idx = np.empty(rows.size, dtype=np.int64)
            for j, row_i in enumerate(rows):
                active = _active_onehot_column(X_arr[int(row_i)], feature_cols)
                if active is None:
                    part_idx[j] = nan_part
                else:
                    bin_idx = _categorical_bin_index(active, bin_categories)
                    part_idx[j] = b2p[bin_idx]
        else:
            thresholds = np.asarray(node["thresholds"], dtype=np.float64)
            b2p_list = _finite_routing_bins(
                list(node["thresholds"]), list(node["bin_to_partition"])
            )
            b2p = np.asarray(b2p_list, dtype=np.int64)
            children = list(node["children"])

            values = X_arr[rows, feature]
            nan_part = _nan_partition(node)
            finite_mask = np.isfinite(values)
            part_idx = np.empty(rows.size, dtype=np.int64)
            if np.any(~finite_mask):
                part_idx[~finite_mask] = nan_part
            if np.any(finite_mask):
                bin_idx = np.searchsorted(thresholds, values[finite_mask], side="left")
                bin_idx = np.clip(bin_idx, 0, len(b2p) - 1)
                part_idx[finite_mask] = b2p[bin_idx]

        for k, cid in enumerate(children):
            mask = part_idx == k
            reach[cid] = rows[mask]
            queue.append(cid)
    for nid in nodes_by_id:
        reach.setdefault(nid, np.empty(0, dtype=np.int64))
    return reach


def _compute_layout_leafcounter(
    tree: dict, max_depth: int | None
) -> dict[int, tuple[float, float]]:
    """Leaf-counter layout in axes coords [0, 1].

    Each visible leaf (or depth-cap-truncated internal node, which renders as
    a draw-leaf) claims the next integer x in DFS left-to-right order; each
    visible internal node's x = mean of its drawn children's x. x is mapped
    with side margins so panels and right-hand feature labels do not clip;
    y is set from depth and rescaled into ``[0.10, 0.88]``.
    """
    nodes_by_id = {n["id"]: n for n in tree["nodes"]}
    root = tree["root_index"]

    x_int: dict[int, float] = {}
    drawn_depths: dict[int, int] = {}
    counter = [0]

    def visit(nid: int, depth: int) -> float:
        drawn_depths[nid] = depth
        if _is_drawn_leaf(nodes_by_id[nid], max_depth):
            xv = float(counter[0])
            counter[0] += 1
            x_int[nid] = xv
            return xv
        child_xs = [visit(cid, depth + 1) for cid in nodes_by_id[nid]["children"]]
        xv = sum(child_xs) / len(child_xs) if child_xs else float(counter[0])
        x_int[nid] = xv
        return xv

    visit(root, 0)
    max_drawn_depth = max(drawn_depths.values()) if drawn_depths else 0

    n_leaves = counter[0]
    if n_leaves <= 1:
        norm_x = {nid: 0.5 for nid in drawn_depths}
    else:
        x_left = min(0.20, max(0.07, 0.45 / n_leaves))
        x_right = 1.0 - min(0.20, max(0.12, 0.45 / n_leaves))
        span_x = x_right - x_left
        norm_x = {
            nid: x_left + span_x * (x_int[nid] / (n_leaves - 1)) for nid in drawn_depths
        }

    if max_drawn_depth == 0:
        norm_y = {nid: 0.5 for nid in drawn_depths}
    else:
        # Leave headroom at the bottom (10%) so leaf text isn't clipped and
        # arrows to leaves can land cleanly; top margin (12%) leaves room
        # above root panels.
        top, bot = 0.88, 0.10
        norm_y = {
            nid: bot + (top - bot) * (1.0 - drawn_depths[nid] / max_drawn_depth)
            for nid in drawn_depths
        }

    return {nid: (norm_x[nid], norm_y[nid]) for nid in drawn_depths}


def _draw_arrow_edge(
    fig,
    parent_xy: tuple[float, float],
    parent_h: float,
    child_xy: tuple[float, float],
    child_h: float,
    color,
    linewidth: float = 2.0,
    mutation_scale: float = 10.0,
    host_ax=None,
):
    """Draw an arrow from a parent panel's bottom-center to a child's top-center.

    Endpoints are in ``host_ax``'s axes-fraction coordinates (matching the
    layout system used by ``_compute_layout_leafcounter``). If ``host_ax`` is
    omitted, the figure's first axes is used. The patch is added to the host
    axes via ``add_patch`` and returned for tracking.
    """

    from matplotlib.patches import FancyArrowPatch

    if host_ax is None:
        host_ax = fig.axes[0]
    px, py = parent_xy
    cx, cy = child_xy
    patch = FancyArrowPatch(
        posA=(px, py - parent_h / 2),
        posB=(cx, cy + child_h / 2),
        arrowstyle="-|>",
        color=color,
        linewidth=linewidth,
        mutation_scale=mutation_scale,
        transform=host_ax.transAxes,
        zorder=1,
        clip_on=False,
    )
    host_ax.add_patch(patch)
    return patch


def _darken_for_text(
    color: Any, *, max_luminance: float = 0.34
) -> tuple[float, float, float]:
    """Darken light/pastel colors so leaf text stays crisp on white backgrounds."""
    from matplotlib.colors import to_rgb

    r, g, b = to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    if s > 0.05:
        s = max(s, 0.52)
    l = min(l, 0.40)
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    if lum > max_luminance:
        scale = max_luminance / lum
        r, g, b = r * scale, g * scale, b * scale
    return (r, g, b)


def _thin_tick_labels(
    ticks: Sequence[float],
    labels: Sequence[str],
    x_span: float,
    panel_width_pts: float,
    fontsize: int | None,
    *,
    keep_last: bool = False,
) -> list[str]:
    """Suppress colliding rotated x-tick labels while keeping all tick marks."""
    if len(ticks) <= 1 or x_span <= 0 or panel_width_pts <= 0:
        return list(labels)
    fs = float(fontsize) if isinstance(fontsize, int) else 8.0
    # At 30° rotation, adjacent parallel labels need ~2.2*fs horizontal pts.
    min_dx_pts = max(fs * 2.2, 14.0)
    min_dx_data = (min_dx_pts / panel_width_pts) * x_span

    out = [""] * len(labels)
    last_kept_idx: int | None = None
    for i, (t, text) in enumerate(zip(ticks, labels)):
        is_pinned = keep_last and i == len(ticks) - 1
        if last_kept_idx is None or t - ticks[last_kept_idx] >= min_dx_data:
            out[i] = text
            last_kept_idx = i
        elif is_pinned:
            # Always show pinned trailing label (e.g. "NaN"); drop prior colliding label.
            out[last_kept_idx] = ""
            out[i] = text
            last_kept_idx = i
    return out


def _draw_leaf_text(
    host_ax,
    x: float,
    y: float,
    node: dict,
    *,
    is_classifier: bool,
    class_names: list[list[str]] | None,
    criterion: str,
    precision: int,
    fontsize: int | None,
    color,
    label: str,
    impurity: bool,
) -> list:
    """Render a leaf as bold colored text (no box).

    ``node`` may also be an internal node cut off by ``max_depth``. Regressor
    internals carry no ``value``, so they render as ``"…"``; classifier
    internals still carry ``class_counts`` and show their majority class.
    Multi-output nodes show one entry per output, as ``[a, b]``.

    Returns a list of Text artists (one bold class/value line, optional
    subtitle lines for ``label='all'``).
    """
    artists: list = []

    if is_classifier:
        assert class_names is not None
        counts_by_output = node.get("class_counts") or []
        primary = (
            _majority_class(counts_by_output, class_names) if counts_by_output else ""
        )
    else:
        primary = _format_regression_value(node["value"], precision, none_text="…")

    bold = host_ax.text(
        x,
        y,
        primary,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=_darken_for_text(color),
        transform=host_ax.transAxes,
    )
    artists.append(bold)

    if label == "none":
        return artists

    if label == "all":
        subtitle_parts = [f"n = {node['n_samples']}"]
        if impurity:
            subtitle_parts.append(f"{criterion} = {node['impurity']:.{precision}f}")
        sub_fontsize = _sub_fontsize(fontsize, 1)
        base_fs = float(fontsize) if isinstance(fontsize, int) else 10.0
        sub = host_ax.annotate(
            "\n".join(subtitle_parts),
            xy=(x, y),
            xycoords=host_ax.transAxes,
            xytext=(0, -(base_fs * 0.75 + 3.0)),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=sub_fontsize,
            color="#444444",
        )
        artists.append(sub)

    return artists


def _style_inset_spines(inset: Any) -> None:
    inset.set_yticks([])
    for spine in ("top", "right", "left"):
        inset.spines[spine].set_visible(False)
    inset.spines["bottom"].set_linewidth(0.5)


def _annotate_node_samples(
    inset: Any, n_samples: int, fontsize: int | None, label: str
) -> Any | None:
    if label == "none":
        return None
    return inset.text(
        0.98,
        0.96,
        f"n={n_samples}",
        transform=inset.transAxes,
        ha="right",
        va="top",
        fontsize=_sub_fontsize(fontsize, 2),
        color="#444444",
    )


def _draw_internal_panel_categorical(
    host_ax,
    center: tuple[float, float],
    size: tuple[float, float],
    node: dict,
    palette,
    feat_names: list[str],
    X_rows: np.ndarray | None,
    fontsize: int | None,
    label: str,
) -> list:
    cx, cy = center
    w, h = size
    inset = host_ax.inset_axes(
        [cx - w / 2, cy - h / 2, w, h], transform=host_ax.transAxes
    )

    b2p = list(node["bin_to_partition"])
    bin_labels = _bin_labels_for_categorical_node(node, feat_names)
    feature_cols = [int(c) for c in node.get("features") or []]
    bin_categories = _bin_categories_for_node(node)
    n_bins = len(b2p)
    if n_bins == 0:
        n_bins = len(bin_labels)
    if n_bins == 0:
        return [inset]

    counts = [0] * n_bins
    if X_rows is not None and X_rows.size and feature_cols and bin_categories:
        for row in X_rows:
            active = _active_onehot_column(row, feature_cols)
            if active is None:
                continue
            counts[_categorical_bin_index(active, bin_categories)] += 1
    has_counts = any(counts)
    max_count = max(counts) if has_counts else 1

    for b in range(n_bins):
        inset.axvspan(
            b,
            b + 1,
            ymin=0.0,
            ymax=counts[b] / max_count if has_counts else 1.0,
            color=palette[b2p[b]] if b < len(b2p) else palette[0],
            alpha=0.5,
            zorder=0,
        )
        if counts[b] > 0:
            inset.bar(
                b + 0.5,
                counts[b] / max_count,
                width=0.85,
                color=palette[b2p[b]] if b < len(b2p) else palette[0],
                edgecolor="white",
                linewidth=0.3,
                zorder=1,
                align="center",
            )

    tick_labels = bin_labels[:n_bins]
    inset.set_xlim(0, n_bins)
    inset.set_ylim(0, 1.28)
    inset.set_xticks([b + 0.5 for b in range(n_bins)])
    inset.set_xticklabels(
        tick_labels,
        fontsize=_sub_fontsize(fontsize, 2),
        rotation=30,
        ha="right",
    )
    _style_inset_spines(inset)
    annot = _annotate_node_samples(inset, node["n_samples"], fontsize, label)
    return [inset, annot] if annot is not None else [inset]


def _draw_internal_panel(
    host_ax,
    center: tuple[float, float],
    size: tuple[float, float],
    node: dict,
    palette,
    feature_values,
    feat_names: list[str],
    n_hist_bins: int,
    precision: int,
    fontsize: int | None,
    label: str,
) -> list:
    """Render a single internal node panel: slabs + optional fine histogram.

    Non-finite feature values are kept out of the extent and histogram; when
    any are present they are drawn as a "NaN" margin in the color of
    ``nan_prediction_partition``.
    """
    cx, cy = center
    w, h = size
    inset = host_ax.inset_axes(
        [cx - w / 2, cy - h / 2, w, h], transform=host_ax.transAxes
    )

    thresholds = list(node["thresholds"])
    b2p = _finite_routing_bins(thresholds, list(node["bin_to_partition"]))

    n_missing = 0
    if feature_values is not None:
        finite_mask = np.isfinite(feature_values)
        n_missing = int(np.count_nonzero(~finite_mask))
        finite_vals = feature_values[finite_mask]
    else:
        finite_vals = np.empty(0, dtype=np.float64)

    x_min, x_max = _axis_extent(finite_vals, thresholds)

    slabs = _merge_routing_regions(thresholds, b2p, x_min, x_max)
    for x0, x1, p in slabs:
        inset.axvspan(x0, x1, color=palette[p], alpha=0.5, zorder=0)

    max_bar_height = 0
    if finite_vals.size:
        widths = [(x1 - x0) for (x0, x1, _p) in slabs] or [x_max - x_min]
        total = sum(widths) or 1.0
        alloc = [max(1, round(n_hist_bins * sw / total)) for sw in widths]
        while sum(alloc) > n_hist_bins and any(a > 1 for a in alloc):
            j = max(range(len(alloc)), key=lambda k: (widths[k], alloc[k]))
            if alloc[j] <= 1:
                break
            alloc[j] -= 1
        while sum(alloc) < n_hist_bins:
            j = max(range(len(alloc)), key=lambda k: widths[k])
            alloc[j] += 1

        bin_edges: list[float] = []
        for j, (x0, x1, _p) in enumerate(slabs):
            edges = np.linspace(x0, x1, alloc[j] + 1)
            bin_edges.extend(edges.tolist() if j == 0 else edges[1:].tolist())
        counts, _ = np.histogram(finite_vals, bins=bin_edges)
        max_bar_height = int(counts.max()) if counts.size else 0
        bar_colors: list = []
        for j, (_x0, _x1, p) in enumerate(slabs):
            bar_colors.extend([palette[p]] * alloc[j])
        centers = [(bin_edges[k] + bin_edges[k + 1]) / 2 for k in range(len(counts))]
        bar_widths = [bin_edges[k + 1] - bin_edges[k] for k in range(len(counts))]
        inset.bar(
            centers,
            counts,
            width=bar_widths,
            color=bar_colors,
            edgecolor="white",
            linewidth=0.3,
            zorder=1,
            align="center",
        )

    ticks = [x1 for (_x0, x1, _p) in slabs[:-1]]
    for t in ticks:
        inset.axvline(
            t, color="#555555", linestyle="--", linewidth=0.7, alpha=0.65, zorder=2
        )
    tick_labels = [f"{t:.{precision}f}" for t in ticks]
    x_hi = x_max
    if n_missing:
        span = x_max - x_min
        m0, m1 = x_max + span * 0.04, x_max + span * 0.12
        color = palette[_nan_partition(node)]
        inset.axvspan(m0, m1, color=color, alpha=0.5, zorder=0)
        inset.bar(
            (m0 + m1) / 2,
            n_missing,
            width=m1 - m0,
            color=color,
            edgecolor="white",
            linewidth=0.3,
            zorder=1,
        )
        max_bar_height = max(max_bar_height, n_missing)
        ticks.append((m0 + m1) / 2)
        tick_labels.append("NaN")
        x_hi = m1
    inset.set_xlim(x_min, x_hi)
    if max_bar_height > 0:
        inset.set_ylim(0, max_bar_height * 1.32)
    if ticks:
        inset.set_xticks(ticks)
        tick_fs = _sub_fontsize(fontsize, 2)
        fig = host_ax.figure
        fig_w_in = float(fig.get_figwidth()) if fig is not None else 8.0
        panel_w_pts = w * fig_w_in * 72.0
        display_labels = _thin_tick_labels(
            ticks,
            tick_labels,
            x_hi - x_min,
            panel_w_pts,
            tick_fs,
            keep_last=bool(n_missing),
        )
        inset.set_xticklabels(
            display_labels,
            fontsize=tick_fs,
            rotation=30,
            ha="right",
        )
    else:
        inset.set_xticks([])
    _style_inset_spines(inset)
    annot = _annotate_node_samples(inset, node["n_samples"], fontsize, label)
    return [inset, annot] if annot is not None else [inset]


def _pair_axis_cells(
    node: dict,
    axis_index: int,
    axis: dict,
    values: np.ndarray | None,
    *,
    include_missing: bool,
) -> list[tuple[float, float, object]]:
    if axis["kind"] == "categorical":
        categories = [int(c) for c in axis["categories"]]
        categorical_cells: list[tuple[float, float, object]] = [
            (float(i), float(i + 1), category) for i, category in enumerate(categories)
        ]
        if include_missing:
            categorical_cells.append(
                (
                    float(len(categories)) + 0.08,
                    float(len(categories)) + 0.38,
                    None,
                )
            )
        return categorical_cells
    thresholds = _pair_axis_thresholds(node, axis_index)
    finite = values[np.isfinite(values)] if values is not None else np.empty(0)
    lo, hi = _axis_extent(finite, thresholds)
    edges = [lo, *[t for t in thresholds if lo < t < hi], hi]
    continuous_cells: list[tuple[float, float, object]] = [
        (edges[i], edges[i + 1], (edges[i] + edges[i + 1]) / 2)
        for i in range(len(edges) - 1)
    ]
    if include_missing:
        span = hi - lo
        continuous_cells.append((hi + span * 0.04, hi + span * 0.12, None))
    return continuous_cells


def _pair_cell_row(
    node: dict, x_axis: dict, x_value, y_axis: dict, y_value
) -> np.ndarray:
    width = max([int(c) for c in node["features"]] + [0]) + 1
    row = np.zeros(width, dtype=np.float64)
    for axis, value in ((x_axis, x_value), (y_axis, y_value)):
        columns = [int(c) for c in axis["columns"]]
        if value is None:
            if axis["kind"] == "continuous":
                row[columns[0]] = np.nan
        elif axis["kind"] == "continuous":
            row[columns[0]] = float(value)
        else:
            row[int(value)] = 1.0
    return row


def _pair_switch_boundaries(
    cells: list[tuple[float, float, object]],
    partitions: np.ndarray,
    *,
    axis: int,
) -> list[float]:
    """Return finite cell boundaries where the outer partition changes."""
    boundaries = []
    for index in range(1, len(cells)):
        if cells[index - 1][2] is None or cells[index][2] is None:
            continue
        before = np.take(partitions, index - 1, axis=axis)
        after = np.take(partitions, index, axis=axis)
        if np.any(before != after):
            boundaries.append(cells[index][0])
    return boundaries


def _pair_axis_cell_counts(
    X_rows: np.ndarray,
    axis: dict,
    cells: list[tuple[float, float, float | int | None]],
) -> list[int]:
    counts = [0] * len(cells)
    is_cont = axis["kind"] == "continuous"
    col0 = int(axis["columns"][0])
    cols = axis["columns"]
    for row in X_rows:
        missing = _pair_axis_missing(row, axis)
        val = row[col0] if (is_cont and not missing) else None
        cat = (
            _active_onehot_column(row, cols) if (not is_cont and not missing) else None
        )
        for idx, (lo, hi, cell_val) in enumerate(cells):
            if missing:
                if cell_val is None:
                    counts[idx] += 1
                    break
            elif cell_val is None:
                continue
            elif is_cont:
                if lo <= val <= hi:
                    counts[idx] += 1
                    break
            elif cat == cell_val:
                counts[idx] += 1
                break
    return counts


def _draw_internal_panel_pair(
    host_ax,
    center: tuple[float, float],
    size: tuple[float, float],
    node: dict,
    palette,
    feat_names: list[str],
    group_label: Callable[[Sequence[int]], str],
    X_rows: np.ndarray | None,
    fontsize: int | None,
    label: str,
    n_hist_bins: int,
    precision: int,
) -> list:
    """Draw exported pair-routing cells and their missing-value margins.

    Without ``X_rows`` both margins are drawn; with it, only axes whose rows
    contain missing values get one.
    """
    from matplotlib.patches import Rectangle

    cx, cy = center
    w, h = size
    left, bottom = cx - w / 2, cy - h / 2
    with_histograms = X_rows is not None and len(X_rows) > 0
    heatmap_width = w * 0.78 if with_histograms else w
    heatmap_height = h * 0.78 if with_histograms else h
    inset = host_ax.inset_axes(
        [left, bottom, heatmap_width, heatmap_height],
        transform=host_ax.transAxes,
    )
    inset.set_label("pair-heatmap")
    x_axis, y_axis = node["pair_axes"]

    def _cont_values(axis: dict) -> np.ndarray | None:
        if X_rows is None or axis["kind"] != "continuous":
            return None
        return X_rows[:, int(axis["columns"][0])]

    x_values, y_values = _cont_values(x_axis), _cont_values(y_axis)
    x_has_missing = X_rows is None or any(
        _pair_axis_missing(row, x_axis) for row in X_rows
    )
    y_has_missing = X_rows is None or any(
        _pair_axis_missing(row, y_axis) for row in X_rows
    )
    x_cells = _pair_axis_cells(node, 0, x_axis, x_values, include_missing=x_has_missing)
    y_cells = _pair_axis_cells(node, 1, y_axis, y_values, include_missing=y_has_missing)
    inner = {int(n["id"]): n for n in node["pair_inner_tree"]}
    partitions = np.empty((len(x_cells), len(y_cells)), dtype=np.intp)
    for xi, (x0, x1, xv) in enumerate(x_cells):
        for yi, (y0, y1, yv) in enumerate(y_cells):
            part = _route_pair_partition(
                node, _pair_cell_row(node, x_axis, xv, y_axis, yv), inner=inner
            )
            partitions[xi, yi] = part
            inset.add_patch(
                Rectangle(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    facecolor=palette[part],
                    alpha=0.55,
                    edgecolor="white",
                    linewidth=0.5,
                )
            )
    inset.set_xlim(x_cells[0][0], x_cells[-1][1])
    inset.set_ylim(y_cells[0][0], y_cells[-1][1])

    histogram_axes = []
    if with_histograms:
        assert X_rows is not None

        def _draw_marginal_hist(
            hist_ax,
            axis: dict,
            values: np.ndarray | None,
            cells: list[tuple[float, float, Any]],
            has_missing: bool,
            *,
            horizontal: bool,
        ) -> None:
            counts = _pair_axis_cell_counts(X_rows, axis, cells)
            bar_fn = hist_ax.barh if horizontal else hist_ax.bar
            size_kw = "height" if horizontal else "width"
            if axis["kind"] == "continuous":
                assert values is not None
                finite_cells = [cell for cell in cells if cell[2] is not None]
                finite_values = values[np.isfinite(values)]
                hist_ax.hist(
                    finite_values,
                    bins=n_hist_bins,
                    range=(finite_cells[0][0], finite_cells[-1][1]),
                    orientation="horizontal" if horizontal else "vertical",
                    color="#777777",
                    alpha=0.65,
                )
                if has_missing:
                    start, end, _ = cells[-1]
                    bar_fn(
                        (start + end) / 2,
                        counts[-1],
                        **{size_kw: end - start},
                        color="#777777",
                        alpha=0.65,
                    )
            else:
                bar_fn(
                    [(start + end) / 2 for start, end, _ in cells],
                    counts,
                    **{size_kw: [end - start for start, end, _ in cells]},
                    color="#777777",
                    alpha=0.65,
                )
            if horizontal:
                hist_ax.set_ylim(cells[0][0], cells[-1][1])
            else:
                hist_ax.set_xlim(cells[0][0], cells[-1][1])
            hist_ax.set_axis_off()

        x_hist = host_ax.inset_axes(
            [left, bottom + h * 0.82, heatmap_width, h * 0.18],
            transform=host_ax.transAxes,
        )
        y_hist = host_ax.inset_axes(
            [left + w * 0.82, bottom, w * 0.18, heatmap_height],
            transform=host_ax.transAxes,
        )
        x_hist.set_label("pair-x-histogram")
        y_hist.set_label("pair-y-histogram")
        _draw_marginal_hist(
            x_hist, x_axis, x_values, x_cells, x_has_missing, horizontal=False
        )
        _draw_marginal_hist(
            y_hist, y_axis, y_values, y_cells, y_has_missing, horizontal=True
        )
        histogram_axes = [x_hist, y_hist]

    label_fs = _sub_fontsize(fontsize, 1)
    tick_fs = _sub_fontsize(fontsize, 2)
    inset.set_xlabel(group_label(x_axis["columns"]), fontsize=label_fs)
    inset.set_ylabel(group_label(y_axis["columns"]), fontsize=label_fs)

    def _axis_ticks(
        axis: dict, cells: list[tuple[float, float, object]], axis_idx: int
    ) -> tuple[list[float], list[str]]:
        if axis["kind"] == "categorical":
            return (
                [(a + b) / 2 for a, b, _ in cells],
                [
                    _column_label(cast(int, v), feat_names) if v is not None else "NaN"
                    for _, _, v in cells
                ],
            )
        ticks = _pair_switch_boundaries(cells, partitions, axis=axis_idx)
        labels = [f"{value:.{precision}f}" for value in ticks]
        if cells[-1][2] is None:
            start, end, _ = cells[-1]
            ticks.append((start + end) / 2)
            labels.append("NaN")
        return ticks, labels

    x_ticks, x_labels = _axis_ticks(x_axis, x_cells, 0)
    inset.set_xticks(x_ticks)
    inset.set_xticklabels(x_labels, rotation=30, ha="right", fontsize=tick_fs)

    y_ticks, y_labels = _axis_ticks(y_axis, y_cells, 1)
    inset.set_yticks(y_ticks)
    inset.set_yticklabels(y_labels, fontsize=tick_fs)

    _annotate_node_samples(inset, node["n_samples"], fontsize, label)
    return [inset, *histogram_axes]


def plot_tree(
    estimator: Any,
    *,
    X=None,
    max_depth: int | None = None,
    feature_names: list[str] | None = None,
    class_names: list[str] | bool | None = None,
    label: str = "feature",
    impurity: bool = False,
    proportion: bool = False,
    precision: int = 2,
    cmap: Any = _DEFAULT_PALETTE_COLORS,
    ax: Axes | None = None,
    fontsize: int | None = None,
    node_aspect_ratio: float = 2.5,
    n_hist_bins: int = 20,
) -> list[Any]:
    """Render a fitted SGT or Literati estimator with matplotlib.

    Univariate nodes show their one-dimensional shape function. Bivariate
    nodes show the exact two-dimensional routing heatmap with a missing-value
    margin on each axis; when ``X`` is supplied, top/right marginal histograms
    are added and only axes with observed missing values keep a margin.
    Continuous axes label only thresholds where the final outer
    partition changes.

    Parameters
    ----------
    estimator : SGTClassifier, SGTRegressor, LiteratiClassifier, or LiteratiRegressor
        Fitted estimator to render.
    X : array-like of shape (n_samples, n_features), optional
        Data routed through the tree to draw node histograms (univariate,
        categorical and bivariate marginal) and missing-value margins. The
        ``n=`` labels always come from the fitted tree, not from ``X``.
    max_depth : int, optional
        Maximum outer-tree depth to display.
    feature_names : list of str, optional
        Display names for input columns.
    class_names : list of str, bool, or None, default=None
        Class labels shown on classifier leaves, in ``classes_`` order.
        ``True`` uses ``classes_``; ``None`` or ``False`` shows the encoded
        class index (``0``, ``1``, ...). For multi-output classifiers, pass
        one list per output.
    label : str, default="feature"
        Sample-count annotations: ``"feature"`` shows ``n=`` on internal
        nodes, ``"all"`` also adds each leaf's ``n`` (and impurity when
        ``impurity=True``), and ``"none"`` hides them. The ``n=`` counts are
        the rounded weighted sample counts for classifiers (so they reflect
        ``sample_weight`` and ``class_weight``) and unweighted training
        sample counts for regressors.
    impurity : bool, default=False
        Whether to display leaf impurity; only used with ``label="all"``.
    proportion : bool, default=False
        Currently ignored; node annotations always show sample counts.
    precision : int, default=2
        Decimal precision for displayed values and routing thresholds.
    cmap : str, Colormap, or list or tuple of colors, default=pastel palette
        Colors for the routing partitions: edges, routing bins and leaf text
        are colored by the child position they lead to. A list or tuple is
        cycled; a colormap (or its registered name) is sampled evenly.
    ax : matplotlib.axes.Axes, optional
        Axes on which to draw.
    fontsize : int, optional
        Node text size.
    node_aspect_ratio : float, default=2.5
        Width-to-height ratio of node boxes.
    n_hist_bins : int, default=20
        Number of histogram bins in each univariate node panel and each
        continuous bivariate marginal histogram (used only when ``X`` is given).

    Returns
    -------
    list
        Matplotlib artists created by the tree exporter.
    """
    tree, feat_names, group_label, resolved_class_names_list = _prepare_export(
        estimator,
        feature_names,
        class_names,
        "plot_tree",
        default_class_indices=True,
        validate_feature_names=False,
    )
    X_arr = _validate_X(estimator, X)
    reach: dict[int, Any] = _route_samples(tree, X_arr) if X_arr is not None else {}

    layout = _compute_layout_leafcounter(tree, max_depth)
    nodes_by_id = {n["id"]: n for n in tree["nodes"]}
    drawn_ids = set(layout)
    n_drawn_leaves = (
        sum(1 for nid in drawn_ids if _is_drawn_leaf(nodes_by_id[nid], max_depth)) or 1
    )
    max_drawn_depth = max((nodes_by_id[nid]["depth"] for nid in drawn_ids), default=0)

    if ax is None:
        import matplotlib.pyplot as plt

        fig_w = max(n_drawn_leaves * 1.8, 8.0)
        fig_h = max((max_drawn_depth + 1) * 2.0, 4.5)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    else:
        fig = ax.figure  # type: ignore[assignment]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    palette = _build_palette(cmap, tree["num_partitions"])
    is_classifier = _is_classifier(estimator)
    resolved_class_names: list[list[str]] | None = (
        resolved_class_names_list if is_classifier else None
    )

    leaf_w = min(0.14, 0.78 / n_drawn_leaves)
    leaf_h = leaf_w / node_aspect_ratio
    internal_w = min(0.22, leaf_w * 1.45)
    level_dy = (0.88 - 0.10) / max(max_drawn_depth, 1)
    internal_h = min(level_dy * 0.42, max(internal_w / node_aspect_ratio, 0.085))

    def _size_for(nid: int) -> tuple[float, float]:
        return (
            (leaf_w, leaf_h)
            if _is_drawn_leaf(nodes_by_id[nid], max_depth)
            else (internal_w, internal_h)
        )

    artists: list[Any] = []

    # Map each drawn child back to its partition index (used to color the
    # leaf text the same as the incoming edge).
    child_partition_of: dict[int, int] = {}
    for nid in drawn_ids:
        node = nodes_by_id[nid]
        if node["is_leaf"]:
            continue
        for k, cid in enumerate(node["children"]):
            if cid in drawn_ids:
                child_partition_of[cid] = k

    # Edges first, so panels render on top.
    for nid in drawn_ids:
        node = nodes_by_id[nid]
        if _is_drawn_leaf(node, max_depth):
            continue
        parent_pos = layout[nid]
        _pw, ph = _size_for(nid)
        for k, child_id in enumerate(node["children"]):
            if child_id not in drawn_ids:
                continue
            child_pos = layout[child_id]
            _cw, ch = _size_for(child_id)
            patch = _draw_arrow_edge(
                fig=fig,
                parent_xy=parent_pos,
                parent_h=ph,
                child_xy=child_pos,
                child_h=ch,
                color=palette[k],
                host_ax=ax,
            )
            artists.append(patch)

    # Nodes.
    for nid in drawn_ids:
        node = nodes_by_id[nid]
        pos = layout[nid]

        if _is_drawn_leaf(node, max_depth):
            partition = child_partition_of.get(nid)
            leaf_color = palette[partition] if partition is not None else "#444444"
            text_artists = _draw_leaf_text(
                host_ax=ax,
                x=pos[0],
                y=pos[1],
                node=node,
                is_classifier=is_classifier,
                class_names=resolved_class_names,
                criterion=tree["criterion"],
                precision=precision,
                fontsize=fontsize,
                color=leaf_color,
                label=label,
                impurity=impurity,
            )
            artists.extend(text_artists)
            continue

        # Internal panel.
        feat_idx = node["feature"]
        node_rows = None
        if X_arr is not None and reach.get(nid) is not None and len(reach[nid]):
            node_rows = X_arr[reach[nid]]
        feat_vals = None
        if node_rows is not None and feat_idx is not None:
            feat_vals = node_rows[:, feat_idx]

        if _is_pair_node(node):
            panel_artists = _draw_internal_panel_pair(
                host_ax=ax,
                center=pos,
                size=(internal_w, internal_h),
                node=node,
                palette=palette,
                feat_names=feat_names,
                group_label=group_label,
                X_rows=node_rows,
                fontsize=fontsize,
                label=label,
                n_hist_bins=n_hist_bins,
                precision=precision,
            )
        elif _is_categorical_node(node):
            panel_artists = _draw_internal_panel_categorical(
                host_ax=ax,
                center=pos,
                size=(internal_w, internal_h),
                node=node,
                palette=palette,
                feat_names=feat_names,
                X_rows=node_rows,
                fontsize=fontsize,
                label=label,
            )
        else:
            panel_artists = _draw_internal_panel(
                host_ax=ax,
                center=pos,
                size=(internal_w, internal_h),
                node=node,
                palette=palette,
                feature_values=feat_vals,
                feat_names=feat_names,
                n_hist_bins=n_hist_bins,
                precision=precision,
                fontsize=fontsize,
                label=label,
            )
        artists.extend(panel_artists)

        feat_name = _node_feature_label(node, feat_names, group_label, pair_sep=" × ")
        feat_text = ax.text(
            pos[0] + internal_w * 0.54,
            pos[1],
            feat_name,
            ha="left",
            va="center",
            fontsize=fontsize,
            transform=ax.transAxes,
        )
        artists.append(feat_text)

    return artists
