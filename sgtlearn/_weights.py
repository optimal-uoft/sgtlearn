"""Sample-weight helpers for sklearn-compatible estimators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sgtlearn._multioutput import as_native_float32, as_output_matrix

__all__ = [
    "apply_class_weight_to_probs",
    "effective_sample_weight_classification",
    "normalize_sample_weight",
]


def _validate_sample_weight_array(sw: np.ndarray, n_samples: int) -> None:
    if sw.ndim != 1 or sw.shape[0] != n_samples:
        raise ValueError(
            f"sample_weight must have shape (n_samples,); got {sw.shape} "
            f"for n_samples={n_samples}"
        )
    if not np.all(np.isfinite(sw)):
        raise ValueError("sample_weight must be finite")
    if np.any(sw < 0):
        raise ValueError("sample_weight must be non-negative")
    if not np.any(sw > 0):
        raise ValueError("sample_weight must contain at least one positive value")


def _coerce_sample_weight_f64(sample_weight: np.ndarray, n_samples: int) -> np.ndarray:
    sw = np.asarray(sample_weight, dtype=np.float64)
    _validate_sample_weight_array(sw, n_samples)
    return sw


def _as_positive_native_float32(sw: np.ndarray, name: str) -> np.ndarray:
    """Cast validated weights to float32 and verify positive mass survives."""
    sw32 = as_native_float32(sw, name)
    if not np.any(sw32 > 0):
        raise ValueError(
            f"Input {name} underflows to all zeros in dtype('float32'); "
            "at least one positive weight is required."
        )
    return sw32


def normalize_sample_weight(
    sample_weight: np.ndarray | None, n_samples: int
) -> np.ndarray | None:
    """Validated C-contiguous float32 weights for native tree ``fit``, or ``None`` for uniform weighting."""
    if sample_weight is None:
        return None
    return _as_positive_native_float32(
        _coerce_sample_weight_f64(sample_weight, n_samples), "sample_weight"
    )


def _normalize_class_weight_list(
    class_weight: Mapping[Any, float] | Sequence[Mapping[Any, float]],
    n_outputs: int,
) -> list[Mapping[Any, float]]:
    """Validate and expand ``class_weight`` to one mapping per output."""
    if isinstance(class_weight, Mapping):
        return [class_weight] * n_outputs
    if isinstance(class_weight, Sequence) and not isinstance(
        class_weight, (str, bytes, bytearray)
    ):
        cw_list = list(class_weight)
        if len(cw_list) != n_outputs:
            raise ValueError(
                "class_weight as a sequence must have one mapping per "
                f"output ({n_outputs}); got {len(cw_list)}"
            )
        for item in cw_list:
            if not isinstance(item, Mapping):
                raise TypeError("each entry in class_weight sequence must be a mapping")
        return cw_list
    raise TypeError("class_weight must be a mapping or a sequence of mappings")


def _build_per_class_weights(
    class_weight: Mapping[Any, float], classes_o: np.ndarray
) -> np.ndarray:
    """Build float64 multiplier vector aligned with ``classes_o``."""
    label_to_idx = {c: i for i, c in enumerate(classes_o)}
    per_class = np.ones(len(classes_o), dtype=np.float64)
    for label, w in class_weight.items():
        if label not in label_to_idx:
            raise ValueError(
                f"class_weight key {label!r} is not in training classes "
                f"{list(classes_o)}"
            )
        w_f = float(w)
        if not np.isfinite(w_f) or w_f < 0:
            raise ValueError("class_weight values must be finite and non-negative")
        per_class[label_to_idx[label]] = w_f
    return per_class


def _per_class_multiplier(
    y_enc_col: np.ndarray,
    class_weight: Mapping[Any, float],
    classes_o: np.ndarray,
) -> np.ndarray:
    """Map ``class_weight`` onto a per-sample multiplier for one output column."""
    per_class = _build_per_class_weights(class_weight, classes_o)
    codes = np.asarray(y_enc_col)
    if codes.size and (codes.min() < 0 or codes.max() >= len(classes_o)):
        raise ValueError(
            f"encoded labels must be in [0, {len(classes_o)}); "
            f"got range [{codes.min()}, {codes.max()}]"
        )
    return per_class[codes]


def effective_sample_weight_classification(
    sample_weight: np.ndarray | None,
    y_enc: np.ndarray,
    class_weight: Mapping[Any, float] | Sequence[Mapping[Any, float]],
    classes_: np.ndarray | Sequence[np.ndarray],
) -> np.ndarray:
    """``sample_weight * class_weight[y]`` in encoded label space.

    Always treats ``y_enc`` as multi-output (a 1-D vector is one output).
    ``class_weight`` may be a single mapping (shared across outputs) or a
    sequence of one mapping per output. Per-output class weights are
    *multiplied* into a single 1-D ``sample_weight`` vector, matching
    sklearn's :func:`~sklearn.utils.class_weight.compute_sample_weight`.
    """
    y2, n_outputs = as_output_matrix(np.asarray(y_enc, dtype=np.int64))
    if n_outputs == 1 and not isinstance(classes_, (list, tuple)):
        classes_list = [np.asarray(classes_)]
    else:
        classes_list = [np.asarray(c) for c in classes_]
    if len(classes_list) != n_outputs:
        raise ValueError(
            "classes_ must provide one class array per output "
            f"({n_outputs}); got {len(classes_list)}"
        )

    cw_list = _normalize_class_weight_list(class_weight, n_outputs)

    n = y2.shape[0]
    sw = (
        np.ones(n, dtype=np.float64)
        if sample_weight is None
        else _coerce_sample_weight_f64(sample_weight, n)
    )

    multiplier = np.ones(n, dtype=np.float64)
    with np.errstate(over="ignore"):
        for o in range(n_outputs):
            multiplier *= _per_class_multiplier(y2[:, o], cw_list[o], classes_list[o])
        sw = sw * multiplier
    sw32 = as_native_float32(sw, "sample_weight * class_weight")
    _validate_sample_weight_array(sw32, n)
    return sw32


def apply_class_weight_to_probs(
    sample_weight: np.ndarray | None,
    y_probs_list: Sequence[np.ndarray],
    class_weight: Mapping[Any, float] | Sequence[Mapping[Any, float]],
    classes_list: Sequence[np.ndarray],
) -> tuple[list[np.ndarray], np.ndarray]:
    """Fold ``class_weight`` into soft-probability targets and sample weights.

    For each output ``o`` and class ``c``, scaling class mass by ``cw[c]`` is
    equivalent to multiplying sample ``i``'s weight by
    ``s_{i,o} = sum_c cw[c] * p_{i,o,c}`` and renormalizing
    ``p_{i,o,c} <- cw[c] * p_{i,o,c} / s_{i,o}`` (when ``s_{i,o} > 0``; rows
    with ``s_{i,o} == 0`` receive zero effective weight and a uniform fallback
    distribution).
    """
    n_outputs = len(y_probs_list)
    if len(classes_list) != n_outputs:
        raise ValueError(
            "classes_ must provide one class array per output "
            f"({n_outputs}); got {len(classes_list)}"
        )

    cw_list = _normalize_class_weight_list(class_weight, n_outputs)

    n = y_probs_list[0].shape[0]
    sw = (
        np.ones(n, dtype=np.float64)
        if sample_weight is None
        else _coerce_sample_weight_f64(sample_weight, n)
    )

    adjusted_probs: list[np.ndarray] = []
    multiplier = np.ones(n, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for o in range(n_outputs):
            classes_o = np.asarray(classes_list[o])
            per_class = _build_per_class_weights(cw_list[o], classes_o)
            weighted_p = y_probs_list[o] * per_class[None, :]
            row_scale = weighted_p.sum(axis=1)
            if not np.all(np.isfinite(row_scale)):
                raise ValueError(
                    "Input sample_weight * class_weight contains infinity or a "
                    "value too large for dtype('float32')."
                )
            multiplier *= row_scale

            pos = row_scale > 0.0
            if np.all(pos):
                norm_p = np.ascontiguousarray(
                    weighted_p / row_scale[:, None], dtype=np.float64
                )
            else:
                norm_p = np.full_like(
                    weighted_p, 1.0 / len(classes_o), dtype=np.float64
                )
                norm_p[pos] = weighted_p[pos] / row_scale[pos, None]
            adjusted_probs.append(norm_p)

        eff_sw = sw * multiplier
    sw32 = as_native_float32(eff_sw, "sample_weight * class_weight")
    _validate_sample_weight_array(sw32, n)
    return adjusted_probs, sw32
