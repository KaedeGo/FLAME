"""Fairness metrics for binary and multi-label EHR predictions.

Undefined rates and aggregation rules are explicit. Multi-label inputs are
macro-averaged first over labels and then over sensitive attributes.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import combinations

import numpy as np

from flame_ehr.data_contract import sensitive_attribute_names_for_width

_ATTRIBUTE_ALIASES = {
    "ins": "insurance",
    "mar": "marital_status",
    "gend": "gender",
}


def _binary_matrix(values: object, *, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape [samples] or [samples, labels]")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must not be empty")
    try:
        finite = np.isfinite(array).all()
    except TypeError as error:
        raise ValueError(f"{name} must contain only binary values") from error
    if not finite or not np.isin(array, (0, 1)).all():
        raise ValueError(f"{name} must contain only binary values 0 and 1")
    return array.astype(np.int8, copy=False)


def _sensitive_matrix(values: object, *, samples: int) -> np.ndarray:
    if hasattr(values, "tolist"):
        values = values.tolist()
    array = np.asarray(values)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2 or array.shape[0] != samples or array.shape[1] == 0:
        raise ValueError(
            "sensitive_attrs must have shape [samples, attributes] with the "
            "same sample count as y_true"
        )
    if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
        raise ValueError("sensitive_attrs must not contain missing values")
    if array.dtype == object:
        for value in array.flat:
            if value is None or (
                isinstance(value, (float, np.floating)) and np.isnan(value)
            ):
                raise ValueError("sensitive_attrs must not contain missing values")
    return array


def _sample_weights(values: object | None, *, samples: int) -> np.ndarray:
    if values is None:
        return np.ones(samples, dtype=float)
    weights = np.asarray(values, dtype=float)
    if weights.ndim != 1 or weights.shape[0] != samples:
        raise ValueError("sample_weight must have shape [samples]")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("sample_weight must contain finite non-negative values")
    if weights.sum() <= 0:
        raise ValueError("sample_weight must contain at least one positive value")
    return weights


def _prepare_binary_inputs(
    y_true: object,
    y_pred: object,
    sample_weight: object | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    truth = _binary_matrix(y_true, name="y_true")
    prediction = _binary_matrix(y_pred, name="y_pred")
    if truth.shape != prediction.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape; got "
            f"{truth.shape} and {prediction.shape}"
        )
    weights = _sample_weights(sample_weight, samples=truth.shape[0])
    return truth, prediction, weights


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(values * weights) / np.sum(weights))


def _group_rates(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_mask: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float]:
    group_weights = weights[group_mask]
    truth = y_true[group_mask]
    prediction = y_pred[group_mask]
    positives = truth == 1
    negatives = ~positives
    positive_weight = float(group_weights[positives].sum())
    negative_weight = float(group_weights[negatives].sum())
    tpr = (
        float(group_weights[positives & (prediction == 1)].sum() / positive_weight)
        if positive_weight > 0
        else float("nan")
    )
    fpr = (
        float(group_weights[negatives & (prediction == 1)].sum() / negative_weight)
        if negative_weight > 0
        else float("nan")
    )
    return tpr, fpr


def _eddi(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive_attr: np.ndarray,
    weights: np.ndarray,
) -> float:
    errors = (y_true != y_pred).astype(float)
    overall_error_rate = _weighted_mean(errors, weights)
    denominator = max(overall_error_rate, 1.0 - overall_error_rate)
    disparities: list[float] = []
    for group in np.unique(sensitive_attr):
        mask = sensitive_attr == group
        group_weights = weights[mask]
        if group_weights.sum() <= 0:
            continue
        group_error_rate = _weighted_mean(errors[mask], group_weights)
        disparities.append(abs(group_error_rate - overall_error_rate) / denominator)
    return float(np.mean(disparities)) if disparities else 0.0


def _pairwise_mean_difference(values: Iterable[float]) -> float | None:
    finite = [float(value) for value in values if np.isfinite(value)]
    differences = [abs(left - right) for left, right in combinations(finite, 2)]
    return float(np.mean(differences)) if differences else None


def _equalized_odds_difference(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive_attr: np.ndarray,
    weights: np.ndarray,
) -> float:
    rates = [
        _group_rates(y_true, y_pred, sensitive_attr == group, weights)
        for group in np.unique(sensitive_attr)
        if weights[sensitive_attr == group].sum() > 0
    ]
    tpr_difference = _pairwise_mean_difference(rate[0] for rate in rates)
    fpr_difference = _pairwise_mean_difference(rate[1] for rate in rates)
    defined = [value for value in (tpr_difference, fpr_difference) if value is not None]
    return float(np.mean(defined)) if defined else 0.0


def _rate_standard_deviations(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive_attr: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float]:
    rates = [
        _group_rates(y_true, y_pred, sensitive_attr == group, weights)
        for group in np.unique(sensitive_attr)
        if weights[sensitive_attr == group].sum() > 0
    ]

    def standard_deviation(index: int) -> float:
        finite = [rate[index] for rate in rates if np.isfinite(rate[index])]
        return float(np.std(finite, ddof=1)) if len(finite) >= 2 else 0.0

    return standard_deviation(0), standard_deviation(1)


def calculate_eddi(
    y_true: object,
    y_pred: object,
    sensitive_attr: object,
    sample_weight: object | None = None,
) -> float:
    """Return the normalized error-rate disparity across sensitive groups."""

    truth, prediction, weights = _prepare_binary_inputs(y_true, y_pred, sample_weight)
    if truth.shape[1] != 1:
        raise ValueError("calculate_eddi expects one binary label")
    sensitive = _sensitive_matrix(sensitive_attr, samples=truth.shape[0])
    if sensitive.shape[1] != 1:
        raise ValueError("sensitive_attr must contain one attribute")
    return _eddi(truth[:, 0], prediction[:, 0], sensitive[:, 0], weights)


def calculate_tpr_and_fpr(
    y_true: object,
    y_pred: object,
    group_mask: object,
    sample_weight: object | None = None,
) -> tuple[float, float]:
    """Return TPR and FPR for a group; an undefined rate is ``nan``."""

    truth, prediction, weights = _prepare_binary_inputs(y_true, y_pred, sample_weight)
    if truth.shape[1] != 1:
        raise ValueError("calculate_tpr_and_fpr expects one binary label")
    mask = np.asarray(group_mask, dtype=bool)
    if mask.ndim != 1 or mask.shape[0] != truth.shape[0]:
        raise ValueError("group_mask must have shape [samples]")
    return _group_rates(truth[:, 0], prediction[:, 0], mask, weights)


def calculate_equalized_odds_difference(
    y_true: object,
    y_pred: object,
    sensitive_attr: object,
    sample_weight: object | None = None,
) -> float:
    """Return the mean pairwise TPR/FPR difference between defined groups."""

    truth, prediction, weights = _prepare_binary_inputs(y_true, y_pred, sample_weight)
    if truth.shape[1] != 1:
        raise ValueError("calculate_equalized_odds_difference expects one binary label")
    sensitive = _sensitive_matrix(sensitive_attr, samples=truth.shape[0])
    if sensitive.shape[1] != 1:
        raise ValueError("sensitive_attr must contain one attribute")
    return _equalized_odds_difference(
        truth[:, 0], prediction[:, 0], sensitive[:, 0], weights
    )


def calculate_sd_for_rates(
    y_true: object,
    y_pred: object,
    sensitive_attr: object,
    sample_weight: object | None = None,
) -> tuple[float, float]:
    """Return sample standard deviations of defined group TPRs and FPRs."""

    truth, prediction, weights = _prepare_binary_inputs(y_true, y_pred, sample_weight)
    if truth.shape[1] != 1:
        raise ValueError("calculate_sd_for_rates expects one binary label")
    sensitive = _sensitive_matrix(sensitive_attr, samples=truth.shape[0])
    if sensitive.shape[1] != 1:
        raise ValueError("sensitive_attr must contain one attribute")
    return _rate_standard_deviations(
        truth[:, 0], prediction[:, 0], sensitive[:, 0], weights
    )


def _resolve_attribute_names(
    width: int,
    attribute_names: Sequence[str] | None,
) -> tuple[str, ...]:
    if attribute_names is None:
        return sensitive_attribute_names_for_width(width)
    names = tuple(attribute_names)
    if len(names) != width or any(
        not isinstance(name, str) or not name for name in names
    ):
        raise ValueError(
            "attribute_names must contain one non-empty name per sensitive column"
        )
    if len(set(names)) != len(names):
        raise ValueError("attribute_names must be unique")
    return names


def _resolve_selected_attributes(
    names: tuple[str, ...], selected_attrs: Sequence[str] | None
) -> tuple[str, ...]:
    if selected_attrs is None:
        return names
    if not selected_attrs:
        raise ValueError("selected_attrs must not be empty")
    resolved = tuple(_ATTRIBUTE_ALIASES.get(name, name) for name in selected_attrs)
    invalid = [name for name in resolved if name not in names]
    if invalid:
        raise ValueError(f"Invalid sensitive attribute: {invalid[0]}")
    if len(set(resolved)) != len(resolved):
        raise ValueError("selected_attrs must not contain duplicates")
    return resolved


def fairness_metrics(
    y_true: object,
    y_pred: object,
    sensitive_attrs: object,
    print_attr_metric: bool = True,
    selected_attrs: Sequence[str] | None = None,
    *,
    attribute_names: Sequence[str] | None = None,
    sample_weight: object | None = None,
) -> dict[str, object]:
    """Calculate EDDI and equalized-odds metrics.

    ``y_true`` and ``y_pred`` may be one-dimensional binary outcomes or
    ``[samples, labels]`` multi-label matrices.  Metrics for multi-label input
    are macro means over label columns.  Undefined TPR/FPR components are
    omitted; an attribute with fewer than two comparable groups has zero
    disparity.
    """

    truth, prediction, weights = _prepare_binary_inputs(y_true, y_pred, sample_weight)
    sensitive = _sensitive_matrix(sensitive_attrs, samples=truth.shape[0])
    names = _resolve_attribute_names(sensitive.shape[1], attribute_names)
    selected = _resolve_selected_attributes(names, selected_attrs)
    name_to_index = {name: index for index, name in enumerate(names)}

    metrics: dict[str, object] = {}
    aggregate_eddi: list[float] = []
    aggregate_eod: list[float] = []
    aggregate_sd_tpr: list[float] = []
    aggregate_sd_fpr: list[float] = []
    for name in selected:
        values = sensitive[:, name_to_index[name]]
        label_eddi: list[float] = []
        label_eod: list[float] = []
        label_sd_tpr: list[float] = []
        label_sd_fpr: list[float] = []
        for label_index in range(truth.shape[1]):
            label_eddi.append(
                _eddi(
                    truth[:, label_index], prediction[:, label_index], values, weights
                )
            )
            label_eod.append(
                _equalized_odds_difference(
                    truth[:, label_index], prediction[:, label_index], values, weights
                )
            )
            sd_tpr, sd_fpr = _rate_standard_deviations(
                truth[:, label_index], prediction[:, label_index], values, weights
            )
            label_sd_tpr.append(sd_tpr)
            label_sd_fpr.append(sd_fpr)

        eddi = float(np.mean(label_eddi))
        eod = float(np.mean(label_eod))
        sd_tpr = float(np.mean(label_sd_tpr))
        sd_fpr = float(np.mean(label_sd_fpr))
        metrics[name] = {
            "EDDI": eddi,
            "Equalized Odds Difference": eod,
            "Standard Deviation of TPR": sd_tpr,
            "Standard Deviation of FPR": sd_fpr,
        }
        aggregate_eddi.append(eddi)
        aggregate_eod.append(eod)
        aggregate_sd_tpr.append(sd_tpr)
        aggregate_sd_fpr.append(sd_fpr)
        if print_attr_metric:
            print(
                f"{name}: EDDI: {eddi:.4f}, EOD: {eod:.4f}, "
                f"SD(TPR): {sd_tpr:.4f}, SD(FPR): {sd_fpr:.4f}"
            )

    metrics["EDDI"] = float(np.mean(aggregate_eddi))
    metrics["Equalized Odds Difference"] = float(np.mean(aggregate_eod))
    metrics["Standard Deviation of TPR"] = float(np.mean(aggregate_sd_tpr))
    metrics["Standard Deviation of FPR"] = float(np.mean(aggregate_sd_fpr))
    metrics["Selected Attributes"] = list(selected)
    metrics["Aggregation"] = "binary" if truth.shape[1] == 1 else "macro"
    return metrics
