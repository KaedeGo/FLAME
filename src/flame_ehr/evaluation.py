"""Prediction, bootstrap, and result-schema helpers for trainer evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from flame_ehr.data_contract import sensitive_attribute_names_for_width
from flame_ehr.fairness_metrics import fairness_metrics

METRIC_NAMES = ("auroc", "auprc", "f1", "eod", "eddi")
RESULT_METRIC_FIELDS = tuple(f"{name}_score" for name in METRIC_NAMES)
RESULT_CI_FIELDS = tuple(f"ci_{name}" for name in METRIC_NAMES)
DEFAULT_THRESHOLD = 0.5
DEFAULT_BOOTSTRAP_ITERATIONS = 1000
DEFAULT_BOOTSTRAP_SEED = 42


def _target_matrix(values: object, *, name: str) -> tuple[np.ndarray, bool]:
    array = np.asarray(values)
    was_vector = array.ndim == 1
    if was_vector:
        array = array.reshape(-1, 1)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(
            f"{name} must have shape [samples] or [samples, labels] and not be empty"
        )
    try:
        finite = np.isfinite(array).all()
    except TypeError as error:
        raise ValueError(f"{name} must contain finite numeric values") from error
    if not finite:
        raise ValueError(f"{name} must contain finite numeric values")
    return array, was_vector


def _validate_evaluation_inputs(
    y_true: object,
    predictions: object,
    sensitive_attributes: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    truth, was_vector = _target_matrix(y_true, name="y_true")
    scores, _ = _target_matrix(predictions, name="predictions")
    if truth.shape != scores.shape:
        raise ValueError(
            "y_true and predictions must have the same shape; got "
            f"{truth.shape} and {scores.shape}"
        )
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("y_true must contain only binary values 0 and 1")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("predictions must contain probabilities in [0, 1]")

    if hasattr(sensitive_attributes, "tolist"):
        sensitive_attributes = sensitive_attributes.tolist()
    sensitive = np.asarray(sensitive_attributes)
    if sensitive.ndim == 1:
        sensitive = sensitive.reshape(-1, 1)
    if (
        sensitive.ndim != 2
        or sensitive.shape[0] != truth.shape[0]
        or sensitive.shape[1] == 0
    ):
        raise ValueError(
            "sensitive_attributes must have shape [samples, attributes] and "
            "match y_true's sample count"
        )
    if np.issubdtype(sensitive.dtype, np.number) and not np.isfinite(sensitive).all():
        raise ValueError("sensitive_attributes must not contain missing values")
    return (
        truth.astype(np.int8, copy=False),
        scores.astype(float, copy=False),
        sensitive,
        was_vector,
    )


def _threshold_array(threshold: object, *, labels: int) -> np.ndarray:
    values = np.asarray(threshold, dtype=float)
    if values.ndim == 0:
        values = np.repeat(values.item(), labels)
    if values.ndim != 1 or values.shape[0] != labels:
        raise ValueError(
            f"threshold must be a scalar or contain one value per label ({labels})"
        )
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("threshold values must be finite and within [0, 1]")
    return values


def select_f1_thresholds(
    y_true: object,
    predictions: object,
    *,
    default: float = DEFAULT_THRESHOLD,
) -> float | tuple[float, ...]:
    """Select deterministic per-label thresholds that maximize validation F1."""

    truth, was_vector = _target_matrix(y_true, name="y_true")
    scores, _ = _target_matrix(predictions, name="predictions")
    if truth.shape != scores.shape:
        raise ValueError(
            "y_true and predictions must have the same shape; got "
            f"{truth.shape} and {scores.shape}"
        )
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("y_true must contain only binary values 0 and 1")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("predictions must contain probabilities in [0, 1]")
    if not 0 <= default <= 1:
        raise ValueError("default threshold must be within [0, 1]")

    selected: list[float] = []
    for label_index in range(truth.shape[1]):
        label_truth = truth[:, label_index].astype(int)
        label_scores = scores[:, label_index]
        if np.unique(label_truth).size < 2:
            selected.append(float(default))
            continue
        candidates = np.unique(
            np.concatenate((label_scores, np.asarray([0.0, default, 1.0])))
        )
        f1_values = np.asarray(
            [
                f1_score(
                    label_truth,
                    label_scores >= candidate,
                    zero_division=0,
                )
                for candidate in candidates
            ]
        )
        maximum = f1_values.max()
        tied = candidates[np.isclose(f1_values, maximum, rtol=0.0, atol=1e-12)]
        best = min(tied, key=lambda value: (abs(value - default), value))
        selected.append(float(best))
    if was_vector:
        return selected[0]
    return tuple(selected)


def _safe_macro_auroc(y_true: np.ndarray, predictions: np.ndarray) -> float:
    values = []
    for label_index in range(y_true.shape[1]):
        truth = y_true[:, label_index]
        if np.unique(truth).size < 2:
            continue
        values.append(roc_auc_score(truth, predictions[:, label_index]))
    return float(np.mean(values)) if values else float("nan")


def _weighted_auroc(
    y_true: np.ndarray, predictions: np.ndarray, sample_weight: np.ndarray
) -> float:
    active = sample_weight > 0
    if np.unique(y_true[active]).size < 2:
        return float("nan")
    order = np.argsort(predictions, kind="mergesort")
    truth = y_true[order]
    scores = predictions[order]
    weights = sample_weight[order]
    positive_weights = weights * (truth == 1)
    negative_weights = weights * (truth == 0)
    positive_total = positive_weights.sum()
    negative_total = negative_weights.sum()
    group_starts = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1]
    grouped_positive = np.add.reduceat(positive_weights, group_starts)
    grouped_negative = np.add.reduceat(negative_weights, group_starts)
    negatives_before = np.cumsum(grouped_negative) - grouped_negative
    numerator = np.sum(grouped_positive * (negatives_before + 0.5 * grouped_negative))
    return float(numerator / (positive_total * negative_total))


def _weighted_auprc(
    y_true: np.ndarray, predictions: np.ndarray, sample_weight: np.ndarray
) -> float:
    order = np.argsort(-predictions, kind="mergesort")
    truth = y_true[order]
    scores = predictions[order]
    weights = sample_weight[order]
    positive_weights = weights * (truth == 1)
    positive_total = positive_weights.sum()
    if positive_total <= 0:
        return 0.0
    group_starts = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1]
    grouped_weight = np.add.reduceat(weights, group_starts)
    grouped_positive = np.add.reduceat(positive_weights, group_starts)
    true_positives = np.cumsum(grouped_positive)
    predicted = np.cumsum(grouped_weight)
    precision = np.divide(
        true_positives,
        predicted,
        out=np.zeros_like(true_positives, dtype=float),
        where=predicted > 0,
    )
    return float(np.sum((grouped_positive / positive_total) * precision))


def _weighted_f1(
    y_true: np.ndarray,
    binary_predictions: np.ndarray,
    sample_weight: np.ndarray,
) -> float:
    true_positive = np.sum(sample_weight * ((y_true == 1) & (binary_predictions == 1)))
    false_positive = np.sum(sample_weight * ((y_true == 0) & (binary_predictions == 1)))
    false_negative = np.sum(sample_weight * ((y_true == 1) & (binary_predictions == 0)))
    denominator = 2 * true_positive + false_positive + false_negative
    return float(2 * true_positive / denominator) if denominator > 0 else 0.0


def _weighted_prediction_metrics(
    y_true: np.ndarray,
    predictions: np.ndarray,
    binary_predictions: np.ndarray,
    sample_weight: np.ndarray,
) -> tuple[float, float, float]:
    aurocs = []
    auprcs = []
    f1s = []
    for label_index in range(y_true.shape[1]):
        truth = y_true[:, label_index]
        aurocs.append(
            _weighted_auroc(truth, predictions[:, label_index], sample_weight)
        )
        auprcs.append(
            _weighted_auprc(truth, predictions[:, label_index], sample_weight)
        )
        f1s.append(
            _weighted_f1(truth, binary_predictions[:, label_index], sample_weight)
        )
    finite_aurocs = [value for value in aurocs if np.isfinite(value)]
    return (
        float(np.mean(finite_aurocs)) if finite_aurocs else float("nan"),
        float(np.mean(auprcs)),
        float(np.mean(f1s)),
    )


def _macro_auprc(y_true: np.ndarray, predictions: np.ndarray) -> float:
    values = []
    for label_index in range(y_true.shape[1]):
        truth = y_true[:, label_index]
        if not np.any(truth == 1):
            values.append(0.0)
            continue
        values.append(average_precision_score(truth, predictions[:, label_index]))
    return float(np.mean(values))


def _macro_f1(y_true: np.ndarray, binary_predictions: np.ndarray) -> float:
    return float(
        f1_score(
            y_true,
            binary_predictions,
            average="macro",
            zero_division=0,
        )
    )


def _attribute_names(width: int) -> tuple[str, ...]:
    return sensitive_attribute_names_for_width(width)


def _prepare_sensitive_groups(
    sensitive_attributes: np.ndarray,
) -> tuple[np.ndarray, ...]:
    return tuple(
        np.stack(
            [
                sensitive_attributes[:, index] == group
                for group in np.unique(sensitive_attributes[:, index])
            ]
        )
        for index in range(sensitive_attributes.shape[1])
    )


def _mean_pairwise_difference(values: np.ndarray) -> float | None:
    finite = np.sort(values[np.isfinite(values)])
    count = finite.size
    if count < 2:
        return None
    coefficients = 2 * np.arange(count) - count + 1
    return float(2 * np.sum(coefficients * finite) / (count * (count - 1)))


def _weighted_fairness_metrics(
    y_true: np.ndarray,
    binary_predictions: np.ndarray,
    group_masks: tuple[np.ndarray, ...],
    sample_weight: np.ndarray,
) -> tuple[float, float]:
    weighted = sample_weight.reshape(-1, 1)
    errors = (y_true != binary_predictions).astype(float)
    overall_error = np.sum(weighted * errors, axis=0) / sample_weight.sum()
    eddi_denominator = np.maximum(overall_error, 1.0 - overall_error)
    positive = y_true == 1
    negative = ~positive
    predicted_positive = binary_predictions == 1
    weighted_errors = weighted * errors
    weighted_positive = weighted * positive
    weighted_negative = weighted * negative
    weighted_true_positive = weighted * (positive & predicted_positive)
    weighted_false_positive = weighted * (negative & predicted_positive)

    attribute_eddi: list[float] = []
    attribute_eod: list[float] = []
    for masks in group_masks:
        indicators = masks.astype(float, copy=False)
        group_weight = indicators @ sample_weight
        active = group_weight > 0
        indicators = indicators[active]
        group_weight = group_weight[active]
        group_error = (indicators @ weighted_errors) / group_weight.reshape(-1, 1)
        disparities = np.abs(group_error - overall_error) / eddi_denominator
        attribute_eddi.append(float(np.mean(disparities)))

        positive_weight = indicators @ weighted_positive
        negative_weight = indicators @ weighted_negative
        true_positive = indicators @ weighted_true_positive
        false_positive = indicators @ weighted_false_positive
        tpr = np.divide(
            true_positive,
            positive_weight,
            out=np.full_like(true_positive, np.nan, dtype=float),
            where=positive_weight > 0,
        )
        fpr = np.divide(
            false_positive,
            negative_weight,
            out=np.full_like(false_positive, np.nan, dtype=float),
            where=negative_weight > 0,
        )
        label_eod: list[float] = []
        for label_index in range(y_true.shape[1]):
            differences = [
                difference
                for difference in (
                    _mean_pairwise_difference(tpr[:, label_index]),
                    _mean_pairwise_difference(fpr[:, label_index]),
                )
                if difference is not None
            ]
            label_eod.append(float(np.mean(differences)) if differences else 0.0)
        attribute_eod.append(float(np.mean(label_eod)))
    return float(np.mean(attribute_eddi)), float(np.mean(attribute_eod))


def _metric_values(
    y_true: np.ndarray,
    predictions: np.ndarray,
    binary_predictions: np.ndarray,
    sensitive_attributes: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    print_attr_metric: bool = False,
    sensitive_groups: tuple[np.ndarray, ...] | None = None,
) -> dict[str, float]:
    if sample_weight is None:
        fair = fairness_metrics(
            y_true,
            binary_predictions,
            sensitive_attributes,
            print_attr_metric=print_attr_metric,
            attribute_names=_attribute_names(sensitive_attributes.shape[1]),
        )
        eddi = float(fair["EDDI"])
        eod = float(fair["Equalized Odds Difference"])
        auroc = _safe_macro_auroc(y_true, predictions)
        auprc = _macro_auprc(y_true, predictions)
        f1 = _macro_f1(y_true, binary_predictions)
    else:
        if sensitive_groups is None:
            sensitive_groups = _prepare_sensitive_groups(sensitive_attributes)
        eddi, eod = _weighted_fairness_metrics(
            y_true, binary_predictions, sensitive_groups, sample_weight
        )
        auroc, auprc, f1 = _weighted_prediction_metrics(
            y_true, predictions, binary_predictions, sample_weight
        )
    return {"auroc": auroc, "auprc": auprc, "f1": f1, "eod": eod, "eddi": eddi}


def _percentile_interval(values: Sequence[float], point: float) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0 or not np.isfinite(point):
        return (float("nan"), float("nan"))
    lower, upper = np.percentile(finite, (2.5, 97.5))
    return (float(lower), float(upper))


def _bootstrap_metrics(
    truth: np.ndarray,
    scores: np.ndarray,
    binary_predictions: np.ndarray,
    sensitive: np.ndarray,
    *,
    iterations: int,
    seed: int,
) -> dict[str, list[float]]:
    bootstrap: dict[str, list[float]] = {name: [] for name in METRIC_NAMES}
    rng = np.random.default_rng(seed)
    sample_count = truth.shape[0]
    sensitive_groups = _prepare_sensitive_groups(sensitive)
    for _ in range(iterations):
        indices = rng.integers(0, sample_count, size=sample_count)
        counts = np.bincount(indices, minlength=sample_count).astype(float)
        values = _metric_values(
            truth,
            scores,
            binary_predictions,
            sensitive,
            sample_weight=counts,
            sensitive_groups=sensitive_groups,
        )
        for name in METRIC_NAMES:
            bootstrap[name].append(values[name])
    return bootstrap


def _result_from_metrics(
    point: Mapping[str, float],
    bootstrap: Mapping[str, Sequence[float]],
    *,
    iterations: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        f"{name}_score": float(point[name]) for name in METRIC_NAMES
    }
    for name in METRIC_NAMES:
        result[f"ci_{name}"] = (
            _percentile_interval(bootstrap[name], point[name])
            if iterations
            else (float("nan"), float("nan"))
        )
    return result


def evaluate_predictions(
    y_true: object,
    predictions: object,
    sensitive_attributes: object,
    *,
    threshold: object | None = None,
    bootstrap_iterations: int = 0,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    print_attr_metric: bool = False,
) -> dict[str, Any]:
    """Evaluate binary or multi-label probabilities using patient bootstrap."""

    if (
        not isinstance(bootstrap_iterations, int)
        or isinstance(bootstrap_iterations, bool)
        or bootstrap_iterations < 0
    ):
        raise ValueError("bootstrap_iterations must be a non-negative integer")
    if not isinstance(bootstrap_seed, int) or isinstance(bootstrap_seed, bool):
        raise ValueError("bootstrap_seed must be an integer")
    truth, scores, sensitive, was_vector = _validate_evaluation_inputs(
        y_true, predictions, sensitive_attributes
    )
    selected = (
        select_f1_thresholds(y_true, predictions) if threshold is None else threshold
    )
    threshold_values = _threshold_array(selected, labels=truth.shape[1])
    binary_predictions = (scores >= threshold_values.reshape(1, -1)).astype(np.int8)
    point = _metric_values(
        truth,
        scores,
        binary_predictions,
        sensitive,
        print_attr_metric=print_attr_metric,
    )
    bootstrap = (
        _bootstrap_metrics(
            truth,
            scores,
            binary_predictions,
            sensitive,
            iterations=bootstrap_iterations,
            seed=bootstrap_seed,
        )
        if bootstrap_iterations
        else {name: [] for name in METRIC_NAMES}
    )
    result = _result_from_metrics(point, bootstrap, iterations=bootstrap_iterations)
    result["threshold"] = (
        float(threshold_values[0])
        if was_vector
        else tuple(float(value) for value in threshold_values)
    )
    result["aggregation"] = "binary" if was_vector else "macro"
    result["evaluated_labels"] = int(
        sum(np.unique(truth[:, index]).size >= 2 for index in range(truth.shape[1]))
    )
    result["total_labels"] = int(truth.shape[1])
    result["bootstrap_iterations"] = int(bootstrap_iterations)
    result["bootstrap_seed"] = int(bootstrap_seed)
    return result


def _evaluate_dataframe(
    df: Any,
    *,
    bootstrap_iterations: int,
    bootstrap_seed: int,
    print_attr_metric: bool,
) -> dict[str, Any]:
    required = {"y_truth", "y_pred", "y_pred_binary", "sens"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(
            f"evaluation dataframe is missing columns: {', '.join(missing)}"
        )
    truth, scores, sensitive, was_vector = _validate_evaluation_inputs(
        df["y_truth"].to_numpy(),
        df["y_pred"].to_numpy(),
        np.asarray(df["sens"].tolist()),
    )
    binary, _ = _target_matrix(df["y_pred_binary"].to_numpy(), name="y_pred_binary")
    if binary.shape != truth.shape or not np.isin(binary, (0, 1)).all():
        raise ValueError(
            "y_pred_binary must contain binary values with the same shape as y_truth"
        )
    binary = binary.astype(np.int8, copy=False)
    point = _metric_values(
        truth,
        scores,
        binary,
        sensitive,
        print_attr_metric=print_attr_metric,
    )
    bootstrap = (
        _bootstrap_metrics(
            truth,
            scores,
            binary,
            sensitive,
            iterations=bootstrap_iterations,
            seed=bootstrap_seed,
        )
        if bootstrap_iterations
        else {name: [] for name in METRIC_NAMES}
    )
    result = _result_from_metrics(point, bootstrap, iterations=bootstrap_iterations)
    result["aggregation"] = "binary" if was_vector else "macro"
    return result


def result_csv_fields() -> tuple[str, ...]:
    fields: list[str] = []
    for name in METRIC_NAMES:
        fields.extend((name, f"{name}_ci_lower", f"{name}_ci_upper"))
    fields.extend(("threshold", "aggregation", "evaluated_labels", "total_labels"))
    return tuple(fields)


def flatten_result(
    result: Mapping[str, Any], *, percentage: bool = True
) -> dict[str, Any]:
    """Flatten an evaluation result into JSON/CSV-safe Python values."""

    missing = [
        field
        for field in (*RESULT_METRIC_FIELDS, *RESULT_CI_FIELDS, "threshold")
        if field not in result
    ]
    if missing:
        raise ValueError(f"evaluation result is missing fields: {', '.join(missing)}")
    scale = 100.0 if percentage else 1.0
    flattened: dict[str, Any] = {}
    for name in METRIC_NAMES:
        value = float(result[f"{name}_score"])
        interval = tuple(result[f"ci_{name}"])
        if len(interval) != 2:
            raise ValueError(f"ci_{name} must contain lower and upper values")
        flattened[name] = value * scale
        flattened[f"{name}_ci_lower"] = float(interval[0]) * scale
        flattened[f"{name}_ci_upper"] = float(interval[1]) * scale
    threshold = result["threshold"]
    if np.asarray(threshold).ndim == 0:
        flattened["threshold"] = float(threshold)
    else:
        flattened["threshold"] = ";".join(
            format(float(value), ".12g") for value in threshold
        )
    flattened["aggregation"] = str(result.get("aggregation", "binary"))
    flattened["evaluated_labels"] = int(result.get("evaluated_labels", 1))
    flattened["total_labels"] = int(result.get("total_labels", 1))
    return flattened
