"""Shared dataset and task dimensions used by model components."""

from dataclasses import dataclass

import torch

from flame_ehr.data_contract import (
    get_dataset_spec,
    get_sensitive_attribute_order,
    validate_dataset_task,
)


@dataclass(frozen=True)
class TaskSpec:
    """Fixed input window and prediction width for one benchmark task."""

    sequence_length: int
    output_dim: int


TASK_SPECS = {
    "ihm": TaskSpec(sequence_length=48, output_dim=2),
    "readm": TaskSpec(sequence_length=48, output_dim=2),
    "los": TaskSpec(sequence_length=24, output_dim=2),
}


def get_task_spec(task: str) -> TaskSpec:
    """Return the shape contract for a supported prediction task."""

    try:
        return TASK_SPECS[task]
    except (KeyError, TypeError) as error:
        supported = ", ".join(sorted(TASK_SPECS))
        raise ValueError(
            f"Unsupported task {task!r}; expected one of: {supported}"
        ) from error


def get_feature_dim(dataset: str) -> int:
    """Return the longitudinal feature count before appending a mask."""

    return get_dataset_spec(dataset).feature_dim


def get_sensitive_dims(dataset: str) -> tuple[int, ...]:
    """Return one-hot class counts in the prepared-data attribute order."""

    spec = get_dataset_spec(dataset)
    dimensions = []
    for field in get_sensitive_attribute_order(dataset):
        encodings = tuple(spec.one_hot_maps[field].values())
        widths = {len(encoding) for encoding in encodings}
        if len(widths) != 1:
            raise ValueError(
                f"{dataset} sensitive attribute {field!r} has inconsistent widths"
            )
        dimensions.append(widths.pop())
    return tuple(dimensions)


def get_sensitive_dim(dataset: str) -> int:
    """Return the width of concatenated one-hot sensitive attributes."""

    return sum(get_sensitive_dims(dataset))


def get_task_sequence_length(task: str, dataset: str | None = None) -> int:
    """Return the regular observation window for one task or dataset/task pair."""

    if dataset is not None:
        return validate_dataset_task(dataset, task)
    return get_task_spec(task).sequence_length


def get_task_output_dim(task: str) -> int:
    """Return the number of prediction logits produced for ``task``."""

    return get_task_spec(task).output_dim


def one_hot_to_labels(
    sensitive_attributes: torch.Tensor,
    group_dims: tuple[int, ...] | list[int],
) -> torch.Tensor:
    """Convert concatenated one-hot groups to integer class labels."""

    if sensitive_attributes.ndim != 2:
        raise ValueError(
            "sensitive_attributes must have shape [batch, attributes], got "
            f"{tuple(sensitive_attributes.shape)}"
        )
    dimensions = tuple(group_dims)
    if not dimensions or any(
        not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0
        for dim in dimensions
    ):
        raise ValueError("group_dims must contain positive integers")
    if sensitive_attributes.shape[1] != sum(dimensions):
        raise ValueError(
            f"sensitive_attributes has width {sensitive_attributes.shape[1]}; "
            f"expected {sum(dimensions)}"
        )
    return torch.stack(
        [
            group.argmax(dim=1)
            for group in sensitive_attributes.split(dimensions, dim=1)
        ],
        dim=1,
    )
