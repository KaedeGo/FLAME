"""Result-table schema shared by the command-line experiment runner."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flame_ehr.evaluation import flatten_result, result_csv_fields

EXPERIMENT_PARAMETER_FIELDS = (
    "epochs",
    "sensitive_epochs",
    "mine_epochs",
    "patience",
    "seed",
    "batch_size",
    "num_workers",
    "learning_rate",
    "dropout",
    "layers",
    "hidden_dim",
    "lamda",
    "ortho_lamda",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "seg_len",
)
EXPERIMENT_RESULT_FIELDS = result_csv_fields()
EXPERIMENT_CSV_FIELDS = EXPERIMENT_PARAMETER_FIELDS + EXPERIMENT_RESULT_FIELDS


def initialize_results_csv(
    path: str | Path,
    *,
    fields: Sequence[str] = EXPERIMENT_CSV_FIELDS,
) -> Path:
    """Create a result table and write its field names exactly once."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        csv.DictWriter(stream, fieldnames=tuple(fields)).writeheader()
    return destination


def experiment_result_row(
    parameters: Mapping[str, Any], result: Mapping[str, Any]
) -> dict[str, Any]:
    """Build one row, rejecting missing parameters or schema drift."""

    missing = [
        field for field in EXPERIMENT_PARAMETER_FIELDS if field not in parameters
    ]
    if missing:
        raise ValueError(
            f"experiment parameters are missing fields: {', '.join(missing)}"
        )
    flattened = flatten_result(result, percentage=True)
    row = {field: parameters[field] for field in EXPERIMENT_PARAMETER_FIELDS}
    row.update(flattened)
    return row


def append_results_csv(path: str | Path, row: Mapping[str, Any]) -> None:
    """Append one complete result row using the same stable schema as the header."""

    missing = [field for field in EXPERIMENT_CSV_FIELDS if field not in row]
    extra = [field for field in row if field not in EXPERIMENT_CSV_FIELDS]
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing: {', '.join(missing)}")
        if extra:
            details.append(f"unexpected: {', '.join(extra)}")
        raise ValueError("invalid experiment result row (" + "; ".join(details) + ")")
    with Path(path).open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=EXPERIMENT_CSV_FIELDS)
        writer.writerow(dict(row))
