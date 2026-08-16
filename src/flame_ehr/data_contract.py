"""Prepared EHR record contract shared by preprocessing and data loading."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SENSITIVE_ATTRIBUTE_ORDER = (
    "insurance",
    "marital_status",
    "race",
    "gender",
    "age",
)

EICU_SENSITIVE_ATTRIBUTE_ORDER = (
    "race",
    "gender",
    "age",
)

EICU_BENCHMARK_FEATURES = (
    "heart_rate",
    "mean_bp",
    "diastolic_bp",
    "systolic_bp",
    "oxygen_saturation",
    "respiratory_rate",
    "temperature",
    "glucose",
    "fio2",
    "ph",
    "height",
    "weight",
    "gcs_total",
    "gcs_eyes",
    "gcs_motor",
    "gcs_verbal",
)

BASE_REQUIRED_RECORD_FIELDS = frozenset(
    {"name", "reg_ts", "irg_ts", "irg_ts_mask", "ts_tt", "label"}
)
PREPARED_SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class DatasetSpec:
    """Shape and sensitive-attribute encoding rules for a prepared dataset."""

    name: str
    feature_dim: int
    sensitive_attributes: tuple[str, ...]
    task_windows: Mapping[str, int]
    one_hot_maps: Mapping[str, Mapping[int, tuple[int, ...]]]
    binary_maps: Mapping[str, Mapping[int, int]]

    @property
    def sensitive_dim(self) -> int:
        return sum(
            len(next(iter(self.one_hot_maps[field].values())))
            for field in self.sensitive_attributes
        )

    @property
    def supported_tasks(self) -> tuple[str, ...]:
        return tuple(self.task_windows)


DATASET_SPECS = {
    "mimic3": DatasetSpec(
        name="mimic3",
        feature_dim=26,
        sensitive_attributes=SENSITIVE_ATTRIBUTE_ORDER,
        task_windows={
            "ihm": 48,
            "readm": 48,
        },
        one_hot_maps={
            "insurance": {
                1: (1, 0, 0, 0, 0),
                2: (0, 1, 0, 0, 0),
                3: (0, 0, 1, 0, 0),
                4: (0, 0, 0, 1, 0),
                5: (0, 0, 0, 0, 1),
            },
            "marital_status": {
                1: (1, 0, 0, 0, 0, 0),
                2: (0, 1, 0, 0, 0, 0),
                3: (0, 0, 1, 0, 0, 0),
                4: (0, 0, 0, 1, 0, 0),
                5: (0, 0, 0, 0, 1, 0),
                6: (0, 0, 0, 0, 0, 1),
            },
            "race": {
                -1: (1, 0, 0, 0, 0, 0),
                1: (0, 1, 0, 0, 0, 0),
                2: (0, 0, 1, 0, 0, 0),
                3: (0, 0, 0, 1, 0, 0),
                4: (0, 0, 0, 0, 1, 0),
                5: (0, 0, 0, 0, 0, 1),
            },
            "gender": {1: (1, 0), 2: (0, 1)},
            "age": {0: (1, 0), 1: (0, 1)},
        },
        binary_maps={
            "insurance": {1: 0, 2: 0, 3: 0, 4: 1, 5: 1},
            "marital_status": {1: 0, 2: 1, 3: 1, 4: 1, 5: 1, 6: 0},
            "race": {-1: 1, 1: 1, 2: 0, 3: 1, 4: 1, 5: 1},
            "gender": {1: 1, 2: 0},
            "age": {0: 1, 1: 0},
        },
    ),
    "mimic4": DatasetSpec(
        name="mimic4",
        feature_dim=25,
        sensitive_attributes=SENSITIVE_ATTRIBUTE_ORDER,
        task_windows={
            "ihm": 48,
            "readm": 48,
        },
        one_hot_maps={
            "insurance": {-1: (1, 0, 0), 1: (0, 1, 0), 2: (0, 0, 1)},
            "marital_status": {
                1: (1, 0, 0, 0),
                2: (0, 1, 0, 0),
                3: (0, 0, 1, 0),
                4: (0, 0, 0, 1),
            },
            "race": {
                -1: (1, 0, 0, 0, 0, 0),
                1: (0, 1, 0, 0, 0, 0),
                2: (0, 0, 1, 0, 0, 0),
                3: (0, 0, 0, 1, 0, 0),
                4: (0, 0, 0, 0, 1, 0),
                5: (0, 0, 0, 0, 0, 1),
            },
            "gender": {1: (1, 0), 2: (0, 1)},
            "age": {0: (1, 0), 1: (0, 1)},
        },
        binary_maps={
            "insurance": {-1: 1, 1: 0, 2: 0},
            "marital_status": {1: 0, 2: 1, 3: 1, 4: 1},
            "race": {-1: 1, 1: 1, 2: 0, 3: 1, 4: 1, 5: 1},
            "gender": {1: 1, 2: 0},
            "age": {0: 1, 1: 0},
        },
    ),
    "eicu": DatasetSpec(
        name="eicu",
        feature_dim=16,
        sensitive_attributes=EICU_SENSITIVE_ATTRIBUTE_ORDER,
        task_windows={"ihm": 24, "los": 24},
        one_hot_maps={
            "race": {
                0: (1, 0, 0, 0, 0, 0),
                1: (0, 1, 0, 0, 0, 0),
                2: (0, 0, 1, 0, 0, 0),
                3: (0, 0, 0, 1, 0, 0),
                4: (0, 0, 0, 0, 1, 0),
                5: (0, 0, 0, 0, 0, 1),
            },
            "gender": {0: (1, 0), 1: (0, 1)},
            "age": {
                0: (1, 0, 0, 0),
                1: (0, 1, 0, 0),
                2: (0, 0, 1, 0),
                3: (0, 0, 0, 1),
            },
        },
        binary_maps={
            "race": {0: 1, 1: 0, 2: 1, 3: 1, 4: 1, 5: 1},
            "gender": {0: 0, 1: 1},
            "age": {0: 0, 1: 0, 2: 1, 3: 1},
        },
    ),
}


def get_dataset_spec(dataset: str) -> DatasetSpec:
    """Return the prepared-data specification for ``dataset``."""

    if not isinstance(dataset, str):
        supported = ", ".join(sorted(DATASET_SPECS))
        raise ValueError(
            f"Unsupported dataset {dataset!r}; expected one of: {supported}"
        )
    try:
        return DATASET_SPECS[dataset]
    except KeyError as error:
        supported = ", ".join(sorted(DATASET_SPECS))
        raise ValueError(
            f"Unsupported dataset {dataset!r}; expected one of: {supported}"
        ) from error


def get_sensitive_attribute_order(dataset: str) -> tuple[str, ...]:
    """Return the raw sensitive-code column order for ``dataset``."""

    return get_dataset_spec(dataset).sensitive_attributes


def sensitive_attribute_names_for_width(width: int) -> tuple[str, ...]:
    """Resolve a known prepared-data attribute order by matrix width."""

    if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
        raise ValueError("sensitive attribute width must be a positive integer")
    orders = {
        spec.sensitive_attributes
        for spec in DATASET_SPECS.values()
        if len(spec.sensitive_attributes) == width
    }
    if len(orders) == 1:
        return orders.pop()
    return tuple(f"sensitive_attribute_{index}" for index in range(width))


def validate_dataset_task(dataset: str, task: str) -> int:
    """Validate a dataset/task pair and return its observation window."""

    spec = get_dataset_spec(dataset)
    try:
        window = spec.task_windows[task]
    except (KeyError, TypeError) as error:
        supported = ", ".join(spec.supported_tasks)
        raise ValueError(
            f"Unsupported task {task!r} for {dataset}; expected one of: {supported}"
        ) from error
    return int(window)


def _record_context(record_index: int | None) -> str:
    return "record" if record_index is None else f"record {record_index}"


def _finite_numeric_array(value: Any, *, field: str, context: str) -> np.ndarray:
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{context} {field} must contain only finite numbers")
    try:
        is_finite = np.isfinite(array).all()
    except TypeError as error:
        raise ValueError(
            f"{context} {field} must contain only finite numbers"
        ) from error
    if not is_finite:
        raise ValueError(f"{context} {field} must contain only finite numbers")
    return array


def _sensitive_code(record: Mapping[str, Any], field: str, spec: DatasetSpec) -> int:
    value = record[field]
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"{spec.name} sensitive attribute {field!r} must be an integer code; "
            f"got {value!r}"
        )
    try:
        code = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{spec.name} sensitive attribute {field!r} must be an integer code; "
            f"got {value!r}"
        ) from error

    if isinstance(value, (float, np.floating)) and not float(value).is_integer():
        raise ValueError(
            f"{spec.name} sensitive attribute {field!r} must be an integer code; "
            f"got {value!r}"
        )
    if code not in spec.one_hot_maps[field]:
        allowed = ", ".join(str(item) for item in sorted(spec.one_hot_maps[field]))
        raise ValueError(
            f"Unknown {spec.name} {field!r} code {code}; expected one of: {allowed}"
        )
    return code


def encode_sensitive_attributes(
    record: Mapping[str, Any], dataset: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode sensitive fields as one-hot, raw-code, and binary vectors.

    Vector columns follow the selected dataset's sensitive-attribute order.
    """

    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}")
    spec = get_dataset_spec(dataset)
    missing = [field for field in spec.sensitive_attributes if field not in record]
    if missing:
        raise ValueError(f"Missing sensitive attributes: {', '.join(missing)}")

    one_hot: list[int] = []
    raw_codes: list[int] = []
    binary: list[int] = []
    for field in spec.sensitive_attributes:
        code = _sensitive_code(record, field, spec)
        one_hot.extend(spec.one_hot_maps[field][code])
        raw_codes.append(code)
        binary.append(spec.binary_maps[field][code])

    return (
        np.asarray(one_hot, dtype=np.int64),
        np.asarray(raw_codes, dtype=np.int64),
        np.asarray(binary, dtype=np.int64),
    )


def validate_prepared_record(
    record: Mapping[str, Any],
    dataset: str,
    tt_max: int,
    *,
    record_index: int | None = None,
) -> None:
    """Validate one normalized pickle record before it reaches a model."""

    if not isinstance(tt_max, int) or isinstance(tt_max, bool) or tt_max <= 0:
        raise ValueError("tt_max must be a positive integer")
    spec = get_dataset_spec(dataset)
    context = _record_context(record_index)
    if not isinstance(record, Mapping):
        raise TypeError(f"{context} must be a mapping, got {type(record).__name__}")

    required_fields = BASE_REQUIRED_RECORD_FIELDS | frozenset(spec.sensitive_attributes)
    missing = sorted(required_fields.difference(record))
    if missing:
        raise ValueError(f"{context} is missing fields: {', '.join(missing)}")

    name = record["name"]
    if not isinstance(name, (str, np.str_)) or not str(name).strip():
        raise ValueError(f"{context} name must be a non-empty string")

    reg_ts = _finite_numeric_array(record["reg_ts"], field="reg_ts", context=context)
    expected_regular_shape = (tt_max, spec.feature_dim * 2)
    if reg_ts.shape != expected_regular_shape:
        raise ValueError(
            f"{context} reg_ts has shape {reg_ts.shape}; expected "
            f"{expected_regular_shape} for {dataset}"
        )
    regular_mask = reg_ts[:, spec.feature_dim :]
    if not np.isin(regular_mask, (0, 1)).all():
        raise ValueError(f"{context} regular missingness mask must contain only 0 or 1")

    irregular = _finite_numeric_array(record["irg_ts"], field="irg_ts", context=context)
    irregular_mask = np.asarray(record["irg_ts_mask"])
    if irregular.ndim != 2 or irregular.shape[1:] != (spec.feature_dim,):
        raise ValueError(
            f"{context} irg_ts has shape {irregular.shape}; expected "
            f"(events, {spec.feature_dim}) for {dataset}"
        )
    if irregular.shape[0] == 0:
        raise ValueError(f"{context} irg_ts must contain at least one event")
    if irregular_mask.shape != irregular.shape:
        raise ValueError(
            f"{context} irg_ts_mask has shape {irregular_mask.shape}; expected "
            f"{irregular.shape}"
        )
    if not np.isin(irregular_mask, (0, 1)).all():
        raise ValueError(
            f"{context} irregular missingness mask must contain only 0 or 1"
        )

    timepoints = _finite_numeric_array(record["ts_tt"], field="ts_tt", context=context)
    if timepoints.ndim != 1 or timepoints.shape[0] != irregular.shape[0]:
        raise ValueError(
            f"{context} ts_tt has shape {timepoints.shape}; expected "
            f"({irregular.shape[0]},)"
        )
    if np.any(timepoints < 0) or np.any(timepoints > tt_max + 1e-6):
        raise ValueError(f"{context} ts_tt must stay within [0, {tt_max}] hours")
    if np.any(np.diff(timepoints) < 0):
        raise ValueError(f"{context} ts_tt must be nondecreasing")

    label = _finite_numeric_array(record["label"], field="label", context=context)
    if label.ndim > 1 or label.size == 0:
        raise ValueError(f"{context} label must be a scalar or one-dimensional vector")
    if not np.isin(label, (0, 1)).all():
        raise ValueError(f"{context} label must contain binary values (0 or 1)")

    encode_sensitive_attributes(record, dataset)


def _metadata_integer(metadata: Mapping[str, Any], field: str, path: Path) -> int:
    value = metadata.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{path} field {field!r} must be an integer")
    return value


def validate_prepared_data_directory(
    directory: str | Path,
    dataset: str,
    task: str,
) -> Path:
    """Validate split availability and dataset-level metadata before a run.

    This check deliberately happens before result or checkpoint directories are
    created.  eICU metadata is required because its native feature order cannot
    be inferred from the MIMIC preprocessing resources.
    """

    spec = get_dataset_spec(dataset)
    expected_window = validate_dataset_task(dataset, task)
    try:
        prepared = Path(directory).expanduser()
    except TypeError as error:
        raise ValueError(f"Invalid prepared-data directory: {directory!r}") from error

    missing_splits = [
        prepared / f"norm_ts_{split}.pkl"
        for split in PREPARED_SPLITS
        if not (prepared / f"norm_ts_{split}.pkl").is_file()
    ]
    if missing_splits:
        expected = ", ".join(str(path) for path in missing_splits)
        raise FileNotFoundError(f"Missing prepared {dataset} {task} splits: {expected}")

    if dataset != "eicu":
        return prepared

    metadata_path = prepared / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Missing prepared eICU metadata: {metadata_path}; run the FLAME "
            "eICU preprocessor first"
        )
    try:
        with metadata_path.open(encoding="utf-8") as stream:
            metadata = json.load(stream)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON metadata at {metadata_path}: {error.msg}"
        ) from error
    if not isinstance(metadata, Mapping):
        raise ValueError(f"{metadata_path} must contain a JSON object")

    expected_values = {
        "dataset": dataset,
        "task": task,
        "sensitive_attributes": list(spec.sensitive_attributes),
    }
    for field, expected in expected_values.items():
        if metadata.get(field) != expected:
            raise ValueError(
                f"{metadata_path} field {field!r} is {metadata.get(field)!r}; "
                f"expected {expected!r}"
            )
    feature_dim = _metadata_integer(metadata, "feature_dim", metadata_path)
    window_hours = _metadata_integer(metadata, "window_hours", metadata_path)
    if feature_dim != spec.feature_dim:
        raise ValueError(
            f"{metadata_path} feature_dim is {feature_dim}; expected "
            f"{spec.feature_dim} for the supported eICU feature set"
        )
    if window_hours != expected_window:
        raise ValueError(
            f"{metadata_path} window_hours is {window_hours}; expected "
            f"{expected_window} for eICU {task}"
        )
    features = metadata.get("features")
    expected_features = list(EICU_BENCHMARK_FEATURES)
    if features != expected_features:
        raise ValueError(
            f"{metadata_path} field 'features' does not match the supported "
            "eICU benchmark feature order"
        )
    return prepared
