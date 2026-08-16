#!/usr/bin/env python
"""Preprocess eICU-CRD 2.0 into FLAME prepared-record pickle files.

The implementation uses eICU-native longitudinal variables and never embeds a
local raw-data path.  It requires an explicit ``--raw-dir`` and writes the
same trusted-pickle contract consumed by :mod:`flame_ehr.dataloader`.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from flame_ehr.data_contract import EICU_BENCHMARK_FEATURES

BENCHMARK_FEATURES = EICU_BENCHMARK_FEATURES

VITAL_MAP = {
    "heartrate": "heart_rate",
    "systemicmean": "mean_bp",
    "systemicdiastolic": "diastolic_bp",
    "systemicsystolic": "systolic_bp",
    "sao2": "oxygen_saturation",
    "respiration": "respiratory_rate",
    "temperature": "temperature",
}
LAB_MAP = {
    "glucose": "glucose",
    "bedside glucose": "glucose",
    "ph": "ph",
}
NURSE_MAP = {
    "gcs total": "gcs_total",
    "eyes": "gcs_eyes",
    "motor response": "gcs_motor",
    "verbal response": "gcs_verbal",
}
RANGES = {
    "heart_rate": (20, 250),
    "mean_bp": (25, 220),
    "diastolic_bp": (20, 200),
    "systolic_bp": (40, 300),
    "oxygen_saturation": (0, 100),
    "respiratory_rate": (1, 80),
    "temperature": (25, 45),
    "glucose": (1, 1200),
    "fio2": (0, 100),
    "ph": (6.5, 8.0),
    "height": (50, 250),
    "weight": (1, 400),
    "gcs_total": (3, 15),
    "gcs_eyes": (1, 4),
    "gcs_motor": (1, 6),
    "gcs_verbal": (1, 5),
}
RACE_MAP = {
    "caucasian": 0,
    "african american": 1,
    "hispanic": 2,
    "asian": 3,
    "native american": 4,
}
GENDER_MAP = {"female": 0, "male": 1}


def _log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def parse_age(value: object) -> float:
    """Parse eICU ages, mapping the deidentified ``> 89`` value to 90."""

    if pd.isna(value):
        return float("nan")
    if str(value).strip() == "> 89":
        return 90.0
    parsed = pd.to_numeric(value, errors="coerce")
    return float(parsed) if pd.notna(parsed) else float("nan")


def age_group(age: float) -> int:
    """Map adult age to the public 18–40, 40–60, 60–80, and 80+ bins."""

    if age < 40:
        return 0
    if age < 60:
        return 1
    if age < 80:
        return 2
    return 3


def race_group(value: object) -> int:
    """Map eICU ethnicity to five named groups plus other/unknown."""

    if pd.isna(value):
        return 5
    return RACE_MAP.get(str(value).strip().casefold(), 5)


def gender_group(value: object) -> int | None:
    """Map female/male to 0/1 and reject missing or unsupported values."""

    if pd.isna(value):
        return None
    return GENDER_MAP.get(str(value).strip().casefold())


def load_cohort(
    raw_dir: Path,
    window_hours: int,
    max_rows: int | None,
) -> pd.DataFrame:
    columns = [
        "patientunitstayid",
        "patienthealthsystemstayid",
        "uniquepid",
        "gender",
        "age",
        "ethnicity",
        "hospitalid",
        "unittype",
        "apacheadmissiondx",
        "admissionheight",
        "admissionweight",
        "unitdischargeoffset",
        "hospitaldischargestatus",
    ]
    cohort = pd.read_csv(raw_dir / "patient.csv.gz", usecols=columns, nrows=max_rows)
    cohort["age_num"] = cohort["age"].map(parse_age)
    cohort["race"] = cohort["ethnicity"].map(race_group)
    cohort["gender_code"] = cohort["gender"].map(gender_group)
    cohort["age_code"] = cohort["age_num"].map(
        lambda value: age_group(value) if pd.notna(value) else np.nan
    )
    cohort = cohort[
        (cohort["age_num"] >= 18)
        & cohort["gender_code"].notna()
        & cohort["age_code"].notna()
        & cohort["unitdischargeoffset"].ge(window_hours * 60)
        & cohort["unittype"].astype(str).str.contains("ICU", case=False, na=False)
    ].copy()
    cohort["label_ihm"] = (
        cohort["hospitaldischargestatus"].astype(str).str.casefold() == "expired"
    ).astype(int)
    cohort["label_los"] = (cohort["unitdischargeoffset"] > 72 * 60).astype(int)
    for column in ("patientunitstayid", "race", "gender_code", "age_code"):
        cohort[column] = cohort[column].astype(int)
    return cohort.reset_index(drop=True)


def make_splits(cohort: pd.DataFrame, seed: int) -> dict[int, str]:
    """Split at unique-patient level using 70/10/20 proportions."""

    groups = np.asarray(
        cohort["uniquepid"]
        .fillna(cohort["patientunitstayid"].astype(str))
        .astype(str)
        .unique(),
        dtype=object,
    )
    np.random.default_rng(seed).shuffle(groups)
    total = len(groups)
    train_groups = set(groups[: int(0.7 * total)])
    validation_groups = set(groups[int(0.7 * total) : int(0.8 * total)])
    assignments = {}
    for row in cohort.itertuples(index=False):
        group = (
            str(row.uniquepid)
            if pd.notna(row.uniquepid)
            else str(row.patientunitstayid)
        )
        assignments[int(row.patientunitstayid)] = (
            "train"
            if group in train_groups
            else "val"
            if group in validation_groups
            else "test"
        )
    return assignments


def init_store(
    stay_ids: list[int], window_hours: int, feature_dim: int
) -> dict[int, np.ndarray]:
    return {
        int(stay_id): np.full((window_hours, feature_dim), np.nan, dtype=np.float32)
        for stay_id in stay_ids
    }


def add_observations(
    store: dict[int, np.ndarray],
    rows: pd.DataFrame,
    offset_column: str,
    feature_column: str,
    value_column: str,
    window_hours: int,
    feature_index: dict[str, int],
) -> None:
    if rows.empty:
        return
    rows = rows.copy()
    rows["hour"] = np.floor(rows[offset_column].astype(float) / 60.0).astype(int)
    rows = rows[(rows["hour"] >= 0) & (rows["hour"] < window_hours)]
    rows[value_column] = pd.to_numeric(rows[value_column], errors="coerce")
    rows = rows.dropna(subset=[value_column])
    if rows.empty:
        return
    grouped = (
        rows.groupby(["patientunitstayid", "hour", feature_column], sort=False)[
            value_column
        ]
        .mean()
        .reset_index()
    )
    values = grouped[
        ["patientunitstayid", "hour", feature_column, value_column]
    ].itertuples(index=False, name=None)
    for stay_id, hour, feature, value in values:
        stay_id = int(stay_id)
        if stay_id not in store or feature not in feature_index:
            continue
        lower, upper = RANGES[feature]
        if lower <= float(value) <= upper:
            store[stay_id][int(hour), feature_index[feature]] = float(value)


def add_static_patient_features(
    store: dict[int, np.ndarray],
    cohort: pd.DataFrame,
    feature_index: dict[str, int],
) -> None:
    for feature, column in {
        "height": "admissionheight",
        "weight": "admissionweight",
    }.items():
        values = pd.to_numeric(cohort[column], errors="coerce")
        lower, upper = RANGES[feature]
        for stay_id, value in zip(cohort["patientunitstayid"], values):
            if pd.notna(value) and lower <= float(value) <= upper:
                store[int(stay_id)][0, feature_index[feature]] = float(value)


def _read_chunks(
    path: Path,
    *,
    usecols: list[str],
    chunksize: int,
    max_chunks: int | None,
    **kwargs,
):
    for index, chunk in enumerate(
        pd.read_csv(path, usecols=usecols, chunksize=chunksize, **kwargs)
    ):
        if max_chunks is not None and index >= max_chunks:
            break
        yield index, chunk


def extract_vitals(
    raw_dir: Path,
    store: dict[int, np.ndarray],
    stay_ids: set[int],
    window_hours: int,
    chunksize: int,
    feature_index: dict[str, int],
    max_chunks: int | None,
) -> None:
    columns = ["patientunitstayid", "observationoffset", *VITAL_MAP]
    for index, chunk in _read_chunks(
        raw_dir / "vitalPeriodic.csv.gz",
        usecols=columns,
        chunksize=chunksize,
        max_chunks=max_chunks,
    ):
        chunk = chunk[chunk["patientunitstayid"].isin(stay_ids)]
        if chunk.empty:
            continue
        long = chunk.melt(
            id_vars=["patientunitstayid", "observationoffset"],
            value_vars=list(VITAL_MAP),
            var_name="source",
            value_name="value",
        )
        long["feature"] = long["source"].map(VITAL_MAP)
        add_observations(
            store,
            long,
            "observationoffset",
            "feature",
            "value",
            window_hours,
            feature_index,
        )
        if index % 20 == 0:
            _log(f"vitalPeriodic chunks processed: {index}")


def extract_labs(
    raw_dir: Path,
    store: dict[int, np.ndarray],
    stay_ids: set[int],
    window_hours: int,
    chunksize: int,
    feature_index: dict[str, int],
    max_chunks: int | None,
) -> None:
    columns = ["patientunitstayid", "labresultoffset", "labname", "labresult"]
    for index, chunk in _read_chunks(
        raw_dir / "lab.csv.gz",
        usecols=columns,
        chunksize=chunksize,
        max_chunks=max_chunks,
    ):
        chunk = chunk[chunk["patientunitstayid"].isin(stay_ids)].copy()
        chunk["lab_key"] = chunk["labname"].astype(str).str.strip().str.casefold()
        chunk = chunk[chunk["lab_key"].isin(LAB_MAP)].copy()
        if chunk.empty:
            continue
        chunk["feature"] = chunk["lab_key"].map(LAB_MAP)
        add_observations(
            store,
            chunk,
            "labresultoffset",
            "feature",
            "labresult",
            window_hours,
            feature_index,
        )
        if index % 20 == 0:
            _log(f"lab chunks processed: {index}")


def extract_respiratory(
    raw_dir: Path,
    store: dict[int, np.ndarray],
    stay_ids: set[int],
    window_hours: int,
    chunksize: int,
    feature_index: dict[str, int],
    max_chunks: int | None,
) -> None:
    columns = [
        "patientunitstayid",
        "respchartoffset",
        "respchartvaluelabel",
        "respchartvalue",
    ]
    for index, chunk in _read_chunks(
        raw_dir / "respiratoryCharting.csv.gz",
        usecols=columns,
        chunksize=chunksize,
        max_chunks=max_chunks,
        engine="python",
        on_bad_lines="skip",
    ):
        chunk = chunk[chunk["patientunitstayid"].isin(stay_ids)].copy()
        key = chunk["respchartvaluelabel"].astype(str).str.strip().str.casefold()
        chunk = chunk[key == "fio2"].copy()
        if chunk.empty:
            continue
        chunk["feature"] = "fio2"
        chunk["respchartvalue"] = pd.to_numeric(
            chunk["respchartvalue"], errors="coerce"
        )
        fractions = chunk["respchartvalue"].between(0, 1, inclusive="both")
        chunk.loc[fractions, "respchartvalue"] *= 100.0
        add_observations(
            store,
            chunk,
            "respchartoffset",
            "feature",
            "respchartvalue",
            window_hours,
            feature_index,
        )
        if index % 20 == 0:
            _log(f"respiratoryCharting chunks processed: {index}")


def extract_gcs(
    raw_dir: Path,
    store: dict[int, np.ndarray],
    stay_ids: set[int],
    window_hours: int,
    chunksize: int,
    feature_index: dict[str, int],
    max_chunks: int | None,
) -> None:
    columns = [
        "patientunitstayid",
        "nursingchartoffset",
        "nursingchartcelltypevallabel",
        "nursingchartcelltypevalname",
        "nursingchartvalue",
    ]
    for index, chunk in _read_chunks(
        raw_dir / "nurseCharting.csv.gz",
        usecols=columns,
        chunksize=chunksize,
        max_chunks=max_chunks,
    ):
        chunk = chunk[chunk["patientunitstayid"].isin(stay_ids)].copy()
        label = (
            chunk["nursingchartcelltypevallabel"].astype(str).str.strip().str.casefold()
        )
        name = (
            chunk["nursingchartcelltypevalname"].astype(str).str.strip().str.casefold()
        )
        keep = (label == "glasgow coma score") | name.isin(NURSE_MAP)
        chunk = chunk[keep].copy()
        if chunk.empty:
            continue
        chunk["feature"] = name[keep].map(NURSE_MAP).to_numpy()
        chunk = chunk.dropna(subset=["feature"])
        add_observations(
            store,
            chunk,
            "nursingchartoffset",
            "feature",
            "nursingchartvalue",
            window_hours,
            feature_index,
        )
        if index % 20 == 0:
            _log(f"nurseCharting chunks processed: {index}")


def fit_normalizer(
    store: dict[int, np.ndarray], train_ids: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    values = np.stack([store[stay_id] for stay_id in train_ids], axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(values, axis=(0, 1))
        standard_deviation = np.nanstd(values, axis=(0, 1))
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    standard_deviation = np.where(
        np.isfinite(standard_deviation) & (standard_deviation > 1e-6),
        standard_deviation,
        1.0,
    ).astype(np.float32)
    return mean, standard_deviation


def locf_standardized(
    raw: np.ndarray, mean: np.ndarray, standard_deviation: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    mask = np.isfinite(raw).astype(np.float32)
    standardized = (np.where(np.isfinite(raw), raw, np.nan) - mean) / standard_deviation
    locf = np.zeros_like(standardized, dtype=np.float32)
    last = np.zeros((standardized.shape[1],), dtype=np.float32)
    seen = np.zeros((standardized.shape[1],), dtype=bool)
    for step in range(standardized.shape[0]):
        observed = np.isfinite(standardized[step])
        last[observed] = standardized[step, observed].astype(np.float32)
        seen[observed] = True
        locf[step] = np.where(seen, last, 0.0)
    observed_rows = np.flatnonzero(mask.sum(axis=1) > 0)
    if observed_rows.size == 0:
        irregular = np.zeros((1, standardized.shape[1]), dtype=np.float32)
        irregular_mask = np.zeros_like(irregular, dtype=np.int64)
        timepoints = [0.0]
    else:
        irregular_mask = mask[observed_rows].astype(np.int64)
        irregular = np.nan_to_num(standardized[observed_rows], nan=0.0).astype(
            np.float32
        )
        timepoints = [float(step) for step in observed_rows]
    return locf, mask, irregular, irregular_mask, timepoints


def build_records(
    cohort: pd.DataFrame,
    store: dict[int, np.ndarray],
    split_map: dict[int, str],
    mean: np.ndarray,
    standard_deviation: np.ndarray,
    task: str,
) -> dict[str, list[dict[str, object]]]:
    records: dict[str, list[dict[str, object]]] = defaultdict(list)
    label_column = "label_ihm" if task == "ihm" else "label_los"
    for row in cohort.itertuples(index=False):
        stay_id = int(row.patientunitstayid)
        locf, mask, irregular, irregular_mask, timepoints = locf_standardized(
            store[stay_id], mean, standard_deviation
        )
        records[split_map[stay_id]].append(
            {
                "reg_ts": np.concatenate([locf, mask], axis=1).astype(np.float32),
                "name": f"eicu_{stay_id}.csv",
                "label": int(getattr(row, label_column)),
                "race": int(row.race),
                "gender": int(row.gender_code),
                "age": int(row.age_code),
                "ts_tt": timepoints,
                "irg_ts": irregular,
                "irg_ts_mask": irregular_mask,
            }
        )
    return records


def write_outputs(
    records: dict[str, list[dict[str, object]]],
    output_directory: Path,
    metadata: dict[str, object],
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        with (output_directory / f"norm_ts_{split}.pkl").open("wb") as stream:
            pickle.dump(records[split], stream, protocol=pickle.HIGHEST_PROTOCOL)
    with (output_directory / "metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")


def write_cohort_stats(
    cohort: pd.DataFrame,
    split_map: dict[int, str],
    store: dict[int, np.ndarray],
    output_root: Path,
    window_hours: int,
) -> None:
    rows = []
    for split in ("train", "val", "test"):
        stay_ids = [
            stay_id for stay_id, assigned in split_map.items() if assigned == split
        ]
        observed = sum(np.isfinite(store[stay_id]).sum() for stay_id in stay_ids)
        total = len(stay_ids) * window_hours * len(BENCHMARK_FEATURES)
        subset = cohort[cohort["patientunitstayid"].isin(stay_ids)]
        rows.append(
            {
                "split": split,
                "total": len(stay_ids),
                "missing_rate": 1.0 - observed / total if total else np.nan,
                "positive_ihm": int(subset["label_ihm"].sum()),
                "positive_los": int(subset["label_los"].sum()),
            }
        )
    output_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_root / "cohort_stats.csv", index=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preprocess eICU-CRD 2.0 for FLAME")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help="Directory containing the eICU-CRD 2.0 compressed CSV tables.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data_prediction_26f/output_eicu"),
    )
    parser.add_argument("--window-hours", type=int, default=24, choices=[24])
    parser.add_argument(
        "--tasks", nargs="+", default=["ihm", "los"], choices=["ihm", "los"]
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-chunks", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_directory = args.raw_dir.expanduser().resolve()
    output_root = args.out_root.expanduser().resolve()
    required_tables = (
        "patient.csv.gz",
        "vitalPeriodic.csv.gz",
        "lab.csv.gz",
        "respiratoryCharting.csv.gz",
        "nurseCharting.csv.gz",
    )
    missing = [
        raw_directory / name
        for name in required_tables
        if not (raw_directory / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing required eICU tables: " + ", ".join(str(path) for path in missing)
        )
    if args.chunksize <= 0:
        raise ValueError("--chunksize must be positive")

    start = time.time()
    _log("loading cohort")
    cohort = load_cohort(raw_directory, args.window_hours, args.max_rows)
    if cohort.empty:
        raise RuntimeError("empty eICU cohort after filtering")
    split_map = make_splits(cohort, args.seed)
    stay_id_list = cohort["patientunitstayid"].astype(int).tolist()
    stay_ids = set(stay_id_list)
    feature_index = {feature: index for index, feature in enumerate(BENCHMARK_FEATURES)}
    store = init_store(stay_id_list, args.window_hours, len(BENCHMARK_FEATURES))
    add_static_patient_features(store, cohort, feature_index)
    extract_vitals(
        raw_directory,
        store,
        stay_ids,
        args.window_hours,
        args.chunksize,
        feature_index,
        args.max_chunks,
    )
    extract_labs(
        raw_directory,
        store,
        stay_ids,
        args.window_hours,
        args.chunksize,
        feature_index,
        args.max_chunks,
    )
    extract_respiratory(
        raw_directory,
        store,
        stay_ids,
        args.window_hours,
        args.chunksize,
        feature_index,
        args.max_chunks,
    )
    extract_gcs(
        raw_directory,
        store,
        stay_ids,
        args.window_hours,
        args.chunksize,
        feature_index,
        args.max_chunks,
    )

    train_ids = [stay_id for stay_id, split in split_map.items() if split == "train"]
    mean, standard_deviation = fit_normalizer(store, train_ids)
    shared_metadata: dict[str, object] = {
        "schema_version": 1,
        "dataset": "eicu",
        "window_hours": args.window_hours,
        "feature_set": "benchmark",
        "feature_dim": len(BENCHMARK_FEATURES),
        "features": list(BENCHMARK_FEATURES),
        "sensitive_attributes": ["race", "gender", "age"],
        "race_map": RACE_MAP | {"other_unknown": 5},
        "gender_map": GENDER_MAP,
        "age_bins": ["18-40", "40-60", "60-80", "80+"],
        "normalizer_mean": mean.tolist(),
        "normalizer_std": standard_deviation.tolist(),
        "split": "grouped by uniquepid with 70/10/20 proportions",
        "tasks": {
            "ihm": "hospitaldischargestatus == Expired",
            "los": "binary prolonged ICU stay: unitdischargeoffset > 72 hours",
        },
    }
    for task in dict.fromkeys(args.tasks):
        _log(f"building records for task={task}")
        records = build_records(
            cohort, store, split_map, mean, standard_deviation, task
        )
        write_outputs(
            records,
            output_root / task,
            shared_metadata | {"task": task},
        )
    write_cohort_stats(cohort, split_map, store, output_root, args.window_hours)
    _log(f"done in {(time.time() - start) / 60:.1f} min; outputs under {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
