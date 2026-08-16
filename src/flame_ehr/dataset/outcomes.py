"""Outcome-label helpers shared by the MIMIC preprocessing pipelines."""

from __future__ import annotations

from collections.abc import Hashable

import pandas as pd


def add_30_day_readmission_labels(
    stays: pd.DataFrame,
    *,
    admission_time: Hashable,
    discharge_time: Hashable,
    label_column: Hashable = "readmission_30d",
) -> pd.DataFrame:
    """Label hospital readmission within 30 days after discharge.

    The input must contain all hospital admissions for one patient. Admissions
    that overlap the current stay, occur before discharge, or begin more than
    30 days later are not labelled as readmissions.
    """

    required = {admission_time, discharge_time}
    missing = required.difference(stays.columns)
    if missing:
        raise ValueError(
            "stays is missing required timestamp columns: "
            + ", ".join(str(column) for column in sorted(missing, key=str))
        )

    ordered = stays.copy()
    ordered[admission_time] = pd.to_datetime(ordered[admission_time], errors="raise")
    ordered[discharge_time] = pd.to_datetime(ordered[discharge_time], errors="raise")
    ordered = ordered.sort_values(
        by=[admission_time, discharge_time], kind="stable"
    ).reset_index(drop=True)

    if ordered[[admission_time, discharge_time]].isna().any(axis=None):
        raise ValueError("admission and discharge timestamps must not be missing")

    admissions = ordered[admission_time]
    next_positions = admissions.searchsorted(ordered[discharge_time], side="right")
    labels = pd.Series(0, index=ordered.index, dtype="int8")
    has_later_admission = next_positions < len(ordered)
    if has_later_admission.any():
        rows = ordered.index[has_later_admission]
        next_admissions = admissions.iloc[next_positions[has_later_admission]].array
        elapsed = next_admissions - ordered.loc[rows, discharge_time].array
        labels.loc[rows] = (elapsed <= pd.Timedelta(days=30)).astype("int8")
    ordered[label_column] = labels
    return ordered
