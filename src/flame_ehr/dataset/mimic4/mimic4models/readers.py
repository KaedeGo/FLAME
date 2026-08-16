"""Readers for the MIMIC-IV tasks reported in the FLAME manuscript."""

import csv
import os
import random

import numpy as np


class Reader:
    def __init__(self, dataset_dir, listfile=None):
        self._dataset_dir = os.fspath(dataset_dir)
        self._current_index = 0
        listfile_path = (
            os.path.join(self._dataset_dir, "listfile.csv")
            if listfile is None
            else os.fspath(listfile)
        )
        with open(listfile_path, newline="") as listfile_handle:
            self._data = list(csv.DictReader(listfile_handle))

    def get_number_of_examples(self):
        return len(self._data)

    def random_shuffle(self, seed=None):
        generator = random.Random(seed)
        generator.shuffle(self._data)

    def read_example(self, index):
        raise NotImplementedError

    def read_next(self):
        if not self._data:
            raise ValueError("The listfile contains no examples.")
        index = self._current_index
        self._current_index = (self._current_index + 1) % len(self._data)
        return self.read_example(index)


class _BinaryTaskReader(Reader):
    """Read a fixed-window binary-outcome cohort and its demographics."""

    REQUIRED_FIELDS = (
        "stay",
        "stay_id",
        "y_true",
        "insurance",
        "race",
        "gender",
        "age",
        "marital_status",
    )

    def __init__(self, dataset_dir, listfile=None, period_length=48.0, columns=None):
        super().__init__(dataset_dir, listfile)
        if self._data:
            missing = set(self.REQUIRED_FIELDS).difference(self._data[0])
            if missing:
                raise ValueError(
                    "The listfile is missing required columns: "
                    + ", ".join(sorted(missing))
                )
        self._period_length = float(period_length)
        self.columns = list(columns or [])

    def _read_timeseries(self, filename):
        rows = []
        path = os.path.join(self._dataset_dir, filename)
        with open(path, newline="") as timeseries_handle:
            reader = csv.reader(timeseries_handle)
            try:
                source_header = next(reader)
            except StopIteration as error:
                raise ValueError(f"Timeseries file is empty: {path}") from error
            if not source_header or source_header[0] != "Hours":
                raise ValueError(
                    f"Timeseries file must start with an Hours column: {path}"
                )

            header = ["Hours", *self.columns] if self.columns else source_header
            try:
                indices = [source_header.index(column) for column in header]
            except ValueError as error:
                missing = [column for column in header if column not in source_header]
                raise ValueError(
                    f"Timeseries file {path} is missing columns: {', '.join(missing)}"
                ) from error

            for row in reader:
                rows.append(np.asarray(row)[indices])

        if not rows:
            raise ValueError(f"Timeseries file contains no events: {path}")
        return np.stack(rows), header

    def read_example(self, index):
        if index < 0 or index >= len(self._data):
            raise ValueError(
                "Index must be from 0 (inclusive) to number of examples (exclusive)."
            )

        row = self._data[index]
        timeseries, header = self._read_timeseries(row["stay"])
        return {
            "X": timeseries,
            "stay_id": int(row["stay_id"]),
            "t": self._period_length,
            "y": int(row["y_true"]),
            "insurance": int(row["insurance"]),
            "race": int(row["race"]),
            "gender": int(row["gender"]),
            "age": int(row["age"]),
            "marital_status": int(row["marital_status"]),
            "header": header,
            "name": row["stay"],
        }


class InHospitalMortalityReader(_BinaryTaskReader):
    """Reader for in-hospital mortality prediction."""


class ReadmissionReader(_BinaryTaskReader):
    """Reader for 30-day hospital readmission prediction."""
