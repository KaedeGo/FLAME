"""PyTorch data loading for normalized FLAME EHR records."""

import pickle
from pathlib import Path

import numpy as np
import torch
from lightning import LightningDataModule
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from flame_ehr.data_contract import (
    encode_sensitive_attributes,
    get_dataset_spec,
    validate_prepared_record,
)


def F_impute(no_feature, reg_ts, duration, tt_max):
    """Split ``[LOCF values | observation mask]`` and derive zero imputation."""

    if (
        not isinstance(no_feature, int)
        or isinstance(no_feature, bool)
        or no_feature <= 0
    ):
        raise ValueError("no_feature must be a positive integer")
    if not isinstance(duration, int) or isinstance(duration, bool) or duration <= 0:
        raise ValueError("duration must be a positive integer")
    if not isinstance(tt_max, int) or isinstance(tt_max, bool) or tt_max <= 0:
        raise ValueError("tt_max must be a positive integer")
    if tt_max % duration:
        raise ValueError("tt_max must be divisible by duration")

    regular = np.asarray(reg_ts)
    steps = tt_max // duration
    expected_shape = (steps, no_feature * 2)
    if regular.shape != expected_shape:
        raise ValueError(f"reg_ts has shape {regular.shape}; expected {expected_shape}")

    reg_tt = np.arange(steps, dtype=np.float32) * duration
    locf_impute = regular[:, :no_feature]
    mask = regular[:, no_feature:]
    zero_impute = locf_impute * mask
    return reg_tt, mask, locf_impute, zero_impute


class MIMICDataset(Dataset):
    """Load one trusted ``norm_ts_<split>.pkl`` prepared-data split.

    Pickle files are executable Python data and must only come from a trusted
    preprocessing run.
    """

    def __init__(
        self,
        file_path: str | Path,
        split: str,
        dataset: str = "mimic4",
        tt_max: int = 48,
        first_nrows: int | None = -1,
    ):
        super().__init__()
        if split not in {"train", "val", "test"}:
            raise ValueError(
                f"Unsupported split {split!r}; expected train, val, or test"
            )
        if not isinstance(tt_max, int) or isinstance(tt_max, bool) or tt_max <= 0:
            raise ValueError("tt_max must be a positive integer")
        if first_nrows is not None and (
            not isinstance(first_nrows, int)
            or isinstance(first_nrows, bool)
            or (first_nrows != -1 and first_nrows <= 0)
        ):
            raise ValueError("first_nrows must be -1, None, or a positive integer")

        self.dataset = dataset
        self.spec = get_dataset_spec(dataset)
        self.tt_max = tt_max
        self.first_nrows = first_nrows
        try:
            prepared_directory = Path(file_path).expanduser()
        except TypeError as error:
            raise ValueError(
                f"Invalid prepared-data directory: {file_path!r}"
            ) from error
        self.data_path = prepared_directory / f"norm_ts_{split}.pkl"
        if not self.data_path.is_file():
            raise FileNotFoundError(
                f"Prepared {dataset} {split} split not found: {self.data_path}"
            )

        with self.data_path.open("rb") as file_handle:
            records = pickle.load(file_handle)
        if not isinstance(records, (list, tuple)):
            raise TypeError(
                f"{self.data_path} must contain a list of records, got "
                f"{type(records).__name__}"
            )
        self.data = list(records)
        if first_nrows not in (None, -1):
            self.data = self.data[:first_nrows]
        if not self.data:
            raise ValueError(f"Prepared split contains no records: {self.data_path}")

        observed = 0
        label_shape = None
        for index, record in enumerate(self.data):
            validate_prepared_record(record, dataset, tt_max, record_index=index)
            regular = np.asarray(record["reg_ts"])
            observed += int(regular[:, self.spec.feature_dim :].sum())
            current_label_shape = np.asarray(record["label"]).shape
            if label_shape is None:
                label_shape = current_label_shape
            elif current_label_shape != label_shape:
                raise ValueError(
                    f"record {index} label has shape {current_label_shape}; "
                    f"expected {label_shape} to match the rest of the split"
                )

        total = len(self.data) * self.tt_max * self.spec.feature_dim
        self.missing_ratio = 1.0 - observed / total
        print(f"Missing ratio of {dataset}_{split}: {self.missing_ratio:.6f}")
        print("Number of samples:", len(self.data))

    def __getitem__(self, idx):
        record = self.data[idx]
        one_hot, raw_codes, binary = encode_sensitive_attributes(record, self.dataset)

        regular = np.asarray(record["reg_ts"])
        reg_tt, mask, locf_impute, zero_impute = F_impute(
            self.spec.feature_dim, regular, 1, self.tt_max
        )

        return {
            "idx": idx,
            "name": str(record["name"]),
            "ts": torch.as_tensor(record["irg_ts"], dtype=torch.float32),
            "ts_mask": torch.as_tensor(record["irg_ts_mask"], dtype=torch.long),
            "ts_tt": torch.as_tensor(record["ts_tt"], dtype=torch.float32)
            / self.tt_max,
            "locf_impute": torch.as_tensor(locf_impute, dtype=torch.float32),
            "zero_impute": torch.as_tensor(zero_impute, dtype=torch.float32),
            "mask": torch.as_tensor(mask, dtype=torch.float32),
            "reg_ts": torch.as_tensor(regular, dtype=torch.float32),
            "reg_tt": torch.as_tensor(reg_tt, dtype=torch.float32) / self.tt_max,
            "label": torch.as_tensor(record["label"], dtype=torch.long),
            "sens": torch.as_tensor(one_hot, dtype=torch.long),
            "sens_": torch.as_tensor(raw_codes, dtype=torch.long),
            "sens_bi": torch.as_tensor(binary, dtype=torch.long),
        }

    def __len__(self):
        return len(self.data)


def collate_mimic_batch(batch):
    """Pad irregular sequences and stack fixed-size prepared record fields."""

    if not batch:
        raise ValueError("Cannot collate an empty batch")

    return {
        "idx": torch.tensor([example["idx"] for example in batch], dtype=torch.long),
        "name": [example["name"] for example in batch],
        "ts": pad_sequence(
            [example["ts"] for example in batch],
            batch_first=True,
            padding_value=0,
        ),
        "ts_mask": pad_sequence(
            [example["ts_mask"] for example in batch],
            batch_first=True,
            padding_value=0,
        ),
        "ts_tt": pad_sequence(
            [example["ts_tt"] for example in batch],
            batch_first=True,
            padding_value=0,
        ),
        "locf_impute": torch.stack([example["locf_impute"] for example in batch]),
        "zero_impute": torch.stack([example["zero_impute"] for example in batch]),
        "mask": torch.stack([example["mask"] for example in batch]),
        "reg_ts": torch.stack([example["reg_ts"] for example in batch]),
        "reg_tt": torch.stack([example["reg_tt"] for example in batch]),
        "label": torch.stack([example["label"] for example in batch]),
        "sens": torch.stack([example["sens"] for example in batch]),
        "sens_": torch.stack([example["sens_"] for example in batch]),
        "sens_bi": torch.stack([example["sens_bi"] for example in batch]),
    }


class MIMICDataModule(LightningDataModule):
    def __init__(
        self,
        batch_size: int = 16,
        num_workers: int = 4,
        file_path: str | Path = "",
        dataset: str = "mimic4",
        tt_max: int = 48,
        first_nrows: int | None = -1,
    ) -> None:
        super().__init__()
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be positive")
        if (
            not isinstance(num_workers, int)
            or isinstance(num_workers, bool)
            or num_workers < 0
        ):
            raise ValueError("num_workers cannot be negative")

        self.batch_size = batch_size
        self.num_workers = num_workers
        try:
            self.file_path = Path(file_path).expanduser()
        except TypeError as error:
            raise ValueError(
                f"Invalid prepared-data directory: {file_path!r}"
            ) from error
        self.dataset = dataset
        self.first_nrows = first_nrows
        self.tt_max = tt_max

    def _make_dataloader(self, split: str, *, shuffle: bool) -> DataLoader:
        dataset = MIMICDataset(
            file_path=self.file_path,
            split=split,
            dataset=self.dataset,
            tt_max=self.tt_max,
            first_nrows=self.first_nrows,
        )
        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=shuffle,
            collate_fn=collate_mimic_batch,
        )

    def train_dataloader(self) -> DataLoader:
        return self._make_dataloader("train", shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._make_dataloader("val", shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._make_dataloader("test", shuffle=False)
