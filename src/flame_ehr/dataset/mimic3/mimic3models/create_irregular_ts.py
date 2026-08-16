"""Format MIMIC-III cohorts as the time-series records consumed by FLAME."""

import argparse
import json
import os
import pickle
import statistics as stat
from pathlib import Path

import numpy as np
from tqdm import tqdm

from flame_ehr.dataset.mimic3.mimic3models import common_utils
from flame_ehr.dataset.mimic3.mimic3models.preprocessing import Discretizer
from flame_ehr.dataset.mimic3.mimic3models.readers import (
    InHospitalMortalityReader,
    Reader,
    ReadmissionReader,
)
from flame_ehr.paths import DATA_ROOT

parser = argparse.ArgumentParser(
    description="Create irregular time series from MIMIC 3"
)
parser.add_argument(
    "--task",
    default="ihm",
    type=str,
    choices=["ihm", "readm"],
    help="task name to create data",
)
parser.add_argument("--output_dir", type=str, default=DATA_ROOT / "output_mimic3")
parser.add_argument(
    "--timestep", type=float, default=1.00, help="fixed timestep used in the dataset"
)
parser.add_argument("--imputation", type=str, default="previous")
parser.add_argument("--small_part", dest="small_part", action="store_true")
parser.add_argument(
    "--dataset_dir",
    type=str,
    default=os.path.join(os.path.dirname(__file__), "../data"),
)
args = parser.parse_args()

args.dataset_dir = Path(args.dataset_dir).expanduser() / args.task
args.output_dir = Path(args.output_dir).expanduser()
args.period_length = 48

output_dir = args.output_dir / args.task
output_dir.mkdir(parents=True, exist_ok=True)
print(args)


class Discretizer_multi(Discretizer):
    """Discretizer variant that retains one numeric column per variable."""

    def __init__(
        self,
        timestep=0.8,
        store_masks=True,
        impute_strategy="zero",
        start_time="zero",
        config_path=os.path.join(
            os.path.dirname(__file__), "resources/discretizer_config.json"
        ),
        channel_path=os.path.join(
            os.path.dirname(__file__), "resources/channel_info.json"
        ),
    ):
        super().__init__(
            timestep, store_masks, impute_strategy, start_time, config_path
        )

        with open(channel_path) as f:
            self.channel_info = json.load(f)

    def transform(self, X, header=None, end=None):
        if header is None:
            header = self._header
        assert header[0] == "Hours"
        eps = 1e-6

        N_channels = len(self._id_to_channel)
        ts = [float(row[0]) for row in X]
        for i in range(len(ts) - 1):
            assert ts[i] < ts[i + 1] + eps

        if self._start_time == "relative":
            first_time = ts[0]
        elif self._start_time == "zero":
            first_time = 0
        else:
            raise ValueError("start_time is invalid")

        if end is None:
            max_hours = max(ts) - first_time
        else:
            max_hours = end - first_time

        N_bins = int(max_hours / self._timestep + 1.0 - eps)

        data = np.zeros(shape=(N_bins, N_channels), dtype=float)
        mask = np.zeros(shape=(N_bins, N_channels), dtype=int)
        original_value = [["" for j in range(N_channels)] for i in range(N_bins)]
        total_data = 0
        unused_data = 0

        def write(data, bin_id, channel, value):
            channel_id = self._channel_to_id[channel]
            if self._is_categorical_channel[channel]:
                value = self.channel_info[channel]["values"][value]
            data[bin_id, channel_id] = float(value)

        # binning
        for row in X:
            t = float(row[0]) - first_time
            if t > max_hours + eps:
                continue
            bin_id = int(t / self._timestep - eps)
            assert 0 <= bin_id < N_bins

            for j in range(1, len(row)):
                if row[j] == "":
                    continue
                channel = header[j]
                channel_id = self._channel_to_id[channel]

                lb = self._normal_values_range[channel][0]
                ub = self._normal_values_range[channel][1]
                if not lb <= float(row[j]) <= ub:
                    continue

                total_data += 1
                if mask[bin_id][channel_id] == 1:
                    unused_data += 1
                mask[bin_id][channel_id] = 1

                write(data, bin_id, channel, row[j])
                original_value[bin_id][channel_id] = row[j]

        if self._impute_strategy not in ["zero", "normal_value", "previous", "next"]:
            raise ValueError("impute strategy is invalid")

        if self._impute_strategy in ["normal_value", "previous"]:
            prev_values = [[] for i in range(len(self._id_to_channel))]
            for bin_id in range(N_bins):
                for channel in self._id_to_channel:
                    channel_id = self._channel_to_id[channel]
                    if mask[bin_id][channel_id] == 1:
                        prev_values[channel_id].append(
                            original_value[bin_id][channel_id]
                        )
                        continue
                    if self._impute_strategy == "normal_value":
                        imputed_value = self._normal_values[channel]
                    elif self._impute_strategy == "previous":
                        if len(prev_values[channel_id]) == 0:
                            imputed_value = self._normal_values[channel]
                        else:
                            imputed_value = prev_values[channel_id][-1]
                    else:
                        raise ValueError("impute strategy is invalid")

                    write(data, bin_id, channel, imputed_value)

        if self._impute_strategy == "next":
            prev_values = [[] for i in range(len(self._id_to_channel))]
            for bin_id in range(N_bins - 1, -1, -1):
                for channel in self._id_to_channel:
                    channel_id = self._channel_to_id[channel]
                    if mask[bin_id][channel_id] == 1:
                        prev_values[channel_id].append(
                            original_value[bin_id][channel_id]
                        )
                        continue
                    if len(prev_values[channel_id]) == 0:
                        imputed_value = self._normal_values[channel]
                    else:
                        imputed_value = prev_values[channel_id][-1]
                    write(data, bin_id, channel, imputed_value)

        empty_bins = np.sum([1 - min(1, np.sum(mask[i, :])) for i in range(N_bins)])
        self._done_count += 1
        self._empty_bins_sum += empty_bins / (N_bins + eps)
        self._unused_data_sum += unused_data / (total_data + eps)

        if self._store_masks:
            data = np.hstack([data, mask.astype(np.float32)])

        new_header = []

        for channel in self._id_to_channel:
            new_header.append(channel)

        if self._store_masks:
            for i in range(len(self._id_to_channel)):
                channel = self._id_to_channel[i]
                new_header.append("mask->" + channel)

        new_header = ",".join(new_header)

        return (data, new_header)


def save_data(
    reader: Reader,
    discretizer: Discretizer_multi,
    outputdir: str,
    small_part: bool,
    mode: str,
    non_mask=None,
):

    N = reader.get_number_of_examples()
    if small_part:
        N = min(N, 1000)
    ret = common_utils.read_chunk(reader, N)
    irg_data = ret["X"]
    ts = ret["t"]
    labels = ret["y"]
    names = ret["name"]
    insurances = ret["insurance"]
    marital_status = ret["marital_status"]
    races = ret["race"]
    genders = ret["gender"]
    ages = ret["age"]
    reg_data = [discretizer.transform(X, end=t)[0] for (X, t) in zip(irg_data, ts)]

    with open(os.path.join(outputdir, f"ts_{mode}.pkl"), "wb") as f:
        pickle.dump(
            (
                irg_data,
                reg_data,
                labels,
                insurances,
                marital_status,
                races,
                genders,
                ages,
                names,
            ),
            f,
        )


def extract_irregular(dataPath_in, dataPath_out):
    """Extract irregular values, masks, and timestamps."""

    channel_info_file = open(
        os.path.join(os.path.dirname(__file__), "resources/channel_info.json")
    )
    channel_info = json.load(channel_info_file)

    dis_config_file = open(
        os.path.join(os.path.dirname(__file__), "resources/discretizer_config.json")
    )
    dis_config = json.load(dis_config_file)

    channel_name = dis_config["id_to_channel"]
    is_catg = dis_config["is_categorical_channel"]

    with open(dataPath_in, "rb") as f:
        (
            ireg_data,
            reg_data,
            y,
            insurances,
            marital_status,
            races,
            genders,
            ages,
            names,
        ) = pickle.load(f)

    data_irregular = []
    for (
        p_id,
        x,
    ) in tqdm(
        enumerate(ireg_data), total=len(ireg_data), desc="Extract irregular time series"
    ):
        data_i = {}
        tt = []
        features_list = []
        features_mask_list = []
        for t_idx, feature in enumerate(x):
            f_list_per_t = []
            f_mask_per_t = []
            for f_idx, val in enumerate(feature):
                if f_idx == 0:
                    tt.append(round(float(val), 2))
                else:
                    head = channel_name[f_idx - 1]
                    if val == "":
                        f_list_per_t.append(0)
                        f_mask_per_t.append(0)
                    else:
                        f_mask_per_t.append(1)
                        if is_catg[head]:
                            val = channel_info[head]["values"][val]
                        f_list_per_t.append(float(round(float(val), 2)))
            assert len(f_list_per_t) == len(f_mask_per_t)
            features_list.append(f_list_per_t)
            features_mask_list.append(f_mask_per_t)
        assert len(features_list) == len(features_mask_list) == len(tt)
        data_i["reg_ts"] = reg_data[p_id]
        data_i["name"] = names[p_id]
        data_i["label"] = y[p_id]
        data_i["insurance"] = insurances[p_id]
        data_i["marital_status"] = marital_status[p_id]
        data_i["race"] = races[p_id]
        data_i["gender"] = genders[p_id]
        data_i["age"] = ages[p_id]
        data_i["ts_tt"] = tt
        data_i["irg_ts"] = np.array(features_list)
        data_i["irg_ts_mask"] = np.array(features_mask_list)
        data_irregular.append(data_i)

    with open(dataPath_out, "wb") as f:
        pickle.dump(data_irregular, f)

    channel_info_file.close()
    dis_config_file.close()


def mean_std(dataPath_in, dataPath_out):
    with open(dataPath_in, "rb") as f:
        data = pickle.load(f)

    irg_f_num = data[0]["irg_ts"].shape[1]
    reg_f_num = data[0]["reg_ts"].shape[1]
    irg_feature_list = [[] for _ in range(irg_f_num)]
    reg_feature_list = [[] for _ in range(reg_f_num)]

    for _, p_data in enumerate(data):
        irg_ts = p_data["irg_ts"]
        irg_ts_mask = p_data["irg_ts_mask"]
        reg_ts = p_data["reg_ts"]

        for _, (ts, mask) in enumerate(zip(irg_ts, irg_ts_mask)):
            for f_idx, (val, mask_val) in enumerate(zip(ts, mask)):
                if mask_val == 1:
                    irg_feature_list[f_idx].append(val)

        for ts in reg_ts:
            for f_idx, (val, mask_val) in enumerate(
                zip(ts[: reg_f_num // 2], ts[reg_f_num // 2 :])
            ):
                reg_feature_list[f_idx].append(val)

    irg_means = []
    irg_stds = []
    reg_means = []
    reg_stds = []

    for idx, (irg_vals, reg_vals) in enumerate(zip(irg_feature_list, reg_feature_list)):
        irg_means.append(stat.mean(irg_vals))
        irg_stds.append(stat.stdev(irg_vals))
        reg_means.append(stat.mean(reg_vals))
        reg_stds.append(stat.stdev(reg_vals))

    with open(dataPath_out, "wb") as f:
        pickle.dump((irg_means, irg_stds, reg_means, reg_stds), f)


def normalize(dataPath_in, dataPath_out, normalizer_path):
    """Normalize irregular and regular time series using training statistics."""
    with open(dataPath_in, "rb") as f:
        data = pickle.load(f)

    with open(normalizer_path, "rb") as f:
        irg_means, irg_stds, reg_means, reg_stds = pickle.load(f)

    for p_id, p_data in tqdm(
        enumerate(data), total=len(data), desc="Normalize the time series"
    ):
        irg_ts = p_data["irg_ts"]
        irg_ts_mask = p_data["irg_ts_mask"]

        reg_ts = p_data["reg_ts"]
        feature_dim = irg_ts.shape[1]
        for t_idx, (ts, ts_mask) in enumerate(zip(irg_ts, irg_ts_mask)):
            for f_idx, (val, mask_val) in enumerate(zip(ts, ts_mask)):
                if mask_val == 1:
                    normed_val = (val - irg_means[f_idx]) / irg_stds[f_idx]
                    if np.abs(normed_val) > 4:
                        normed_val = 0
                    irg_ts[t_idx][f_idx] = normed_val

        for t_idx, ts in enumerate(reg_ts):
            for f_idx, val in enumerate(ts[:feature_dim]):
                reg_ts[t_idx][f_idx] = (val - reg_means[f_idx]) / reg_stds[f_idx]

    with open(dataPath_out, "wb") as f:
        pickle.dump(data, f)


def create_irregular_ts():
    config_path = os.path.join(
        os.path.dirname(__file__), "resources/discretizer_config.json"
    )
    with open(config_path) as f:
        config = json.load(f)
    variables = config["id_to_channel"]

    if args.task == "ihm":
        train_reader = InHospitalMortalityReader(
            dataset_dir=args.dataset_dir / "train",
            listfile=args.dataset_dir / "train_listfile.csv",
            period_length=args.period_length,
            columns=variables,
        )

        val_reader = InHospitalMortalityReader(
            dataset_dir=args.dataset_dir / "train",
            listfile=args.dataset_dir / "val_listfile.csv",
            period_length=args.period_length,
            columns=variables,
        )

        test_reader = InHospitalMortalityReader(
            dataset_dir=args.dataset_dir / "test",
            listfile=args.dataset_dir / "test_listfile.csv",
            period_length=args.period_length,
            columns=variables,
        )
    elif args.task == "readm":
        train_reader = ReadmissionReader(
            dataset_dir=args.dataset_dir / "train",
            listfile=args.dataset_dir / "train_listfile.csv",
            period_length=args.period_length,
            columns=variables,
        )
        val_reader = ReadmissionReader(
            dataset_dir=args.dataset_dir / "train",
            listfile=args.dataset_dir / "val_listfile.csv",
            period_length=args.period_length,
            columns=variables,
        )
        test_reader = ReadmissionReader(
            dataset_dir=args.dataset_dir / "test",
            listfile=args.dataset_dir / "test_listfile.csv",
            period_length=args.period_length,
            columns=variables,
        )
    else:
        raise ValueError("Task is invalid")

    discretizer = Discretizer_multi(
        timestep=float(args.timestep),
        store_masks=True,
        impute_strategy="previous",
        start_time="zero",
    )

    print("Step 1: Load regular time series data")
    save_data(train_reader, discretizer, output_dir, args.small_part, mode="train")
    save_data(val_reader, discretizer, output_dir, args.small_part, mode="val")
    save_data(test_reader, discretizer, output_dir, args.small_part, mode="test")

    print("Step 2: Load irregular time series data")
    for mode in ["train", "val", "test"]:
        extract_irregular(
            os.path.join(output_dir, f"ts_{mode}.pkl"),
            os.path.join(output_dir, f"ts_{mode}.pkl"),
        )

    print("Step 3: compute mean and std of the whole dataset")
    mean_std(
        os.path.join(output_dir, "ts_train.pkl"),
        os.path.join(output_dir, "mean_std.pkl"),
    )

    print("Step 4: normalize the time series data")
    for mode in ["train", "val", "test"]:
        normalize(
            os.path.join(output_dir, f"ts_{mode}.pkl"),
            os.path.join(output_dir, f"norm_ts_{mode}.pkl"),
            os.path.join(output_dir, "mean_std.pkl"),
        )


if __name__ == "__main__":
    create_irregular_ts()
