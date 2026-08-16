import argparse
import os
import shutil

from flame_ehr.dataset.splitting import discover_subject_ids, split_subject_ids


def main():
    parser = argparse.ArgumentParser(
        description="Split train data into train and validation sets."
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "../data"),
        help="Path to the directory which contains the dataset",
    )
    parser.add_argument(
        "--subjects_root_path",
        type=str,
        required=True,
        help="Root containing the partitioned subject directories.",
    )
    args, _ = parser.parse_known_args()

    _, val_patients, _ = split_subject_ids(
        discover_subject_ids(args.subjects_root_path)
    )

    with open(os.path.join(args.dataset_dir, "train/listfile.csv")) as listfile:
        lines = listfile.readlines()
        header = lines[0]
        lines = lines[1:]

    train_lines = [x for x in lines if x.split("_", 1)[0] not in val_patients]
    val_lines = [x for x in lines if x.split("_", 1)[0] in val_patients]
    assert len(train_lines) + len(val_lines) == len(lines)

    with open(
        os.path.join(args.dataset_dir, "train_listfile.csv"), "w"
    ) as train_listfile:
        train_listfile.write(header)
        train_listfile.writelines(train_lines)

    with open(os.path.join(args.dataset_dir, "val_listfile.csv"), "w") as val_listfile:
        val_listfile.write(header)
        val_listfile.writelines(val_lines)

    shutil.copy(
        os.path.join(args.dataset_dir, "test/listfile.csv"),
        os.path.join(args.dataset_dir, "test_listfile.csv"),
    )


if __name__ == "__main__":
    main()
