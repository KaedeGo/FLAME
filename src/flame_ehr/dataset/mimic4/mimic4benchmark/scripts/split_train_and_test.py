import argparse
import shutil
from pathlib import Path

from flame_ehr.dataset.splitting import split_subject_ids


def move_to_partition(subjects_root_path, patients, partition):
    partition_path = subjects_root_path / partition
    partition_path.mkdir(exist_ok=True)
    for patient in sorted(patients):
        src = subjects_root_path / patient
        dest = partition_path / patient
        shutil.move(src, dest)


def main():
    parser = argparse.ArgumentParser(
        description='Split data into train and test sets.')
    parser.add_argument('--subjects_root_path', type=str, required=True,
                        help='Directory containing subject sub-directories.')
    args, _ = parser.parse_known_args()

    subjects_root_path = Path(args.subjects_root_path).expanduser()
    patients = sorted(
        entry.name
        for entry in subjects_root_path.iterdir()
        if entry.is_dir() and entry.name.isdigit()
    )
    train_patients, validation_patients, test_patients = split_subject_ids(patients)
    train_patients.update(validation_patients)

    assert not train_patients & test_patients

    move_to_partition(subjects_root_path, train_patients, "train")
    move_to_partition(subjects_root_path, test_patients, "test")


if __name__ == '__main__':
    main()
