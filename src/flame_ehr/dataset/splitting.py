"""Deterministic subject-level splits without committed patient identifiers."""

from collections.abc import Iterable
from pathlib import Path

from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TRAIN_FRACTION = 0.7
VALIDATION_FRACTION = 0.1
TEST_FRACTION = 0.2


def discover_subject_ids(subjects_root_path: str | Path) -> list[str]:
    """Find numeric subject directories before or after train/test partitioning."""

    root = Path(subjects_root_path).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Subject root does not exist: {root}")

    subject_ids: list[str] = []
    for parent in (root, root / "train", root / "test"):
        if not parent.is_dir():
            continue
        subject_ids.extend(
            entry.name
            for entry in parent.iterdir()
            if entry.is_dir() and entry.name.isdigit()
        )

    if not subject_ids:
        raise ValueError(f"No numeric subject directories found under {root}")
    if len(subject_ids) != len(set(subject_ids)):
        raise ValueError(f"Duplicate subject directories found under {root}")
    return sorted(subject_ids)


def split_subject_ids(
    subject_ids: Iterable[str], *, random_state: int = RANDOM_STATE
) -> tuple[set[str], set[str], set[str]]:
    """Return the deterministic 70/10/20 train, validation, and test split.

    IDs are sorted before applying the two scikit-learn splits. This reproduces
    the study split while deriving membership from each authorized local
    cohort instead of shipping subject-ID manifests in the repository.
    """

    subjects = [str(subject_id) for subject_id in subject_ids]
    if any(not subject_id.isdigit() for subject_id in subjects):
        raise ValueError("Subject IDs must contain only decimal digits")
    if len(subjects) != len(set(subjects)):
        raise ValueError("Subject IDs must be unique")
    if len(subjects) < 7:
        raise ValueError("At least seven subjects are required for a 70/10/20 split")

    subjects.sort()
    train, validation_and_test = train_test_split(
        subjects,
        test_size=1 - TRAIN_FRACTION,
        random_state=random_state,
    )
    validation, test = train_test_split(
        validation_and_test,
        test_size=TEST_FRACTION / (TEST_FRACTION + VALIDATION_FRACTION),
        random_state=random_state,
    )
    return set(train), set(validation), set(test)
