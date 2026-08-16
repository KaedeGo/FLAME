import os
from pathlib import Path

ROOT_PATH = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = ROOT_PATH / "data_prediction_26f"
DATA_ROOT = Path(os.environ.get("FLAME_DATA_ROOT", DEFAULT_DATA_ROOT)).expanduser()


def prepared_data_path(
    dataset: str, task: str, *, data_root: str | os.PathLike[str] | None = None
) -> Path:
    """Return the directory containing normalized split pickles for a task."""

    if dataset not in {"mimic3", "mimic4", "eicu"}:
        raise ValueError(f"Unsupported prepared dataset: {dataset!r}")
    if not isinstance(task, str) or not task or task in {".", ".."}:
        raise ValueError(f"Task must be a single path component, got {task!r}")
    task_path = Path(task)
    if task_path.is_absolute() or len(task_path.parts) != 1:
        raise ValueError(f"Task must be a single path component, got {task!r}")
    try:
        root = DATA_ROOT if data_root is None else Path(data_root).expanduser()
    except TypeError as error:
        raise ValueError(f"Invalid data root: {data_root!r}") from error
    return root / f"output_{dataset}" / task


if __name__ == "__main__":
    print(DATA_ROOT)
