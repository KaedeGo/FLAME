"""Command-line configuration and path resolution for FLAME experiments."""

from __future__ import annotations

from argparse import (
    SUPPRESS,
    ArgumentDefaultsHelpFormatter,
    ArgumentError,
    ArgumentParser,
    ArgumentTypeError,
    Namespace,
)
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from flame_ehr.data_contract import DATASET_SPECS, validate_dataset_task
from flame_ehr.models.flame import FLAME_ABLATION_TYPES
from flame_ehr.paths import ROOT_PATH, prepared_data_path

DATASETS = tuple(DATASET_SPECS)
TASKS = tuple(
    dict.fromkeys(
        task for spec in DATASET_SPECS.values() for task in spec.supported_tasks
    )
)
IMPUTATIONS = ("LOCF", "ZERO", "MASK", "LOCF+MASK", "ZERO+MASK")
MODELS = ("flame",)

_TRUE_VALUES = frozenset({"1", "true", "yes", "y", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "n", "off"})
_CONFIG_PATH_FIELDS = frozenset({"data_path", "output_root", "checkpoint_path"})
_CONFIG_BOOL_FIELDS = frozenset(
    {"grid_search", "dry_run", "ablation", "lora", "resume", "test_only"}
)


@dataclass(frozen=True)
class ExperimentPaths:
    """Resolved locations used by one CLI invocation."""

    run_name: str
    data_path: Path
    output_dir: Path
    results_path: Path
    checkpoint_path: Path | None
    checkpoint_stage: str | None


def parse_bool(value: str | bool) -> bool:
    """Parse an explicit command-line boolean without Python truthiness traps."""

    if isinstance(value, bool):
        return value
    normalized = value.strip().casefold()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    expected = ", ".join(sorted(_TRUE_VALUES | _FALSE_VALUES))
    raise ArgumentTypeError(f"expected a boolean value ({expected}), got {value!r}")


def _add_bool_argument(
    parser: ArgumentParser,
    name: str,
    *,
    default: bool | None,
    help: str,
    aliases: Sequence[str] = (),
) -> None:
    option = name.replace("_", "-")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        f"--{option}",
        *aliases,
        dest=name,
        nargs="?",
        const=True,
        default=default,
        type=parse_bool,
        metavar="BOOL",
        help=help,
    )
    group.add_argument(
        f"--no-{option}",
        dest=name,
        action="store_false",
        default=SUPPRESS,
        help=f"Disable {option.replace('-', ' ')}.",
    )


def build_parser(
    *,
    defaults: Mapping[str, Any] | None = None,
) -> ArgumentParser:
    """Build the experiment parser without parsing arguments or touching disk."""

    parser = ArgumentParser(
        prog="flame-ehr",
        description="Train and evaluate fairness-aware EHR models with FLAME.",
        formatter_class=lambda prog: ArgumentDefaultsHelpFormatter(
            prog, max_help_position=32
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "YAML experiment configuration. Command-line options override "
            "configuration values."
        ),
    )

    data = parser.add_argument_group("data and model")
    data.add_argument("--dataset", choices=DATASETS, default="mimic3")
    data.add_argument("--task", choices=TASKS, default="readm")
    data.add_argument("--impute", choices=IMPUTATIONS, default="LOCF+MASK")
    data.add_argument("--model", choices=MODELS, default="flame")
    data.add_argument(
        "--data-path",
        "--data_path",
        dest="data_path",
        type=Path,
        default=None,
        help=(
            "Directory containing norm_ts_{train,val,test}.pkl; derive it from "
            "FLAME_DATA_ROOT, dataset and task when omitted."
        ),
    )
    data.add_argument(
        "--first-nrows",
        "--first_nrows",
        dest="first_nrows",
        type=int,
        default=-1,
        help="Load only the first N records per split for smoke runs; -1 uses all.",
    )

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--device", default="cuda")
    runtime.add_argument("--epochs", type=int, default=100)
    runtime.add_argument(
        "--sensitive-epochs",
        "--sensitive_epochs",
        dest="sensitive_epochs",
        type=int,
        default=30,
        help=(
            "Epochs used to train FLAME's sensitive-attribute model; reduce "
            "only for pipeline smoke tests."
        ),
    )
    runtime.add_argument(
        "--mine-epochs",
        "--mine_epochs",
        dest="mine_epochs",
        type=int,
        default=30,
        help="Epochs used to pre-train the MINE critic before fairness adaptation.",
    )
    runtime.add_argument("--patience", type=int, default=10)
    runtime.add_argument("--seed", type=int, default=42)
    runtime.add_argument(
        "--bootstrap-iterations",
        "--bootstrap_iterations",
        dest="bootstrap_iterations",
        type=int,
        default=1000,
        help="Patient-level bootstrap samples used for test confidence intervals.",
    )
    runtime.add_argument(
        "--bootstrap-seed",
        "--bootstrap_seed",
        dest="bootstrap_seed",
        type=int,
        default=None,
        help="Bootstrap RNG seed; use --seed when omitted.",
    )
    _add_bool_argument(
        runtime,
        "grid_search",
        aliases=("--grid_search",),
        default=False,
        help="Sample up to 100 hyperparameter settings.",
    )
    _add_bool_argument(
        runtime,
        "dry_run",
        default=False,
        help="Print resolved configuration without reading data or writing files.",
    )

    optimization = parser.add_argument_group("optimization")
    optimization.add_argument(
        "--num-workers", "--num_workers", dest="num_workers", type=int, default=4
    )
    optimization.add_argument(
        "--batch-size", "--batch_size", dest="batch_size", type=int, default=128
    )
    optimization.add_argument(
        "--learning-rate",
        "--learning_rate",
        dest="learning_rate",
        type=float,
        default=5e-5,
    )
    optimization.add_argument("--dropout", type=float, default=0.0)
    optimization.add_argument("--layers", type=int, default=6)
    optimization.add_argument(
        "--hidden-dim", "--hidden_dim", dest="hidden_dim", type=int, default=128
    )

    flame = parser.add_argument_group("FLAME")
    _add_bool_argument(
        flame,
        "ablation",
        default=None,
        help="Enable ablation naming; inferred when --ablation-type is selected.",
    )
    flame.add_argument(
        "--ablation-type",
        "--ablation_type",
        dest="ablation_type",
        choices=FLAME_ABLATION_TYPES,
        default="None",
    )
    flame.add_argument("--seg-len", "--seg_len", dest="seg_len", type=int, default=4)
    _add_bool_argument(
        flame,
        "lora",
        default=None,
        help="Run FLAME low-rank fairness adaptation after base training.",
    )
    flame.add_argument("--lamda", type=float, default=0.5)
    flame.add_argument(
        "--ortho-lamda",
        "--ortho_lamda",
        dest="ortho_lamda",
        type=float,
        default=0.1,
    )
    flame.add_argument("--lora-r", "--lora_r", dest="lora_r", type=int, default=8)
    flame.add_argument(
        "--lora-alpha",
        "--lora_alpha",
        dest="lora_alpha",
        type=int,
        default=None,
        help="LoRA scale; defaults to twice --lora-r.",
    )
    flame.add_argument(
        "--lora-dropout",
        "--lora_dropout",
        dest="lora_dropout",
        type=float,
        default=0.0,
    )

    persistence = parser.add_argument_group("outputs and checkpoints")
    persistence.add_argument(
        "--output-dir",
        "--model-save-path",
        "--model_save_path",
        dest="output_root",
        type=Path,
        default=SUPPRESS,
        help=(
            "Root directory beneath which the named run is stored; defaults "
            "to the repository's predict directory."
        ),
    )
    _add_bool_argument(
        persistence,
        "resume",
        default=False,
        help="Resume training from the last checkpoint.",
    )
    _add_bool_argument(
        persistence,
        "test_only",
        aliases=("--test_only",),
        default=False,
        help="Skip fitting and evaluate a checkpoint.",
    )
    persistence.add_argument(
        "--checkpoint-path",
        "--checkpoint_path",
        dest="checkpoint_path",
        type=Path,
        default=None,
        help="Explicit checkpoint file used with --resume or --test-only.",
    )
    if defaults:
        parser.set_defaults(**dict(defaults))
    return parser


def _discover_config_path(argv: Sequence[str] | None) -> Path | None:
    probe = ArgumentParser(add_help=False)
    probe.add_argument("--config", type=Path, default=None)
    config_args, _ = probe.parse_known_args(argv)
    return config_args.config


def _normalize_config_key(key: str) -> str:
    return key.strip().replace("-", "_")


def _read_config_defaults(
    config_path: Path,
    parser: ArgumentParser,
) -> tuple[Path, dict[str, Any]]:
    resolved = _absolute_path(config_path)
    if not resolved.is_file():
        parser.error(f"configuration file does not exist: {resolved}")
    try:
        with resolved.open(encoding="utf-8") as stream:
            document = yaml.safe_load(stream)
    except yaml.YAMLError as error:
        parser.error(f"invalid YAML configuration {resolved}: {error}")
    if document is None:
        document = {}
    if not isinstance(document, Mapping):
        parser.error(f"configuration file must contain a mapping: {resolved}")

    defaults: dict[str, Any] = {}
    for raw_key, value in document.items():
        if not isinstance(raw_key, str):
            parser.error("configuration keys must be strings")
        key = _normalize_config_key(raw_key)
        if key in defaults:
            parser.error(f"duplicate configuration key after normalization: {key}")
        defaults[key] = value

    actions: dict[str, Any] = {}
    for action in parser._actions:
        if action.dest in {
            "help",
            "config",
        }:
            continue
        actions.setdefault(action.dest, action)
    allowed = set(actions)
    unknown = sorted(set(defaults).difference(allowed))
    if unknown:
        parser.error(f"unknown configuration keys: {', '.join(unknown)}")

    for field in _CONFIG_PATH_FIELDS.intersection(defaults):
        value = defaults[field]
        if value is None:
            continue
        if not isinstance(value, (str, Path)):
            parser.error(f"configuration key {field!r} must be a path string")
        path = Path(value).expanduser()
        defaults[field] = path if path.is_absolute() else resolved.parent / path

    for field, value in tuple(defaults.items()):
        action = actions[field]
        if value is None:
            if action.default is not None:
                parser.error(f"configuration key {field!r} must not be null")
            continue
        if field in _CONFIG_BOOL_FIELDS and not isinstance(value, bool):
            parser.error(f"configuration key {field!r} must be a boolean")
        if action.type is None:
            if not isinstance(value, str):
                parser.error(f"configuration key {field!r} must be a string")
            converted = value
        else:
            try:
                converted = parser._get_value(action, str(value))
            except (ArgumentError, ArgumentTypeError, TypeError, ValueError) as error:
                parser.error(f"invalid value for configuration key {field!r}: {error}")
        try:
            parser._check_value(action, converted)
        except ArgumentError as error:
            parser.error(f"invalid value for configuration key {field!r}: {error}")
        defaults[field] = converted
    return resolved, defaults


def _absolute_path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def _require_range(
    parser: ArgumentParser,
    name: str,
    value: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    maximum_inclusive: bool = True,
) -> None:
    if minimum is not None and value < minimum:
        parser.error(f"--{name} must be at least {minimum}")
    if maximum is not None:
        invalid = value > maximum if maximum_inclusive else value >= maximum
        if invalid:
            relation = "at most" if maximum_inclusive else "less than"
            parser.error(f"--{name} must be {relation} {maximum}")


def _normalize_args(parser: ArgumentParser, args: Namespace) -> Namespace:
    try:
        validate_dataset_task(args.dataset, args.task)
    except ValueError as error:
        parser.error(str(error))

    if args.resume and args.test_only:
        parser.error("--resume and --test-only are mutually exclusive")
    if args.checkpoint_path is not None and not (args.resume or args.test_only):
        parser.error("--checkpoint-path requires --resume or --test-only")
    if args.grid_search and (args.resume or args.test_only):
        parser.error("--grid-search cannot be combined with checkpoint operations")

    ablation_selected = args.ablation_type != "None"
    if args.ablation is False and ablation_selected:
        parser.error("--no-ablation conflicts with a non-default --ablation-type")
    if args.ablation is None:
        args.ablation = ablation_selected
    lora_was_explicit = args.lora is not None
    if args.lora is None:
        args.lora = True
    if args.ablation_type in {"ADV", "ADV_FT"} and args.lora:
        message = "ADV and ADV_FT use adversarial training instead of LoRA"
        if lora_was_explicit:
            parser.error(message)
        args.lora = False

    if args.grid_search and args.ablation_type in {"ADV", "ADV_FT"}:
        parser.error("--grid-search does not support ADV or ADV_FT ablations")
    if args.resume and args.ablation_type == "ADV_FT":
        parser.error("--resume is not supported for the two-stage ADV_FT workflow")
    args.lora_alpha_auto = args.lora_alpha is None
    if args.lora_alpha_auto:
        args.lora_alpha = 2 * args.lora_r
    if args.bootstrap_seed is None:
        args.bootstrap_seed = args.seed

    _require_range(parser, "epochs", args.epochs, minimum=1)
    _require_range(parser, "sensitive-epochs", args.sensitive_epochs, minimum=1)
    _require_range(parser, "mine-epochs", args.mine_epochs, minimum=1)
    _require_range(parser, "patience", args.patience, minimum=0)
    _require_range(parser, "bootstrap-iterations", args.bootstrap_iterations, minimum=0)
    _require_range(parser, "num-workers", args.num_workers, minimum=0)
    _require_range(parser, "batch-size", args.batch_size, minimum=1)
    if args.first_nrows != -1:
        _require_range(parser, "first-nrows", args.first_nrows, minimum=1)
    _require_range(parser, "learning-rate", args.learning_rate, minimum=0)
    if args.learning_rate == 0:
        parser.error("--learning-rate must be greater than 0")
    _require_range(
        parser, "dropout", args.dropout, minimum=0, maximum=1, maximum_inclusive=False
    )
    _require_range(parser, "layers", args.layers, minimum=1)
    _require_range(parser, "hidden-dim", args.hidden_dim, minimum=1)
    _require_range(parser, "seg-len", args.seg_len, minimum=1)
    _require_range(parser, "lamda", args.lamda, minimum=0)
    _require_range(parser, "ortho-lamda", args.ortho_lamda, minimum=0)
    _require_range(parser, "lora-r", args.lora_r, minimum=1)
    _require_range(parser, "lora-alpha", args.lora_alpha, minimum=1)
    _require_range(
        parser,
        "lora-dropout",
        args.lora_dropout,
        minimum=0,
        maximum=1,
        maximum_inclusive=False,
    )
    if not isinstance(args.device, str) or not args.device.strip():
        parser.error("--device must not be empty")

    args.output_root = _absolute_path(
        getattr(args, "output_root", ROOT_PATH / "predict")
    )
    if args.data_path is not None:
        args.data_path = _absolute_path(args.data_path)
    if args.checkpoint_path is not None:
        args.checkpoint_path = _absolute_path(args.checkpoint_path)
    if args.config is not None:
        args.config = _absolute_path(args.config)
    return args


def parse_args(argv: Sequence[str] | None = None) -> Namespace:
    """Parse, normalize and validate one experiment configuration."""

    parser = build_parser()
    config_path = _discover_config_path(argv)
    if config_path is None:
        return _normalize_args(parser, parser.parse_args(argv))
    resolved_config, defaults = _read_config_defaults(config_path, parser)
    parser = build_parser(defaults=defaults)
    args = parser.parse_args(argv)
    args.config = resolved_config
    return _normalize_args(parser, args)


def run_name(args: Namespace) -> str:
    name = f"{args.dataset}_{args.impute}_{args.task}_{args.model}"
    if args.ablation:
        suffix = args.seg_len if args.ablation_type == "None" else args.ablation_type
        name = f"{name}_{suffix}"
    return name


def default_checkpoint_stage(args: Namespace) -> str:
    """Return the checkpoint stage implied by the selected operation."""

    best = args.test_only
    if args.ablation_type == "ADV_FT":
        return "best_ft" if best else "last_ft"
    if args.lora:
        return "best_lora" if best else "last_lora"
    return "best" if best else "last"


def resolve_experiment_paths(args: Namespace) -> ExperimentPaths:
    """Resolve all run paths without creating them."""

    name = run_name(args)
    output_dir = args.output_root / name
    data_path = (
        prepared_data_path(args.dataset, args.task)
        if args.data_path is None
        else args.data_path
    )
    results_parts = ["results"]
    if args.grid_search:
        results_parts.append("grid")
    if args.lora:
        results_parts.append("lora")
    results_path = output_dir / ("_".join(results_parts) + ".csv")

    checkpoint_stage = None
    checkpoint_path = None
    if args.resume or args.test_only:
        checkpoint_stage = default_checkpoint_stage(args)
        checkpoint_path = (
            args.checkpoint_path
            if args.checkpoint_path is not None
            else output_dir / f"{checkpoint_stage}_checkpoint.pth.tar"
        )

    return ExperimentPaths(
        run_name=name,
        data_path=Path(data_path),
        output_dir=output_dir,
        results_path=results_path,
        checkpoint_path=checkpoint_path,
        checkpoint_stage=checkpoint_stage,
    )


def dry_run_payload(args: Namespace, paths: ExperimentPaths) -> dict[str, Any]:
    """Return the stable, JSON-serializable dry-run report."""

    return {
        "run_name": paths.run_name,
        "data_path": str(paths.data_path),
        "output_dir": str(paths.output_dir),
        "results_path": str(paths.results_path),
        "checkpoint_path": (
            None if paths.checkpoint_path is None else str(paths.checkpoint_path)
        ),
        "config": {
            "config_file": None if args.config is None else str(args.config),
            "dataset": args.dataset,
            "task": args.task,
            "impute": args.impute,
            "model": args.model,
            "device": args.device,
            "epochs": args.epochs,
            "sensitive_epochs": args.sensitive_epochs,
            "mine_epochs": args.mine_epochs,
            "patience": args.patience,
            "seed": args.seed,
            "bootstrap_iterations": args.bootstrap_iterations,
            "bootstrap_seed": args.bootstrap_seed,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "first_nrows": args.first_nrows,
            "learning_rate": args.learning_rate,
            "dropout": args.dropout,
            "layers": args.layers,
            "hidden_dim": args.hidden_dim,
            "grid_search": args.grid_search,
            "ablation_type": args.ablation_type,
            "seg_len": args.seg_len,
            "lora": args.lora,
            "lamda": args.lamda,
            "ortho_lamda": args.ortho_lamda,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "resume": args.resume,
            "test_only": args.test_only,
        },
    }
