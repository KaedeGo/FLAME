"""FLAME experiment runner.

Importing this module is deliberately side-effect free. Argument parsing, path
creation and all training work begin only when :func:`main` is called.
"""

from __future__ import annotations

import copy
import json
from argparse import Namespace
from collections.abc import Mapping, Sequence
from random import Random
from typing import Any

from flame_ehr.config import (
    ExperimentPaths,
    dry_run_payload,
    parse_args,
    resolve_experiment_paths,
)


def _grid_parameters(args: Namespace) -> dict[str, list[Any]]:
    parameters: dict[str, list[Any]] = {
        "batch_size": [32, 64, 128],
        "num_workers": [4, 8, 16],
        "learning_rate": [1e-4, 5e-5, 1e-5],
        "dropout": [0.0, 0.1, 0.2, 0.3],
        "layers": [2, 4, 6],
        "hidden_dim": [64, 128, 256],
    }
    if not args.lora:
        parameters["seg_len"] = [4, 6, 8, 12, 24]
    if args.lora:
        parameters.update(
            batch_size=[128],
            num_workers=[4],
            dropout=[0.0],
            layers=[6],
            hidden_dim=[128],
            lora_r=[4, 8, 16],
            lora_dropout=[0.0, 0.1, 0.2, 0.3],
            seg_len=[4],
            lamda=[0.1, 0.2, 0.5, 0.7, 1.0],
            ortho_lamda=[0.1, 0.2, 0.5, 1],
        )
    return parameters


def _experiment_settings(args: Namespace) -> list[Namespace]:
    if not args.grid_search:
        return [args]

    from flame_ehr.utils import total

    parameters = _grid_parameters(args)
    total_settings = min(total(parameters), 100)
    print(
        f"Sampling {total_settings} of {total(parameters)} possible "
        "hyperparameter settings."
    )
    rng = Random(args.seed)
    settings: list[Namespace] = []
    seen: set[tuple[Any, ...]] = set()
    names = tuple(parameters)
    while len(settings) < total_settings:
        values = tuple(rng.choice(parameters[name]) for name in names)
        if values in seen:
            continue
        seen.add(values)
        setting = copy.copy(args)
        for name, value in zip(names, values):
            setattr(setting, name, value)
        if setting.lora_alpha_auto:
            setting.lora_alpha = 2 * setting.lora_r
        settings.append(setting)
    return settings


def _paths_for_setting(
    base_args: Namespace,
    setting: Namespace,
    base_paths: ExperimentPaths,
) -> ExperimentPaths:
    if not base_args.grid_search:
        return base_paths
    suffix = "_".join(
        f"{name}-{getattr(setting, name)}" for name in _grid_parameters(base_args)
    )
    return ExperimentPaths(
        run_name=base_paths.run_name,
        data_path=base_paths.data_path,
        output_dir=base_paths.output_dir / suffix,
        results_path=base_paths.results_path,
        checkpoint_path=None,
        checkpoint_stage=None,
    )


def _build_model(args: Namespace):
    from flame_ehr.models.flame import build_flame_model

    return build_flame_model(args)


def _build_trainer(
    args: Namespace,
    *,
    train_dl,
    val_dl,
    test_dl,
    model,
    optimizer,
    start_epoch: int,
):
    from flame_ehr.trainers.flame_trainer import FLAMETrainer

    return FLAMETrainer(
        args=args,
        train_dl=train_dl,
        val_dl=val_dl,
        test_dl=test_dl,
        model=model,
        start_epoch=start_epoch,
        optimizer=optimizer,
    )


def _run_one_experiment(
    args: Namespace,
    paths: ExperimentPaths,
    *,
    train_dl,
    val_dl,
    test_dl,
) -> Mapping[str, Any]:
    from torch.optim import Adam

    model = _build_model(args)
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    start_epoch = 0

    trainer = _build_trainer(
        args,
        train_dl=train_dl,
        val_dl=val_dl,
        test_dl=test_dl,
        model=model,
        optimizer=optimizer,
        start_epoch=start_epoch,
    )

    if args.resume:
        assert paths.checkpoint_path is not None
        assert paths.checkpoint_stage is not None
        checkpoint = trainer.load_checkpoint(
            paths.checkpoint_stage,
            path=paths.checkpoint_path,
            restore_optimizer=True,
        )
        trainer.start_epoch = int(checkpoint["epoch"]) + 1

    if not args.test_only:
        try:
            trainer.fit()
            return trainer.eval()
        except FloatingPointError as error:
            raise RuntimeError(
                "training produced a non-finite value for this configuration"
            ) from error
    assert paths.checkpoint_path is not None
    assert paths.checkpoint_stage is not None
    return trainer.eval(
        checkpoint_path=paths.checkpoint_path,
        checkpoint_prefix=paths.checkpoint_stage,
    )


def run_experiments(args: Namespace, paths: ExperimentPaths) -> None:
    """Run all requested settings after configuration has been validated."""

    from lightning import seed_everything

    from flame_ehr.data_contract import validate_prepared_data_directory
    from flame_ehr.dataloader import MIMICDataModule
    from flame_ehr.models.specs import get_task_sequence_length
    from flame_ehr.results import (
        append_results_csv,
        experiment_result_row,
        initialize_results_csv,
    )

    if paths.checkpoint_path is not None and not paths.checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {paths.checkpoint_path}")

    # Validate every expected input before result initialization or trainer
    # construction can create output files.
    validate_prepared_data_directory(paths.data_path, args.dataset, args.task)

    seed_everything(args.seed)
    initialize_results_csv(paths.results_path)
    print(f"Results and checkpoints will be saved in {paths.output_dir}")
    print(f"Experiment table: {paths.results_path}")

    settings = _experiment_settings(args)
    for setting in settings:
        setting_paths = _paths_for_setting(args, setting, paths)
        setting.model_save_path = setting_paths.output_dir
        datamodule = MIMICDataModule(
            file_path=paths.data_path,
            tt_max=get_task_sequence_length(setting.task, setting.dataset),
            dataset=setting.dataset,
            batch_size=setting.batch_size,
            num_workers=setting.num_workers,
            first_nrows=setting.first_nrows,
        )
        result = _run_one_experiment(
            setting,
            setting_paths,
            train_dl=datamodule.train_dataloader(),
            val_dl=datamodule.val_dataloader(),
            test_dl=datamodule.test_dataloader(),
        )
        parameter_names = (
            "epochs",
            "sensitive_epochs",
            "mine_epochs",
            "patience",
            "seed",
            "batch_size",
            "num_workers",
            "learning_rate",
            "dropout",
            "layers",
            "hidden_dim",
            "lamda",
            "ortho_lamda",
            "lora_r",
            "lora_alpha",
            "lora_dropout",
            "seg_len",
        )
        parameters = {name: getattr(setting, name) for name in parameter_names}
        append_results_csv(
            paths.results_path, experiment_result_row(parameters, result)
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run FLAME; return a process exit status."""

    args = parse_args(argv)
    paths = resolve_experiment_paths(args)
    if args.dry_run:
        print(json.dumps(dry_run_payload(args, paths), indent=2, sort_keys=True))
        return 0
    run_experiments(args, paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
