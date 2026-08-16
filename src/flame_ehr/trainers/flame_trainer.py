"""Training lifecycle for FLAME prediction and fairness stages."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from flame_ehr.models.components import classification_loss
from flame_ehr.models.flame import MINE, SENS, build_flame_model
from flame_ehr.models.flame.flame_loss import mi_estimation, orthogonality_loss
from flame_ehr.models.lora import discover_lora_target_modules
from flame_ehr.models.specs import (
    get_feature_dim,
    get_sensitive_dim,
    get_sensitive_dims,
    get_task_output_dim,
    get_task_sequence_length,
    one_hot_to_labels,
)
from flame_ehr.trainers.trainer import Trainer

_BASE_PREFIXES = frozenset({"best", "last", "best_ft", "last_ft"})
_LORA_PREFIXES = frozenset({"best_lora", "last_lora"})
_CHECKPOINT_STAGE_FAMILIES = (
    frozenset({"best", "last"}),
    frozenset({"best_lora", "last_lora"}),
    frozenset({"best_ft", "last_ft"}),
    frozenset({"sens"}),
)


def _safe_attribute_auroc(targets: np.ndarray, probabilities: np.ndarray) -> float:
    """Compute macro one-vs-rest AUROC while tolerating absent classes."""

    per_class = []
    for class_index in range(probabilities.shape[1]):
        binary_targets = (targets == class_index).astype(np.int64)
        if np.unique(binary_targets).size < 2:
            continue
        per_class.append(roc_auc_score(binary_targets, probabilities[:, class_index]))
    return float(np.mean(per_class)) if per_class else 0.5


@contextmanager
def _frozen(module: nn.Module):
    """Temporarily freeze module parameters while retaining input gradients."""

    original = [parameter.requires_grad for parameter in module.parameters()]
    try:
        for parameter in module.parameters():
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in zip(module.parameters(), original):
            parameter.requires_grad_(requires_grad)


class FLAMETrainer(Trainer):
    """Own every FLAME model, optimizer, scheduler and checkpoint stage."""

    def __init__(
        self,
        args: Any,
        train_dl: Iterable[Mapping[str, Any]],
        val_dl: Iterable[Mapping[str, Any]],
        test_dl: Iterable[Mapping[str, Any]],
        model: nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        start_epoch: int = 0,
    ) -> None:
        super().__init__(args, start_epoch)
        self.train_dl = train_dl
        self.val_dl = val_dl
        self.test_dl = test_dl
        self.device = torch.device(args.device)
        self.model = model if model is not None else build_flame_model(args)
        self.sens_model = SENS(args)
        self.mine_net = MINE(x_dim=args.hidden_dim, y_dim=args.hidden_dim)
        self.model_lora: nn.Module | None = None
        self._sensitive_state_restored = False
        self._mine_state_restored = False

        self.optimizer = optimizer or torch.optim.Adam(
            self.model.parameters(), lr=args.learning_rate
        )
        self.optimizer_sens = torch.optim.Adam(
            self.sens_model.parameters(), lr=args.learning_rate
        )
        self.optimizer_mine = torch.optim.Adam(
            self.mine_net.parameters(), lr=args.learning_rate
        )
        self.optimizer_lora: torch.optim.Optimizer | None = None
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, factor=0.5, patience=10, mode="min"
        )
        self.scheduler_lora: ReduceLROnPlateau | None = None
        self.sensitive_loss = nn.CrossEntropyLoss()

        self.best_auroc = float("-inf")
        self.best_auroc_sens = float("-inf")
        self.best_auroc_lora = float("-inf")
        self.best_adv_score = float("-inf")
        self.best_stats = None
        self.best_stats_lora = None
        self.patience = 0
        self.epochs_stats = {
            "loss init train": [],
            "loss sens train": [],
            "loss lora train": [],
            "mi loss lora train": [],
            "clf loss lora train": [],
            "ortho loss lora train": [],
            "mine loss pretrain": [],
            "loss init val": [],
            "loss lora val": [],
            "mi loss lora val": [],
            "clf loss lora val": [],
            "auroc sens val": [],
            "auroc init val": [],
            "auroc lora val": [],
            "eod lora val": [],
        }

    @property
    def checkpoint_dir(self) -> Path:
        directory = Path(self.args.model_save_path)
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def checkpoint_path(self, prefix: str) -> Path:
        return self.checkpoint_dir / f"{prefix}_checkpoint.pth.tar"

    def _require_loader(
        self, loader: Iterable[Mapping[str, Any]], name: str
    ) -> Iterable[Mapping[str, Any]]:
        try:
            size = len(loader)  # type: ignore[arg-type]
        except TypeError:
            return loader
        if size == 0:
            raise ValueError(f"{name} dataloader must contain at least one batch")
        return loader

    def _prediction_batch(
        self,
        data: Mapping[str, Any],
        *,
        require_sensitive: bool,
    ) -> dict[str, torch.Tensor]:
        if not isinstance(data, Mapping):
            raise TypeError("FLAME batches must be mappings")
        required = {"reg_ts", "label"}
        if require_sensitive:
            required.update({"sens", "sens_"})
        if self.args.ablation_type == "ZERO":
            required.add("zero_impute")
        missing = sorted(required.difference(data))
        if missing:
            raise ValueError(f"FLAME batch is missing fields: {', '.join(missing)}")

        regular = data["reg_ts"]
        label = data["label"]
        if not isinstance(regular, torch.Tensor) or not isinstance(label, torch.Tensor):
            raise TypeError("reg_ts and label must be torch tensors")
        expected_steps = get_task_sequence_length(self.args.task, self.args.dataset)
        feature_dim = get_feature_dim(self.args.dataset)
        expected_regular = (expected_steps, feature_dim * 2)
        if regular.ndim != 3 or tuple(regular.shape[1:]) != expected_regular:
            raise ValueError(
                "reg_ts must have shape "
                f"[batch, {expected_steps}, {feature_dim * 2}], got "
                f"{tuple(regular.shape)}"
            )
        if not regular.is_floating_point():
            raise TypeError("reg_ts must be a floating-point tensor")

        output_dim = get_task_output_dim(self.args.task)
        if output_dim == 2:
            if label.ndim == 2 and label.shape[1] == 1:
                label = label.squeeze(1)
            if label.ndim != 1 or label.shape[0] != regular.shape[0]:
                raise ValueError(
                    "binary labels must have shape [batch] or [batch, 1], got "
                    f"{tuple(label.shape)}"
                )
        elif tuple(label.shape) != (regular.shape[0], output_dim):
            raise ValueError(
                f"multi-label targets must have shape "
                f"({regular.shape[0]}, {output_dim}), got {tuple(label.shape)}"
            )

        mask = regular[:, :, feature_dim:]
        if self.args.ablation_type == "ZERO":
            ts = data["zero_impute"]
            if not isinstance(ts, torch.Tensor):
                raise TypeError("zero_impute must be a torch tensor")
            if tuple(ts.shape) != (regular.shape[0], expected_steps, feature_dim):
                raise ValueError(
                    "zero_impute must have shape "
                    f"[batch, {expected_steps}, {feature_dim}], got "
                    f"{tuple(ts.shape)}"
                )
        else:
            ts = regular[:, :, :feature_dim]

        batch = {
            "ts": ts.to(self.device),
            "mask": mask.to(self.device),
            "label": label.to(self.device),
        }
        if require_sensitive:
            sens = data["sens"]
            sens_codes = data["sens_"]
            if not isinstance(sens, torch.Tensor) or not isinstance(
                sens_codes, torch.Tensor
            ):
                raise TypeError("sens and sens_ must be torch tensors")
            expected_sens = (regular.shape[0], get_sensitive_dim(self.args.dataset))
            expected_codes = (
                regular.shape[0],
                len(get_sensitive_dims(self.args.dataset)),
            )
            if tuple(sens.shape) != expected_sens:
                raise ValueError(
                    f"sens must have shape {expected_sens}, got {tuple(sens.shape)}"
                )
            if tuple(sens_codes.shape) != expected_codes:
                raise ValueError(
                    f"sens_ must have shape {expected_codes}, "
                    f"got {tuple(sens_codes.shape)}"
                )
            batch["sens"] = sens.to(self.device).float()
            batch["sens_"] = sens_codes.to(self.device)
        return batch

    def _sensitive_batch(
        self, data: Mapping[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if "sens" not in data:
            raise ValueError("FLAME batch is missing field: sens")
        attributes = data["sens"]
        if not isinstance(attributes, torch.Tensor):
            raise TypeError("sens must be a torch tensor")
        expected_width = get_sensitive_dim(self.args.dataset)
        if attributes.ndim != 2 or attributes.shape[1] != expected_width:
            raise ValueError(
                f"sens must have shape [batch, {expected_width}], got "
                f"{tuple(attributes.shape)}"
            )
        labels = one_hot_to_labels(attributes, get_sensitive_dims(self.args.dataset))
        return attributes.to(self.device).float(), labels.to(self.device)

    def _sensitive_objective(
        self, attributes: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]]]:
        output = self.sens_model(attributes)
        loss = attributes.new_zeros(())
        for index, logits in enumerate(output["logits"]):
            loss = loss + self.sensitive_loss(logits, labels[:, index])
        return loss, output

    def _set_fairness_models_eval(self) -> None:
        self.sens_model.eval()
        self.mine_net.eval()
        for parameter in self.sens_model.parameters():
            parameter.requires_grad_(False)

    def _build_lora_model(self) -> nn.Module:
        if self.model_lora is not None:
            return self.model_lora
        config = LoraConfig(
            r=self.args.lora_r,
            target_modules=discover_lora_target_modules(self.model),
            lora_alpha=self.args.lora_alpha,
            lora_dropout=self.args.lora_dropout,
        )
        self.model_lora = get_peft_model(self.model, config)
        self.optimizer_lora = torch.optim.Adam(
            (
                parameter
                for parameter in self.model_lora.parameters()
                if parameter.requires_grad
            ),
            lr=self.args.learning_rate,
        )
        self.scheduler_lora = ReduceLROnPlateau(
            self.optimizer_lora, factor=0.5, patience=10, mode="min"
        )
        return self.model_lora

    def fit(self) -> None:
        print(f"Training for {self.args.model}")
        lora_resumed = self.model_lora is not None
        fairness_training = self.args.lora or self.args.ablation_type in {
            "ADV",
            "ADV_FT",
        }
        if fairness_training and not self._sensitive_state_restored:
            if self.checkpoint_path("sens").is_file():
                self.load_checkpoint("sens", restore_optimizer=True)
            else:
                self.train_sens_model()
        if fairness_training:
            self.sens_model.to(self.device)
            self.sens_model.eval()

        if self.args.ablation_type == "ADV":
            self._set_fairness_models_eval()
            if not self._mine_state_restored:
                self.pretrain_mine(self.model)
            self.train_adv_model()
            return
        if self.args.ablation_type == "ADV_FT":
            if self.checkpoint_path("best").is_file():
                self.load_checkpoint("best", restore_optimizer=True)
            else:
                self.train_initial_model()
            self._set_fairness_models_eval()
            if not self._mine_state_restored:
                self.pretrain_mine(self.model)
            self.train_ft_model()
            return

        if (
            not lora_resumed
            and self.args.lora
            and self.checkpoint_path("best").is_file()
        ):
            self.load_checkpoint("best", restore_optimizer=True)
        elif not lora_resumed:
            self.train_initial_model()
        if self.args.lora:
            if not lora_resumed:
                self.start_epoch = 0
            if not self._mine_state_restored:
                self.pretrain_mine(self.model)
            self.train_lora_model()

    def train_sens_model(self, epochs: int | None = None) -> nn.Module:
        print("Sensitive model training ...")
        self.sens_model.to(self.device)
        self.best_auroc_sens = float("-inf")
        epochs = int(
            getattr(self.args, "sensitive_epochs", 30) if epochs is None else epochs
        )
        if epochs <= 0:
            raise ValueError("sensitive training epochs must be positive")
        for epoch in range(epochs):
            self.epoch = epoch
            self.train_sens_epoch()
            auroc = self.val_sens_epoch()
            self.epochs_stats["auroc sens val"].append(auroc)
            if auroc > self.best_auroc_sens:
                self.best_auroc_sens = auroc
                self.save_checkpoint("sens")
            self.plot_stats(key="auroc sens", filename="auroc_sens.pdf")
            self.plot_stats(key="loss sens", filename="loss_sens.pdf")
        self.load_checkpoint("sens")
        self.sens_model.eval()
        return self.sens_model

    def train_sens_epoch(self) -> float:
        self._require_loader(self.train_dl, "training")
        for parameter in self.sens_model.parameters():
            parameter.requires_grad_(True)
        self.sens_model.train()
        total = 0.0
        count = 0
        for data in self.train_dl:
            attributes, labels = self._sensitive_batch(data)
            loss, _ = self._sensitive_objective(attributes, labels)
            self.optimizer_sens.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer_sens.step()
            total += loss.item()
            count += 1
        mean = self._mean(total, count, "training")
        self.epochs_stats["loss sens train"].append(mean)
        return mean

    def val_sens_epoch(self) -> float:
        self._require_loader(self.val_dl, "validation")
        self.sens_model.eval()
        group_predictions = [[] for _ in get_sensitive_dims(self.args.dataset)]
        group_targets = [[] for _ in get_sensitive_dims(self.args.dataset)]
        count = 0
        with torch.no_grad():
            for data in self.val_dl:
                attributes, labels = self._sensitive_batch(data)
                _, output = self._sensitive_objective(attributes, labels)
                for index, probabilities in enumerate(output["pred"]):
                    group_predictions[index].append(probabilities.cpu())
                    group_targets[index].append(labels[:, index].cpu())
                count += 1
        self._mean(0.0, count, "validation")
        aurocs = [
            _safe_attribute_auroc(
                torch.cat(targets).numpy(), torch.cat(predictions).numpy()
            )
            for targets, predictions in zip(group_targets, group_predictions)
        ]
        return float(np.mean(aurocs))

    def pretrain_mine(
        self, representation_model: nn.Module, epochs: int | None = None
    ) -> nn.Module:
        """Pre-train the MINE critic on frozen patient representations."""

        self._require_loader(self.train_dl, "training")
        epochs = int(self.args.mine_epochs if epochs is None else epochs)
        if epochs <= 0:
            raise ValueError("MINE pretraining epochs must be positive")

        representation_model.to(self.device)
        representation_model.eval()
        self.sens_model.to(self.device)
        self.sens_model.eval()
        self.mine_net.to(self.device)
        for parameter in self.sens_model.parameters():
            parameter.requires_grad_(False)
        for parameter in self.mine_net.parameters():
            parameter.requires_grad_(True)

        print(f"Pre-training MINE critic for {epochs} epochs ...")
        for mine_epoch in range(epochs):
            self.mine_net.train()
            total = 0.0
            count = 0
            for data in self.train_dl:
                batch = self._prediction_batch(data, require_sensitive=True)
                with torch.no_grad():
                    output = representation_model(
                        batch["ts"], batch["mask"], return_fused=True
                    )
                    sensitive_embedding = self.sens_model.get_sensitive_embedding(
                        batch["sens"]
                    )
                mine_loss = mi_estimation(
                    output["fused"], sensitive_embedding, self.mine_net
                )
                self.optimizer_mine.zero_grad(set_to_none=True)
                mine_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.mine_net.parameters(), max_norm=1.0)
                self.optimizer_mine.step()
                total += mine_loss.item()
                count += 1
            mean = self._mean(total, count, "MINE pretraining")
            self.epochs_stats["mine loss pretrain"].append(mean)
            print(f"MINE [{mine_epoch + 1} / {epochs}] loss: {mean:.5f}")

        self._mine_state_restored = True
        self.mine_net.eval()
        self.plot_stats(key="mine loss pretrain", filename="mine_pretrain.pdf")
        return self.mine_net

    def train_initial_model(self) -> nn.Module:
        print("Training initial model ...")
        self.model.to(self.device)
        self.patience = 0
        if self.start_epoch == 0:
            self.best_auroc = float("-inf")
        elif self.checkpoint_path("best").is_file():
            best_checkpoint = torch.load(
                self.checkpoint_path("best"),
                map_location="cpu",
                weights_only=True,
            )
            self.best_auroc = float(
                best_checkpoint.get("selection_score", float("-inf"))
            )
        for epoch in range(self.start_epoch, self.args.epochs):
            self.epoch = epoch
            self.train_epoch()
            ret = self.validate(self.val_dl, step_scheduler=True)
            if float(ret["auroc_score"]) > self.best_auroc:
                self.best_auroc = float(ret["auroc_score"])
                self.best_threshold = ret["threshold"]
                self.best_stats = ret
                self.save_checkpoint("best")
                self.print_and_write(ret, isbest=True)
                self.patience = 0
            else:
                self.print_and_write(ret, isbest=False)
                self.patience += 1
            self.save_checkpoint("last")
            self.plot_stats(key="loss init", filename="loss_init.pdf")
            self.plot_stats(key="auroc init", filename="auroc_init.pdf")
            if self.patience >= self.args.patience:
                print("Early stopping")
                break
        if self.best_stats is not None:
            self.print_and_write(
                self.best_stats, prefix="overall init val epoch", isbest=True
            )
        self.load_checkpoint("best")
        return self.model

    def train_epoch(self) -> float:
        self._require_loader(self.train_dl, "training")
        self.model.train()
        total = 0.0
        count = 0
        for data in self.train_dl:
            batch = self._prediction_batch(data, require_sensitive=False)
            output = self.model(batch["ts"], batch["mask"])
            loss = classification_loss(output["logits"], batch["label"])
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            total += loss.item()
            count += 1
        mean = self._mean(total, count, "training")
        self.epochs_stats["loss init train"].append(mean)
        return mean

    def _collect_predictions(
        self,
        loader: Iterable[Mapping[str, Any]],
        model: nn.Module,
        *,
        include_mi: bool,
    ) -> dict[str, Any]:
        self._require_loader(loader, "evaluation")
        predictions = []
        targets = []
        sensitive_codes = []
        embeddings = []
        loss_total = 0.0
        mi_total = 0.0
        classification_total = 0.0
        count = 0
        with torch.no_grad():
            for data in loader:
                batch = self._prediction_batch(data, require_sensitive=True)
                output = model(batch["ts"], batch["mask"], return_fused=True)
                classification = classification_loss(output["logits"], batch["label"])
                mi_loss = output["logits"].new_zeros(())
                loss = classification
                if include_mi:
                    sensitive_embedding = self.sens_model.get_sensitive_embedding(
                        batch["sens"]
                    )
                    mi_loss = -mi_estimation(
                        output["fused"], sensitive_embedding, self.mine_net
                    )
                    loss = classification + self.args.lamda * mi_loss
                loss_total += loss.item()
                mi_total += mi_loss.item()
                classification_total += classification.item()
                predictions.append(output["pred"].detach().cpu())
                targets.append(batch["label"].detach().cpu())
                sensitive_codes.append(batch["sens_"].detach().cpu())
                embeddings.append(output["fused"].detach().cpu())
                count += 1
        return {
            "loss": self._mean(loss_total, count, "evaluation"),
            "mi_loss": self._mean(mi_total, count, "evaluation"),
            "classification_loss": self._mean(
                classification_total, count, "evaluation"
            ),
            "predictions": torch.cat(predictions).numpy(),
            "targets": torch.cat(targets).numpy(),
            "sensitive_codes": torch.cat(sensitive_codes).numpy(),
            "embeddings": torch.cat(embeddings).numpy(),
        }

    def validate(
        self,
        loader: Iterable[Mapping[str, Any]],
        test: bool = False,
        *,
        step_scheduler: bool = False,
        save_outputs: bool = False,
    ) -> dict[str, Any]:
        self.model.eval()
        collected = self._collect_predictions(loader, self.model, include_mi=False)
        if step_scheduler:
            self.scheduler.step(collected["loss"])
        ret = self._prediction_metrics(collected, test=test)
        print(
            f"val [{self.epoch} / {self.args.epochs}] validation loss: "
            f"{collected['loss']:.5f}"
        )
        self.epochs_stats["auroc init val"].append(ret["auroc_score"])
        self.epochs_stats["loss init val"].append(collected["loss"])
        if save_outputs:
            self._save_outputs(collected, embedding_name="embs_pre.npy")
        return ret

    def train_lora_model(self) -> nn.Module:
        print("Fine-tuning model with LoRA ...")
        self._build_lora_model()
        assert self.model_lora is not None
        self.model_lora.to(self.device)
        self.sens_model.to(self.device)
        self.mine_net.to(self.device)
        self._set_fairness_models_eval()
        self.patience = 0
        if self.start_epoch == 0:
            self.best_auroc_lora = float("-inf")
        elif self.checkpoint_path("best_lora").is_file():
            best_checkpoint = torch.load(
                self.checkpoint_path("best_lora"),
                map_location="cpu",
                weights_only=True,
            )
            self.best_auroc_lora = float(
                best_checkpoint.get("selection_score", float("-inf"))
            )
        for epoch in range(self.start_epoch, self.args.epochs):
            self.epoch = epoch
            self.train_lora_epoch()
            ret = self.validate_lora(self.val_dl, step_scheduler=True)
            if float(ret["auroc_score"]) > self.best_auroc_lora:
                self.best_auroc_lora = float(ret["auroc_score"])
                self.best_threshold = ret["threshold"]
                self.best_stats_lora = ret
                self.save_checkpoint("best_lora")
                self.print_and_write(ret, isbest=True)
                self.patience = 0
            else:
                self.print_and_write(ret, isbest=False)
                self.patience += 1
            self.save_checkpoint("last_lora")
            self.plot_stats(key="loss lora", filename="loss_lora.pdf")
            self.plot_stats(key="auroc lora", filename="auroc_lora.pdf")
            self.plot_stats(key="eod lora", filename="eod_lora.pdf")
            if self.patience >= self.args.patience:
                print("Early stopping")
                break
        if self.best_stats_lora is not None:
            self.print_and_write(
                self.best_stats_lora, prefix="overall val epoch", isbest=True
            )
        return self.model_lora

    def _adversarial_batch_step(
        self,
        data: Mapping[str, Any],
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        include_orthogonality: bool,
    ) -> dict[str, float]:
        batch = self._prediction_batch(data, require_sensitive=True)
        self.sens_model.eval()
        sensitive_embedding = self.sens_model.get_sensitive_embedding(
            batch["sens"]
        ).detach()
        output = model(batch["ts"], batch["mask"], return_fused=True)
        fused_embedding = output["fused"]

        self.mine_net.train()
        mine_loss = mi_estimation(
            fused_embedding.detach(), sensitive_embedding, self.mine_net
        )
        self.optimizer_mine.zero_grad(set_to_none=True)
        mine_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.mine_net.parameters(), max_norm=1.0)
        self.optimizer_mine.step()

        self.mine_net.eval()
        classification = classification_loss(output["logits"], batch["label"])
        self.optimizer_mine.zero_grad(set_to_none=True)
        with _frozen(self.mine_net):
            representation_mi = -mi_estimation(
                fused_embedding, sensitive_embedding, self.mine_net
            )
        orthogonality = (
            orthogonality_loss(model)
            if include_orthogonality
            else fused_embedding.new_zeros(())
        )
        total = (
            classification
            + self.args.lamda * representation_mi
            + self.args.ortho_lamda * orthogonality
        )
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()
        self._set_fairness_models_eval()
        return {
            "loss": total.item(),
            "mine_loss": mine_loss.item(),
            "classification_loss": classification.item(),
            "orthogonality_loss": orthogonality.item(),
        }

    def train_lora_epoch(self) -> dict[str, float]:
        self._require_loader(self.train_dl, "training")
        if self.model_lora is None or self.optimizer_lora is None:
            raise RuntimeError("LoRA model must be built before training")
        self.model_lora.train()
        totals = {
            "loss": 0.0,
            "mine_loss": 0.0,
            "classification_loss": 0.0,
            "orthogonality_loss": 0.0,
        }
        count = 0
        for data in self.train_dl:
            values = self._adversarial_batch_step(
                data,
                model=self.model_lora,
                optimizer=self.optimizer_lora,
                include_orthogonality=True,
            )
            for name, value in values.items():
                totals[name] += value
            count += 1
        means = {
            name: self._mean(total, count, "training") for name, total in totals.items()
        }
        self.epochs_stats["loss lora train"].append(means["loss"])
        self.epochs_stats["mi loss lora train"].append(means["mine_loss"])
        self.epochs_stats["clf loss lora train"].append(means["classification_loss"])
        self.epochs_stats["ortho loss lora train"].append(means["orthogonality_loss"])
        return means

    def validate_lora(
        self,
        loader: Iterable[Mapping[str, Any]],
        test: bool = False,
        *,
        step_scheduler: bool = False,
        save_outputs: bool = False,
    ) -> dict[str, Any]:
        if self.model_lora is None:
            raise RuntimeError("LoRA model must be built before validation")
        self.model_lora.eval()
        self._set_fairness_models_eval()
        collected = self._collect_predictions(loader, self.model_lora, include_mi=True)
        if step_scheduler:
            if self.scheduler_lora is None:
                raise RuntimeError("LoRA scheduler has not been initialized")
            self.scheduler_lora.step(collected["loss"])
        print(
            f"val [{self.epoch} / {self.args.epochs}] validation loss: "
            f"{collected['loss']:.5f}, mi_loss: {collected['mi_loss']:.5f}, "
            f"clf_loss: {collected['classification_loss']:.5f}"
        )
        ret = self._prediction_metrics(collected, test=test)
        self.epochs_stats["auroc lora val"].append(ret["auroc_score"])
        self.epochs_stats["eod lora val"].append(ret["eod_score"])
        self.epochs_stats["loss lora val"].append(collected["loss"])
        self.epochs_stats["mi loss lora val"].append(collected["mi_loss"])
        self.epochs_stats["clf loss lora val"].append(collected["classification_loss"])
        if save_outputs:
            self._save_outputs(collected, embedding_name="embs_lora.npy")
        return ret

    def train_adv_epoch(self) -> dict[str, float]:
        self._require_loader(self.train_dl, "training")
        self.model.train()
        totals = {
            "loss": 0.0,
            "mine_loss": 0.0,
            "classification_loss": 0.0,
            "orthogonality_loss": 0.0,
        }
        count = 0
        for data in self.train_dl:
            values = self._adversarial_batch_step(
                data,
                model=self.model,
                optimizer=self.optimizer,
                include_orthogonality=False,
            )
            for name, value in values.items():
                totals[name] += value
            count += 1
        return {
            name: self._mean(total, count, "training") for name, total in totals.items()
        }

    def train_adv_model(self) -> nn.Module:
        print("Training adversarial model ...")
        return self._train_adversarial_stage(
            best_prefix="best",
            last_prefix="last",
        )

    def train_ft_model(self) -> nn.Module:
        print("Training adversarial fine-tuning stage ...")
        return self._train_adversarial_stage(
            best_prefix="best_ft",
            last_prefix="last_ft",
        )

    def _train_adversarial_stage(
        self,
        *,
        best_prefix: str,
        last_prefix: str,
    ) -> nn.Module:
        self.model.to(self.device)
        self.mine_net.to(self.device)
        self.sens_model.to(self.device)
        self.patience = 0
        best = self.best_adv_score if self.start_epoch > 0 else float("-inf")
        if self.start_epoch > 0 and self.checkpoint_path(best_prefix).is_file():
            best_checkpoint = torch.load(
                self.checkpoint_path(best_prefix),
                map_location="cpu",
                weights_only=True,
            )
            best = float(best_checkpoint.get("selection_score", best))
        self.best_adv_score = best
        for epoch in range(self.start_epoch, self.args.epochs):
            self.epoch = epoch
            self.train_adv_epoch()
            ret = self.validate(self.val_dl, step_scheduler=True)
            score = float(ret["auroc_score"])
            if score > best:
                best = score
                self.best_adv_score = score
                self.best_threshold = ret["threshold"]
                self.best_stats = ret
                self.save_checkpoint(best_prefix)
                self.print_and_write(ret, isbest=True)
                self.patience = 0
            else:
                self.print_and_write(ret, isbest=False)
                self.patience += 1
            self.save_checkpoint(last_prefix)
            if self.patience >= self.args.patience:
                print("Early stopping")
                break
        if self.best_stats is not None:
            self.print_and_write(
                self.best_stats, prefix="overall adversarial val epoch", isbest=True
            )
        return self.model

    def eval(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        checkpoint_prefix: str | None = None,
    ) -> dict[str, Any]:
        if not self.args.lora or self.args.ablation_type in {"ADV", "ADV_FT"}:
            return self.eval_initial_model(
                checkpoint_path=checkpoint_path,
                checkpoint_prefix=checkpoint_prefix,
            )
        return self.eval_lora_model(
            checkpoint_path=checkpoint_path,
            checkpoint_prefix=checkpoint_prefix,
        )

    def eval_initial_model(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        checkpoint_prefix: str | None = None,
    ) -> dict[str, Any]:
        prefix = checkpoint_prefix or (
            "best_ft" if self.args.ablation_type == "ADV_FT" else "best"
        )
        self.load_checkpoint(prefix, path=checkpoint_path)
        self.model.to(self.device)
        self.model.eval()
        print("validating ...")
        ret = self.validate(self.val_dl)
        self.best_threshold = ret["threshold"]
        self.print_and_write(
            ret,
            isbest=True,
            prefix=f"{self.args.model} val",
            filename="results_val.txt",
        )
        print("testing ...")
        ret = self.validate(self.test_dl, test=True, save_outputs=True)
        self.print_and_write(
            ret,
            isbest=True,
            prefix=f"{self.args.model} test",
            filename="results_test.txt",
        )
        return ret

    def eval_lora_model(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        checkpoint_prefix: str | None = None,
    ) -> dict[str, Any]:
        self._build_lora_model()
        self.load_checkpoint(checkpoint_prefix or "best_lora", path=checkpoint_path)
        self.model_lora.to(self.device)
        self.sens_model.to(self.device)
        self.mine_net.to(self.device)
        self.model_lora.eval()
        self._set_fairness_models_eval()
        print("validating ...")
        ret = self.validate_lora(self.val_dl)
        self.best_threshold = ret["threshold"]
        self.print_and_write(
            ret,
            isbest=True,
            prefix=f"{self.args.model} val",
            filename="results_lora_val.txt",
        )
        print("testing ...")
        ret = self.validate_lora(self.test_dl, test=True, save_outputs=True)
        self.print_and_write(
            ret,
            isbest=True,
            prefix=f"{self.args.model} test",
            filename="results_lora_test.txt",
        )
        return ret

    def _checkpoint_contract(self) -> dict[str, Any]:
        return {
            "model": "flame",
            "dataset": self.args.dataset,
            "task": self.args.task,
            "ablation_type": self.args.ablation_type,
            "hidden_dim": self.args.hidden_dim,
            "layers": self.args.layers,
            "seg_len": self.args.seg_len,
            "lora_r": self.args.lora_r,
            "lora_alpha": self.args.lora_alpha,
            "lora_dropout": self.args.lora_dropout,
        }

    def _validate_checkpoint_contract(self, checkpoint: Mapping[str, Any]) -> None:
        expected = self._checkpoint_contract()
        observed = checkpoint.get("contract")
        if observed is None:
            return
        mismatches = [
            f"{name}: checkpoint={observed.get(name)!r}, current={value!r}"
            for name, value in expected.items()
            if observed.get(name) != value
        ]
        if mismatches:
            raise ValueError(
                "FLAME checkpoint is incompatible with the current run ("
                + "; ".join(mismatches)
                + ")"
            )

    @staticmethod
    def _validate_checkpoint_stage(
        checkpoint: Mapping[str, Any], expected_prefix: str
    ) -> None:
        observed = checkpoint.get("stage")
        if observed is None:
            return
        expected_family = next(
            family for family in _CHECKPOINT_STAGE_FAMILIES if expected_prefix in family
        )
        if observed not in expected_family:
            raise ValueError(
                "FLAME checkpoint stage is incompatible with the requested operation "
                f"(checkpoint={observed!r}, requested={expected_prefix!r})"
            )

    def save_checkpoint(self, prefix: str = "best") -> Path:
        if prefix not in _BASE_PREFIXES | _LORA_PREFIXES | {"sens"}:
            raise ValueError(f"Unsupported FLAME checkpoint prefix: {prefix}")
        checkpoint: dict[str, Any] = {
            "format_version": 1,
            "stage": prefix,
            "epoch": self.epoch,
            "best_threshold": self.best_threshold,
            "contract": self._checkpoint_contract(),
        }
        if prefix in _LORA_PREFIXES:
            checkpoint["selection_score"] = self.best_auroc_lora
        elif prefix in {"best", "last"} and self.args.ablation_type != "ADV":
            checkpoint["selection_score"] = self.best_auroc
        elif prefix in {"best_ft", "last_ft"} or (
            prefix in {"best", "last"} and self.args.ablation_type == "ADV"
        ):
            checkpoint["selection_score"] = self.best_adv_score
        if prefix == "sens":
            checkpoint.update(
                model_state_dict=self.sens_model.state_dict(),
                optimizer_state_dict=self.optimizer_sens.state_dict(),
            )
        elif prefix in _LORA_PREFIXES:
            if (
                self.model_lora is None
                or self.optimizer_lora is None
                or self.scheduler_lora is None
            ):
                raise RuntimeError("LoRA model must be built before checkpointing")
            checkpoint.update(
                model_state_dict=self.model_lora.state_dict(),
                optimizer_state_dict=self.optimizer_lora.state_dict(),
                scheduler_state_dict=self.scheduler_lora.state_dict(),
                mine_state_dict=self.mine_net.state_dict(),
                mine_optimizer_state_dict=self.optimizer_mine.state_dict(),
                sensitive_state_dict=self.sens_model.state_dict(),
            )
        else:
            checkpoint.update(
                model_state_dict=self.model.state_dict(),
                optimizer_state_dict=self.optimizer.state_dict(),
                scheduler_state_dict=self.scheduler.state_dict(),
            )
            if prefix in {"best_ft", "last_ft"} or self.args.ablation_type == "ADV":
                checkpoint.update(
                    mine_state_dict=self.mine_net.state_dict(),
                    mine_optimizer_state_dict=self.optimizer_mine.state_dict(),
                    sensitive_state_dict=self.sens_model.state_dict(),
                )
        path = self.checkpoint_path(prefix)
        torch.save(checkpoint, path)
        print(f"saving {prefix} checkpoint at epoch {self.epoch}")
        return path

    def load_checkpoint(
        self,
        prefix: str = "best",
        *,
        path: str | Path | None = None,
        restore_optimizer: bool = False,
    ) -> Mapping[str, Any]:
        if prefix not in _BASE_PREFIXES | _LORA_PREFIXES | {"sens"}:
            raise ValueError(f"Unsupported FLAME checkpoint prefix: {prefix}")
        checkpoint_path = self.checkpoint_path(prefix) if path is None else Path(path)
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=True
        )
        self._validate_checkpoint_stage(checkpoint, prefix)
        self._validate_checkpoint_contract(checkpoint)
        requires_resume_state = restore_optimizer and prefix != "sens"
        if requires_resume_state and "optimizer_state_dict" not in checkpoint:
            raise ValueError(
                f"{prefix} checkpoint cannot resume training without optimizer state"
            )
        if requires_resume_state and "scheduler_state_dict" not in checkpoint:
            raise ValueError(
                f"{prefix} checkpoint cannot resume training without scheduler state"
            )
        if restore_optimizer and prefix in _LORA_PREFIXES:
            if "mine_optimizer_state_dict" not in checkpoint:
                raise ValueError(
                    f"{prefix} checkpoint cannot resume training without MINE "
                    "optimizer state"
                )
            if "mine_state_dict" not in checkpoint:
                raise ValueError(
                    f"{prefix} checkpoint cannot resume training without MINE state"
                )
            if "sensitive_state_dict" not in checkpoint:
                raise ValueError(
                    f"{prefix} checkpoint cannot resume training without sensitive "
                    "model state"
                )
        if restore_optimizer and self.args.ablation_type in {"ADV", "ADV_FT"}:
            if "mine_optimizer_state_dict" not in checkpoint:
                raise ValueError(
                    f"{prefix} checkpoint cannot resume training without MINE "
                    "optimizer state"
                )
            if "mine_state_dict" not in checkpoint:
                raise ValueError(
                    f"{prefix} checkpoint cannot resume training without MINE state"
                )
            if "sensitive_state_dict" not in checkpoint:
                raise ValueError(
                    f"{prefix} checkpoint cannot resume training without sensitive "
                    "model state"
                )
        if prefix == "sens":
            self.sens_model.load_state_dict(checkpoint["model_state_dict"])
            self._sensitive_state_restored = True
            if restore_optimizer and "optimizer_state_dict" in checkpoint:
                self.optimizer_sens.load_state_dict(checkpoint["optimizer_state_dict"])
        elif prefix in _LORA_PREFIXES:
            self._build_lora_model()
            assert self.model_lora is not None
            self.model_lora.load_state_dict(checkpoint["model_state_dict"])
            if "mine_state_dict" in checkpoint:
                self.mine_net.load_state_dict(checkpoint["mine_state_dict"])
                self._mine_state_restored = True
            if "sensitive_state_dict" in checkpoint:
                self.sens_model.load_state_dict(checkpoint["sensitive_state_dict"])
                self._sensitive_state_restored = True
            elif self.checkpoint_path("sens").is_file():
                sensitive = torch.load(
                    self.checkpoint_path("sens"),
                    map_location=self.device,
                    weights_only=True,
                )
                self.sens_model.load_state_dict(sensitive["model_state_dict"])
                self._sensitive_state_restored = True
            if restore_optimizer:
                assert self.optimizer_lora is not None
                if "optimizer_state_dict" in checkpoint:
                    self.optimizer_lora.load_state_dict(
                        checkpoint["optimizer_state_dict"]
                    )
                if "scheduler_state_dict" in checkpoint:
                    assert self.scheduler_lora is not None
                    self.scheduler_lora.load_state_dict(
                        checkpoint["scheduler_state_dict"]
                    )
                if "mine_optimizer_state_dict" in checkpoint:
                    self.optimizer_mine.load_state_dict(
                        checkpoint["mine_optimizer_state_dict"]
                    )
        else:
            self.model.load_state_dict(checkpoint["model_state_dict"])
            if "mine_state_dict" in checkpoint:
                self.mine_net.load_state_dict(checkpoint["mine_state_dict"])
                self._mine_state_restored = True
            if "sensitive_state_dict" in checkpoint:
                self.sens_model.load_state_dict(checkpoint["sensitive_state_dict"])
                self._sensitive_state_restored = True
            if restore_optimizer:
                if "optimizer_state_dict" in checkpoint:
                    self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                if "scheduler_state_dict" in checkpoint:
                    self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                if "mine_optimizer_state_dict" in checkpoint:
                    self.optimizer_mine.load_state_dict(
                        checkpoint["mine_optimizer_state_dict"]
                    )
        selection_score = checkpoint.get("selection_score")
        if selection_score is not None:
            if prefix in _LORA_PREFIXES:
                self.best_auroc_lora = float(selection_score)
            elif self.args.ablation_type in {"ADV", "ADV_FT"}:
                self.best_adv_score = float(selection_score)
            else:
                self.best_auroc = float(selection_score)
        self.epoch = int(checkpoint.get("epoch", self.epoch))
        restored_threshold = checkpoint.get("best_threshold", self.best_threshold)
        if isinstance(restored_threshold, (list, tuple)):
            self.best_threshold = tuple(float(value) for value in restored_threshold)
        else:
            self.best_threshold = float(restored_threshold)
        print(f"loaded {prefix} checkpoint from {checkpoint_path}")
        return checkpoint

    def _save_outputs(
        self, collected: Mapping[str, Any], *, embedding_name: str
    ) -> None:
        np.save(self.checkpoint_dir / "pred.npy", collected["predictions"])
        np.save(self.checkpoint_dir / "gt.npy", collected["targets"])
        np.save(self.checkpoint_dir / "sens.npy", collected["sensitive_codes"])
        np.save(self.checkpoint_dir / embedding_name, collected["embeddings"])

    def _prediction_metrics(
        self, collected: Mapping[str, Any], *, test: bool
    ) -> dict[str, Any]:
        return self.get_metric(
            collected["targets"],
            collected["predictions"],
            collected["sensitive_codes"],
            test=test,
        )

    @staticmethod
    def _mean(total: float, count: int, name: str) -> float:
        if count == 0:
            raise ValueError(f"{name} dataloader must contain at least one batch")
        return total / count
