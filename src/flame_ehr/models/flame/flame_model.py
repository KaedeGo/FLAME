"""FLAME prediction models and supported architectural ablations."""

from types import MappingProxyType
from typing import Any, NotRequired, TypedDict

import torch
from torch import nn

from flame_ehr.models.components import (
    SensitiveAttributeDecoder,
    SensitiveAttributeEncoder,
    classification_probabilities,
)
from flame_ehr.models.flame.modules import (
    CrossAttentionFusion,
    MissingnessMaskEncoder,
    TemporalTransformerEncoder,
    TimeSeriesEncoder,
)
from flame_ehr.models.specs import (
    get_feature_dim,
    get_sensitive_dim,
    get_task_output_dim,
    get_task_sequence_length,
)


class FLAMEOutput(TypedDict):
    """Public prediction contract returned by every FLAME architecture."""

    logits: torch.Tensor
    pred: torch.Tensor
    fused: NotRequired[torch.Tensor]


def _positive_int(value: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_attention_width(hidden_dim: int, num_heads: int, component: str) -> None:
    if hidden_dim % num_heads:
        raise ValueError(
            f"hidden_dim ({hidden_dim}) must be divisible by {num_heads} "
            f"for {component}"
        )


class SensitiveAttributeModel(nn.Module):
    """Autoencoder used to learn one shared sensitive-attribute embedding."""

    def __init__(self, args: Any, hidden_dim: int | None = None):
        super().__init__()
        self.args = args
        resolved_hidden_dim = (
            getattr(args, "hidden_dim", None) if hidden_dim is None else hidden_dim
        )
        self.hidden_dim = _positive_int(resolved_hidden_dim, "hidden_dim")
        self.n_sens = get_sensitive_dim(args.dataset)
        self.encoder = SensitiveAttributeEncoder(self.n_sens, self.hidden_dim)
        self.decoder = SensitiveAttributeDecoder(args.dataset, self.hidden_dim)

    def forward(self, attributes: torch.Tensor) -> dict[str, list[torch.Tensor]]:
        return self.decoder(self.get_sensitive_embedding(attributes))

    def get_sensitive_embedding(self, attributes: torch.Tensor) -> torch.Tensor:
        return self.encoder(attributes)


# Retain the published training-code name while exposing a descriptive class.
SENS = SensitiveAttributeModel


class MutualInformationEstimator(nn.Module):
    """Neural estimator used by FLAME's adversarial fine-tuning objective."""

    def __init__(
        self,
        x_dim: int,
        y_dim: int,
        hidden_size: int = 512,
        proj_size: int = 256,
    ):
        super().__init__()
        self.x_dim = _positive_int(x_dim, "x_dim")
        self.y_dim = _positive_int(y_dim, "y_dim")
        hidden_size = _positive_int(hidden_size, "hidden_size")
        proj_size = _positive_int(proj_size, "proj_size")
        self.x_proj = nn.Sequential(
            nn.Linear(self.x_dim, proj_size),
            nn.LayerNorm(proj_size),
            nn.ReLU(),
        )
        self.y_proj = nn.Sequential(
            nn.Linear(self.y_dim, proj_size),
            nn.LayerNorm(proj_size),
            nn.ReLU(),
        )
        self.net = nn.Sequential(
            nn.Linear(proj_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.x_dim:
            raise ValueError(
                f"x must have shape [batch, {self.x_dim}], got {tuple(x.shape)}"
            )
        if y.ndim != 2 or y.shape[1] != self.y_dim:
            raise ValueError(
                f"y must have shape [batch, {self.y_dim}], got {tuple(y.shape)}"
            )
        if x.shape[0] != y.shape[0]:
            raise ValueError("x and y must have the same batch size")
        if x.device != y.device:
            raise ValueError("x and y must be on the same device")
        return self.net(torch.cat([self.x_proj(x), self.y_proj(y)], dim=1))


# Retain the published training-code name while exposing a descriptive class.
MINE = MutualInformationEstimator


class _FLAMEModel(nn.Module):
    """Shared input, embedding and output contract for FLAME architectures."""

    architecture = "None"

    def __init__(
        self,
        args: Any,
        hidden_dim: int | None = None,
        n_classes: int | None = None,
    ):
        super().__init__()
        self.args = args
        resolved_hidden_dim = (
            getattr(args, "hidden_dim", None) if hidden_dim is None else hidden_dim
        )
        self.hidden_dim = _positive_int(resolved_hidden_dim, "hidden_dim")
        resolved_classes = (
            get_task_output_dim(args.task) if n_classes is None else n_classes
        )
        self.n_classes = _positive_int(resolved_classes, "n_classes")
        if self.n_classes < 2:
            raise ValueError("n_classes must be greater than one")

        self.n_sens = get_sensitive_dim(args.dataset)
        self.feat_dim = get_feature_dim(args.dataset)
        self.seq_len = get_task_sequence_length(args.task, args.dataset)
        self.requested_ablation = self.architecture

    def _label_predictor(self) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.n_classes),
        )

    def _structured_time_series_encoder(self) -> TimeSeriesEncoder:
        return TimeSeriesEncoder(
            seq_len=self.seq_len,
            seg_len=self.args.seg_len,
            feat_dim=self.feat_dim,
            vit_dim=self.hidden_dim,
            vit_depth=self.args.layers,
            dropout=self.args.dropout,
        )

    def _missingness_mask_encoder(self) -> MissingnessMaskEncoder:
        return MissingnessMaskEncoder(
            seq_len=self.seq_len,
            feat_dim=self.feat_dim,
            embed_dim=self.hidden_dim,
            num_layers=self.args.layers,
            dropout=self.args.dropout,
        )

    def _validate_inputs(
        self,
        ts: torch.Tensor,
        mask: torch.Tensor,
        return_fused: bool,
    ) -> None:
        if not isinstance(return_fused, bool):
            raise TypeError("return_fused must be a boolean")
        expected = (self.seq_len, self.feat_dim)
        for name, tensor in (("ts", ts), ("mask", mask)):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if tensor.ndim != 3 or tuple(tensor.shape[1:]) != expected:
                raise ValueError(
                    f"{name} must have shape [batch, {self.seq_len}, "
                    f"{self.feat_dim}], got {tuple(tensor.shape)}"
                )
            if not tensor.is_floating_point():
                raise TypeError(f"{name} must be a floating-point tensor")
        if ts.shape[0] != mask.shape[0]:
            raise ValueError("ts and mask must have the same batch size")
        if ts.device != mask.device:
            raise ValueError("ts and mask must be on the same device")

    def encode(self, ts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return one fixed-width patient embedding for a validated batch."""

        raise NotImplementedError

    def forward(
        self,
        ts: torch.Tensor,
        mask: torch.Tensor,
        return_fused: bool = True,
    ) -> FLAMEOutput:
        self._validate_inputs(ts, mask, return_fused)
        fused = self.encode(ts, mask)
        expected_embedding_shape = (ts.shape[0], self.hidden_dim)
        if tuple(fused.shape) != expected_embedding_shape:
            raise RuntimeError(
                f"{type(self).__name__}.encode returned {tuple(fused.shape)}; "
                f"expected {expected_embedding_shape}"
            )
        logits = self.label_predictor(fused)
        output: FLAMEOutput = {
            "logits": logits,
            "pred": classification_probabilities(logits),
        }
        if return_fused:
            output["fused"] = fused
        return output


class FLAME(_FLAMEModel):
    """Full FLAME model: structured time and mask encoders with fusion."""

    def __init__(self, args: Any, hidden_dim=None, n_classes=None):
        super().__init__(args, hidden_dim, n_classes)
        _require_attention_width(self.hidden_dim, 8, "FLAME cross-attention fusion")
        self.ts_encoder = self._structured_time_series_encoder()
        self.mask_encoder = self._missingness_mask_encoder()
        self.fusion = CrossAttentionFusion(
            in_ts_size=self.hidden_dim,
            in_mask_size=self.hidden_dim,
            shared_emb_dim=self.hidden_dim,
            dropout=self.args.dropout,
        )
        self.label_predictor = self._label_predictor()

    def encode(self, ts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.fusion(self.ts_encoder(ts), self.mask_encoder(mask))


class FLAME_STE(_FLAMEModel):
    """Plain temporal Transformer plus mask encoder and attention fusion."""

    architecture = "STE"

    def __init__(self, args: Any, hidden_dim=None, n_classes=None):
        super().__init__(args, hidden_dim, n_classes)
        _require_attention_width(
            self.hidden_dim, 8, "temporal Transformer and cross-attention fusion"
        )
        self.ts_encoder = TemporalTransformerEncoder(
            input_dim=self.feat_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.args.layers,
            dropout=self.args.dropout,
        )
        self.mask_encoder = self._missingness_mask_encoder()
        self.fusion = CrossAttentionFusion(
            in_ts_size=self.hidden_dim,
            in_mask_size=self.hidden_dim,
            shared_emb_dim=self.hidden_dim,
            dropout=self.args.dropout,
        )
        self.label_predictor = self._label_predictor()

    def encode(self, ts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.fusion(self.ts_encoder(ts), self.mask_encoder(mask))


class FLAME_TF(_FLAMEModel):
    """Plain temporal Transformer without the missingness branch."""

    architecture = "TF"

    def __init__(self, args: Any, hidden_dim=None, n_classes=None):
        super().__init__(args, hidden_dim, n_classes)
        _require_attention_width(self.hidden_dim, 8, "temporal Transformer")
        self.ts_encoder = TemporalTransformerEncoder(
            input_dim=self.feat_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.args.layers,
            dropout=self.args.dropout,
        )
        self.label_predictor = self._label_predictor()

    def encode(self, ts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        del mask
        return self.ts_encoder(ts).mean(dim=1)


class FLAME_MASK(_FLAMEModel):
    """Missingness-mask encoder without a time-series value branch."""

    architecture = "MASK"

    def __init__(self, args: Any, hidden_dim=None, n_classes=None):
        super().__init__(args, hidden_dim, n_classes)
        _require_attention_width(self.hidden_dim, 4, "missingness-mask encoder")
        self.mask_encoder = self._missingness_mask_encoder()
        self.label_predictor = self._label_predictor()

    def encode(self, ts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        del ts
        return self.mask_encoder(mask).mean(dim=1)


class FLAME_MIE(_FLAMEModel):
    """Structured time-series encoder without a missingness branch."""

    architecture = "MIE"

    def __init__(self, args: Any, hidden_dim=None, n_classes=None):
        super().__init__(args, hidden_dim, n_classes)
        self.ts_encoder = self._structured_time_series_encoder()
        self.label_predictor = self._label_predictor()

    def encode(self, ts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        del mask
        return self.ts_encoder(ts).mean(dim=1)


class FLAME_MPF(_FLAMEModel):
    """Structured value and mask encoders combined by concatenation."""

    architecture = "MPF"

    def __init__(self, args: Any, hidden_dim=None, n_classes=None):
        super().__init__(args, hidden_dim, n_classes)
        _require_attention_width(self.hidden_dim, 4, "missingness-mask encoder")
        self.ts_encoder = self._structured_time_series_encoder()
        self.mask_encoder = self._missingness_mask_encoder()
        self.proj = nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        self.label_predictor = self._label_predictor()

    def encode(self, ts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        ts_embedding = self.ts_encoder(ts).mean(dim=1)
        mask_embedding = self.mask_encoder(mask).mean(dim=1)
        return self.proj(torch.cat([ts_embedding, mask_embedding], dim=1))


class FLAME_CONCAT(_FLAMEModel):
    """Concatenate raw values and mask channels before one Transformer."""

    architecture = "Concat"

    def __init__(self, args: Any, hidden_dim=None, n_classes=None):
        super().__init__(args, hidden_dim, n_classes)
        _require_attention_width(self.hidden_dim, 8, "temporal Transformer")
        self.ts_encoder = TemporalTransformerEncoder(
            input_dim=self.feat_dim * 2,
            hidden_dim=self.hidden_dim,
            num_layers=self.args.layers,
            dropout=self.args.dropout,
        )
        self.label_predictor = self._label_predictor()

    def encode(self, ts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([ts, mask], dim=-1)
        return self.ts_encoder(combined).mean(dim=1)


class FLAME_ZERO(_FLAMEModel):
    """Structured encoder applied to zero-imputed values only."""

    architecture = "ZERO"

    def __init__(self, args: Any, hidden_dim=None, n_classes=None):
        super().__init__(args, hidden_dim, n_classes)
        self.ts_encoder = self._structured_time_series_encoder()
        self.label_predictor = self._label_predictor()

    def encode(self, ts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        del mask
        return self.ts_encoder(ts).mean(dim=1)


_FLAME_ARCHITECTURE_CLASSES = {
    "None": FLAME,
    "TF": FLAME_TF,
    "MASK": FLAME_MASK,
    "STE": FLAME_STE,
    "MIE": FLAME_MIE,
    "MPF": FLAME_MPF,
    "Concat": FLAME_CONCAT,
    "ZERO": FLAME_ZERO,
}

# Read-only public registry. ADV and ADV_FT alter training, not architecture.
FLAME_ARCHITECTURES = MappingProxyType(_FLAME_ARCHITECTURE_CLASSES)
FLAME_TRAINING_ABLATIONS = ("ADV_FT", "ADV")
FLAME_ABLATION_TYPES = tuple(FLAME_ARCHITECTURES) + FLAME_TRAINING_ABLATIONS


def get_flame_model_class(ablation_type: str | None) -> type[_FLAMEModel]:
    """Resolve an architecture class from a CLI ablation value."""

    normalized = "None" if ablation_type is None else ablation_type
    if not isinstance(normalized, str):
        raise TypeError("ablation_type must be a string or None")
    if normalized in FLAME_TRAINING_ABLATIONS:
        normalized = "None"
    try:
        return FLAME_ARCHITECTURES[normalized]
    except KeyError as error:
        supported = ", ".join(FLAME_ABLATION_TYPES)
        raise ValueError(
            f"Unsupported FLAME ablation {ablation_type!r}; expected one of: "
            f"{supported}"
        ) from error


def build_flame_model(
    args: Any,
    *,
    ablation_type: str | None = None,
    hidden_dim: int | None = None,
    n_classes: int | None = None,
) -> _FLAMEModel:
    """Build the FLAME architecture selected by arguments or an override."""

    requested = (
        getattr(args, "ablation_type", "None")
        if ablation_type is None
        else ablation_type
    )
    if requested is None:
        requested = "None"
    model_type = get_flame_model_class(requested)
    model = model_type(args, hidden_dim=hidden_dim, n_classes=n_classes)
    model.requested_ablation = requested
    return model
