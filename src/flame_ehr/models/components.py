"""Model-agnostic neural network components shared across methods."""

import torch
from torch import nn
from torch.nn import functional as F

from flame_ehr.data_contract import get_sensitive_attribute_order
from flame_ehr.models.specs import get_sensitive_dims


def _positive_dimension(value: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def classification_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """Convert binary or multi-label logits to the public prediction shape."""

    if logits.ndim < 2 or logits.shape[-1] < 2:
        raise ValueError(
            "logits must have shape [batch, classes] with at least 2 classes"
        )
    if logits.shape[-1] == 2:
        return F.softmax(logits, dim=-1)[..., 1]
    return torch.sigmoid(logits)


def classification_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Apply binary-class or multi-label loss from the logits width."""

    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError(
            "logits must have shape [batch, classes] with at least 2 classes"
        )
    if logits.shape[1] == 2:
        return F.cross_entropy(logits, labels.long())
    if tuple(labels.shape) != tuple(logits.shape):
        raise ValueError(
            f"multi-label targets must have shape {tuple(logits.shape)}, "
            f"got {tuple(labels.shape)}"
        )
    return F.binary_cross_entropy_with_logits(logits, labels.float())


class SensitiveAttributeEncoder(nn.Module):
    """Encode a concatenated one-hot sensitive vector into a latent vector."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.input_dim = _positive_dimension(input_dim, "input_dim")
        self.hidden_dim = _positive_dimension(hidden_dim, "hidden_dim")
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.ReLU(),
        )

    def forward(self, attributes: torch.Tensor) -> torch.Tensor:
        if attributes.ndim != 2 or attributes.shape[1] != self.input_dim:
            raise ValueError(
                "attributes must have shape "
                f"[batch, {self.input_dim}], got {tuple(attributes.shape)}"
            )
        return self.net(attributes)


class SensitiveAttributeDecoder(nn.Module):
    """Decode a latent vector into one classifier per sensitive attribute."""

    def __init__(self, dataset: str, hidden_dim: int):
        super().__init__()
        self.dataset = dataset
        self.hidden_dim = _positive_dimension(hidden_dim, "hidden_dim")
        self.group_names = get_sensitive_attribute_order(dataset)
        self.group_dims = get_sensitive_dims(dataset)
        if len(self.group_dims) != len(self.group_names):
            raise ValueError(
                f"{dataset} defines {len(self.group_dims)} sensitive groups; "
                f"expected {len(self.group_names)}"
            )

        self.net = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.ReLU(),
        )
        self.head_names = tuple(f"{name}_cls" for name in self.group_names)
        for head_name, output_dim in zip(self.head_names, self.group_dims):
            setattr(self, head_name, nn.Linear(self.hidden_dim, output_dim))

    def forward(self, embedding: torch.Tensor) -> dict[str, list[torch.Tensor]]:
        if embedding.ndim != 2 or embedding.shape[1] != self.hidden_dim:
            raise ValueError(
                "embedding must have shape "
                f"[batch, {self.hidden_dim}], got {tuple(embedding.shape)}"
            )
        hidden = self.net(embedding)
        logits = [getattr(self, name)(hidden) for name in self.head_names]
        return {
            "logits": logits,
            "pred": [F.softmax(group_logits, dim=1) for group_logits in logits],
        }
