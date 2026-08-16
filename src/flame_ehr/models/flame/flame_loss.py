"""Losses used by FLAME's adversarial low-rank adaptation stage."""

import torch
from torch.nn import functional as F


def mi_estimation(
    x: torch.Tensor,
    y: torch.Tensor,
    mine_net: torch.nn.Module,
) -> torch.Tensor:
    """Return the negative Donsker-Varadhan mutual-information estimate.

    Minimizing this value trains ``mine_net`` to maximize its MI estimate.  A
    representation model can minimize the estimated MI by negating the result.
    ``logsumexp`` keeps the marginal term finite for large estimator outputs.
    """

    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x and y must both have shape [batch, features]")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same batch size")
    if x.shape[0] == 0:
        raise ValueError("mutual-information estimation requires a non-empty batch")
    if x.device != y.device:
        raise ValueError("x and y must be on the same device")

    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)

    joint = mine_net(x, y).mean()
    permutation = torch.randperm(y.shape[0], device=y.device)
    marginal_scores = mine_net(x, y[permutation]).reshape(-1)
    log_marginal = torch.logsumexp(marginal_scores, dim=0) - torch.log(
        marginal_scores.new_tensor(marginal_scores.numel())
    )
    return -(joint - log_marginal)


def orthogonality_loss(model: torch.nn.Module) -> torch.Tensor:
    """Penalize correlations between the learned rows of every LoRA A matrix."""

    penalties = []
    fallback = None
    for name, parameter in model.named_parameters():
        if fallback is None:
            fallback = parameter
        if "lora_A" not in name:
            continue
        if parameter.ndim != 2:
            raise ValueError(
                f"LoRA A parameter {name!r} must be a matrix, got "
                f"{tuple(parameter.shape)}"
            )
        gram = parameter @ parameter.transpose(0, 1)
        identity = torch.eye(
            gram.shape[0], device=parameter.device, dtype=parameter.dtype
        )
        penalties.append(F.mse_loss(gram, identity))

    if penalties:
        return torch.stack(penalties).sum()
    if fallback is not None:
        return fallback.new_zeros(())
    return torch.zeros(())
