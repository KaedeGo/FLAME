"""LoRA target discovery for FLAME attention implementations."""

from torch import nn


def discover_lora_target_modules(model: nn.Module) -> list[str]:
    """Return real attention modules that PEFT can wrap with LoRA.

    FLAME uses both a custom attention implementation, whose joint projection
    is named ``to_qkv``, and PyTorch ``MultiheadAttention`` layers.  Walking the
    instantiated model keeps the target list aligned with its actual depth and
    selected ablation.
    """

    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")

    targets = []
    for name, module in model.named_modules():
        if not name:
            continue
        if isinstance(module, nn.MultiheadAttention):
            targets.append(name)
        elif isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] == "to_qkv":
            targets.append(name)

    if not targets:
        raise ValueError(
            "No LoRA-compatible attention modules were found in "
            f"{type(model).__name__}"
        )
    return targets
