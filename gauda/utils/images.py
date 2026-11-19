from __future__ import annotations

import torch


def normalize(images: torch.Tensor, normalization: list[float]) -> torch.Tensor:
    mean, std = normalization
    return (images - mean) / std


def denormalize(images: torch.Tensor, normalization: list[float]) -> torch.Tensor:
    mean, std = normalization
    return images * std + mean


def integer_to_onehot(
    masks: torch.Tensor,
    num_classes: int,
    ignore_index: int | None,
) -> torch.Tensor:
    if masks.ndim == 4:
        masks = masks.squeeze(1)
    output = torch.zeros(
        masks.shape[0], num_classes, *masks.shape[-2:],
        device=masks.device, dtype=torch.float32,
    )
    if ignore_index is None:
        return output.scatter_(1, masks.unsqueeze(1), 1.0)
    valid = masks != ignore_index
    labels = masks.masked_fill(~valid, 0)
    output.scatter_(1, labels.unsqueeze(1), valid.unsqueeze(1).float())
    output[:, -1] = (~valid).float()
    return output


def onehot_to_integer(probabilities: torch.Tensor, ignore_index: int | None) -> torch.Tensor:
    masks = probabilities.argmax(dim=1)
    if ignore_index is not None:
        masks = masks.clone()
        masks[masks == probabilities.shape[1] - 1] = ignore_index
    return masks

