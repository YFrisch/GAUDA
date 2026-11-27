from __future__ import annotations

import torch
import torch.nn.functional as F


def convert_batch_to_onehot(
    labels: torch.Tensor,
    num_classes: int,
    ignore_index: int | None = None,
) -> torch.Tensor:
    """Convert ``(N, 1, H, W)`` or ``(N, H, W)`` labels to one-hot masks."""
    if labels.ndim == 4:
        labels = labels.squeeze(1)
    labels = labels.long()
    valid = torch.ones_like(labels, dtype=torch.bool)
    if ignore_index is not None:
        valid = labels != ignore_index
        labels = labels.masked_fill(~valid, 0)
    onehot = F.one_hot(labels, num_classes=num_classes).permute(0, 3, 1, 2)
    return onehot * valid.unsqueeze(1)


def classwise_dice(
    intersections: torch.Tensor,
    prediction_sizes: torch.Tensor,
    target_sizes: torch.Tensor,
) -> torch.Tensor:
    """Calculate Dice per class, leaving unsupported classes undefined.

    A class absent from both predictions and targets has no measurable Dice
    score. Returning NaN lets callers exclude it with ``torch.nanmean`` rather
    than treating the class as either perfectly or incorrectly segmented.
    """
    support = prediction_sizes + target_sizes
    dtype = (
        intersections.dtype if intersections.is_floating_point() else torch.float32
    )
    dice = torch.full(
        intersections.shape,
        torch.nan,
        dtype=dtype,
        device=intersections.device,
    )
    present = support > 0
    dice[present] = (
        2 * intersections[present].to(dtype) / support[present].to(dtype)
    )
    return dice


def stochastic_predictions(model, images: torch.Tensor, samples: int) -> torch.Tensor:
    """Draw independent PHiSeg prior predictions as ``(S, N, K, H, W)``."""
    if samples < 2:
        raise ValueError("Epistemic uncertainty requires at least two predictions")
    predictions = []
    for _ in range(samples):
        logits = model.predict(images)
        predictions.append(torch.softmax(logits, dim=1))
    return torch.stack(predictions, dim=0)


def classwise_uncertainty(
    predictions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Eq. 8 uncertainty sums and pixel counts for one batch.

    Args:
        predictions: Probability predictions with shape ``(S, N, K, H, W)``.
    """
    if predictions.shape[0] < 2:
        raise ValueError("Epistemic uncertainty requires at least two predictions")
    mean_prediction = predictions.mean(dim=0)
    predicted_classes = mean_prediction.argmax(dim=1)
    variance = predictions.var(dim=0, unbiased=True)
    num_classes = predictions.shape[2]
    sums = predictions.new_zeros(num_classes)
    counts = predictions.new_zeros(num_classes)
    for class_id in range(num_classes):
        pixels = predicted_classes == class_id
        counts[class_id] = pixels.sum()
        if pixels.any():
            sums[class_id] = variance[:, class_id][pixels].sum()
    return sums, counts
