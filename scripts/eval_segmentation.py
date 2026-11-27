from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
from torchmetrics.classification import MulticlassAveragePrecision
from tqdm import tqdm

from gauda.factories.data import build_data, task_num_classes
from gauda.factories.models import build_phiseg
from gauda.utils.checkpoint import load_checkpoint
from gauda.utils.phiseg import (
    classwise_dice,
    classwise_uncertainty,
    stochastic_predictions,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a PHiSeg checkpoint on its SDS_Playground test split"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--uncertainty-samples", type=int)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--ap-thresholds", type=int, default=100)
    parser.add_argument("--output", default="evaluation/segmentation")
    return parser.parse_args()


def _safe_mean(values: torch.Tensor) -> float:
    finite = torch.isfinite(values)
    return values[finite].mean().item() if finite.any() else 0.0


@torch.no_grad()
def evaluate(args):
    checkpoint = load_checkpoint(args.checkpoint, args.device)
    config = checkpoint["config"]
    data_config = deepcopy(config["data"])
    data_config["root"] = args.data
    training = deepcopy(config["training"])
    training["strategy"] = "default"
    training["augmentation"] = False
    training["loader"].update({
        "batch_size": args.batch_size,
        "validation_batch_size": args.batch_size,
        "workers": args.workers,
    })
    data = build_data(data_config, training)
    num_classes = task_num_classes(data.test_dataset)
    model = build_phiseg(
        config["model"],
        (3, *data_config["image_size"]),
        num_classes,
        args.device,
        data.test_dataset.ignore_index,
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()

    ignore_index = data.test_dataset.ignore_index
    uncertainty_samples = args.uncertainty_samples or config.get("gauda", {}).get(
        "uncertainty_samples", 10
    )
    average_precision = MulticlassAveragePrecision(
        num_classes=num_classes,
        average=None,
        thresholds=args.ap_thresholds,
        ignore_index=ignore_index,
    ).to(args.device)
    intersections = torch.zeros(num_classes, device=args.device)
    prediction_sizes = torch.zeros_like(intersections)
    target_sizes = torch.zeros_like(intersections)
    unions = torch.zeros_like(intersections)
    uncertainty_sums = torch.zeros_like(intersections)
    uncertainty_counts = torch.zeros_like(intersections)

    for batch_index, (images, masks, _, _) in enumerate(
        tqdm(data.test_loader, desc="PHiSeg evaluation")
    ):
        if args.max_batches is not None and batch_index >= args.max_batches:
            break
        images, masks = images.to(args.device), masks.to(args.device)
        predictions = stochastic_predictions(model, images, uncertainty_samples)
        probabilities = predictions.mean(dim=0)
        integer_predictions = probabilities.argmax(dim=1)
        average_precision.update(probabilities, masks)
        valid = torch.ones_like(masks, dtype=torch.bool)
        if ignore_index is not None:
            valid = masks != ignore_index
        for class_id in range(num_classes):
            predicted = (integer_predictions == class_id) & valid
            target = (masks == class_id) & valid
            intersections[class_id] += (predicted & target).sum()
            prediction_sizes[class_id] += predicted.sum()
            target_sizes[class_id] += target.sum()
            unions[class_id] += (predicted | target).sum()
        sums, counts = classwise_uncertainty(predictions)
        uncertainty_sums += sums
        uncertainty_counts += counts

    dice = classwise_dice(intersections, prediction_sizes, target_sizes)
    iou = intersections / unions.clamp_min(1)
    ap = average_precision.compute()
    uncertainty = uncertainty_sums / uncertainty_counts.clamp_min(1)
    uncertainty[uncertainty_counts == 0] = torch.nan
    names = data.test_dataset.get_class_names()
    if len(names) != num_classes:
        names = [str(index) for index in range(num_classes)]

    per_class = []
    for index, name in enumerate(names):
        per_class.append({
            "id": index,
            "name": name,
            "dice": dice[index].item() if torch.isfinite(dice[index]) else None,
            "iou": iou[index].item(),
            "average_precision": (
                ap[index].item() if torch.isfinite(ap[index]) else None
            ),
            "uncertainty": (
                uncertainty[index].item()
                if torch.isfinite(uncertainty[index])
                else None
            ),
            "uncertainty_pixels": int(uncertainty_counts[index].item()),
        })
    metrics = {
        "uncertainty_samples": uncertainty_samples,
        "mean_dice": _safe_mean(dice),
        "mean_iou": _safe_mean(iou),
        "mean_average_precision": _safe_mean(ap),
        "mean_uncertainty": _safe_mean(uncertainty),
        "per_class": per_class,
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, allow_nan=False)
    print(json.dumps(metrics, indent=2))


def main():
    evaluate(parse_args())


if __name__ == "__main__":
    main()
