from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
from PIL import Image
from torchmetrics.image import FrechetInceptionDistance, KernelInceptionDistance
from torchvision.utils import save_image
from tqdm import tqdm

from gauda.factories.data import build_data, task_num_classes
from gauda.factories.models import build_vqgan
from gauda.generator import JointLDMGenerator
from gauda.utils.checkpoint import load_checkpoint
from gauda.utils.images import denormalize, integer_to_onehot, onehot_to_integer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate GAUDA VQ-GAN reconstructions or joint-LDM samples"
    )
    subparsers = parser.add_subparsers(dest="task", required=True)

    reconstruction = subparsers.add_parser("vqgan", help="Evaluate a VQ-GAN")
    reconstruction.add_argument("--checkpoint", required=True)
    reconstruction.add_argument("--data", required=True)
    reconstruction.add_argument("--device", default="cuda:0")
    reconstruction.add_argument("--batch-size", type=int, default=16)
    reconstruction.add_argument("--workers", type=int, default=4)
    reconstruction.add_argument("--max-batches", type=int)
    reconstruction.add_argument("--export", type=int, default=16)
    reconstruction.add_argument("--output", default="evaluation/vqgan")

    generation = subparsers.add_parser("ldm", help="Evaluate a joint LDM")
    generation.add_argument("--checkpoint", required=True)
    generation.add_argument("--data", required=True)
    generation.add_argument("--device", default="cuda:0")
    generation.add_argument("--batch-size", type=int, default=16)
    generation.add_argument("--workers", type=int, default=4)
    generation.add_argument("--samples", type=int, default=1000)
    generation.add_argument("--kid-subset-size", type=int, default=100)
    generation.add_argument("--guidance-scale", type=float)
    generation.add_argument("--output", default="evaluation/ldm")
    return parser.parse_args()


def _data_from_checkpoint(checkpoint, root, batch_size, workers):
    data_config = deepcopy(checkpoint["config"]["data"])
    data_config["root"] = root
    training = deepcopy(checkpoint["config"]["training"])
    training["strategy"] = "default"
    training["augmentation"] = False
    training["loader"].update({
        "batch_size": batch_size,
        "validation_batch_size": batch_size,
        "workers": workers,
    })
    return build_data(data_config, training)


def _write_json(values: dict, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(values, handle, indent=2, allow_nan=False)


def _save_mask(mask: torch.Tensor, path: Path):
    array = mask.detach().to(torch.uint8).cpu().numpy()
    Image.fromarray(array).save(path)


@torch.no_grad()
def evaluate_vqgan(args):
    checkpoint = load_checkpoint(args.checkpoint, args.device)
    data = _data_from_checkpoint(
        checkpoint, args.data, args.batch_size, args.workers
    )
    config = checkpoint["config"]
    mask_model = config["trainer"] == "mask_vqgan"
    channels = data.test_dataset.num_classes if mask_model else 3
    model, _ = build_vqgan(
        config["model"],
        (channels, *config["data"]["image_size"]),
        args.device,
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()

    output = Path(args.output)
    samples = output / "reconstructions"
    samples.mkdir(parents=True, exist_ok=True)
    exported = 0

    if mask_model:
        num_classes = task_num_classes(data.test_dataset)
        intersections = torch.zeros(num_classes, device=args.device)
        unions = torch.zeros_like(intersections)
        correct = total = 0
    else:
        squared_error = 0.0
        absolute_error = 0.0
        elements = 0

    for batch_index, (images, masks, names, _) in enumerate(
        tqdm(data.test_loader, desc="VQ-GAN reconstruction")
    ):
        if args.max_batches is not None and batch_index >= args.max_batches:
            break
        images, masks = images.to(args.device), masks.to(args.device)
        if mask_model:
            inputs = integer_to_onehot(
                masks, data.test_dataset.num_classes, data.test_dataset.ignore_index
            )
        else:
            inputs = images
        raw_reconstruction, _ = model(inputs)

        if mask_model:
            probabilities = 0.5 * (torch.tanh(raw_reconstruction) + 1.0)
            predictions = onehot_to_integer(
                probabilities, data.test_dataset.ignore_index
            )
            valid = torch.ones_like(masks, dtype=torch.bool)
            if data.test_dataset.ignore_index is not None:
                valid = masks != data.test_dataset.ignore_index
            correct += ((predictions == masks) & valid).sum().item()
            total += valid.sum().item()
            for class_id in range(num_classes):
                predicted = (predictions == class_id) & valid
                target = (masks == class_id) & valid
                intersections[class_id] += (predicted & target).sum()
                unions[class_id] += (predicted | target).sum()
            for index in range(min(images.shape[0], args.export - exported)):
                stem = Path(names[index]).stem
                _save_mask(masks[index], samples / f"{stem}_target.png")
                _save_mask(predictions[index], samples / f"{stem}_reconstruction.png")
                exported += 1
        else:
            reconstruction = torch.sigmoid(raw_reconstruction)
            target = denormalize(images, config["data"]["normalization"]).clamp(0, 1)
            difference = reconstruction - target
            squared_error += difference.square().sum().item()
            absolute_error += difference.abs().sum().item()
            elements += difference.numel()
            for index in range(min(images.shape[0], args.export - exported)):
                stem = Path(names[index]).stem
                save_image(target[index], samples / f"{stem}_target.png")
                save_image(
                    reconstruction[index], samples / f"{stem}_reconstruction.png"
                )
                exported += 1

    if mask_model:
        iou = intersections / unions.clamp_min(1)
        metrics = {
            "pixel_accuracy": correct / max(total, 1),
            "mean_iou": iou.mean().item(),
            "per_class_iou": iou.cpu().tolist(),
        }
    else:
        metrics = {
            "mse": squared_error / max(elements, 1),
            "mae": absolute_error / max(elements, 1),
        }
    _write_json(metrics, output)
    print(json.dumps(metrics, indent=2))


@torch.no_grad()
def evaluate_ldm(args):
    if args.samples < 2:
        raise ValueError("FID/KID evaluation requires at least two samples")
    checkpoint = load_checkpoint(args.checkpoint, args.device)
    data = _data_from_checkpoint(
        checkpoint, args.data, args.batch_size, args.workers
    )
    generator = JointLDMGenerator(args.checkpoint, args.device)
    guidance_scale = (
        args.guidance_scale
        if args.guidance_scale is not None
        else checkpoint["config"]["diffusion"].get("guidance_scale", 3.0)
    )
    subset_size = min(args.kid_subset_size, args.samples)
    kid = KernelInceptionDistance(
        subset_size=subset_size, normalize=True
    ).to(args.device)
    fid = FrechetInceptionDistance(normalize=True).to(args.device)

    output = Path(args.output)
    pairs = output / "pairs"
    pairs.mkdir(parents=True, exist_ok=True)
    generated = 0
    iterator = iter(data.test_loader)
    progress = tqdm(total=args.samples, desc="Joint-LDM generation")
    while generated < args.samples:
        try:
            real_images, _, _, labels = next(iterator)
        except StopIteration:
            iterator = iter(data.test_loader)
            real_images, _, _, labels = next(iterator)
        count = min(real_images.shape[0], args.samples - generated)
        real_images = real_images[:count].to(args.device)
        labels = labels[:count].to(args.device)
        images, masks = generator.sample(labels, guidance_scale)
        real_images = denormalize(
            real_images, checkpoint["config"]["data"]["normalization"]
        ).clamp(0, 1)
        fid.update(real_images, real=True)
        fid.update(images, real=False)
        kid.update(real_images, real=True)
        kid.update(images, real=False)
        for index in range(count):
            sample_id = generated + index
            save_image(images[index], pairs / f"{sample_id:06d}_image.png")
            _save_mask(masks[index], pairs / f"{sample_id:06d}_mask.png")
            torch.save(labels[index].cpu(), pairs / f"{sample_id:06d}_condition.pt")
        generated += count
        progress.update(count)
    progress.close()

    kid_mean, kid_std = kid.compute()
    metrics = {
        "samples": generated,
        "guidance_scale": guidance_scale,
        "fid": fid.compute().item(),
        "kid_mean": kid_mean.item(),
        "kid_std": kid_std.item(),
    }
    _write_json(metrics, output)
    print(json.dumps(metrics, indent=2))


def main():
    args = parse_args()
    if args.task == "vqgan":
        evaluate_vqgan(args)
    else:
        evaluate_ldm(args)


if __name__ == "__main__":
    main()
