from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import albumentations as A
from torch.utils.data import DataLoader, WeightedRandomSampler

from sds_playground.datasets import CaDISv2_Dataset, CholecSeg8kDataset


@dataclass
class DataBundle:
    train_dataset: object
    validation_dataset: object
    test_dataset: object
    train_loader: DataLoader
    validation_loader: DataLoader
    test_loader: DataLoader


def _normalization(config: dict) -> A.Normalize:
    mean, std = config["normalization"]
    return A.Normalize(mean=(mean,) * 3, std=(std,) * 3)


def _transform(
    dataset_type,
    image_size: list[int],
    augment: bool,
    mask_fill: int,
) -> A.Compose:
    transforms = []
    if augment:
        _, height, width = dataset_type.original_shape
        transforms.extend([
            A.RandomCrop(int(height * 0.9), int(width * 0.9), p=0.2),
            A.Rotate(limit=45, mask_value=mask_fill, p=0.2),
            A.HorizontalFlip(p=0.2),
        ])
    transforms.append(A.Resize(*image_size))
    return A.Compose(transforms)


def _dataset(config: dict, mode: str, augment: bool, unique_classes: bool):
    name = config["name"].lower()
    root = str(Path(config["root"]).expanduser().resolve()) + "/"
    common = {
        "root": root,
        "spatial_transform": _transform(
            CaDISv2_Dataset if name == "cadisv2" else CholecSeg8kDataset,
            config["image_size"],
            augment and mode == "train",
            config.get("ignore_index") or 0,
        ),
        "img_normalization": _normalization(config),
        "mode": mode,
        "sample_img": True,
        "sample_mask": True,
        "compute_unique_classes_per_sample": unique_classes and mode == "train",
    }
    if name == "cadisv2":
        return CaDISv2_Dataset(
            **common,
            exp=config.get("experiment_id", 2),
            filter_mislabeled=config.get("filter_mislabeled", True),
        )
    if name == "cholecseg8k":
        return CholecSeg8kDataset(**common)
    raise ValueError(f"Unsupported dataset '{config['name']}'")


def build_data(config: dict, training: dict) -> DataBundle:
    strategy = training.get("strategy", "default")
    unique_classes = strategy == "adaptive_sampling"
    augment = training.get("augmentation", False)
    train_dataset = _dataset(config, "train", augment, unique_classes)
    validation_dataset = _dataset(config, "val", False, False)
    test_dataset = _dataset(config, "test", False, False)

    loader = training["loader"]
    sampler = None
    shuffle = True
    if unique_classes:
        sampler = WeightedRandomSampler(
            train_dataset.sampling_weights,
            num_samples=len(train_dataset),
            replacement=True,
        )
        shuffle = False
    train_loader = DataLoader(
        train_dataset,
        batch_size=loader["batch_size"],
        num_workers=loader["workers"],
        sampler=sampler,
        shuffle=shuffle,
        pin_memory=loader.get("pin_memory", False),
        drop_last=True,
    )
    eval_batch_size = loader.get("validation_batch_size", loader["batch_size"])
    eval_kwargs = {
        "batch_size": eval_batch_size,
        "num_workers": loader["workers"],
        "shuffle": False,
        "pin_memory": loader.get("pin_memory", False),
    }
    return DataBundle(
        train_dataset,
        validation_dataset,
        test_dataset,
        train_loader,
        DataLoader(validation_dataset, **eval_kwargs),
        DataLoader(test_dataset, **eval_kwargs),
    )


def task_num_classes(dataset) -> int:
    return dataset.num_classes - int(dataset.ignore_index is not None)
