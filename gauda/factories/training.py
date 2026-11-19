from __future__ import annotations

import torch


def build_optimizer(parameters, config: dict):
    name = config["optimizer"].lower()
    kwargs = {
        "lr": config["learning_rate"],
        "betas": tuple(config.get("betas", [0.9, 0.999])),
        "weight_decay": config.get("weight_decay", 0.0),
        "eps": config.get("epsilon", 1e-8),
    }
    if name == "adam":
        return torch.optim.Adam(parameters, **kwargs)
    if name == "adamw":
        return torch.optim.AdamW(parameters, **kwargs)
    raise ValueError(f"Unsupported optimizer '{config['optimizer']}'")


def build_scheduler(optimizer, config: dict):
    scheduler = config.get("scheduler", {"type": "constant"})
    name = scheduler["type"].lower()
    if name == "constant":
        return torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    if name == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=scheduler["factor"])
    if name == "polynomial":
        return torch.optim.lr_scheduler.PolynomialLR(
            optimizer,
            total_iters=config["epochs"],
            power=scheduler["power"],
        )
    raise ValueError(f"Unsupported scheduler '{scheduler['type']}'")

