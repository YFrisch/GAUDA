from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from gauda.factories.models import unwrap_model


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    config: dict[str, Any],
    *,
    optimizer=None,
    scheduler=None,
    ema=None,
    progress: int = 0,
    best: float | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    state = {
        "model": unwrap_model(model).state_dict(),
        "config": config,
        "progress": progress,
        "best": best,
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if ema is not None:
        state["ema"] = ema.state_dict()
    if extra:
        state.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=device)


def restore_training_state(checkpoint, model, optimizer=None, scheduler=None, ema=None):
    unwrap_model(model).load_state_dict(checkpoint["model"])
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if ema is not None and "ema" in checkpoint:
        ema.load_state_dict(checkpoint["ema"])
    return checkpoint.get("progress", 0), checkpoint.get("best")

