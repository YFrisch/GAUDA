from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from gauda.config import dump_config


class Trainer:
    """Small shared base class for the paper's training workflows."""

    def __init__(self, config: dict, data, output_dir: str | Path, devices: list[str]):
        self.config = config
        self.data = data
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        dump_config(config, self.output_dir / "config.yaml")
        self.devices = devices
        self.device = devices[0]
        self.writer = SummaryWriter(self.output_dir)

    def train(self):
        raise NotImplementedError

    def close(self):
        self.writer.flush()
        self.writer.close()

