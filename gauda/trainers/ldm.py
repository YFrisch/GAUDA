from __future__ import annotations

import random

import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from gauda.factories.diffusion import build_sampler
from gauda.factories.models import (
    build_denoiser,
    build_vqgan,
    unwrap_model,
    wrap_model,
)
from gauda.factories.training import build_optimizer, build_scheduler
from gauda.models.ema import EMAHelper
from gauda.trainers.base import Trainer
from gauda.utils.checkpoint import load_checkpoint, save_checkpoint
from gauda.utils.images import integer_to_onehot


def load_autoencoder(path: str, channels: int, image_size: list[int], device: str):
    checkpoint = load_checkpoint(path, device)
    model, _ = build_vqgan(checkpoint["config"]["model"], (channels, *image_size), device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    model.requires_grad_(False)
    return model


class JointLDMTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        dataset = self.data.train_dataset
        image_size = self.config["data"]["image_size"]
        checkpoints = self.config["model"]["autoencoders"]
        self.image_autoencoder = load_autoencoder(checkpoints["image"], 3, image_size, self.device)
        self.mask_autoencoder = load_autoencoder(
            checkpoints["mask"], dataset.num_classes, image_size, self.device
        )
        with torch.no_grad():
            image_latent = self.image_autoencoder.quant_conv(
                self.image_autoencoder.encoder(torch.zeros(1, 3, *image_size, device=self.device))
            )
            mask_latent = self.mask_autoencoder.quant_conv(
                self.mask_autoencoder.encoder(
                    torch.zeros(1, dataset.num_classes, *image_size, device=self.device)
                )
            )
        self.image_latent_channels = image_latent.shape[1]
        latent_shape = tuple(torch.cat([image_latent, mask_latent], dim=1).shape[1:])
        self.model = build_denoiser(
            self.config["model"], latent_shape, dataset.num_classes, self.device
        )
        self.model = wrap_model(self.model, self.devices)
        self.sampler = build_sampler(self.config["diffusion"], self.model, self.device)
        train = self.config["training"]
        self.optimizer = build_optimizer(self.model.parameters(), train)
        self.scheduler = build_scheduler(self.optimizer, train)
        self.scaler = GradScaler(enabled=train.get("amp", False))
        self.ema = EMAHelper(unwrap_model(self.model), self.config["model"].get("ema_decay", 0.999))
        self.best = float("inf")

    def _latents(self, images, masks):
        dataset = self.data.train_dataset
        onehot_masks = integer_to_onehot(masks, dataset.num_classes, dataset.ignore_index)
        with torch.no_grad():
            image_latent = self.image_autoencoder.quant_conv(self.image_autoencoder.encoder(images))
            mask_latent = self.mask_autoencoder.quant_conv(self.mask_autoencoder.encoder(onehot_masks))
        return torch.cat([image_latent, mask_latent], dim=1)

    def _loss(self, images, masks, labels):
        latents = self._latents(images, masks)
        noise = torch.randn_like(latents)
        batch_size = latents.shape[0]
        half = torch.randint(
            0, self.config["diffusion"]["steps"],
            (batch_size // 2 + 1,), device=self.device,
        )
        timesteps = torch.cat([
            half, self.config["diffusion"]["steps"] - half - 1
        ])[:batch_size]
        noisy_latents = self.sampler.q_sample(
            latents, timesteps.view(-1, 1, 1, 1), noise
        )
        if random.random() < self.config["diffusion"]["condition_dropout"]:
            labels = -torch.ones_like(labels)
        with autocast(enabled=self.config["training"].get("amp", False)):
            prediction = self.model(noisy_latents, timesteps, labels.float())
            return F.mse_loss(prediction, noise)

    @torch.no_grad()
    def _validate(self):
        self.model.eval()
        losses = []
        for images, masks, _, labels in self.data.validation_loader:
            losses.append(self._loss(
                images.to(self.device), masks.to(self.device), labels.to(self.device)
            ))
        return torch.stack(losses).mean().item()

    def train(self):
        train = self.config["training"]
        for epoch in range(1, train["epochs"] + 1):
            self.model.train()
            losses = []
            for index, (images, masks, _, labels) in enumerate(
                tqdm(self.data.train_loader, desc=f"epoch {epoch}")
            ):
                if train.get("steps_per_epoch", -1) >= 0 and index >= train["steps_per_epoch"]:
                    break
                self.optimizer.zero_grad(set_to_none=True)
                loss = self._loss(
                    images.to(self.device), masks.to(self.device), labels.to(self.device)
                )
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), train["gradient_clip"])
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.ema.update()
                losses.append(loss.detach())
            self.writer.add_scalar("train/loss", torch.stack(losses).mean(), epoch)
            if epoch % train["validation_interval"] == 0:
                with self.ema:
                    validation_loss = self._validate()
                self.writer.add_scalar("validation/loss", validation_loss, epoch)
                if validation_loss < self.best:
                    self.best = validation_loss
                    save_checkpoint(
                        self.output_dir / "best.pt", self.model, self.config,
                        optimizer=self.optimizer, scheduler=self.scheduler, ema=self.ema,
                        progress=epoch, best=self.best,
                    )
            self.scheduler.step()
        self.close()
