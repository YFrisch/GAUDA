from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity
from tqdm import tqdm

from gauda.factories.models import build_vqgan, unwrap_model, wrap_model
from gauda.factories.training import build_optimizer, build_scheduler
from gauda.trainers.base import Trainer
from gauda.utils.checkpoint import save_checkpoint
from gauda.utils.images import integer_to_onehot


class VQGANTrainer(Trainer):
    def __init__(self, *args, mask_model: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.mask_model = mask_model
        dataset = self.data.train_dataset
        image_size = self.config["data"]["image_size"]
        channels = dataset.num_classes if mask_model else 3
        shape = (channels, *image_size)
        self.model, self.discriminator = build_vqgan(self.config["model"], shape, self.device)
        self.model = wrap_model(self.model, self.devices)
        train = self.config["training"]
        self.generator_optimizer = build_optimizer(self.model.parameters(), train)
        self.discriminator_optimizer = build_optimizer(self.discriminator.parameters(), train)
        self.generator_scheduler = build_scheduler(self.generator_optimizer, train)
        self.discriminator_scheduler = build_scheduler(self.discriminator_optimizer, train)
        self.generator_scaler = GradScaler(enabled=train.get("amp", False))
        self.discriminator_scaler = GradScaler(enabled=train.get("amp", False))
        self.perceptual = None
        if not self.mask_model:
            self.perceptual = LearnedPerceptualImagePatchSimilarity(
                net_type="vgg", normalize=False
            ).to(self.device)
        self.best = float("inf")
        self.total_step = 0

    def _input(self, images, masks):
        if self.mask_model:
            dataset = self.data.train_dataset
            return integer_to_onehot(
                masks, dataset.num_classes, dataset.ignore_index
            )
        return images

    def _activate(self, reconstruction):
        return 0.5 * (torch.tanh(reconstruction) + 1.0) if self.mask_model else torch.sigmoid(reconstruction)

    def _reconstruction_loss(
        self,
        reconstruction,
        target,
        integer_masks,
        raw_reconstruction=None,
    ):
        model = self.config["model"]
        if self.mask_model:
            ignore_index = self.data.train_dataset.ignore_index
            return F.cross_entropy(
                raw_reconstruction,
                integer_masks.long(),
                ignore_index=ignore_index if ignore_index is not None else -100,
            ) * model.get("mask_reconstruction_weight", 1.0)
        lpips = self.perceptual(target * 2.0 - 1.0, reconstruction * 2.0 - 1.0)
        l1 = torch.abs(target - reconstruction).mean()
        return model.get("perceptual_weight", 1.0) * lpips + model.get("reconstruction_weight", 1.0) * l1

    def _step(self, images, masks):
        train = self.config["training"]
        target = self._input(images, masks)
        self.generator_optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=train.get("amp", False)):
            raw_reconstruction, quantization_loss = self.model(target)
            reconstruction = self._activate(raw_reconstruction)
            fake_logits = self.discriminator(reconstruction)
            reconstruction_loss = self._reconstruction_loss(
                reconstruction, target, masks, raw_reconstruction
            )
            generator_adversarial = -fake_logits.mean()
            module = unwrap_model(self.model)
            adaptive_weight = module.calculate_lambda(reconstruction_loss, generator_adversarial)
            discriminator_factor = module.adopt_weight(
                self.config["model"].get("discriminator_factor", 0.75),
                self.total_step,
                self.config["model"].get("discriminator_start", 0),
            )
            generator_loss = (
                reconstruction_loss
                + self.config["model"].get("codebook_weight", 1.0) * quantization_loss.mean()
                + discriminator_factor * adaptive_weight * generator_adversarial
            )
        self.generator_scaler.scale(generator_loss).backward()
        self.generator_scaler.unscale_(self.generator_optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), train["gradient_clip"])
        self.generator_scaler.step(self.generator_optimizer)
        self.generator_scaler.update()

        self.discriminator_optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=train.get("amp", False)):
            real_logits = self.discriminator(target)
            fake_logits = self.discriminator(reconstruction.detach())
            discriminator_loss = discriminator_factor * 0.5 * (
                F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()
            )
        self.discriminator_scaler.scale(discriminator_loss).backward()
        self.discriminator_scaler.unscale_(self.discriminator_optimizer)
        torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), train["gradient_clip"])
        self.discriminator_scaler.step(self.discriminator_optimizer)
        self.discriminator_scaler.update()
        return generator_loss.detach(), reconstruction_loss.detach(), discriminator_loss.detach()

    @torch.no_grad()
    def _validate(self):
        self.model.eval()
        losses = []
        for images, masks, _, _ in self.data.validation_loader:
            images, masks = images.to(self.device), masks.to(self.device)
            target = self._input(images, masks)
            raw_reconstruction, _ = self.model(target)
            reconstruction = self._activate(raw_reconstruction)
            losses.append(self._reconstruction_loss(
                reconstruction, target, masks, raw_reconstruction
            ).detach())
        return torch.stack(losses).mean().item()

    def train(self):
        train = self.config["training"]
        for epoch in range(1, train["epochs"] + 1):
            self.model.train()
            self.discriminator.train()
            totals = torch.zeros(3, device=self.device)
            for images, masks, _, _ in tqdm(self.data.train_loader, desc=f"epoch {epoch}"):
                self.total_step += 1
                values = self._step(images.to(self.device), masks.to(self.device))
                totals += torch.stack(values)
            totals /= len(self.data.train_loader)
            self.writer.add_scalars("train/loss", {
                "generator": totals[0], "reconstruction": totals[1], "discriminator": totals[2]
            }, epoch)
            if epoch % train["validation_interval"] == 0:
                validation_loss = self._validate()
                self.writer.add_scalar("validation/reconstruction_loss", validation_loss, epoch)
                if validation_loss < self.best:
                    self.best = validation_loss
                    save_checkpoint(
                        self.output_dir / "best.pt", self.model, self.config,
                        optimizer=self.generator_optimizer,
                        scheduler=self.generator_scheduler,
                        progress=epoch, best=self.best,
                        extra={"discriminator": self.discriminator.state_dict()},
                    )
            self.generator_scheduler.step()
            self.discriminator_scheduler.step()
        self.close()


class ImageVQGANTrainer(VQGANTrainer):
    pass


class MaskVQGANTrainer(VQGANTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, mask_model=True, **kwargs)
