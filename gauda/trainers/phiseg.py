from __future__ import annotations

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from gauda.factories.data import task_num_classes
from gauda.factories.models import build_phiseg
from gauda.factories.training import build_optimizer
from gauda.generator import JointLDMGenerator
from gauda.trainers.base import Trainer
from gauda.utils.adaptive_sampling import aggregate_sample_weights, calculate_class_weights
from gauda.utils.checkpoint import save_checkpoint
from gauda.utils.images import normalize
from gauda.utils.phiseg import (
    classwise_dice,
    classwise_uncertainty,
    stochastic_predictions,
)


class PHiSegTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        dataset = self.data.train_dataset
        self.num_classes = task_num_classes(dataset)
        self.model = build_phiseg(
            self.config["model"],
            (3, *self.config["data"]["image_size"]),
            self.num_classes,
            self.device,
            dataset.ignore_index,
        )
        self.optimizer = build_optimizer(self.model.parameters(), self.config["training"])
        self.best_dice = -1.0
        self.synthetic_images = None
        self.synthetic_masks = None
        self.generator = None
        if self.config["training"]["strategy"] == "gauda":
            self.generator = JointLDMGenerator(
                self.config["gauda"]["ldm_checkpoint"], self.device
            )

    def _replace_with_synthetic(self, images, masks):
        if self.synthetic_images is None:
            return images, masks
        probability = self.config["gauda"]["replacement_probability"]
        replace = torch.rand(images.shape[0], device=self.device) < probability
        count = int(replace.sum())
        if count:
            indices = torch.randint(
                0, self.synthetic_images.shape[0], (count,), device=self.device
            )
            images = images.clone()
            masks = masks.clone()
            images[replace] = self.synthetic_images[indices]
            masks[replace] = self.synthetic_masks[indices]
        return images, masks

    def _training_step(self, images, masks):
        images, masks = self._replace_with_synthetic(images, masks)
        self.optimizer.zero_grad(set_to_none=True)
        self.model(images, masks.unsqueeze(1), training=True)
        loss = self.model.loss(masks.unsqueeze(1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config["training"]["gradient_clip"]
        )
        self.optimizer.step()
        return loss.detach()

    @torch.no_grad()
    def _validate(self):
        self.model.eval()
        intersections = torch.zeros(self.num_classes, device=self.device)
        prediction_sizes = torch.zeros_like(intersections)
        target_sizes = torch.zeros_like(intersections)
        uncertainty_sums = torch.zeros_like(intersections)
        uncertainty_counts = torch.zeros_like(intersections)
        losses = []
        uncertainty_samples = self.config["gauda"].get("uncertainty_samples", 10)
        ignore_index = self.data.validation_dataset.ignore_index

        for images, masks, _, _ in tqdm(self.data.validation_loader, desc="validation"):
            images, masks = images.to(self.device), masks.to(self.device)
            self.model(images, masks.unsqueeze(1), training=False)
            losses.append(self.model.loss(masks.unsqueeze(1)).detach())
            predictions = stochastic_predictions(
                self.model, images, uncertainty_samples
            )
            mean_prediction = predictions.mean(dim=0)
            integer_prediction = mean_prediction.argmax(dim=1)
            valid = torch.ones_like(masks, dtype=torch.bool)
            if ignore_index is not None:
                valid = masks != ignore_index
            for class_id in range(self.num_classes):
                predicted = (integer_prediction == class_id) & valid
                target = (masks == class_id) & valid
                intersections[class_id] += (predicted & target).sum()
                prediction_sizes[class_id] += predicted.sum()
                target_sizes[class_id] += target.sum()
            sums, counts = classwise_uncertainty(predictions)
            uncertainty_sums += sums
            uncertainty_counts += counts

        dice = classwise_dice(intersections, prediction_sizes, target_sizes)
        uncertainty = uncertainty_sums / uncertainty_counts.clamp_min(1)
        uncertainty[uncertainty_counts == 0] = torch.nan
        return {
            "loss": torch.stack(losses).mean(),
            "dice": dice,
            "uncertainty": uncertainty,
        }

    def _update_adaptive_sampler(self, dice):
        class_weights = calculate_class_weights(dice.cpu())
        sample_weights = aggregate_sample_weights(
            class_weights, self.data.train_dataset
        )
        sampler = WeightedRandomSampler(
            sample_weights, len(self.data.train_dataset), replacement=True
        )
        loader = self.config["training"]["loader"]
        self.data.train_loader = DataLoader(
            self.data.train_dataset,
            batch_size=loader["batch_size"],
            num_workers=loader["workers"],
            sampler=sampler,
            drop_last=True,
        )

    @torch.no_grad()
    def _update_gauda_batch(self, uncertainty):
        available = torch.isfinite(uncertainty)
        candidate_ids = torch.arange(self.num_classes, device=self.device)[available]
        candidate_uncertainty = uncertainty[available]
        top_k = min(self.config["gauda"]["top_k_classes"], candidate_ids.numel())
        if top_k == 0:
            self.synthetic_images = self.synthetic_masks = None
            return
        selected = candidate_ids[candidate_uncertainty.topk(top_k).indices]
        batch_size = self.config["gauda"].get(
            "synthetic_batch_size", self.config["training"]["loader"]["batch_size"]
        )
        selected = selected.repeat((batch_size + top_k - 1) // top_k)[:batch_size]
        conditions = torch.zeros(
            batch_size, self.generator.num_classes, device=self.device
        )
        conditions[torch.arange(batch_size, device=self.device), selected] = 1.0
        images, masks = self.generator.sample(
            conditions, self.config["gauda"]["guidance_scale"]
        )
        self.synthetic_images = normalize(
            images, self.config["data"]["normalization"]
        )
        self.synthetic_masks = masks

    def train(self):
        training = self.config["training"]
        loader_iterator = iter(self.data.train_loader)
        running_loss = 0.0
        for step in range(1, training["steps"] + 1):
            self.model.train()
            try:
                images, masks, _, _ = next(loader_iterator)
            except StopIteration:
                loader_iterator = iter(self.data.train_loader)
                images, masks, _, _ = next(loader_iterator)
            loss = self._training_step(images.to(self.device), masks.to(self.device))
            running_loss += loss.item()
            if step % training["log_interval"] == 0:
                self.writer.add_scalar(
                    "train/loss", running_loss / training["log_interval"], step
                )
                running_loss = 0.0

            if step % training["validation_interval"] == 0:
                values = self._validate()
                mean_dice = torch.nanmean(values["dice"]).item()
                self.writer.add_scalar("validation/loss", values["loss"], step)
                self.writer.add_scalar("validation/mean_dice", mean_dice, step)
                for class_id, value in enumerate(values["uncertainty"]):
                    self.writer.add_scalar(
                        f"validation/uncertainty_class_{class_id}", value, step
                    )
                if mean_dice >= self.best_dice:
                    self.best_dice = mean_dice
                    save_checkpoint(
                        self.output_dir / "best.pt", self.model, self.config,
                        optimizer=self.optimizer, progress=step, best=self.best_dice,
                    )
                if training["strategy"] == "adaptive_sampling":
                    self._update_adaptive_sampler(values["dice"])
                    loader_iterator = iter(self.data.train_loader)
                elif training["strategy"] == "gauda":
                    self._update_gauda_batch(values["uncertainty"])
        self.close()
