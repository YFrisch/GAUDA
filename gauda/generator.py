from __future__ import annotations

import torch

from gauda.factories.diffusion import build_sampler
from gauda.factories.models import build_denoiser, build_vqgan
from gauda.utils.checkpoint import load_checkpoint
from gauda.utils.images import onehot_to_integer


class JointLDMGenerator:
    """Frozen image/mask VQ-GANs and joint LDM used by GAUDA."""

    def __init__(self, checkpoint_path: str, device: str = "cuda"):
        checkpoint = load_checkpoint(checkpoint_path, device)
        self.config = checkpoint["config"]
        self.device = device
        data_config = self.config["data"]
        model_config = self.config["model"]
        self.num_classes = data_config["generative_num_classes"]
        image_size = data_config["image_size"]

        self.image_autoencoder = self._load_autoencoder(
            model_config["autoencoders"]["image"], 3, image_size
        )
        self.mask_autoencoder = self._load_autoencoder(
            model_config["autoencoders"]["mask"], self.num_classes, image_size
        )
        with torch.no_grad():
            image_latent = self.image_autoencoder.quant_conv(
                self.image_autoencoder.encoder(torch.zeros(1, 3, *image_size, device=device))
            )
            mask_latent = self.mask_autoencoder.quant_conv(
                self.mask_autoencoder.encoder(
                    torch.zeros(1, self.num_classes, *image_size, device=device)
                )
            )
        self.image_latent_channels = image_latent.shape[1]
        self.latent_shape = tuple(torch.cat([image_latent, mask_latent], dim=1).shape[1:])
        self.denoiser = build_denoiser(
            model_config, self.latent_shape, self.num_classes, device
        )
        self.denoiser.load_state_dict(checkpoint["model"])
        if "ema" in checkpoint:
            for name, parameter in self.denoiser.named_parameters():
                if name in checkpoint["ema"]:
                    parameter.data.copy_(checkpoint["ema"][name])
        self.denoiser.eval().requires_grad_(False)
        self.sampler = build_sampler(self.config["diffusion"], self.denoiser, device)
        self.ignore_index = data_config.get("ignore_index")

    def _load_autoencoder(self, path, channels, image_size):
        checkpoint = load_checkpoint(path, self.device)
        model, _ = build_vqgan(
            checkpoint["config"]["model"], (channels, *image_size), self.device
        )
        model.load_state_dict(checkpoint["model"])
        return model.eval().requires_grad_(False)

    @torch.no_grad()
    def sample(self, conditions: torch.Tensor, guidance_scale: float = 3.0):
        conditions = conditions.to(self.device).float()
        if conditions.shape[1] != self.num_classes:
            raise ValueError(
                f"Expected {self.num_classes} conditioning labels, got {conditions.shape[1]}"
            )
        latents = self.sampler.sample(
            shape=(conditions.shape[0], *self.latent_shape),
            cond=conditions,
            uncond_scale=guidance_scale,
            uncond_cond=-torch.ones_like(conditions),
        )
        image_latent = latents[:, :self.image_latent_channels]
        mask_latent = latents[:, self.image_latent_channels:]
        image_quantized, _, _ = self.image_autoencoder.quantize(image_latent)
        mask_quantized, _, _ = self.mask_autoencoder.quantize(mask_latent)
        images = torch.sigmoid(self.image_autoencoder.decode(image_quantized))
        mask_probabilities = 0.5 * (
            torch.tanh(self.mask_autoencoder.decode(mask_quantized)) + 1.0
        )
        masks = onehot_to_integer(mask_probabilities, self.ignore_index)
        return images, masks
