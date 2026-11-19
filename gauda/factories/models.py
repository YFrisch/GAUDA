from __future__ import annotations

import numpy as np
import torch

from gauda.models.ae import Decoder, Encoder
from gauda.models.denoising_unet import DenoisingUNet
from gauda.models.phiseg import PHISeg
from gauda.models.vq_gan import Patch_GAN_Discriminator, VQ_GAN
from gauda.utils.model import init_weights


def build_vqgan(config: dict, input_shape: tuple[int, int, int], device: str):
    encoder = Encoder(
        in_shape=input_shape,
        ch=config["channels"],
        ch_mult=config["channel_multipliers"],
        attn_resolutions=config.get("attention_resolutions", []),
        n_res_blocks=config["encoder_residual_blocks"],
        z_ch=config["latent_channels"],
        double_z=False,
        dropout=config.get("dropout", 0.0),
    ).to(device)
    decoder = Decoder(
        out_shape=input_shape,
        ch=config["channels"],
        ch_mult=config["channel_multipliers"],
        attn_resolutions=config.get("attention_resolutions", []),
        n_res_blocks=config["decoder_residual_blocks"],
        z_ch=config["latent_channels"],
        dropout=config.get("dropout", 0.0),
    ).to(device)
    discriminator = Patch_GAN_Discriminator(
        in_ch=input_shape[0],
        num_filters_last=config["discriminator_channels"],
        n_layers=config["discriminator_layers"],
    ).to(device)
    discriminator.apply(init_weights)
    model = VQ_GAN(
        z_ch=config["latent_channels"],
        n_embed=config["codebook_size"],
        embed_dim=config["embedding_dim"],
        encoder=encoder,
        decoder=decoder,
    ).to(device)
    return model, discriminator


def build_denoiser(config: dict, input_shape: tuple[int, ...], num_classes: int, device: str):
    return DenoisingUNet(
        in_shape=input_shape,
        out_ch=input_shape[0],
        ch=config["channels"],
        n_res_blocks=config["residual_blocks"],
        res_scale=1.0 / np.sqrt(2) if config.get("residual_scaling", False) else 1.0,
        attn_resolutions=config["attention_resolutions"],
        ch_multipliers=config["channel_multipliers"],
        attn_type=config.get("attention_type", "SA"),
        n_mhsa_heads=config.get("attention_heads", 64),
        dropout=config.get("dropout", 0.0),
        norm_type=config.get("normalization", "GN"),
        conditioning_type=config.get("conditioning", "unconditional"),
        num_classes=num_classes,
    ).to(device)


def build_phiseg(
    config: dict,
    input_shape: tuple[int, int, int],
    num_classes: int,
    device: str,
    ignore_index: int | None = None,
):
    return PHISeg(
        input_channels=input_shape[0],
        num_classes=num_classes,
        num_filters=config["filters"],
        latent_levels=config.get("latent_levels", 5),
        image_size=input_shape,
        reversible=config.get("reversible", False),
        exponential_weighting=config.get("exponential_weighting", True),
        ignore_index=ignore_index,
        device=device,
    ).to(device)


def wrap_model(model: torch.nn.Module, devices: list[str]) -> torch.nn.Module:
    if len(devices) == 1:
        return model
    device_ids = [torch.device(device).index for device in devices]
    return torch.nn.DataParallel(model, device_ids=device_ids)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model
