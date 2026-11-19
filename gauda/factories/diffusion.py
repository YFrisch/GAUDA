from gauda.models.ddpm_sampler import DDPMSampler


def build_sampler(config: dict, denoiser, device: str) -> DDPMSampler:
    if config["type"].lower() != "ddpm":
        raise ValueError("The published GAUDA pipeline supports DDPM sampling only")
    return DDPMSampler(
        beta_schedule=config["beta_schedule"],
        beta_start=config["beta_start"],
        beta_end=config["beta_end"],
        n_steps=config["steps"],
        denoiser=denoiser,
        conditioning_type=config.get("conditioning", "unconditional"),
        device=device,
    )

