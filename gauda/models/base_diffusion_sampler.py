""" Inspired by https://nn.labml.ai/diffusion/stable_diffusion/ """

from typing import Optional

import torch
import torch.nn as nn


class BaseDiffusionSampler:

    def __init__(self,
                 denoiser: nn.Module,
                 beta_schedule: str = 'linear',
                 beta_start: float = 0.0001,
                 beta_end: float = 0.02,
                 n_steps: int = 1000,
                 conditioning_type: str = 'unconditional',
                 rescale_zero_terminal_snr: bool = False,
                 cosine_s: float = 8e-3,
                 cfg_rescale_weight: float | None = None,
                 use_fft: bool = False,
                 device: str = 'cpu'
                 ):

        """ Creates class instance.

        :param beta_schedule: Type of beta schedule.
        :param beta_start: Initial noise scale
        :param beta_end: Noise scale at end of diffusion chain
        :param denoiser: Denoising model (typically UNet)
        :param n_steps: Number of steps for (de)noising process
        :param cosine_s: Cosine beta schedule scaling
        :param device: GPU/Device ID
        """

        super(BaseDiffusionSampler, self).__init__()

        self.denoiser = denoiser
        self.n_steps = n_steps
        self.device = device
        self.conditioning_type = conditioning_type

        match beta_schedule.upper():
            case 'LINEAR':
                beta = torch.linspace(beta_start, beta_end, n_steps, dtype=torch.float64)
            case 'LINEAR_LDM':
                beta = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, n_steps, dtype=torch.float64) ** 2
            case 'COSINE':
                ts = torch.arange(n_steps + 1, dtype=torch.float64) / n_steps + cosine_s
                alphas = ts / (1 + cosine_s) * torch.pi / 2
                alphas = torch.cos(alphas).pow(2)
                alphas = alphas / alphas[0]
                beta = 1 - alphas[1:] / alphas[:-1]
                if not rescale_zero_terminal_snr:
                    beta = torch.clip(beta, min=0, max=0.999)
            case _:
                raise NotImplementedError(f"Beta schedule '{beta_schedule}' not supported.")
        self.beta = nn.Parameter(beta.to(torch.float32), requires_grad=False).to(device)

        self.rescale_zero_terminal_snr = rescale_zero_terminal_snr
        if rescale_zero_terminal_snr:
            assert cfg_rescale_weight is not None
            self.cfg_rescale_weight = cfg_rescale_weight
            self.beta = self.enforce_zero_terminal_snr(self.beta)

        self.use_fft = use_fft

        alpha = 1. - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        self.alpha_bar = nn.Parameter(alpha_bar.to(torch.float32), requires_grad=False).to(device)
        self.sqrt_alpha_bar = self.alpha_bar ** .5
        self.sqrt_1m_alpha_bar = (1. - self.alpha_bar) ** .5

    def enforce_zero_terminal_snr(self, betas: torch.Tensor) -> torch.Tensor:
        """

        Paper: Common Diffusion Noise Schedules and Sample Steps are Flawed

        """

        # Convert betas to sqrt(alpha bar)
        alphas = 1 - betas
        alphas_bar = alphas.cumprod(0)
        alphas_bar_sqrt = alphas_bar.sqrt()

        alphas_bar_sqrt_0 = alphas_bar_sqrt[0].clone()
        alphas_bar_sqrt_T = alphas_bar_sqrt[-1].clone()

        # Shift
        alphas_bar_sqrt -= alphas_bar_sqrt_T

        # Rescale
        alphas_bar_sqrt *= alphas_bar_sqrt_0 / (alphas_bar_sqrt_0 - alphas_bar_sqrt_T)

        # Convert back to betas
        alphas_bar = alphas_bar_sqrt ** 2
        alphas = alphas_bar[1:] / alphas_bar[:-1]
        alphas = torch.cat([alphas_bar[0:1], alphas])
        betas = 1 - alphas

        return betas

    def get_epsilon(self,
                    x: torch.Tensor,
                    t: torch.Tensor,
                    c: torch.Tensor,
                    *,
                    uncond_scale: float = 1.0,
                    uncond_cond: Optional[torch.Tensor] | None = None) -> torch.Tensor:

        # TODO: Double check conditioning mechanisms!
        # TODO: Implement classifier guidance

        if self.use_fft:
            x = torch.fft.fft2(x, norm='forward')
            x = torch.fft.fftshift(x, dim=[-2, -1])
            x = torch.cat([x.real, x.imag], 1)

        if self.conditioning_type.upper() == 'UNCONDITIONAL':
            assert uncond_scale == 1.0  # TODO: Move this check to the sample call to avoid repeated assert calls

            epsilon_t = self.denoiser(x, t, c)

            if self.use_fft:
                epsilon_t = torch.complex(epsilon_t[:, :epsilon_t.shape[1] // 2, ...],
                                           epsilon_t[:, epsilon_t.shape[1] // 2:, ...])
                epsilon_t = torch.fft.ifftshift(epsilon_t, dim=[-2, -1])
                epsilon_t = torch.fft.ifft2(epsilon_t, norm='forward').real

            return epsilon_t

        elif self.conditioning_type.upper() in ['CFG_BASIC', 'CROSS_ATTENTION']:

            # TODO How to avoid sampling twice when uncond_cond=None?
            if uncond_cond is not None and type(uncond_cond) is torch.Tensor:
                x = torch.cat([x] * 2)
                t = torch.cat([t] * 2)
                c = torch.cat([uncond_cond, c])
                epsilon_t_uncond, epsilon_t_cond = self.denoiser(x, t, c).chunk(2)
            else:
                epsilon_t_uncond = self.denoiser(x, t, uncond_cond)
                epsilon_t_cond = self.denoiser(x, t, c)

            if self.use_fft:
                epsilon_t_cond = torch.complex(epsilon_t_cond[:, :epsilon_t_cond.shape[1] // 2, ...],
                                               epsilon_t_cond[:, epsilon_t_cond.epsilon_t_cond[1] // 2:, ...])
                epsilon_t_cond = torch.fft.ifftshift(epsilon_t_cond, dim=[-2, -1])
                epsilon_t_cond = torch.fft.ifft2(epsilon_t_cond, norm='forward').real

                epsilon_t_uncond = torch.complex(epsilon_t_uncond[:, :epsilon_t_uncond.shape[1] // 2, ...],
                                                 epsilon_t_uncond[:, epsilon_t_uncond.shape[1] // 2:, ...])
                epsilon_t_uncond = torch.fft.ifftshift(epsilon_t_uncond, dim=[-2, -1])
                epsilon_t_uncond = torch.fft.ifft2(epsilon_t_uncond, norm='forward').real

            # Paper notation: epsilon' = (1 + omega) * epsilon_cond - omega * epsilon_uncond.
            epsilon_t = epsilon_t_cond + uncond_scale * (epsilon_t_cond - epsilon_t_uncond)

            if self.rescale_zero_terminal_snr:
                # Rescale for use with zero terminal SNR
                sigma_pos = torch.std(epsilon_t_cond)
                sigma_cfg = torch.std(epsilon_t)
                epsilon_t_rescaled = epsilon_t * (sigma_pos/sigma_cfg)
                epsilon_t = self.cfg_rescale_weight * epsilon_t_rescaled + (1 - self.cfg_rescale_weight) * epsilon_t

            return epsilon_t

        else:
            raise ValueError(f"Conditioning type {self.conditioning_type} not supported.")

    def sample(self,
               shape: list | tuple,
               cond: torch.Tensor | None,
               repeat_noise: bool = False,
               temp: float = 1.,
               x_last: Optional[torch.Tensor] = None,
               uncond_scale: float = 1.,
               uncond_cond: Optional[torch.Tensor] = None,
               skip_steps: int = 0) -> torch.Tensor:

        raise NotImplementedError

    def q_sample(self,
                 x0: torch.Tensor,
                 index: int,
                 noise: Optional[torch.Tensor] = None):

        raise NotImplementedError
