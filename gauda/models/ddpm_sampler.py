""" Inspired by https://nn.labml.ai/diffusion/stable_diffusion/ """

from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from gauda.models.base_diffusion_sampler import BaseDiffusionSampler


class DDPMSampler(BaseDiffusionSampler):

    def __init__(self,
                 *args,
                 **kwargs):

        super(DDPMSampler, self).__init__(*args, **kwargs)

        self.time_steps = np.asarray(list(range(self.n_steps)))

        # Noise schedule properties
        with torch.no_grad():

            alpha_bar_prev = torch.cat([self.alpha_bar.new_tensor([1.]), self.alpha_bar[:-1]])

            self.sqrt_recip_alpha_bar = self.alpha_bar ** -.5
            # TODO: Bug?? Double check!!
            self.sqrt_recip_1m_alpha_bar = (1 / self.alpha_bar - 1) ** .5
            # self.sqrt_recip_1m_alpha_bar = (1 - self.alpha_bar) ** -.5

            variance = self.beta * (1. - alpha_bar_prev) / (1. - self.alpha_bar)

            self.log_var = torch.log(torch.clamp(variance, min=1e-20))

            self.mean_x0_coef = self.beta * (alpha_bar_prev ** .5) / (1. - self.alpha_bar)

            self.mean_xt_coef = (1. - alpha_bar_prev) * ((1 - self.beta) ** 0.5) / (1. - self.alpha_bar)

    @torch.no_grad()
    def sample(self,
               shape: list | tuple,
               cond: torch.Tensor | None = None,
               repeat_noise: bool = False,
               temp: float = 1.,
               x_last: Optional[torch.Tensor] = None,
               uncond_scale: float = 1.,
               uncond_cond: Optional[torch.Tensor] | None = None,
               skip_steps: int = 0) -> torch.Tensor:

        """ Reverse process.

        :param shape:
        :param cond:
        :param repeat_noise:
        :param temp:
        :param x_last:
        :param uncond_scale:
        :param uncond_cond:
        :param skip_steps:
        :return:
        """

        x = x_last if x_last is not None else torch.randn(shape, device=self.device)

        time_steps = np.flip(self.time_steps)[skip_steps:]

        for step in tqdm(time_steps):
            ts = x.new_full((shape[0],), step, dtype=torch.long)
            x, pred_x0, e_t = self.p_sample(x, cond, ts, step,
                                            repeat_noise=repeat_noise,
                                            temp=temp,
                                            uncond_scale=uncond_scale,
                                            uncond_cond=uncond_cond)

        return x

    @torch.no_grad()
    def p_sample(self,
                 x: torch.Tensor,
                 c: torch.Tensor,
                 t: torch.Tensor,
                 step: int,
                 repeat_noise: bool = False,
                 temp: float = 1.,
                 uncond_scale: float = 1.,
                 uncond_cond: Optional[torch.Tensor] | None = None) -> (torch.Tensor, torch.Tensor, torch.Tensor):

        """ p_theta(x_{t-1}|x_t)

        :param x: Current x_t
        :param c: Condition
        :param t: Timestep (embedded)
        :param step: Timestep
        :param repeat_noise: Use same noise for all samples in batch
        :param temp:
        :param uncond_scale:
        :param uncond_cond:
        :return:
        """

        N = x.shape[0]
        # num_dims = x.dim()

        e_t = self.get_epsilon(x, t, c, uncond_scale=uncond_scale, uncond_cond=uncond_cond)

        """
        sqrt_recip_alpha_bar = x.new_full([N] + [1] * (num_dims - 1), self.sqrt_recip_alpha_bar[step])
        sqrt_recip_1m_alpha_bar = x.new_full([N] + [1] * (num_dims - 1), self.sqrt_recip_m1_alpha_bar[step])
        x0 = sqrt_recip_alpha_bar * x - sqrt_recip_1m_alpha_bar * e_t

        mean_x0_coef = x.new_full([N] + [1] * (num_dims - 1), self.mean_x0_coef[step])
        mean_xt_coef = x.new_full([N] + [1] * (num_dims - 1), self.mean_xt_coef[step])
        mean = mean_x0_coef * x0 + mean_xt_coef * x
        log_var = x.new_full([N] + [1] * (num_dims - 1), self.log_var[step])
        """

        sqrt_recip_alpha_bar = x.new_full((N, 1, 1, 1), self.sqrt_recip_alpha_bar[step])
        sqrt_recip_1m_alpha_bar = x.new_full((N, 1, 1, 1), self.sqrt_recip_1m_alpha_bar[step])
        x0 = sqrt_recip_alpha_bar * x - sqrt_recip_1m_alpha_bar * e_t

        mean_x0_coef = x.new_full((N, 1, 1, 1), self.mean_x0_coef[step])
        mean_xt_coef = x.new_full((N, 1, 1, 1), self.mean_xt_coef[step])
        mean = mean_x0_coef * x0 + mean_xt_coef * x
        log_var = x.new_full((N, 1, 1, 1), self.log_var[step])

        if step == 0:
            noise = torch.zeros_like(x)
        elif repeat_noise:
            noise = torch.randn(1, *x.shape[1:])
        else:
            noise = torch.randn(x.shape)
        noise = noise.to(self.device) * temp

        x_prev = mean + (.5 * log_var).exp() * noise

        return x_prev, x0, e_t

    @torch.no_grad()
    def q_sample(self,
                 x0: torch.Tensor,
                 index: int,
                 noise: Optional[torch.Tensor] = None) -> torch.Tensor:

        """ q(x_t∣x_0) = N(x_t|sqrt(alpha_bar_t) * x_0, sqrt(1 - alpha_bar_t) * ϵ_t)

        :param x0: Original images
        :param index: Diffusion step
        :param noise:
        :return: Noisy images
        """

        if noise is None:
            noise = torch.randn_like(x0)

        # return self.sqrt_alpha_bar[index] * x0 + self.sqrt_1m_alpha_bar[index] * noise
        return torch.mul(self.sqrt_alpha_bar[index], x0) + torch.mul(self.sqrt_1m_alpha_bar[index], noise)
