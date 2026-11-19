import math

import torch


def time_step_embedding(ch: int,
                        time_steps: torch.Tensor,
                        max_period: int = 10000):

    """ Sinusoidal timestep embeddings.

    :param ch:
    :param time_steps:
    :param max_period:
    :return:
    """

    half_ch = ch // 2

    freq = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half_ch, dtype=torch.float32) / half_ch
    ).to(time_steps.device)

    args = time_steps[:, None].float() * freq[None]

    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
