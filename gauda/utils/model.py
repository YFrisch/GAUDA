import torch
import torch.nn as nn


class AdaGN(nn.Module):
    def __init__(self, num_channels: int, num_groups: int, d_time_emb: int):
        super(AdaGN, self).__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=1e-6, affine=True)

        # The output dimension of these layers should match num_channels
        self.gamma_embed = nn.Linear(d_time_emb, num_channels)
        self.beta_embed = nn.Linear(d_time_emb, num_channels)

    def forward(self, x: torch.Tensor, timestep_embedding: torch.Tensor) -> torch.Tensor:
        # Normalise
        x = self.group_norm(x)

        # Process timestep embedding
        gamma = self.gamma_embed(timestep_embedding).unsqueeze(-1).unsqueeze(-1)
        beta = self.beta_embed(timestep_embedding).unsqueeze(-1).unsqueeze(-1)

        # Ensure gamma and beta are broadcastable to x's shape
        gamma = gamma.expand_as(x)
        beta = beta.expand_as(x)

        return gamma * x + beta


class GroupNorm32(nn.Module):
    def __init__(self, num_groups, num_channels, eps=1e-6, affine=True):
        super(GroupNorm32, self).__init__()
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels, eps=eps, affine=affine)

    def forward(self, x, timestep_embedding):
        # Apply group normalization
        return self.group_norm(x)


def normalization(ch: int, d_time_emb: int | None = None, norm_type: str = 'GN'):
    match norm_type:
        case 'old':
            # For backwards compatibility with old models
            return nn.GroupNorm(num_groups=32, num_channels=ch, eps=1e-6, affine=True)
        case 'GN':
            return nn.GroupNorm(num_groups=32, num_channels=ch, eps=1e-6, affine=True)
        case 'AdaGN':
            assert d_time_emb is not None
            return AdaGN(num_groups=32, num_channels=ch, d_time_emb=d_time_emb)
        case _:
            raise ValueError(f"Unknown normalisation type {norm_type}")


class WrappedModel(nn.Module):
    def __init__(self, module):
        super(WrappedModel, self).__init__()
        self.module = module

    def forward(self, *args):
        return self.module(*args)


"""
class GroupNorm32(nn.GroupNorm):

    '''Modular group norm layer.'''

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super(GroupNorm32, self).forward(input.float()).type(input.dtype)


"""


def init_weights(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        # nn.init.normal_(m.weight.data, 0.0, 0.02)
        nn.init.kaiming_normal_(m.weight.data, mode='fan_in', nonlinearity='leaky_relu')
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
