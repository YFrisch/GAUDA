""" Inspired by https://nn.labml.ai/diffusion/stable_diffusion/model/unet.html """

import torch
import torch.nn as nn

from gauda.models.ae import DownSample, UpSample
from gauda.models.residual import ResidualBlock
from gauda.models.attention import SelfAttn, MultiHeadSelfAttn, CrossAttention
from gauda.models.embeddings import ClassLabelEmbedding, MultiLabelEmbedding
from gauda.utils.model import normalization, AdaGN
from gauda.utils.train import time_step_embedding


class SpatialTransformer(nn.Module):
    """ TODO: Placeholder """

    def __init__(self):
        super(SpatialTransformer, self).__init__()

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        return x


class EmbedSequential(nn.Sequential):

    def forward(self, x: torch.Tensor, t_emb, cond=None):
        for layer in self:
            if isinstance(layer, ResidualBlock):
                x = layer(x, t_emb, cond)
            elif isinstance(layer, (AdaGN, MultiHeadSelfAttn)):
                x = layer(x, t_emb)
            elif isinstance(layer, (SpatialTransformer, CrossAttention)):
                x = layer(x, cond)
            else:
                x = layer(x)
        return x


class DenoisingUNet(nn.Module):

    def __init__(self,
                 in_shape: tuple,
                 out_ch: int,
                 ch: int,
                 n_res_blocks: int,
                 attn_resolutions: list[int],
                 ch_multipliers: list[int],
                 res_scale: float = 1.0,
                 attn_type: str = 'SA',
                 n_xatt_heads: int = 16,
                 n_mhsa_heads: int = 64,
                 d_xatt_head: int = 64,
                 dropout: float = .0,
                 resamp_with_conv: bool = True,
                 tf_layers: int = 1,
                 norm_type: str = 'GN',
                 conditioning_type: str = 'unconditional',
                 num_classes: int = 0,
                 d_cond: int = 0):

        """ Creates class instances.

        TODO: Double check with LDM repo.

        :param in_shape: Input tensor shape
        :param out_ch: Number of output modality channels
        :param ch: Number of (base) hidden channels
        :param n_res_blocks: Number of res blocks per up-/downsampling block
        :param attn_resolutions: Resolutions with attention
        :param ch_multipliers: Channel multiplication factor for each level
        :param n_heads: Number of attention heads in transformers
        :param tf_layers: Number of layers in transformers
        :param d_cond: Channel dimension of conditioning
        """

        super(DenoisingUNet, self).__init__()

        self.ch = ch

        resolution = in_shape[-1]
        in_ch = in_shape[0]

        n_levels = len(ch_multipliers)

        d_time_emb = ch * 4

        self.time_proj = nn.Sequential(
            nn.Linear(ch, d_time_emb),
            nn.SiLU(),
            nn.Linear(d_time_emb, d_time_emb)
        )

        match attn_type:
            case 'SA':
                print("Attention type: Self Attention")
                self.att_type = lambda channel_dim: SelfAttn(channel_dim, norm_type, d_time_emb)
            case 'MHSA':
                print("Attention type: Multi-Head Self Attention")
                # TODO: with current MHSA this only works if ch is divisible by n_heads...
                self.att_type = lambda channel_dim: MultiHeadSelfAttn(channel_dim, n_mhsa_heads, norm_type, d_time_emb)
            case _:
                raise ValueError(f"Unknown attention type {attn_type}")

        self.conditioning = conditioning_type
        match conditioning_type.upper():
            case 'UNCONDITIONAL':
                print("Conditioning type: unconditional")
            case 'CFG_BASIC':
                print("Conditioning type: CFG_Basic")
                assert num_classes > 0
                self.conditioning_embedding = nn.Sequential(
                    nn.Linear(num_classes, d_time_emb),
                    nn.SiLU(),
                    nn.Linear(d_time_emb, d_time_emb),
                )
            case 'CROSS_ATTENTION':
                print("Conditioning type: cross_attention")
                assert num_classes > 0 and d_cond > 0
                self.conditioning_embedding = MultiLabelEmbedding(num_classes=num_classes, embedding_dim=d_cond)
            case _:
                raise ValueError("Error in conditioning type")

        self.down = nn.ModuleList()

        # Input projection layer
        self.down.append(
            EmbedSequential(nn.Conv2d(in_channels=in_ch, out_channels=ch,
                                      kernel_size=3, stride=1, padding=1))
        )

        #
        #   Downsampling
        #

        input_block_channels = [ch]
        current_res = resolution
        ch_list = [ch * mult for mult in ch_multipliers]

        for l in range(n_levels):

            for block_id in range(n_res_blocks):

                layers = [ResidualBlock(in_ch=ch,
                                        d_time_emb=d_time_emb,
                                        out_ch=ch_list[l],
                                        dropout_p=dropout,
                                        norm_type=norm_type,
                                        residual_scale=res_scale)]
                ch = ch_list[l]

                if current_res in attn_resolutions:
                    # layers.append(SpatialTransformer())
                    layers.append(self.att_type(ch))
                    if conditioning_type.upper() in ['CROSS_ATTENTION']:
                        # TODO: Query dim should match feature map dimensions...
                        layers.append(CrossAttention(query_dim=ch,
                                                     context_dim=d_cond,
                                                     heads=n_xatt_heads,
                                                     dim_head=d_xatt_head,
                                                     dropout=dropout))

                self.down.append(EmbedSequential(*layers))
                input_block_channels.append(ch)

            # Downsampling, except for last level
            if l != n_levels - 1:
                self.down.append(EmbedSequential(DownSample(ch, resamp_with_conv)))
                input_block_channels.append(ch)
                current_res //= 2

        #
        #   Bottom layers
        #

        self.middle = [ResidualBlock(in_ch=ch,
                                     d_time_emb=d_time_emb,
                                     dropout_p=dropout,
                                     norm_type=norm_type,
                                     residual_scale=res_scale)]
        self.middle.append(self.att_type(ch))
        if conditioning_type.upper() in ['CROSS_ATTENTION']:
            self.middle.append(CrossAttention(query_dim=ch,
                                              context_dim=d_cond,
                                              heads=n_xatt_heads,
                                              dim_head=d_xatt_head,
                                              dropout=dropout))
        self.middle.append(ResidualBlock(in_ch=ch,
                                         d_time_emb=d_time_emb,
                                         dropout_p=dropout,
                                         norm_type=norm_type,
                                         residual_scale=res_scale))
        self.middle = EmbedSequential(*self.middle)

        #
        #   Upsampling
        #

        self.up = nn.ModuleList([])

        for l in reversed(range(n_levels)):

            for block_id in range(n_res_blocks + 1):

                layers = [ResidualBlock(in_ch=ch + input_block_channels.pop(),
                                        d_time_emb=d_time_emb,
                                        out_ch=ch_list[l],
                                        dropout_p=dropout,
                                        norm_type=norm_type,
                                        residual_scale=res_scale)]
                ch = ch_list[l]

                if current_res in attn_resolutions:
                    # layers.append(SpatialTransformer())
                    layers.append(self.att_type(ch))
                    if conditioning_type.upper() in ['CROSS_ATTENTION']:
                        layers.append(CrossAttention(query_dim=ch, context_dim=d_cond,
                                                     heads=n_xatt_heads, dim_head=d_xatt_head,
                                                     dropout=dropout))

                if l != 0 and block_id == n_res_blocks:
                    layers.append(UpSample(ch, resamp_with_conv))
                    current_res *= 2

                #
                self.up.append(EmbedSequential(*layers))

        # Output projection
        self.out = EmbedSequential(
            normalization(ch, d_time_emb, norm_type),
            nn.SiLU(),
            nn.Conv2d(in_channels=ch, out_channels=out_ch,
                      kernel_size=3, stride=1, padding=1)
        )

    @property
    def device(self):
        return next(iter(self.parameters())).device

    def forward(self, x: torch.Tensor,
                time_steps: torch.Tensor,
                condition: torch.Tensor | None = None) -> torch.Tensor:

        downsampling_outputs = []

        time_emb = time_step_embedding(ch=self.ch, time_steps=time_steps)
        time_emb = self.time_proj(time_emb)

        if condition is not None:
            condition = self.conditioning_embedding(condition)
            if self.conditioning.upper() == 'CFG_BASIC':
                # Append label/condition embedding to timestep embedding
                assert condition.shape == time_emb.shape, f"{condition.shape=} != {time_emb.shape}"
                time_emb += condition

        for i, m in enumerate(self.down):
            x = m(x, time_emb, condition)
            downsampling_outputs.append(x)

        x = self.middle(x, time_emb, condition)

        for m in self.up:
            x = torch.cat([x, downsampling_outputs.pop()], dim=1)
            x = m(x, time_emb, condition)

        x = self.out(x, time_emb, condition)

        return x
