import torch
import torch.nn as nn
import torch.nn.functional as F

from gauda.models.attention import SelfAttn
from gauda.models.residual import ResidualBlock, normalization


class DownSample(nn.Module):

    """ Down-sampling by strided convolution + padding"""

    def __init__(self,
                 ch: int,
                 with_conv: bool = True):
        """ Creates class instance.

        :param ch: Channel dimension
        """

        super(DownSample, self).__init__()

        self.with_conv = with_conv

        if with_conv:
            self.down = nn.Conv2d(in_channels=ch, out_channels=ch, kernel_size=3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.with_conv:
            # Asymmetric padding
            pad = (0, 1, 0, 1)
            x = torch.nn.functional.pad(x, pad, mode="constant", value=0)
            x = self.down(x)
        else:
            x = torch.nn.functional.avg_pool2d(x, kernel_size=2, stride=2)
        return x


class DownSample3D(nn.Module):

    """ Down-sampling by strided convolution + padding"""

    def __init__(self,
                 ch: int,
                 with_conv: bool = True):
        """ Creates class instance.

        :param ch: Channel dimension
        """

        super(DownSample3D, self).__init__()

        self.with_conv = with_conv

        if with_conv:
            # self.down = nn.Conv3d(in_channels=ch, out_channels=ch, kernel_size=(1, 3, 3), stride=2, padding=0)
            self.down = nn.Conv3d(in_channels=ch, out_channels=ch, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.with_conv:
            # Asymmetric padding for 3D
            # pad = (0, 1, 0, 1, 0, 1)  # pad depth, height, and width
            pad = (0, 1, 0, 1, 0, 0)  # pad only height and width
            x = torch.nn.functional.pad(x, pad, mode="constant", value=0)
            x = self.down(x)
        else:
            # x = torch.nn.functional.avg_pool3d(x, kernel_size=2, stride=2)
            x = torch.nn.functional.avg_pool3d(x, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        return x


class UpSample(nn.Module):

    """ Up-sampling by interpolation """

    def __init__(self,
                 ch: int,
                 with_conv: bool = True,
                 interpol_mode: str = 'nearest'):
                 # interpol_mode: str = 'bilinear'):
        """ Creates class instance.

        :param ch:
        """
        super(UpSample, self).__init__()

        self.interpol_mode = interpol_mode

        if with_conv:
            self.up = nn.Conv2d(in_channels=ch, out_channels=ch,
                                kernel_size=3, stride=1, padding=1)
        else:
            self.up = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # TODO: Make interpolation mode modular to work with different modalities?
        x = F.interpolate(x, scale_factor=2.0, mode=self.interpol_mode)

        return self.up(x)


class UpSample3D(nn.Module):

    """ 3D Up-sampling by interpolation """

    def __init__(self,
                 ch: int,
                 with_conv: bool = True):
        """ Creates class instance.

        :param ch:
        """
        super(UpSample3D, self).__init__()

        if with_conv:
            self.up = nn.Conv3d(in_channels=ch, out_channels=ch,
                                kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        else:
            self.up = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # TODO: Double check for interpolation type / method
        # x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        x = F.interpolate(x, scale_factor=(1.0, 2.0, 2.0), mode="trilinear", align_corners=False)

        return self.up(x)


class Encoder(nn.Module):

    def __init__(self,
                 *,
                 in_shape: tuple,
                 ch: int,
                 ch_mult: list[int],
                 z_ch: int,
                 n_res_blocks: int,
                 attn_resolutions: list,
                 dropout: float = 0.,
                 resamp_with_conv: bool = True,
                 double_z: bool = True,
                 norm_type: str = 'GN',
                 d_timestep_embedding: int | None = None,
                 use_linear_attn: bool = False,
                 attn_type: str = 'vanilla'
                 ):

        """ Creates class instance.

        :param in_shape: Input image/map shape in (C, H, W)
        :param ch: Hidden channel dimension
        :param ch_mult: Multiplier for Hidden channel dimension per level
        :param z_ch: Latent representation channel dimension
        :param n_res_blocks: Number of residual blocks at each level
        :param attn_resolutions: List of resolutions to use attention at
        :param dropout: Dropout probability
        :param resamp_with_conv: To use convolution for resampling
        :param double_z: To double z size in output convolution layer
        :param use_linear_attn: To use linear attn # TODO
        :param attn_type: Type of attention layers # TODO
        """

        super(Encoder, self).__init__()
        self.n_res = len(ch_mult)
        self.n_res_blocks = n_res_blocks
        in_ch = in_shape[0]
        resolution = in_shape[-1]

        # Input convolution
        self.conv_in = nn.Conv2d(in_channels=in_ch, out_channels=ch,
                                 kernel_size=3, stride=1, padding=1)

        current_res = resolution
        ch_list = [m * ch for m in [1] + ch_mult]

        # Downsampling
        self.down = nn.ModuleList()
        for lvl in range(self.n_res):
            res_blocks = nn.ModuleList()
            attn_blocks = nn.ModuleList()
            for _ in range(n_res_blocks):
                res_blocks.append(ResidualBlock(in_ch=ch,
                                                out_ch=ch_list[lvl + 1],
                                                d_time_emb=0,
                                                dropout_p=dropout))
                ch = ch_list[lvl + 1]
                if current_res in attn_resolutions:
                    attn_blocks.append(SelfAttn(ch))
            down = nn.Module()
            down.block = res_blocks
            down.attn = attn_blocks
            if lvl != self.n_res - 1:
                down.downsample = DownSample(ch, resamp_with_conv)
                current_res //= 2
            else:
                down.downsample = nn.Identity()

            self.down.append(down)

        # Bottom layers
        self.mid = nn.Module()
        self.mid.block_1 = ResidualBlock(in_ch=ch, out_ch=ch)
        self.mid.attn_1 = SelfAttn(channels=ch)
        self.mid.block_2 = ResidualBlock(in_ch=ch, out_ch=ch)
        self.norm_out = normalization(ch, d_timestep_embedding, norm_type)
        self.conv_out = nn.Conv2d(in_channels=ch, out_channels=2 * z_ch if double_z else z_ch,
                                  kernel_size=3, stride=1, padding=1)

    def forward(self, img: torch.Tensor,
                t_emb: torch.Tensor | None = None,
                cond: torch.Tensor | None = None):

        x = self.conv_in(img)

        for down in self.down:
            for block in down.block:
                x = block(x)
            for att in down.attn:
                x = att(x)
            x = down.downsample(x)

        x = self.mid.block_1(x)
        x = self.mid.attn_1(x)
        x = self.mid.block_2(x)

        x = self.conv_out(F.silu(self.norm_out(x)))
        return x


class Decoder(nn.Module):

    def __init__(self,
                 *,
                 out_shape: tuple,
                 ch: int,
                 ch_mult: list[int],
                 z_ch: int,
                 n_res_blocks: int,
                 attn_resolutions: list[int],
                 dropout: float = 0.,
                 resamp_with_conv: bool = True,
                 give_pre_end: bool = False,
                 tanh_out: bool = False,
                 norm_type: str = 'GN',
                 d_timestep_embedding: int | None = None,
                 use_linear_attn: bool = False,
                 attn_type: str = 'vanilla'):

        """ Creates class instance.

        :param out_shape: Output image/map shape in (C, H, W)
        :param ch: Hidden channel dimension
        :param ch_mult: Multiplier for Hidden channel dimension per level
        :param z_ch: Latent representation channel dimension
        :param n_res_blocks: Number of residual blocks at each level
        :param attn_resolutions: List of resolutions to use attention at
        :param dropout: Dropout probability
        :param resamp_with_conv: To use convolution for resampling
        :param give_pre_end: To return hidden feature map before output convolution
        :param tanh_out: To apply tanh nonlinearity to output image
        :param use_linear_attn: To use linear attn # TODO
        :param attn_type: Type of attention layers # TODO
        """

        super(Decoder, self).__init__()
        resolution = out_shape[-1]
        n_res = len(ch_mult)
        ch_list = [m * ch for m in ch_mult]
        ch = ch_list[-1]
        self.give_pre_end = give_pre_end
        self.tanh_out = tanh_out

        # Input convolution
        self.conv_in = nn.Conv2d(in_channels=z_ch, out_channels=ch,
                                 kernel_size=3, stride=1, padding=1)

        # Bottom Layers
        self.mid = nn.Module()
        self.mid.block_1 = ResidualBlock(in_ch=ch, out_ch=ch,
                                         d_time_emb=0, dropout_p=dropout)
        self.mid.attn_1 = SelfAttn(ch)
        self.mid.block_2 = ResidualBlock(in_ch=ch, out_ch=ch,
                                         d_time_emb=0, dropout_p=dropout)

        # Upsampling
        self.up = nn.ModuleList()
        curr_res = resolution // 2 ** (n_res - 1)
        self.z_shape = (1, z_ch, curr_res, curr_res)
        for lvl in reversed(range(n_res)):
            res_blocks = nn.ModuleList()
            attn_blocks = nn.ModuleList()
            for _ in range(n_res_blocks + 1):
                res_blocks.append(ResidualBlock(in_ch=ch, out_ch=ch_list[lvl],
                                                d_time_emb=0, dropout_p=dropout))
                ch = ch_list[lvl]
                if curr_res in attn_resolutions:
                    attn_blocks.append(SelfAttn(ch))
            up = nn.Module()
            up.block = res_blocks
            up.attn = attn_blocks
            if lvl != 0:
                up.upsample = UpSample(ch, resamp_with_conv)
                curr_res *= 2
            else:
                up.upsample = nn.Identity()

            self.up.insert(0, up)

        self.norm_out = normalization(ch, d_timestep_embedding, norm_type)
        self.conv_out = nn.Conv2d(in_channels=ch, out_channels=out_shape[0],
                                  kernel_size=3, stride=1, padding=1)

    def forward(self, z: torch.Tensor,
                t_emb: torch.Tensor | None = None,
                cond: torch.Tensor | None = None
                ):
        h = self.conv_in(z)
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)
        for up in reversed(self.up):
            for block in up.block:
                h = block(h)
            for att in up.attn:
                h = att(h)
            h = up.upsample(h)
        if self.give_pre_end:
            return h
        img = self.conv_out(F.silu(self.norm_out(h)))
        if self.tanh_out:
            img = torch.tanh(img)
        return img
