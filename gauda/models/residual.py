import torch
import torch.nn as nn

from gauda.utils.model import normalization, AdaGN


class EmbedLayer(nn.Sequential):

    def forward(self, x: torch.Tensor,
                t_emb: torch.Tensor | None = None,
                cond: torch.Tensor | None = None):
        for layer in self:
            if isinstance(layer, AdaGN):
                x = layer(x, t_emb)
            else:
                x = layer(x)
        return x


class ResidualBlock(nn.Module):

    def __init__(self,
                 in_ch: int,
                 d_time_emb: int | None = None,
                 dropout_p: float = 0.,
                 residual_scale: float = 1.0,
                 conv_shortcut: bool = False,
                 norm_type: str = 'GN',
                 out_ch=None):

        """ Creates class instance.

        :param in_ch: Input channel dimension
        :param d_time_emb: Time embedding channel dimension
        :param dropout_p: Dropout probability
        :param conv_shortcut:
        :param out_ch: Output channel dimension (= in_ch if None)
        """

        super(ResidualBlock, self).__init__()
        self.residual_scale = residual_scale

        if out_ch is None:
            out_ch = in_ch

        self.in_layers = EmbedLayer(*nn.Sequential(
            normalization(in_ch, d_time_emb, norm_type),
            nn.SiLU(),
            nn.Conv2d(in_channels=in_ch, out_channels=out_ch,
                      kernel_size=3, stride=1, padding=1)
        ))

        if d_time_emb is not None and d_time_emb > 0:
            self.emb_layers = EmbedLayer(*nn.Sequential(
                nn.SiLU(),
                nn.Linear(d_time_emb, out_ch)
            ))

        self.out_layers = EmbedLayer(*nn.Sequential(
            # normalization(out_ch, d_time_emb, norm_type),
            normalization(out_ch, out_ch, norm_type),
            nn.SiLU(),
            nn.Dropout(dropout_p),
            nn.Conv2d(in_channels=out_ch, out_channels=out_ch,
                      kernel_size=3, stride=1, padding=1)
        ))

        if out_ch == in_ch:
            self.skip_connection = nn.Identity()
        else:
            if conv_shortcut:
                self.skip_connection = nn.Conv2d(in_channels=in_ch, out_channels=out_ch,
                                                 kernel_size=3, stride=1, padding=1)
            else:
                self.skip_connection = nn.Conv2d(in_channels=in_ch, out_channels=out_ch,
                                                 kernel_size=1, stride=1, padding=0)

    def forward(self,
                x: torch.Tensor,
                time_emb: torch.Tensor | None = None,
                cond: torch.Tensor | None = None) -> torch.Tensor:

        h = self.in_layers(x, time_emb, cond)
        if time_emb is not None:
            time_emb = self.emb_layers(time_emb, None, None).type(h.dtype)
            h = h + time_emb[:, :, None, None]

        h = self.out_layers(h, time_emb, cond)
        return self.skip_connection(x) + h * self.residual_scale


class ResidualBlock3D(nn.Module):

    def __init__(self,
                 in_ch: int,
                 d_time_emb: int = 0,
                 dropout_p: float = 0.,
                 conv_shortcut: bool = False,
                 norm_type: str = 'GN',
                 d_timestep_embedding: int | None = None,
                 out_ch=None):

        """ Creates class instance.

            Uses space-only 3D convolution (kernel_size=(1,3,3)

        :param in_ch: Input channel dimension
        :param d_time_emb: Time embedding channel dimension
        :param dropout_p: Dropout probability
        :param conv_shortcut:
        :param out_ch: Output channel dimension (= in_ch if None)
        """

        super(ResidualBlock3D, self).__init__()

        if out_ch is None:
            out_ch = in_ch

        self.in_layers = nn.Sequential(
            normalization(in_ch, d_timestep_embedding, norm_type),
            nn.SiLU(),
            nn.Conv3d(in_channels=in_ch, out_channels=out_ch,
                      kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        )

        if d_time_emb > 0:
            self.emb_layers = nn.Sequential(
                nn.SiLU(),
                nn.Linear(d_time_emb, out_ch)
            )

        self.out_layers = nn.Sequential(
            normalization(out_ch, d_timestep_embedding, norm_type),
            nn.SiLU(),
            nn.Dropout(dropout_p),
            nn.Conv3d(in_channels=out_ch, out_channels=out_ch,
                      kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        )

        if out_ch == in_ch:
            self.skip_connection = nn.Identity()
        else:
            if conv_shortcut:
                self.skip_connection = nn.Conv3d(in_channels=in_ch, out_channels=out_ch,
                                                 kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
            else:
                self.skip_connection = nn.Conv3d(in_channels=in_ch, out_channels=out_ch,
                                                 kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor = None) -> torch.Tensor:

        h = self.in_layers(x)
        if time_emb is not None:
            time_emb = self.emb_layers(time_emb).type(h.dtype)
            h = h + time_emb[:, :, None, None, None]
        h = self.out_layers(h)
        return self.skip_connection(x) + h
