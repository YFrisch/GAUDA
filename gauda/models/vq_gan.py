import functools

import torch
import torch.nn as nn

from gauda.models.quantization import VectorQuantizer2 as VectorQuantizer


class Patch_GAN_Discriminator(nn.Module):
    """(https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/models/networks.py#L538)"""

    def __init__(self,
                 in_ch: int = 3,
                 num_filters_last: int = 64,
                 n_layers: int = 3,
                 norm_layer: functools.partial = nn.InstanceNorm2d):

        super(Patch_GAN_Discriminator, self).__init__()
        if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm2d has affine parameters
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        kernel_w = 4
        padding_w = 1
        num_filters_mult = 1

        layers = [nn.Conv2d(in_channels=in_ch, out_channels=num_filters_last,
                            kernel_size=4, stride=2, padding=1),
                  nn.LeakyReLU(0.2, True)]

        for i in range(1, n_layers + 1):
            num_filters_mult_prev = num_filters_mult
            num_filters_mult = min(2 ** i, 8)
            layers += [
                nn.Conv2d(in_channels=num_filters_last * num_filters_mult_prev,
                          out_channels=num_filters_last * num_filters_mult,
                          kernel_size=kernel_w,
                          stride=2 if i < n_layers else 1,
                          padding=padding_w,
                          bias=use_bias),
                norm_layer(num_filters_last * num_filters_mult),
                nn.LeakyReLU(0.2, True)
            ]

        layers.append(nn.Conv2d(in_channels=num_filters_last * num_filters_mult, out_channels=1,
                                kernel_size=kernel_w, stride=1, padding=padding_w))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class VQ_GAN(nn.Module):

    def __init__(self,
                 z_ch: int,
                 n_embed: int,
                 embed_dim: int,
                 encoder: nn.Module,
                 decoder: nn.Module):

        super(VQ_GAN, self).__init__()

        self.encoder = encoder
        self.decoder = decoder

        self.quantize = VectorQuantizer(n_e=n_embed, e_dim=embed_dim, beta=0.25)

        self.quant_conv = nn.Conv2d(in_channels=z_ch, out_channels=embed_dim,
                                    kernel_size=1, stride=1, padding=0)

        self.post_quant_conv = nn.Conv2d(in_channels=embed_dim, out_channels=z_ch,
                                         kernel_size=1, stride=1, padding=0)

    def encode(self, x: torch.Tensor) -> (torch.Tensor, float, tuple):
        h = self.encoder(x)
        h = self.quant_conv(h)
        quant, emb_loss, info = self.quantize(h)
        return quant, emb_loss, info

    def decode(self, quant: torch.Tensor) -> torch.Tensor:
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec

    def forward(self, inp: torch.Tensor, return_pred_indices: bool = False):
        quant, diff, (_, _, ind) = self.encode(inp)
        dec = self.decode(quant)
        if return_pred_indices:
            return dec, diff, ind
        return dec, diff

    def calculate_lambda(self, perceptual_loss: torch.FloatTensor, gan_loss: torch.FloatTensor) -> torch.FloatTensor:
        last_layer_weight = self.decoder.conv_out.weight
        percep_loss_grads = torch.autograd.grad(perceptual_loss, last_layer_weight, retain_graph=True)[0]
        gan_loss_grads = torch.autograd.grad(gan_loss, last_layer_weight, retain_graph=True)[0]

        lambd = torch.norm(percep_loss_grads) / (torch.norm(gan_loss_grads) + 1e-4)
        lambd = torch.clamp(lambd, 0, 1e4).detach()
        return 0.8 * lambd

    @staticmethod
    def adopt_weight(disc_factor: float, step: int, step_threshold: int, value: float = 0.) -> float:
        if step < step_threshold:
            disc_factor = value
        return disc_factor
