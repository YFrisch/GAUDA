import torch
import torch.nn as nn
import revtorch as rv


class Conv2D(nn.Module):
    """
    2D Convolutional layer with customizable parameters and normalisation layer.

    Attributes:
        input_dim (int): The number of input channels.
        output_dim (int): The number of output channels.
        kernel_size (int): The size of the convolution kernel.
        stride (int): The stride of the convolution.
        padding (int): The padding added to both sides of the input.
        activation (torch.nn): Activation function to use.
        norm (torch.nn): Normalisation function to use.
        norm_before_activation (bool): Whether to apply normalisation before activation.
    """

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 kernel_size: int = 3,
                 stride: int = 1,
                 padding: int = 1,
                 activation=torch.nn.ReLU,
                 norm=torch.nn.BatchNorm2d,
                 norm_before_activation: bool = True):

        """
            Initializes the Conv2D layer.
        """

        super(Conv2D, self).__init__()

        if kernel_size == 3:
            padding = 1
        else:
            padding = 0

        layers = []
        layers.append(nn.Conv2d(input_dim, output_dim, kernel_size=kernel_size, stride=stride, padding=padding))
        if norm_before_activation:
            layers.append(norm(num_features=output_dim, eps=1e-3, momentum=0.01))
            layers.append(activation())
        else:
            layers.append(activation())
            layers.append(norm(num_features=output_dim, eps=1e-3, momentum=0.01))

        self.convolution = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convolution(x)


class Conv2DSequence(nn.Module):
    """Block with multiple sequential 2D convolutions with ReLU activations inbetween. """

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 kernel_size: int = 3,
                 depth: int = 2,
                 activation=torch.nn.ReLU,
                 norm=torch.nn.BatchNorm2d,
                 norm_before_activation: bool = True):
        super(Conv2DSequence, self).__init__()

        assert depth >= 1
        if kernel_size == 3:
            padding = 1
        else:
            padding = 0

        layers = []
        for i in range(depth):
            layers.append(
                Conv2D(input_dim=input_dim if i == 0 else output_dim,
                       output_dim=output_dim, kernel_size=kernel_size, padding=padding, activation=activation, norm=norm,
                       norm_before_activation=norm_before_activation))

        self.convolution = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convolution(x)


class ReversibleSequence(nn.Module):
    """
        Reversible sequence of n convolutions with ReLU activation and BN.
        There is an initial 1x1 convolution to get to the desired number of channels.
    """

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 reversible_depth: int = 3,
                 kernel_size: int = 3):
        super(ReversibleSequence, self).__init__()

        if input_dim != output_dim:
            self.inital_conv = Conv2D(input_dim, output_dim, kernel_size=1)
        else:
            self.inital_conv = nn.Identity()

        blocks = []
        for i in range(reversible_depth):
            # f and g must both be a nn.Module with output shape equal to input shape
            f_func = nn.Sequential(Conv2D(output_dim // 2, output_dim // 2, kernel_size=kernel_size, padding=1))
            g_func = nn.Sequential(Conv2D(output_dim // 2, output_dim // 2, kernel_size=kernel_size, padding=1))

            # Reversible block with f and g functions
            blocks.append(rv.ReversibleBlock(f_func, g_func))

        # pack all reversible blocks into a reversible sequence
        self.sequence = rv.ReversibleSequence(nn.ModuleList(blocks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.inital_conv(x)
        return self.sequence(x)

