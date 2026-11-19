""" Source: https://github.com/gigantenbein/UNet-Zoo/ """

import torch
import torch.nn as nn

from gauda.utils.phiseg import convert_batch_to_onehot
from gauda.models.phiseg_layers import Conv2D, Conv2DSequence, ReversibleSequence


class DownConvolutionalBlock(nn.Module):
    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 depth: int = 3,
                 padding: int = 1,
                 pool: bool = True,
                 reversible: bool = False):
        super(DownConvolutionalBlock, self).__init__()

        if depth <= 1:
            raise ValueError

        layers = []
        if pool:
            layers.append(nn.AvgPool2d(kernel_size=2, stride=2, padding=0, ceil_mode=True))

        if reversible:
            layers.append(ReversibleSequence(input_dim, output_dim, reversible_depth=3))
        else:
            layers.append(Conv2D(input_dim, output_dim, kernel_size=3, stride=1, padding=padding))

            for i in range(depth - 1):
                layers.append(Conv2D(output_dim, output_dim, kernel_size=3, stride=1, padding=padding))

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class UpConvolutionalBlock(nn.Module):
    """
        A block consists of an upsampling layer followed by a convolutional layer to reduce the amount of channels and then a DownConvBlock
        If bilinear is set to false, we do a transposed convolution instead of upsampling
    """

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 padding: int = 1,
                 bilinear: bool = True,
                 reversible: bool = False):
        super(UpConvolutionalBlock, self).__init__()
        self.bilinear = bilinear

        if self.bilinear:
            if reversible:
                self.upconv_layer = ReversibleSequence(input_dim, output_dim, reversible_depth=2)
            else:
                self.upconv_layer = nn.Sequential(
                    Conv2D(input_dim, output_dim, kernel_size=3, stride=1, padding=padding),
                    Conv2D(output_dim, output_dim, kernel_size=3, stride=1, padding=padding),
                )

        else:
            raise NotImplementedError

    def forward(self, x: torch.Tensor, bridge: torch.Tensor) -> torch.Tensor:
        if self.bilinear:
            x = nn.functional.interpolate(x, mode='bilinear', scale_factor=2, align_corners=True)
            x = self.upconv_layer(x)

        assert x.shape[3] == bridge.shape[3]
        assert x.shape[2] == bridge.shape[2]
        out = torch.cat([x, bridge], dim=1)

        return out


class SampleZBlock(nn.Module):
    """
    Performs 2 3X3 convolutions and a 1x1 convolution to mu and sigma which are used as parameters for a Gaussian
    for generating z
    """

    def __init__(self,
                 input_dim: int,
                 z_dim0: int = 2,
                 depth: int = 2,
                 reversible: bool = False):
        super(SampleZBlock, self).__init__()
        self.input_dim = input_dim

        layers = []

        if reversible:
            layers.append(ReversibleSequence(input_dim, input_dim, reversible_depth=3))
        else:
            for i in range(depth):
                layers.append(Conv2D(input_dim, input_dim, kernel_size=3, padding=1))

        self.conv = nn.Sequential(*layers)

        self.mu_conv = nn.Sequential(nn.Conv2d(input_dim, z_dim0, kernel_size=1))
        self.sigma_conv = nn.Sequential(nn.Conv2d(input_dim, z_dim0, kernel_size=1),
                                        nn.Softplus())

    def forward(self, pre_z: torch.Tensor) -> (torch.Tensor, torch.Tensor, torch.Tensor):
        pre_z = self.conv(pre_z)
        mu = self.mu_conv(pre_z)
        sigma = self.sigma_conv(pre_z)

        z = mu + sigma * torch.randn_like(sigma, dtype=torch.float32)

        return mu, sigma, z


class Posterior(nn.Module):
    """
    Posterior network of the PHiSeg Module
    For each latent level a sample of the distribution of the latent level is returned

    Parameters
    ----------
    input_channels : Number of input channels, 1 for greyscale,
    is_posterior: if True, the mask is concatenated to the input of the encoder, causing it to be a ConditionalVAE
    """

    def __init__(self,
                 input_channels: int,
                 num_classes: int,
                 num_filters: list[int],
                 padding: int = 1,
                 is_posterior: bool = True,
                 reversible: bool = False,
                 ignore_index: int | None = None,
                 device: str = 'cuda'):
        super(Posterior, self).__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.num_filters = num_filters

        self.latent_levels = 5
        self.resolution_levels = 7
        self.lvl_diff = self.resolution_levels - self.latent_levels

        self.padding = padding
        self.activation_maps = []

        self.device = device

        if is_posterior:
            self.input_channels += num_classes

        self.contracting_path = nn.ModuleList()

        for i in range(self.resolution_levels):
            input = self.input_channels if i == 0 else output
            output = self.num_filters[i]

            pool = False if i == 0 else True

            self.contracting_path.append(DownConvolutionalBlock(input,
                                                                output,
                                                                depth=3,
                                                                padding=padding,
                                                                pool=pool,
                                                                reversible=reversible)
                                         )

        self.upsampling_path = nn.ModuleList()

        for _ in reversed(range(self.latent_levels)):  # iterates from [latent_levels -1, ... ,0]
            input = 2
            output = self.num_filters[0] * 2
            self.upsampling_path.append(
                UpConvolutionalBlock(input, output, padding=padding, reversible=reversible))

        self.sample_z_path = nn.ModuleList()
        for i in reversed(range(self.latent_levels)):
            input = 2 * self.num_filters[0] + self.num_filters[i + self.lvl_diff]
            if i == self.latent_levels - 1:
                input = self.num_filters[i + self.lvl_diff]
                self.sample_z_path.append(SampleZBlock(input, depth=2, reversible=reversible))
            else:
                self.sample_z_path.append(SampleZBlock(input, depth=2, reversible=reversible))

    def forward(self,
                patch: torch.Tensor,
                segm: torch.Tensor | None = None,
                training_prior: bool = False,
                z_list: list[torch.Tensor] | None = None) -> (torch.Tensor, torch.Tensor, torch.Tensor):
        if segm is not None:
            with torch.no_grad():
                segm_one_hot = convert_batch_to_onehot(
                    segm, self.num_classes, self.ignore_index
                ).to(self.device)
                segm_one_hot = segm_one_hot.float()
            patch = torch.cat([patch, torch.add(segm_one_hot, -0.5)], dim=1)

        blocks = []
        z = [None] * self.latent_levels  # contains all hidden z
        sigma = [None] * self.latent_levels
        mu = [None] * self.latent_levels

        x = patch
        for i, down in enumerate(self.contracting_path):
            x = down(x)
            if i != len(self.contracting_path) - 1:
                blocks.append(x)

        pre_conv = x
        for i, sample_z in enumerate(self.sample_z_path):
            if i != 0:
                pre_conv = self.upsampling_path[i - 1](z[-i], blocks[-i])
            mu[-i - 1], sigma[-i - 1], z[-i - 1] = self.sample_z_path[i](pre_conv)
            if training_prior:
                z[-i - 1] = z_list[-i - 1]

        del blocks

        return z, mu, sigma


def increase_resolution(times: int, input_dim: int, output_dim: int):
    """ Increase the resolution by n times for the beginning of the likelihood path"""
    module_list = []
    for i in range(times):
        module_list.append(nn.Upsample(
            mode='bilinear',
            scale_factor=2,
            align_corners=True))
        if i != 0:
            input_dim = output_dim
        module_list.append(Conv2DSequence(input_dim=input_dim, output_dim=output_dim, depth=1))

    return nn.Sequential(*module_list)


class Likelihood(nn.Module):
    # TODO: add latent_level and resolution_levels to exp_config file
    def __init__(self,
                 input_channels: int,
                 num_classes: int,
                 num_filters: list[int],
                 latent_levels: int = 5,
                 resolution_levels: int = 7,
                 image_size: tuple = (128, 128, 1),
                 reversible: bool = False,
                 apply_last_layer: bool = True,
                 padding: int = 1):
        super(Likelihood, self).__init__()

        self.input_channels = input_channels
        self.num_classes = num_classes
        self.num_filters = num_filters

        self.latent_levels = latent_levels
        self.resolution_levels = resolution_levels
        self.lvl_diff = resolution_levels - latent_levels

        self.image_size = image_size
        self.reversible = reversible

        self.padding = padding
        self.activation_maps = []
        self.apply_last_layer = apply_last_layer
        # LIKELIHOOD
        self.likelihood_ups_path = nn.ModuleList()
        self.likelihood_post_ups_path = nn.ModuleList()

        # path for upsampling
        for i in reversed(range(self.latent_levels)):
            input = self.num_filters[i]
            output = self.num_filters[i]
            if reversible:
                self.likelihood_ups_path.append(ReversibleSequence(input_dim=2, output_dim=input, reversible_depth=2))
            else:
                self.likelihood_ups_path.append(Conv2DSequence(input_dim=2, output_dim=input, depth=2))

            self.likelihood_post_ups_path.append(
                increase_resolution(times=self.lvl_diff, input_dim=input, output_dim=input))

        # path after concatenation
        self.likelihood_post_c_path = nn.ModuleList()
        for i in range(latent_levels - 1):
            input = self.num_filters[i] + self.num_filters[i + 1 + self.lvl_diff]
            output = self.num_filters[i + self.lvl_diff]

            if reversible:
                self.likelihood_post_c_path.append(
                    ReversibleSequence(input_dim=input, output_dim=output, reversible_depth=2))
            else:
                self.likelihood_post_c_path.append(Conv2DSequence(input_dim=input, output_dim=output, depth=2))

        self.s_layer = nn.ModuleList()
        output = self.num_classes
        for i in reversed(range(self.latent_levels)):
            input = self.num_filters[i + self.lvl_diff]
            self.s_layer.append(Conv2DSequence(
                input_dim=input, output_dim=output, depth=1, kernel_size=1, activation=torch.nn.Identity,
                norm=torch.nn.Identity))

    def forward(self, z: torch.Tensor) -> list[torch.Tensor]:
        """Likelihood network which takes list of latent variables z with dimension latent_levels"""
        s = [None] * self.latent_levels
        post_z = [None] * self.latent_levels
        post_c = [None] * self.latent_levels

        # start from the downmost layer and the last filter
        for i in range(self.latent_levels):
            assert z[-i - 1].shape[1] == 2
            assert z[-i - 1].shape[2] == self.image_size[1] * 2 ** (-self.resolution_levels + 1 + i)
            post_z[-i - 1] = self.likelihood_ups_path[i](z[-i - 1])

            post_z[-i - 1] = self.likelihood_post_ups_path[i](post_z[-i - 1])
            assert post_z[-i - 1].shape[2] == self.image_size[1] * 2 ** (-self.latent_levels + i + 1)
            assert post_z[-i - 1].shape[1] == self.num_filters[-i - 1 - self.lvl_diff], '{} != {}'.format(
                post_z[-i - 1].shape[1], self.num_filters[-i - 1])

        post_c[self.latent_levels - 1] = post_z[self.latent_levels - 1]

        for i in reversed(range(self.latent_levels - 1)):
            ups_below = nn.functional.interpolate(
                post_c[i + 1],
                mode='bilinear',
                scale_factor=2,
                align_corners=True)

            assert post_z[i].shape[3] == ups_below.shape[3]
            assert post_z[i].shape[2] == ups_below.shape[2]

            # Reminder: Pytorch standard is NCHW, TF NHWC
            concat = torch.cat([post_z[i], ups_below], dim=1)

            post_c[i] = self.likelihood_post_c_path[i](concat)

        for i, block in enumerate(self.s_layer):
            s_in = block(post_c[-i - 1])  # no activation in the last layer
            s[-i - 1] = torch.nn.functional.interpolate(s_in, size=[self.image_size[1], self.image_size[2]],
                                                        mode='nearest')

        return s


class PHISeg(nn.Module):
    """
    A PHISeg (https://arxiv.org/abs/1906.04045) implementation.

    Attributes:
        input_channels (int): Number of channels in the input image (1 for greyscale, 3 for RGB).
        num_classes (int): Number of classes for segmentation.
        num_filters (list[int]): Number of filters per layer in the network.
        latent_levels (int): Number of levels in the latent space.
        latent_dim (int): Dimensionality of the latent space.
        initializers: Initializers for the network layers (if any).
        no_convs_fcomb (int): Number of convolutional layers in the combining network.
        beta (float): Hyperparameter for the ELBO loss.
        image_size (tuple): Size of the input images.
        reversible (bool): If True, makes the network reversible.
        apply_last_layer (bool): If True, applies the last layer in the network.
        exponential_weighting (bool): If True, uses exponential weighting in the loss function.
        padding (int): Padding size for convolutional layers.
    """

    def __init__(self,
                 input_channels: int,
                 num_classes: int,
                 num_filters: list[int],
                 latent_levels: int = 5,
                 latent_dim: int = 2,
                 initializers=None,
                 no_convs_fcomb: int = 4,
                 beta: float = 10.0,
                 image_size: tuple = (128, 128, 1),
                 reversible: bool = False,
                 apply_last_layer: bool = True,
                 exponential_weighting: bool = True,
                 padding: int = 1,
                 ignore_index: int | None = None,
                 device: str = 'cuda'):
        super(PHISeg, self).__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.num_filters = num_filters
        self.ignore_index = ignore_index

        self.latent_levels = latent_levels
        self.image_size = image_size

        self.loss_tot = 0

        self.loss_dict = {}
        self.kl_divergence_loss_weight = 1.0

        self.beta = 1.0

        self.padding = padding
        self.activation_maps = []
        self.apply_last_layer = apply_last_layer
        self.exponential_weighting = exponential_weighting
        self.exponential_weight = 4  # default was 4
        self.residual_multinoulli_loss_weight = 1.0

        self.kl_divergence_loss = 0
        self.reconstruction_loss = 0

        self.posterior = Posterior(input_channels, num_classes, num_filters,
                                   padding=True, reversible=reversible,
                                   ignore_index=ignore_index, device=device)
        self.likelihood = Likelihood(input_channels, num_classes, num_filters,
                                     apply_last_layer=True, padding=True, image_size=self.image_size,
                                     reversible=reversible)
        self.prior = Posterior(input_channels, num_classes, num_filters,
                               padding=True, is_posterior=False, reversible=reversible, device=device)

        self.s_out_list = [None] * self.latent_levels
        self.s_out_list_with_softmax = [None] * self.latent_levels

    def sample_posterior(self) -> list[torch.Tensor]:
        """
        Samples from the posterior distribution using the current model parameters.

        Returns:
            list[torch.Tensor]: A list of tensors representing samples from the posterior.
        """
        # Assuming posterior_mu and posterior_sigma are lists of tensors
        z_sample = [mu + sigma * torch.randn_like(sigma) for mu, sigma in zip(self.posterior_mu, self.posterior_sigma)]
        return z_sample

    def sample_prior(self) -> list[torch.Tensor]:
        """
        Samples from the prior distribution using the current model parameters.

        Returns:
            list[torch.Tensor]: A list of tensors representing samples from the prior.
        """
        # Assuming prior_mu and prior_sigma are lists of tensors
        z_sample = [mu + sigma * torch.randn_like(sigma) for mu, sigma in zip(self.prior_mu, self.prior_sigma)]
        return z_sample

    def sample(self, testing: bool = True):
        """
        Generates a segmentation sample from the model.

        Args:
            testing (bool): If True, samples from the prior; otherwise, raises NotImplementedError.

        Returns:
            torch.Tensor: Generated segmentation sample.
        """
        if testing:
            sample, _ = self.reconstruct(self.sample_prior(), use_softmax=False)
            return sample
        else:
            raise NotImplementedError

    def predict(self, patch: torch.Tensor) -> torch.Tensor:
        """Draw one stochastic segmentation from the image-conditioned prior."""
        z, self.prior_mu, self.prior_sigma = self.prior(patch, training_prior=False)
        logits, _ = self.reconstruct(z, use_softmax=False)
        return logits

    def reconstruct(self, z_posterior: list[torch.Tensor], use_softmax: bool = True):
        """
        Reconstructs the output from the given latent space posterior representation.

        Args:
            z_posterior (list[torch.Tensor]): The latent space representation.
            use_softmax (bool): If True, applies softmax to the output.

        Returns:
            tuple: Accumulated output and layer-wise reconstruction.
        """
        layer_recon = self.likelihood(z_posterior)
        return self.accumulate_output(layer_recon, use_softmax=use_softmax), layer_recon

    def forward(self, patch: torch.Tensor, mask: torch.Tensor, training: bool = True) -> list[torch.Tensor]:
        """
        Forward pass through the PHISeg model.

        Args:
            patch (torch.Tensor): Input image patch in (N, C, H, W)
            mask (torch.Tensor): Corresponding segmentation mask in (N, 1, H, W)
            training (bool): If True, model is in training mode; otherwise, in evaluation mode.

        Returns:
            list[torch.Tensor]: Segmentation predictions at different levels of the model.
        """

        if training:
            self.posterior_latent_space, self.posterior_mu, self.posterior_sigma = self.posterior(patch, mask)
            self.prior_latent_space, self.prior_mu, self.prior_sigma = self.prior(patch,
                                                                                  training_prior=True,
                                                                                  z_list=self.posterior_latent_space)
            self.s_out_list = self.likelihood(self.posterior_latent_space)
        else:
            self.posterior_latent_space, self.posterior_mu, self.posterior_sigma = self.posterior(patch, mask)
            self.prior_latent_space, self.prior_mu, self.prior_sigma = self.prior(patch, training_prior=False)
            self.s_out_list = self.likelihood(self.prior_latent_space)

        return self.s_out_list

    def accumulate_output(self, output_list: list[torch.Tensor], use_softmax: bool = False) -> torch.Tensor:
        """
        Accumulates the outputs from all levels of the network.

        This method sums up the segmentation predictions from all levels of the network.
        Optionally applies a softmax function to the final accumulated output.

        Args:
            output_list (list[torch.Tensor]): A list of output tensors from each level of the network.
            use_softmax (bool): If True, applies softmax to the final accumulated output.

        Returns:
            torch.Tensor: The accumulated output tensor.
        """
        """
        # Using torch.stack to create a new dimension and sum along it
        s_accum = torch.sum(torch.stack(output_list, dim=0), dim=0)

        if use_softmax:
            return torch.nn.functional.softmax(s_accum, dim=1)
        return s_accum
        """
        # Using torch.stack to create a new dimension and sum along it
        s_accum = torch.sum(torch.stack(output_list, dim=0), dim=0)

        if use_softmax:
            return torch.nn.functional.softmax(s_accum, dim=1)
        return s_accum


    def KL_two_gauss_with_diag_cov(self,
                                   mu0: torch.Tensor,
                                   sigma0: torch.Tensor,
                                   mu1: torch.Tensor,
                                   sigma1: torch.Tensor) -> torch.Tensor:
        """
        Calculates the Kullback-Leibler divergence between two Gaussian distributions with diagonal covariance matrices.
        TODO: Can be moved outside of the class

        Args:
            mu0 (torch.Tensor): Mean of the first Gaussian distribution.
            sigma0 (torch.Tensor): Standard deviation of the first Gaussian distribution.
            mu1 (torch.Tensor): Mean of the second Gaussian distribution.
            sigma1 (torch.Tensor): Standard deviation of the second Gaussian distribution.

        Returns:
            torch.Tensor: The calculated KL divergence.
        """
        sigma0_fs = torch.mul(torch.flatten(sigma0, start_dim=1), torch.flatten(sigma0, start_dim=1))
        sigma1_fs = torch.mul(torch.flatten(sigma1, start_dim=1), torch.flatten(sigma1, start_dim=1))

        logsigma0_fs = torch.log(sigma0_fs + 1e-10)
        logsigma1_fs = torch.log(sigma1_fs + 1e-10)

        mu0_f = torch.flatten(mu0, start_dim=1)
        mu1_f = torch.flatten(mu1, start_dim=1)

        return torch.mean(
            0.5 * torch.sum(
                torch.div(
                    sigma0_fs + torch.mul((mu1_f - mu0_f), (mu1_f - mu0_f)),
                    sigma1_fs + 1e-10)
                + logsigma1_fs - logsigma0_fs - 1, dim=1)
        )

    def calculate_hierarchical_KL_div_loss(self) -> torch.Tensor:
        """
        Calculates the hierarchical KL divergence loss across all levels of the latent space.

        This method computes the KL divergence loss for each level of the latent space,
        weighted by the level's significance.

        Returns:
            torch.Tensor: Total KL divergence loss summed across all levels.
        """
        prior_sigma_list = self.prior_sigma
        prior_mu_list = self.prior_mu
        posterior_sigma_list = self.posterior_sigma
        posterior_mu_list = self.posterior_mu

        if self.exponential_weighting:
            level_weights = [self.exponential_weight ** i for i in list(range(self.latent_levels))]
        else:
            level_weights = [1] * self.exp_config.latent_levels

        for ii, mu_i, sigma_i in zip(reversed(range(self.latent_levels)),
                                     reversed(posterior_mu_list),
                                     reversed(posterior_sigma_list)):
            self.loss_dict['KL_divergence_loss_lvl%d' % ii] = level_weights[ii] * self.KL_two_gauss_with_diag_cov(
                mu_i,
                sigma_i,
                prior_mu_list[ii],
                prior_sigma_list[ii])

            self.loss_tot += self.kl_divergence_loss_weight * self.loss_dict['KL_divergence_loss_lvl%d' % ii]

        return self.loss_tot

    def multinoulli_loss(self, reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Computes the multinoulli loss between the reconstruction and the target segmentation.
        TODO: Can be moved outside of the class

        Args:
            reconstruction (torch.Tensor): The reconstructed output of the network.
            target (torch.Tensor): The target segmentation mask.

        Returns:
            torch.Tensor: Calculated multinoulli loss.
        """
        criterion = torch.nn.CrossEntropyLoss(
            reduction='none',
            ignore_index=self.ignore_index if self.ignore_index is not None else -100,
        )

        batch_size = reconstruction.shape[0]

        recon_flat = reconstruction.view(batch_size, self.num_classes, -1)
        target_flat = target.view(batch_size, -1).long()
        return torch.mean(
            torch.sum(criterion(target=target_flat, input=recon_flat), dim=1)
        )

    def residual_multinoulli_loss(self, reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Calculates the residual multinoulli loss for the hierarchical model.

        This method computes the multinoulli loss at each level and accumulates it across all levels.

        TODO: Expected shapes of reconstruction and target?

        Args:
            reconstruction (list[torch.Tensor]): List of reconstructed outputs at each level of the network.
            target (torch.Tensor): The target segmentation mask.

        Returns:
            torch.Tensor: Total accumulated multinoulli loss.
        """
        self.s_accumulated = [None] * self.latent_levels

        for ii, s_ii in zip(reversed(range(self.latent_levels)),
                            reversed(reconstruction)):
            self.s_accumulated[ii] = s_ii if ii == self.latent_levels - 1 else self.s_accumulated[ii + 1] + s_ii
            self.loss_dict['residual_multinoulli_loss_lvl%d' % ii] = \
                self.multinoulli_loss(self.s_accumulated[ii], target)
            self.loss_tot += self.residual_multinoulli_loss_weight * self.loss_dict[
                'residual_multinoulli_loss_lvl%d' % ii]

        return self.loss_tot

    def kl_divergence(self) -> torch.Tensor:
        """
        Wrapper method for calculating the KL divergence loss.

        Returns:
            torch.Tensor: The calculated KL divergence loss.
        """
        loss = self.calculate_hierarchical_KL_div_loss()
        return loss

    def elbo(self, segm: torch.Tensor, reconstruct_posterior_mean: bool = False):
        """
        Computes the Evidence Lower Bound (ELBO) of the log-likelihood of P(Y|X).

        This method calculates the ELBO, which includes the reconstruction loss and the KL divergence loss.

        Args:
            segm (torch.Tensor): The segmentation mask.
            reconstruct_posterior_mean (bool): If True, reconstructs using the posterior mean.

        Returns:
            torch.Tensor: The calculated ELBO.
        """
        self.loss_tot = 0
        z_posterior = self.posterior_latent_space

        self.kl_divergence_loss = self.kl_divergence()

        # Here we use the posterior sample sampled above
        # self.reconstruction, layer_reconstruction = self.reconstruct(z_posterior=z_posterior, use_softmax=False)

        self.reconstruction_loss = self.residual_multinoulli_loss(reconstruction=self.s_out_list, target=segm)

        # return self.reconstruction_loss + self.kl_divergence_loss_weight * self.kl_divergence_loss
        return self.loss_tot

    def loss(self, segm):
        """
        Calculates the loss for a given segmentation mask.

        This is a wrapper method that internally computes the ELBO.

        TODO: Remove? We can call self.elbo() directly

        Args:
            segm (torch.Tensor): The segmentation mask.

        Returns:
            torch.Tensor: The computed loss.
        """
        return self.elbo(segm)
