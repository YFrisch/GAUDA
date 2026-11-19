import torch
import torch.nn.functional as F
from torch import nn, einsum
from einops import rearrange, repeat

from gauda.utils.model import normalization, AdaGN


class EmbedSequentialLayers(nn.Sequential):

    def forward(self, x: torch.Tensor,
                t_emb: torch.Tensor | None = None,
                cond: torch.Tensor | None = None):
        for layer in self:
            if isinstance(layer, AdaGN):
                x = layer(x, t_emb)
            else:
                x = layer(x)
        return x


class SelfAttn(nn.Module):

    """ Self-Attention for 2D input

        Non-local Neural Network

        See https://arxiv.org/abs/1711.07971

    """

    def __init__(self, channels: int, norm_type: str = 'GN', d_timestep_embedding: int | None = None):
        super(SelfAttn, self).__init__()
        self.norm = EmbedSequentialLayers(normalization(channels, d_timestep_embedding, norm_type))
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** -.5

    def forward(self,
                x: torch.Tensor,
                time_emb: torch.Tensor | None = None,
                cond: torch.Tensor | None = None
                ) -> torch.Tensor:
        x_norm = self.norm(x, time_emb, cond)
        q, k, v = self.q(x_norm), self.k(x_norm), self.v(x_norm)
        N, C, H, W = q.shape
        q, k, v = q.view(N, C, H*W), k.view(N, C, H*W), v.view(N, C, H*W)
        attn = torch.einsum('bci,bcj->bij', q, k) * self.scale
        attn = F.softmax(attn, dim=2)
        out = torch.einsum('bij,bcj->bci', attn, v).view(N, C, H, W)
        out = self.proj_out(out)
        return x + out


class MultiHeadSelfAttn(nn.Module):
    """ Multi-Head Self-Attention for 2D input """

    def __init__(self, channels: int,
                 num_heads: int = 8,
                 norm_type: str = 'GN',
                 d_timestep_embedding: int | None = None):
        super(MultiHeadSelfAttn, self).__init__()
        self.num_heads = num_heads
        self.channels = channels
        self.head_dim = channels // num_heads
        # TODO: This implementation is limiting in terms of possible values for 'channel' ...
        assert self.head_dim * num_heads == channels, "channels must be divisible by num_heads"
        self.norm = EmbedSequentialLayers(normalization(channels, d_timestep_embedding, norm_type))
        self.qkv = nn.Conv2d(channels, channels * 3, 1)  # Combined Q, K, V
        self.proj_out = nn.Conv2d(channels, channels, 1)
        self.scale = self.head_dim ** -0.5

    def forward(self,
                x: torch.Tensor,
                time_emb: torch.Tensor | None = None,
                cond: torch.Tensor | None = None
                ) -> torch.Tensor:
        x_norm = self.norm(x, time_emb, cond)
        N, C, H, W = x_norm.shape
        # qkv = self.qkv(x_norm).view(N, 3, self.num_heads, self.head_dim, H * W)
        qkv = self.qkv(x_norm).view(N, 3, self.num_heads, self.head_dim, H, W)
        q, k, v = qkv.unbind(1)  # split into Q, K, V

        attn = torch.einsum('bnhij,bnhkj->bnhik', q, k) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.einsum('bnhik,bnhkj->bnhij', attn, v).view(N, C, H, W)

        out = self.proj_out(out)
        return x + out


class CrossAttention(nn.Module):
    def __init__(self,
                 query_dim: int,
                 context_dim: int | None = None,
                 heads: int = 8,
                 dim_head: int = 64,
                 dropout: float = 0.):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = context_dim if context_dim is not None else query_dim

        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, context=None, mask=None):
        num_heads = self.heads
        b, c, height, width = x.shape

        x = rearrange(x, 'b c h w -> b (h w) c')  # Flatten spatial dimensions

        q = self.to_q(x)
        if context is None:
            context = x
        else:
            # Repeat context for each token
            context = repeat(context, 'b d -> b (h w) d', h=height, w=width)
        k = self.to_k(context)
        v = self.to_v(context)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=num_heads), (q, k, v))

        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale

        if mask is not None:
            mask = rearrange(mask, 'b ... -> b (...)')
            max_neg_value = -torch.finfo(sim.dtype).max
            mask = repeat(mask, 'b j -> (b h) () j', h=num_heads)
            sim.masked_fill_(~mask, max_neg_value)

        # attention, what we cannot get enough of
        attn = sim.softmax(dim=-1)

        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=num_heads)

        out = self.to_out(out)
        out = rearrange(out, 'b (h w) c -> b c h w', h=height, w=width)  # Revert flattening
        return out


class AttnBlock3D(nn.Module):
    def __init__(self, channels: int, norm_type: str = 'GN', d_timestep_embedding: int | None = None):
        super(AttnBlock3D, self).__init__()
        self.norm = EmbedSequentialLayers(normalization(channels, d_timestep_embedding, norm_type))
        self.query = nn.Conv3d(channels, channels, (1, 1, 1))
        self.key = nn.Conv3d(channels, channels, (1, 1, 1))
        self.value = nn.Conv3d(channels, channels, (1, 1, 1))
        self.proj_out = nn.Conv3d(channels, channels, (1, 1, 1))
        self.scale = channels ** -0.5

    def forward(self,
                x: torch.Tensor,
                time_emb: torch.Tensor | None = None,
                cond: torch.Tensor | None = None
                ) -> torch.Tensor:
        x_norm = self.norm(x, time_emb, cond)
        q, k, v = self.query(x_norm), self.key(x_norm), self.value(x_norm)
        N, C, D, H, W = q.shape
        q, k, v = q.view(N, C, D*H*W), k.view(N, C, D*H*W), v.view(N, C, D*H*W)
        attn = torch.einsum('bci,bcj->bij', q, k) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.einsum('bij,bcj->bci', attn, v).view(N, C, D, H, W)
        out = self.proj_out(out)
        return x + out


class SpatialAttentionBlock3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # Define layers for query, key, value, and output projection
        self.query = nn.Conv3d(channels, channels, kernel_size=1)
        self.key = nn.Conv3d(channels, channels, kernel_size=1)
        self.value = nn.Conv3d(channels, channels, kernel_size=1)
        self.proj_out = nn.Conv3d(channels, channels, kernel_size=1)
        self.scale = channels ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, channels, depth, height, width)
        N, C, D, H, W = x.shape

        # Flatten spatial dimensions for query and key, and treat depth as a batch axis for attention
        q = self.query(x).view(N, C, D * H * W)
        q = q.permute(0, 2, 1).contiguous().view(N * D, C, H * W)

        k = self.key(x).view(N, C, D * H * W)
        k = k.permute(0, 2, 1).contiguous().view(N * D, C, H * W)

        v = self.value(x).view(N, C, D * H * W)
        v = v.permute(0, 2, 1).contiguous().view(N * D, C, H * W)

        # Compute attention using einsum for efficiency
        attn = torch.einsum('bci,bcj->bij', q, k) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.einsum('bij,bcj->bci', attn, v).view(N, D, C, H, W)

        # Permute to bring channels back to the second dimension
        out = out.permute(0, 2, 1, 3, 4).contiguous()

        # Output projection and reshape to original size
        out = self.proj_out(out)
        return x + out


class TemporalAttentionBlock3D(nn.Module):

    def __init__(self, channels: int, depth: int):
        super().__init__()
        # Define layers for query, key, value, and output projection
        self.query = nn.Conv3d(channels, channels, kernel_size=1)
        self.key = nn.Conv3d(channels, channels, kernel_size=1)
        self.value = nn.Conv3d(channels, channels, kernel_size=1)
        self.proj_out = nn.Conv3d(channels, channels, kernel_size=1)
        self.relative_pos_embedding = nn.Parameter(torch.randn(depth, depth))
        self.scale = channels ** -0.5

    def forward(self, x):
        # x shape: (batch, channels, depth, height, width)
        batch, channels, depth, height, width = x.shape

        # Treat the spatial dimensions as a batch dimension and the depth as the sequence
        q = self.query(x).view(batch, channels, depth, height * width).permute(0, 3, 2, 1).contiguous()
        q = q.view(batch * height * width, depth, channels)

        k = self.key(x).view(batch, channels, depth, height * width).permute(0, 3, 2, 1).contiguous()
        k = k.view(batch * height * width, depth, channels)

        v = self.value(x).view(batch, channels, depth, height * width).permute(0, 3, 2, 1).contiguous()
        v = v.view(batch * height * width, depth, channels)

        # Compute attention across the temporal dimension
        attn = torch.einsum('bci,bcj->bij', q, k) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.einsum('bij,bcj->bci', attn, v)

        # Reshape back to the original dimensions
        out = out.view(batch, height * width, depth, channels).permute(0, 3, 2, 1).contiguous()
        out = out.view(batch, channels, depth, height, width)

        # Output projection without changing the number of channels
        out = self.proj_out(out)
        return x + out

