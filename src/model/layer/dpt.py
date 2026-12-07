import torch
import torch.nn as nn

from einops import rearrange
from typing import Optional, Callable, List
from torch.utils.checkpoint import checkpoint


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        act_layer: Optional[Callable[..., nn.Module]] = nn.GELU,
    ):
        super().__init__()

        # Residual connection
        self.shortcut = nn.Conv2d(in_channels, out_channels, 1, 1, 0)

        # 1st Conv. block
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)

        # 2nd Conv. block
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)

        # Activation function
        self.activation_fn = act_layer()

    def forward(self, x):
        shortcut = self.shortcut(x)
        x = self.activation_fn(self.conv1(x))
        x = self.activation_fn(shortcut + self.conv2(x))
        return x


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, 2)

    def forward(self, x):
        return self.up(x)


class ProjectionBlock(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        scale_factor: float = 2,
    ):
        super().__init__()
        assert scale_factor in [0.5, 1, 2, 4]

        self.in_features = in_features
        self.out_features = out_features
        self.scale_factor = scale_factor

        # Normalization layer
        self.norm = nn.LayerNorm(in_features)

        # Projection layer
        if scale_factor == 0.5:
            self.proj = nn.Conv2d(in_features, out_features, 2, 2)
        elif scale_factor == 1:
            self.proj = nn.Conv2d(in_features, out_features, 1, 1)
        elif scale_factor == 2:
            self.proj = nn.ConvTranspose2d(in_features, out_features, 2, 2)
        else:  # scale_factor == 4
            self.proj = nn.ConvTranspose2d(in_features, out_features, 4, 4)

    def forward(self, x, patch_height, patch_width):
        h = patch_height
        w = patch_width
        x = self.norm(x)
        x = rearrange(x, "b v (h w) d -> (b v) d h w", h=h, w=w)
        x = x.contiguous()
        x = self.proj(x)
        return x


class DPTHead(nn.Module):
    """3-tap DPT head with additive lateral fusion (Ranftl et al. style).

    Taps (deepest -> shallowest) are laterally projected to channels
    `[out_channels[2], out_channels[1], out_channels[0]]`
    at per-tap spatial scales `[scale_factors[0], scale_factors[1], scale_factors[2]]`
    of the embedding patch grid `(h, w)`. ``scale_factors`` is ordered
    **shallowest -> deepest**, mirroring ``out_channels``.

    The bottom-up chain uses stride-2 upsamples between adjacent stages, so the
    three per-tap scales must form a 2x geometric progression:
        ``scale_factors[0] == 2 * scale_factors[1] == 4 * scale_factors[2]``.
    Each entry must be one of ``{0.5, 1, 2, 4}`` (``ProjectionBlock`` constraint).

    With the default `scale_factors=[4, 2, 1]` and `out_channels=[256, 512, 1024]`:
        x = residual1(proj1(t_deepest))                # (1024,   h,   w)
        x = residual2(up1(x) + proj2(t_mid))           # ( 512,  2h,  2w)
        x = residual3(up2(x) + proj3(t_shallowest))    # ( 256,  4h,  4w)
    Final output: ``out_channels[0]`` channels at ``(scale_factors[0] * h, scale_factors[0] * w)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: List[int] = [256, 512, 1024],
        scale_factors: List[float] = [4, 2, 1],
        enable_checkpoint: bool = True,
        act_layer: Optional[Callable[..., nn.Module]] = nn.GELU,
    ):
        super().__init__()
        assert len(out_channels) == 3
        assert len(scale_factors) == 3, f"scale_factors must have length 3, got {list(scale_factors)}"
        assert scale_factors[0] == 2 * scale_factors[1] == 4 * scale_factors[2], (
            f"scale_factors must form a 2x geometric progression (shallow -> deep), "
            f"got {list(scale_factors)}"
        )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.scale_factors = scale_factors
        self.enable_checkpoint = enable_checkpoint

        # Lateral projections (deepest -> shallowest)
        self.proj1 = ProjectionBlock(in_channels, out_channels[2], scale_factor=scale_factors[2])
        self.proj2 = ProjectionBlock(in_channels, out_channels[1], scale_factor=scale_factors[1])
        self.proj3 = ProjectionBlock(in_channels, out_channels[0], scale_factor=scale_factors[0])

        # Refinement residual blocks (channel-preserving)
        self.residual1 = ResidualBlock(out_channels[2], out_channels[2], act_layer)
        self.residual2 = ResidualBlock(out_channels[1], out_channels[1], act_layer)
        self.residual3 = ResidualBlock(out_channels[0], out_channels[0], act_layer)

        # Upsample + channel-halving transitions between adjacent stages (stride 2 each).
        self.up1 = UpsampleBlock(out_channels[2], out_channels[1])
        self.up2 = UpsampleBlock(out_channels[1], out_channels[0])

    def _forward_chunk(self, chunk_list: List[torch.Tensor], patch_height: int, patch_width: int):
        x = self.residual1(self.proj1(chunk_list[2], patch_height, patch_width))
        x = self.residual2(self.up1(x) + self.proj2(chunk_list[1], patch_height, patch_width))
        x = self.residual3(self.up2(x) + self.proj3(chunk_list[0], patch_height, patch_width))
        return x

    def forward(
        self,
        tokens_list: List[torch.Tensor],
        patch_height: int,
        patch_width: int,
        chunk_size: int = 1,
    ):
        assert len(tokens_list) == 3

        # For convenience
        B, V = tokens_list[0].shape[:2]
        D = self.out_channels[0]

        # chunk_size > 0: fuse 'chunk_size' views per pass
        # chunk_size <= 0: fuse all V views in one full-batched pass
        step = V if chunk_size <= 0 else chunk_size

        # Output container
        output = []

        # Project, merge, and upsample
        for start in range(0, V, step):

            # Slice chunk
            chunk_list = [tokens[:, start:start+step] for tokens in tokens_list]

            # Run forward
            if self.enable_checkpoint:
                x = checkpoint(
                    self._forward_chunk, chunk_list, patch_height, patch_width,
                    use_reentrant=False,
                )
            else:
                x = self._forward_chunk(chunk_list, patch_height, patch_width)
            
            # (B x chunk, C0, 4h, 4w) -> (B, chunk x 4h x 4w, C0)
            output.append(x.permute(0, 2, 3, 1).reshape(B, -1, D))

        # Concatenate along the sequence axis: (B, V x 4h x 4w, C0)
        output = (
            output[0] if len(output) == 1 else torch.cat(output, dim=1)
        ).contiguous()

        return output
