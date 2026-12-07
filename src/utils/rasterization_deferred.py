import torch

from torch import Tensor
from typing import Literal, List
from easydict import EasyDict

from einops import rearrange
from gsplat import rasterization

from .sh_util import _spherical_harmonics


class GaussianRenderer(torch.autograd.Function):
    @staticmethod
    def render(
        means,
        quats,
        scales,
        opacities,
        shs,
        viewmats,
        Ks,
        width,
        height,
        near_plane,
        far_plane,
        sh_degree,
        render_mode,
    ):
        if viewmats.ndim == 2:
            viewmats = viewmats[None, ...]
            Ks = Ks[None, ...]

        color, _, _ = rasterization(
            means=means,
            quats=quats,
            scales=torch.exp(scales),
            opacities=torch.sigmoid(opacities),
            colors=shs,
            viewmats=viewmats,
            Ks=Ks,
            width=width,
            height=height,
            near_plane=near_plane,
            far_plane=far_plane,
            sh_degree=sh_degree,
            backgrounds=None,  # Black
            packed=False,
            render_mode=render_mode,
        )

        return color  # (B | 1, H, W, 3 | 4)

    @staticmethod
    def forward(
        ctx,
        means: torch.Tensor,
        quats: torch.Tensor,
        scales: torch.Tensor,
        opacities: torch.Tensor,
        shs: torch.Tensor,
        viewmats: torch.Tensor,
        Ks: torch.Tensor,
        width: int,
        height: int,
        near_plane: float,
        far_plane: float,
        sh_degree: int,
        render_mode: str,
    ):
        # Sanity check
        assert viewmats.ndim == Ks.ndim == 3
        assert opacities.ndim == 3 or opacities.ndim == 1

        # Save for backward
        ctx.save_for_backward(means, quats, scales, opacities, shs, viewmats, Ks)
        ctx.width = width
        ctx.height = height
        ctx.near_plane = near_plane
        ctx.far_plane = far_plane
        ctx.sh_degree = sh_degree
        ctx.render_mode = render_mode

        # Rasterize splats
        with torch.no_grad():
            # Number of target views
            num_views = len(viewmats)

            if opacities.ndim > 1:
                opacity_degree = int(opacities.shape[-2]**0.5) - 1
            else:
                opacity_degree = 0

            if opacity_degree > 0:
                # Camera positions in world space: (num_views, 3)
                camtoworlds = torch.inverse(viewmats)[:, :3, 3]
                renderings = torch.zeros(
                    num_views, height, width, 3 if render_mode == "RGB" else 4
                ).to(means.device)
                for i in range(num_views):
                    # Per-view direction and view-dependent opacity
                    # dirs_i:        (N, 3)
                    # opacities_i:   (N,)  after squeeze(-1)
                    dirs_i = means - camtoworlds[i]
                    opacities_i = _spherical_harmonics(
                        opacity_degree, dirs_i, opacities
                    ).squeeze(-1)
                    renderings[i:i+1] = GaussianRenderer.render(
                        means=means,
                        quats=quats,
                        scales=scales,
                        opacities=opacities_i,
                        shs=shs,
                        viewmats=viewmats[i],
                        Ks=Ks[i],
                        width=width,
                        height=height,
                        near_plane=near_plane,
                        far_plane=far_plane,
                        sh_degree=sh_degree,
                        render_mode=render_mode,
                    )
                    del dirs_i, opacities_i
            else:
                renderings = GaussianRenderer.render(
                    means=means,
                    quats=quats,
                    scales=scales,
                    opacities=opacities,
                    shs=shs,
                    viewmats=viewmats,
                    Ks=Ks,
                    width=width,
                    height=height,
                    near_plane=near_plane,
                    far_plane=far_plane,
                    sh_degree=sh_degree,
                    render_mode=render_mode,
                )
        renderings = renderings.requires_grad_()
        return renderings

    @staticmethod
    def backward(ctx, grad_output):
        # Retrieve the saved tensors
        means, quats, scales, opacities, shs, viewmats, Ks = ctx.saved_tensors

        # Set requires grad True
        means = means.detach().requires_grad_(True)
        quats = quats.detach().requires_grad_(True)
        scales = scales.detach().requires_grad_(True)
        opacities = opacities.detach().requires_grad_(True)
        shs = shs.detach().requires_grad_(True)
        
        # Rasterize splats
        with torch.enable_grad():
            # Number of target views
            num_views = len(viewmats)

            if opacities.ndim > 1:
                opacity_degree = int(opacities.shape[-2]**0.5) - 1
            else:
                opacity_degree = 0

            # Render
            if opacity_degree > 0:
                camtoworlds = torch.inverse(viewmats)[:, :3, 3]  # (num_views, 3)
                rendering = []
                for i in range(num_views):
                    # Per-view direction and view-dependent opacity
                    dirs_i = means - camtoworlds[i]
                    opacities_i = _spherical_harmonics(
                        opacity_degree, dirs_i, opacities
                    ).squeeze(-1)
                    _rendering = GaussianRenderer.render(
                        means=means,
                        quats=quats,
                        scales=scales,
                        opacities=opacities_i,
                        shs=shs,
                        viewmats=viewmats[i],
                        Ks=Ks[i],
                        width=ctx.width,
                        height=ctx.height,
                        near_plane=ctx.near_plane,
                        far_plane=ctx.far_plane,
                        sh_degree=ctx.sh_degree,
                        render_mode=ctx.render_mode,
                    )
                    rendering.append(_rendering)
                rendering = torch.cat(rendering, dim=0)
            else:
                rendering = GaussianRenderer.render(
                    means=means,
                    quats=quats,
                    scales=scales,
                    opacities=opacities,
                    shs=shs,
                    viewmats=viewmats,
                    Ks=Ks,
                    width=ctx.width,
                    height=ctx.height,
                    near_plane=ctx.near_plane,
                    far_plane=ctx.far_plane,
                    sh_degree=ctx.sh_degree,
                    render_mode=ctx.render_mode,
                )
        
        grads = torch.autograd.grad(
            outputs=rendering,
            inputs=[means, quats, scales, opacities, shs],
            grad_outputs=grad_output,
        )

        return (
            *grads,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@torch.autocast(
    device_type="cuda", 
    enabled=False
)
def rasterize_splats_deferred(
    gaussians: List[EasyDict],
    worldtocams: Tensor,
    intrinsics: Tensor,
    near_plane: float,
    far_plane: float,
    image_width: int,
    image_height: int,
    render_mode: Literal["RGB", "RGB+D"],
    squeeze_channel: bool = True,
    normalized_intrinsics: bool = True,
):
    # Unnormalize intrinsic
    if normalized_intrinsics:
        intrinsics = intrinsics.clone()
        intrinsics[:, :, 0, :] *= image_width
        intrinsics[:, :, 1, :] *= image_height
    
    renderings = []
    for i in range(len(gaussians)):
        rendering = GaussianRenderer.apply(
            gaussians[i].means,
            gaussians[i].quats,
            gaussians[i].scales,
            gaussians[i].opacities,
            gaussians[i].shs,
            worldtocams[i],
            intrinsics[i],
            image_width,
            image_height,
            near_plane,
            far_plane,
            int(gaussians[i].shs.shape[-2]**0.5) - 1,
            render_mode,
        )
        renderings.append(rendering)
    
    # Stack all
    renderings = torch.stack(renderings, dim=0)

    # Post-processing
    depth_maps = None
    if render_mode == "RGB+D":
        color_maps = rearrange(renderings[..., :3], "b v h w c -> b v c h w")
        depth_maps = rearrange(renderings[..., 3:], "b v h w 1 -> b v 1 h w")
    else:
        color_maps = rearrange(renderings, "b v h w c -> b v c h w")

    if squeeze_channel and depth_maps is not None:
        depth_maps = depth_maps.squeeze(2)
    
    return EasyDict(
        color=color_maps,
        depth=depth_maps,
    )


@torch.autocast(
    device_type="cuda", 
    enabled=False
)
def rasterize_splat_deferred(
    gaussians: EasyDict,
    worldtocams: Tensor,
    intrinsics: Tensor,
    near_plane: float,
    far_plane: float,
    image_width: int,
    image_height: int,
    render_mode: Literal["RGB", "RGB+D"],
    squeeze_channel: bool = True,
    normalized_intrinsics: bool = True,
):
    # Unnormalize intrinsic
    if normalized_intrinsics:
        intrinsics = intrinsics.clone()
        intrinsics[:, 0, :] *= image_width
        intrinsics[:, 1, :] *= image_height
    
    # Rasterization
    rendering = GaussianRenderer.apply(
        gaussians.means,
        gaussians.quats,
        gaussians.scales,
        gaussians.opacities,
        gaussians.shs,
        worldtocams,
        intrinsics,
        image_width,
        image_height,
        near_plane,
        far_plane,
        int(gaussians.shs.shape[-2]**0.5) - 1,
        render_mode,
    )

    # Post-processing
    depth_maps = None
    if render_mode == "RGB+D":
        color_maps = rearrange(rendering[..., :3], "v h w c -> v c h w")
        depth_maps = rearrange(rendering[..., 3:], "v h w 1 -> v 1 h w")
    else:
        color_maps = rearrange(rendering, "v h w c -> v c h w")

    if squeeze_channel and depth_maps is not None:
        depth_maps = depth_maps.squeeze(1)

    return EasyDict(
        color=color_maps,
        depth=depth_maps,
    )
