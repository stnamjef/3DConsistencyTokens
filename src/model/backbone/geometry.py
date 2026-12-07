# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch


def unproject_depth_map_to_point_map_tensor(
    depth_map: torch.Tensor,
    extrinsics_cam: torch.Tensor,
    intrinsics_cam: torch.Tensor,
) -> torch.Tensor:
    """
    Unproject depth maps to 3D world coordinates using torch tensors.

    Args:
        depth_map: Depth maps of shape (..., H, W, 1) or (..., H, W).
        extrinsics_cam: Camera extrinsics of shape (..., 3, 4) or (..., 4, 4),
            following OpenCV convention: camera coordinates from world coordinates.
        intrinsics_cam: Camera intrinsics of shape (..., 3, 3).

    Returns:
        World coordinates of shape (..., H, W, 3), kept on ``depth_map.device``.
        Leading dimensions are broadcast across depth, extrinsics, and intrinsics.
    """
    if not isinstance(depth_map, torch.Tensor):
        raise TypeError(f"depth_map must be a torch.Tensor, got {type(depth_map)}.")
    if not isinstance(extrinsics_cam, torch.Tensor):
        raise TypeError(f"extrinsics_cam must be a torch.Tensor, got {type(extrinsics_cam)}.")
    if not isinstance(intrinsics_cam, torch.Tensor):
        raise TypeError(f"intrinsics_cam must be a torch.Tensor, got {type(intrinsics_cam)}.")

    if depth_map.ndim < 2:
        raise ValueError(f"depth_map must have shape (..., H, W[, 1]), got {tuple(depth_map.shape)}.")

    if depth_map.ndim >= 3 and depth_map.shape[-1] == 1:
        depth_map = depth_map.squeeze(-1)

    if depth_map.ndim < 2:
        raise ValueError(f"depth_map must have shape (..., H, W[, 1]), got {tuple(depth_map.shape)}.")
    if extrinsics_cam.shape[-2:] not in ((3, 4), (4, 4)):
        raise ValueError(
            f"extrinsics_cam must have shape (..., 3, 4) or (..., 4, 4), "
            f"got {tuple(extrinsics_cam.shape)}."
        )
    if intrinsics_cam.shape[-2:] != (3, 3):
        raise ValueError(f"intrinsics_cam must have shape (..., 3, 3), got {tuple(intrinsics_cam.shape)}.")

    device = depth_map.device
    compute_dtype = torch.float64 if (
        depth_map.dtype == torch.float64
        or extrinsics_cam.dtype == torch.float64
        or intrinsics_cam.dtype == torch.float64
    ) else torch.float32

    depth = depth_map.to(device=device, dtype=compute_dtype)
    extrinsics = extrinsics_cam[..., :3, :4].to(device=device, dtype=compute_dtype)
    intrinsics = intrinsics_cam.to(device=device, dtype=compute_dtype)

    batch_shape = torch.broadcast_shapes(depth.shape[:-2], extrinsics.shape[:-2], intrinsics.shape[:-2])
    H, W = depth.shape[-2:]

    depth = depth.expand(batch_shape + (H, W))
    extrinsics = extrinsics.expand(batch_shape + (3, 4))
    intrinsics = intrinsics.expand(batch_shape + (3, 3))

    u = torch.arange(W, device=device, dtype=compute_dtype).view(1, W)
    v = torch.arange(H, device=device, dtype=compute_dtype).view(H, 1)

    fu = intrinsics[..., 0, 0][..., None, None]
    fv = intrinsics[..., 1, 1][..., None, None]
    cu = intrinsics[..., 0, 2][..., None, None]
    cv = intrinsics[..., 1, 2][..., None, None]

    x_cam = (u - cu) * depth / fu
    y_cam = (v - cv) * depth / fv
    z_cam = depth
    cam_coords = torch.stack((x_cam, y_cam, z_cam), dim=-1)

    R_world_to_cam = extrinsics[..., :3, :3]
    t_world_to_cam = extrinsics[..., :3, 3]
    R_cam_to_world = R_world_to_cam.transpose(-1, -2)
    t_cam_to_world = -torch.matmul(R_cam_to_world, t_world_to_cam[..., None]).squeeze(-1)

    world_coords = torch.einsum("...hwj,...ij->...hwi", cam_coords, R_cam_to_world)
    world_coords = world_coords + t_cam_to_world[..., None, None, :]

    return world_coords
