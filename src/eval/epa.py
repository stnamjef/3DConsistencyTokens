# The pose-update functions (skew_sym_mat, SO3_exp, V, SE3_exp, update_pose) are copied from
# YoNoSplat, src/misc/cam_utils.py (https://github.com/cvg/YoNoSplat), under the MIT License:
#
# Copyright (c) 2026 Botao Ye
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import torch
import torch.nn.functional as F

from ..utils.metrics import get_lpips
from ..utils.rasterization_deferred import GaussianRenderer


def skew_sym_mat(x):
    device = x.device
    dtype = x.dtype
    ssm = torch.zeros(3, 3, device=device, dtype=dtype)
    ssm[0, 1] = -x[2]
    ssm[0, 2] = x[1]
    ssm[1, 0] = x[2]
    ssm[1, 2] = -x[0]
    ssm[2, 0] = -x[1]
    ssm[2, 1] = x[0]
    return ssm


def SO3_exp(theta):
    device = theta.device
    dtype = theta.dtype

    W = skew_sym_mat(theta)
    W2 = W @ W
    angle = torch.norm(theta)
    I = torch.eye(3, device=device, dtype=dtype)  # noqa: E741
    if angle < 1e-5:
        return I + W + 0.5 * W2
    else:
        return (
            I
            + (torch.sin(angle) / angle) * W
            + ((1 - torch.cos(angle)) / (angle**2)) * W2
        )


def V(theta):
    dtype = theta.dtype
    device = theta.device
    I = torch.eye(3, device=device, dtype=dtype)  # noqa: E741
    W = skew_sym_mat(theta)
    W2 = W @ W
    angle = torch.norm(theta)
    if angle < 1e-5:
        V = I + 0.5 * W + (1.0 / 6.0) * W2
    else:
        V = (
            I
            + W * ((1.0 - torch.cos(angle)) / (angle**2))
            + W2 * ((angle - torch.sin(angle)) / (angle**3))
        )
    return V


def SE3_exp(tau):
    dtype = tau.dtype
    device = tau.device

    rho = tau[:3]
    theta = tau[3:]
    R = SO3_exp(theta)
    t = V(theta) @ rho

    T = torch.eye(4, device=device, dtype=dtype)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def update_pose(cam_trans_delta, cam_rot_delta, extrinsics):
    # extrinsics is c2w, here we need w2c as input, so we need to invert it
    bs = cam_trans_delta.shape[0]

    tau = torch.cat([cam_trans_delta, cam_rot_delta], dim=-1)
    T_w2c = extrinsics.inverse()

    new_w2c_list = []
    for i in range(bs):
        new_w2c = SE3_exp(tau[i]) @ T_w2c[i]
        new_w2c_list.append(new_w2c)

    new_w2c = torch.stack(new_w2c_list, dim=0)
    return new_w2c.inverse()


def render(gaussians, worldtocams, intrinsics, near, far, height, width):
    """Differentiable w.r.t. the cameras. Normalized intrinsics; returns (V, 3, H, W) in [0, 1]."""
    K = intrinsics.clone()
    K[:, 0, :] *= width
    K[:, 1, :] *= height
    color = GaussianRenderer.render(
        gaussians.means,
        gaussians.quats,
        gaussians.scales,
        gaussians.opacities,
        gaussians.shs,
        worldtocams,
        K,
        width,
        height,
        near,
        far,
        int(gaussians.shs.shape[-2] ** 0.5) - 1,
        "RGB",
    )
    return color.permute(0, 3, 1, 2).clamp(0, 1)


def align_target_poses(gaussians, camtoworlds, intrinsics, images, near, far, steps, lr):
    """Optimize the target cameras (V, 4, 4) c2w against the target images (V, 3, H, W).
    Returns the aligned c2ws."""
    H, W = images.shape[-2:]
    camtoworlds = camtoworlds.detach().clone()
    rot_delta = camtoworlds.new_zeros(len(camtoworlds), 3).requires_grad_(True)
    trans_delta = camtoworlds.new_zeros(len(camtoworlds), 3).requires_grad_(True)
    optimizer = torch.optim.Adam([{"params": [rot_delta], "lr": lr}, {"params": [trans_delta], "lr": lr}])
    lpips = get_lpips(images.device).eval().requires_grad_(False)

    with torch.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad()
            c2ws = update_pose(cam_trans_delta=trans_delta, cam_rot_delta=rot_delta, extrinsics=camtoworlds)
            renderings = render(gaussians, torch.inverse(c2ws), intrinsics, near, far, H, W)
            loss = F.mse_loss(renderings, images)
            loss = loss + 0.05 * lpips.forward(renderings, images, normalize=True).mean()
            loss.backward()
            with torch.no_grad():
                optimizer.step()
                camtoworlds = update_pose(cam_trans_delta=trans_delta, cam_rot_delta=rot_delta, extrinsics=camtoworlds)
                rot_delta.zero_()
                trans_delta.zero_()
    return camtoworlds
