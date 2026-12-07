"""Geometry alignment utilities (backbone-agnostic, reusable across VGGT/DA3 backbones)."""

import torch


def solve_sim3(src_c2w: torch.Tensor, dst_c2w: torch.Tensor, mode: str = "extrinsics", eps: float = 1e-8):
    """Estimate a similarity ``(s, R, t)`` aligning ``src`` cameras onto ``dst`` cameras, where a
    world point maps as ``x_dst ≈ s·R·x_src + t`` (apply to poses via ``apply_sim3``).

    Structure mirrors ``pytorch3d.ops.corresponding_cameras_alignment`` (a ``mode`` dispatch to
    ``_align_camera_centers`` / ``_align_camera_extrinsics``), adapted to this repo's OpenCV
    column-vector camera-to-world convention and to a ``(s, R, t)`` point-map output.

    Args:
        src_c2w, dst_c2w: ``(B, V, 4, 4)`` camera-to-world matrices.
        mode:
          - ``"centers"``:    Umeyama on camera **centers**. Ill-conditioned when the centers are
            near-collinear (e.g. forward-moving trajectories).
          - ``"extrinsics"``: ``R`` from averaging the camera **orientations** (robust to collinear
            centers); ``s, t`` then fit from the centers given ``R``.
        eps: small constant guarding the scale denominator.

    Returns:
        ``s`` ``(B,)``, ``R`` ``(B, 3, 3)``, ``t`` ``(B, 3)``. float32, autocast disabled
        (``torch.linalg.svd`` has no bf16 kernel).
    """
    if mode == "centers":
        align_fn = _align_camera_centers
    elif mode == "extrinsics":
        align_fn = _align_camera_extrinsics
    else:
        raise ValueError(f"unknown align mode: {mode!r} (expected 'centers' | 'extrinsics')")

    with torch.autocast(device_type="cuda", enabled=False):
        return align_fn(src_c2w.float(), dst_c2w.float(), eps)


def _align_camera_centers(src_c2w: torch.Tensor, dst_c2w: torch.Tensor, eps: float = 1e-8):
    """Umeyama (1991) similarity from camera **centers** (``dst ≈ s·R·src + t``).

    ``R`` comes from the SVD of the centered centers' cross-covariance, so it is ill-conditioned
    when the centers are near-collinear (the rotation about the trajectory axis is unconstrained).
    """
    src = src_c2w[..., :3, 3]   # (B, V, 3)
    dst = dst_c2w[..., :3, 3]
    N = src.shape[1]

    mu_src = src.mean(dim=1)
    mu_dst = dst.mean(dim=1)
    src_c = src - mu_src[:, None, :]
    dst_c = dst - mu_dst[:, None, :]

    var_src = src_c.pow(2).sum(dim=-1).mean(dim=1)                  # (B,)
    cov = torch.einsum("bni,bnj->bij", dst_c, src_c) / N           # (B, 3, 3)

    U, S, Vh = torch.linalg.svd(cov)
    d = torch.sign(torch.det(torch.matmul(U, Vh)))                 # reflection fix (det = +1)
    diag = torch.stack([torch.ones_like(d), torch.ones_like(d), d], dim=-1)
    R = torch.matmul(U * diag[:, None, :], Vh)

    s = (S * diag).sum(dim=1) / (var_src + eps)
    t = mu_dst - s[:, None] * torch.einsum("bij,bj->bi", R, mu_src)
    return s, R, t


def _align_camera_extrinsics(src_c2w: torch.Tensor, dst_c2w: torch.Tensor, eps: float = 1e-8):
    """Similarity whose rotation is recovered from the camera **orientations** (robust to
    near-collinear centers); scale and translation are then fit from the centers given ``R``.

    ``R`` averages the per-view relative rotations ``R_dst · R_srcᵀ`` and projects to SO(3),
    mirroring ``pytorch3d.ops.cameras_alignment._align_camera_extrinsics`` (adapted to c2w).
    """
    R_src = src_c2w[..., :3, :3]
    R_dst = dst_c2w[..., :3, :3]
    RR = torch.matmul(R_dst, R_src.transpose(-1, -2)).mean(dim=1)  # (B, 3, 3)

    U, _, Vh = torch.linalg.svd(RR)
    d = torch.sign(torch.det(torch.matmul(U, Vh)))                 # reflection fix (det = +1)
    diag = torch.stack([torch.ones_like(d), torch.ones_like(d), d], dim=-1)
    R = torch.matmul(U * diag[:, None, :], Vh)

    src = src_c2w[..., :3, 3]
    dst = dst_c2w[..., :3, 3]
    mu_src = src.mean(dim=1)
    mu_dst = dst.mean(dim=1)
    src_c = src - mu_src[:, None, :]
    dst_c = dst - mu_dst[:, None, :]

    R_src_c = torch.einsum("bij,bvj->bvi", R, src_c)               # (B, V, 3)
    s = (dst_c * R_src_c).sum(dim=(1, 2)) / (src_c * src_c).sum(dim=(1, 2)).clamp_min(eps)
    t = mu_dst - s[:, None] * torch.einsum("bij,bj->bi", R, mu_src)
    return s, R, t


def apply_sim3(c2w: torch.Tensor, s: torch.Tensor, R: torch.Tensor, t: torch.Tensor):
    """Apply a world similarity ``x -> s·R·x + t`` to camera-to-world matrices.

    Camera centers (points) transform by the full similarity; camera orientation
    (a rotation) transforms by ``R`` only (scale/translation do not rotate axes).

    Args:
        c2w: ``(B, V, 4, 4)`` camera-to-world matrices.
        s: ``(B,)`` scale, ``R`` ``(B, 3, 3)`` rotation, ``t`` ``(B, 3)`` translation.

    Returns:
        ``(B, V, 4, 4)`` transformed camera-to-world matrices (same dtype/device as ``c2w``).
    """
    s = s.to(dtype=c2w.dtype, device=c2w.device)
    R = R.to(dtype=c2w.dtype, device=c2w.device)
    t = t.to(dtype=c2w.dtype, device=c2w.device)

    R_c = c2w[..., :3, :3]                              # (B, V, 3, 3)
    t_c = c2w[..., :3, 3]                               # (B, V, 3)
    R_b = R[:, None]                                    # (B, 1, 3, 3)

    # In the input dtype (matmuls would run in bf16 under autocast)
    with torch.autocast(device_type="cuda", enabled=False):
        R_new = torch.matmul(R_b, R_c)                  # (B, V, 3, 3)
        t_new = s[:, None, None] * torch.matmul(R_b, t_c[..., None]).squeeze(-1) + t[:, None, :]

    out = c2w.clone()
    out[..., :3, :3] = R_new
    out[..., :3, 3] = t_new
    return out


def solve_scale(src_c2w: torch.Tensor, dst_c2w: torch.Tensor, eps: float = 1e-6):
    """Scale-only alignment (no rotation): center the src camera positions at their mean, then the
    least-squares scale onto the dst camera positions.

    Args:
        src_c2w, dst_c2w: ``(B, V, 4, 4)`` camera-to-world matrices of the same cameras.

    Returns:
        ``(scale, center)``: ``(B,)`` and ``(B, 1, 3)``; apply with :func:`apply_scale`.
    """
    center = src_c2w[..., :3, 3].mean(dim=1, keepdim=True)
    src = src_c2w[..., :3, 3] - center
    num = (src * dst_c2w[..., :3, 3]).sum(dim=(1, 2))
    den = (src * src).sum(dim=(1, 2))
    return torch.where(den > eps, num / den, torch.ones_like(num)), center


def apply_scale(c2w: torch.Tensor, scale: torch.Tensor, center: torch.Tensor):
    """Camera positions -> ``(position - center) * scale``; orientations unchanged. ``c2w`` is ``(B, V, 4, 4)``."""
    out = c2w.clone()
    out[..., :3, 3] = (c2w[..., :3, 3] - center) * scale[:, None, None]
    return out
