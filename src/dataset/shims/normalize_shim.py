import torch
import torch.nn.functional as F


class DegenerateScene(Exception):
    """Raised by apply_normalize_shim when the canonical frame or scale is unusable."""
    pass


def apply_normalize_shim(cxt_c2w, tgt_c2w, xyz, mode: str = "camera"):
    """Normalize camera poses and point cloud to a canonical coordinate system.

    The canonical frame is computed from the context cameras. The scale comes from
    mode "camera": the farthest context camera is at distance 1 (posed MVP), or
    mode "point": origin at the point median, 90th-percentile point radius 1 (YoNoSplat).
    Both are applied to context cameras, target cameras, and points.
    """
    # (1) Normalize input camera poses
    position_avg = cxt_c2w[:, :3, 3].mean(0)    # (3,)
    forward_avg = cxt_c2w[:, :3, 2].mean(0)     # (3,)
    down_avg = cxt_c2w[:, :3, 1].mean(0)        # (3,)

    # Gram-Schmidt process
    forward_avg = F.normalize(forward_avg, dim=0)
    down_avg = F.normalize(down_avg - down_avg.dot(forward_avg) * forward_avg, dim=0)
    right_avg = torch.linalg.cross(down_avg, forward_avg)
    pos_avg = torch.stack([right_avg, down_avg, forward_avg, position_avg], dim=1)  # (3, 4)
    pos_avg = torch.cat([pos_avg, torch.tensor([[0, 0, 0, 1]], device=pos_avg.device).float()], dim=0)  # (4, 4)

    if not torch.isfinite(pos_avg).all():
        raise DegenerateScene("non-finite canonical frame (pos_avg)")
    det = torch.linalg.det(pos_avg[:3, :3]).item()
    if abs(det - 1.0) > 1e-2:
        raise DegenerateScene(f"degenerate canonical frame: det(R)={det:.4f}")

    pos_avg_inv = torch.inverse(pos_avg)

    # Apply to cameras and points
    cxt_c2w = pos_avg_inv.unsqueeze(0) @ cxt_c2w
    tgt_c2w = pos_avg_inv.unsqueeze(0) @ tgt_c2w
    if xyz is not None:
        xyz = (pos_avg_inv[:3, :3] @ xyz.T).T + pos_avg_inv[:3, 3]

    # (2) Scale scene size
    if mode == "camera":
        scene_scale = 1.0 / cxt_c2w[:, :3, 3].norm(dim=1).max()
        if scene_scale.item() > 100:
            raise DegenerateScene(f"scene_scale too large: {scene_scale.item():.3f}")
    elif mode == "point":
        center = xyz.median(dim=0).values
        cxt_c2w[:, :3, 3] -= center
        tgt_c2w[:, :3, 3] -= center
        xyz = xyz - center
        r90 = xyz.norm(dim=-1).quantile(0.9)
        if not torch.isfinite(r90) or r90.item() < 1e-6:
            raise DegenerateScene(f"degenerate point radius: r90={r90.item():.3g}")
        scene_scale = 1.0 / r90
    else:
        raise ValueError(f"Unknown normalization mode: {mode}")

    cxt_c2w[:, :3, 3] *= scene_scale
    tgt_c2w[:, :3, 3] *= scene_scale
    if xyz is not None:
        xyz = xyz * scene_scale

    return (
        cxt_c2w.to(torch.float32),
        tgt_c2w.to(torch.float32),
        xyz.float() if xyz is not None else xyz,
    )
