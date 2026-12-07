import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from .alignment import apply_scale, apply_sim3, solve_scale, solve_sim3
from .geometry import unproject_depth_map_to_point_map_tensor


def to_4x4(matrices):
    """(..., 3, 4) or (..., 4, 4) -> (..., 4, 4) with a [0, 0, 0, 1] bottom row."""
    if matrices.shape[-2:] == (4, 4):
        return matrices
    bottom = torch.zeros(*matrices.shape[:-2], 1, 4, device=matrices.device, dtype=matrices.dtype)
    bottom[..., 0, 3] = 1.0
    return torch.cat([matrices[..., :3, :4], bottom], dim=-2)


def normalize_intrinsics(K_pixel, height, width):
    """Pixel-unit intrinsics -> intrinsics normalized by the image width and height."""
    intrinsics = K_pixel.clone()
    intrinsics[..., 0, :] /= width
    intrinsics[..., 1, :] /= height
    return intrinsics


def average_camera_frame(c2ws):
    """Average camera frame (2Xplat), (V, 4, 4) -> (4, 4) c2w.

    forward: mean optical axis; down: mean down axis, orthogonalized against forward;
    origin: mean camera center.
    """
    forward = F.normalize(c2ws[:, :3, 2].mean(0), dim=-1)
    down = c2ws[:, :3, 1].mean(0)
    down = F.normalize(down - (down * forward).sum() * forward, dim=-1)
    right = torch.cross(down, forward, dim=-1)
    frame = torch.eye(4, dtype=c2ws.dtype, device=c2ws.device)
    frame[:3, 0], frame[:3, 1], frame[:3, 2], frame[:3, 3] = right, down, forward, c2ws[:, :3, 3].mean(0)
    return frame


class BaseBackbone(nn.Module):
    """Frozen geometry backbone: context images -> context cameras + a normalized point cloud.

    A backbone (DA3, VGGT, ...) implements ``load_pretrained`` and ``run_network``. The rest
    (resizing, unprojection, scene normalization, filtering, sampling, target cameras) is shared.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def load_pretrained(self):
        raise NotImplementedError

    def run_network(self, images):
        """Resized images (B, V, 3, H, W) in [0, 1] -> depth (B, V, H, W), confidence (B, V, H, W),
        w2cs (B, V, 4, 4) (OpenCV) and pixel-unit intrinsics (B, V, 3, 3), all fp32."""
        raise NotImplementedError

    def forward(self, images):
        """Context images (B, V, 3, H, W) in [0, 1] -> points and colors (lists of (N_b, 3)),
        c2ws (B, V, 4, 4) and normalized intrinsics (B, V, 3, 3), in the normalized scene frame."""
        B, V, C, H, W = images.shape

        # 1. Resize; point colors from the input images (nearest pixel) or the resized images
        resized = self.resize(images)
        new_h, new_w = resized.shape[-2:]
        if self.cfg.point_color == "input":
            colors = F.interpolate(images.reshape(B * V, C, H, W), size=(new_h, new_w), mode="nearest-exact")
            colors = colors.reshape(B, V, C, new_h, new_w)
        else:
            colors = resized

        # 2. Depth, confidence and cameras
        depth, conf, w2cs, K_pixel = self.run_network(resized)

        # The rest in fp32 (matmuls would run in bf16 under autocast)
        with torch.autocast(device_type="cuda", enabled=False):
            colors = colors.float()

            # 3. Unproject every depth_stride-th pixel (intrinsics / stride keep each point on its pixel ray)
            s = self.cfg.depth_stride
            depth, conf, colors = depth[:, :, ::s, ::s], conf[:, :, ::s, ::s], colors[..., ::s, ::s]
            K_strided = K_pixel.clone()
            K_strided[..., :2, :] /= s
            points = unproject_depth_map_to_point_map_tensor(depth, w2cs, K_strided).reshape(B, -1, 3)  # (B, N, 3)
            colors = colors.permute(0, 1, 3, 4, 2).reshape(B, -1, 3)                                     # (B, N, 3)
            conf = conf.reshape(B, -1)                                                                   # (B, N)
            c2ws = torch.inverse(w2cs)
            intrinsics = normalize_intrinsics(K_pixel, new_h, new_w)

            # 4-6. Per scene: normalize, keep confident points inside the bounding box, subsample
            points_list, colors_list, c2ws_list = [], [], []
            for p, col, cf, c2w in zip(points, colors, conf, c2ws):
                confident = cf >= cf.quantile(self.cfg.conf_drop_ratio)
                p, c2w = self.normalize_scene(p, c2w, confident)
                keep = self.filter_points(p, cf, confident)
                keep = self.sample_points(keep, cf, V)
                points_list.append(p[keep])
                colors_list.append(col[keep])
                c2ws_list.append(c2w)

        return points_list, colors_list, torch.stack(c2ws_list), intrinsics

    def resize(self, images):
        """Width -> img_size, height -> the same aspect ratio, rounded to a multiple of patch_size."""
        B, V, C, H, W = images.shape
        new_w = self.cfg.img_size
        new_h = round(H * (new_w / W) / self.cfg.patch_size) * self.cfg.patch_size
        images = images.reshape(B * V, C, H, W)
        images = F.interpolate(images, size=(new_h, new_w), mode="bicubic", align_corners=False)
        return images.reshape(B, V, C, new_h, new_w)

    def normalize_scene(self, points, c2ws, confident):
        """One scene: points (N, 3), c2ws (V, 4, 4), confident (N,) -> normalized points and c2ws.

        point:  rotate into the average camera frame, center at the median confident point,
                scale so the 90th-percentile radius of the confident points is 1
        camera: center at the mean camera position, scale so the max camera distance is 1
        """
        if self.cfg.normalization == "point":
            world_to_avg = torch.linalg.inv(average_camera_frame(c2ws))
            points = points @ world_to_avg[:3, :3].T + world_to_avg[:3, 3]
            c2ws = torch.cat([(world_to_avg[None] @ c2ws)[:, :3], c2ws[:, 3:]], dim=1)  # keep the [0, 0, 0, 1] row
            center = points[confident].median(dim=0).values
            radius = (points[confident] - center).norm(dim=-1).quantile(0.9)
        else:
            center = c2ws[:, :3, 3].mean(dim=0)
            radius = (c2ws[:, :3, 3] - center).norm(dim=-1).max()
        scale = 1.0 / radius.clamp(min=1e-6)
        c2ws = c2ws.clone()
        c2ws[:, :3, 3] = scale * (c2ws[:, :3, 3] - center)
        return scale * (points - center), c2ws

    def filter_points(self, points, conf, confident):
        """Indices of the confident points inside the bounding box (fallback: the 1000 most confident)."""
        in_bbox = ((points >= self.cfg.min_scene_bbox) & (points <= self.cfg.max_scene_bbox)).all(dim=-1)
        keep = confident & in_bbox
        if keep.sum() < 1000:
            warnings.warn("Fewer than 1000 points kept, keeping the 1000 most confident.")
            keep[torch.topk(conf, k=min(1000, len(conf))).indices] = True
        return keep.nonzero().squeeze(1)

    def sample_points(self, keep, conf, num_views):
        """A random point_sample_ratio / sqrt(V) of the kept indices (fallback: the most confident)."""
        if self.cfg.point_sample_ratio >= 1.0:
            return keep
        ratio = min(1.0, self.cfg.point_sample_ratio * num_views ** -0.5)
        indices = torch.randperm(len(keep), device=keep.device)[:int(len(keep) * ratio)]
        if indices.numel() == 0:
            warnings.warn("No points sampled, using the most confident ones.")
            indices = torch.topk(conf, k=min(100, len(keep))).indices[:int(len(keep) * ratio)]
        return keep[indices]

    @torch.no_grad()
    def predict_target_cameras(self, context_images, target_images, context_c2ws):
        """Target cameras in the frame of the context cameras ``context_c2ws`` (from ``forward``).

        A second pass on [context, target] images, then the target cameras are mapped by
        sim3:  the Sim3 (2Xplat) from this pass's context cameras onto ``context_c2ws``
        scale: centering by this pass's context cameras, then the least-squares scale of the
               context camera positions onto those of ``context_c2ws`` (no rotation)
        Returns target c2ws (B, V_tgt, 4, 4) and normalized intrinsics (B, V_tgt, 3, 3).
        """
        V = context_images.shape[1]
        resized = self.resize(torch.cat([context_images, target_images], dim=1))
        _, _, w2cs, K_pixel = self.run_network(resized)
        c2ws = torch.inverse(w2cs)                                               # (B, V + V_tgt, 4, 4)
        intrinsics = normalize_intrinsics(K_pixel, *resized.shape[-2:])[:, V:]

        if self.cfg.target_align == "sim3":
            s, R, t = solve_sim3(c2ws[:, :V], context_c2ws, mode="extrinsics")
            target_c2ws = apply_sim3(c2ws[:, V:], s, R, t)
        else:
            scale, center = solve_scale(c2ws[:, :V], context_c2ws)
            target_c2ws = apply_scale(c2ws[:, V:], scale, center)
        return target_c2ws, intrinsics
