import csv
import os
from itertools import islice

import numpy as np
import torch
from easydict import EasyDict
from torchvision.utils import save_image
from tqdm import tqdm

from ..utils.metrics import compute_lpips, compute_psnr, compute_ssim
from .epa import align_target_poses
from ..utils.rasterization_deferred import rasterize_splat_deferred

METRICS = ("psnr", "ssim", "lpips")


def to_cuda(x):
    if torch.is_tensor(x):
        return x.cuda(non_blocking=True)
    if isinstance(x, dict):
        return EasyDict({k: to_cuda(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return type(x)(to_cuda(v) for v in x)
    return x


@torch.no_grad()  # not inference_mode: EPA backpropagates through the rendering
def evaluate_scene(cfg, model, batch) -> dict:
    """Predict Gaussians from the context views, then render and score the targets chunk by chunk."""
    torch.manual_seed(cfg.seed)  # same backbone point sample per scene (pose-free)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = model(context=batch.context, pc_xyz_list=batch.pc_xyz_list, pc_rgb_list=batch.pc_rgb_list)

    # Pose-free: target cameras from a second backbone pass, in the frame of the predicted context cameras
    pose_free = cfg.model.name == "consistency_tokens_unposed"
    if pose_free:
        c2ws, batch.target.intrinsics = model.backbone.predict_target_cameras(
            batch.context.images, batch.target.images, output.camtoworlds
        )
        if cfg.epa:
            c2ws = align_target_poses(
                gaussians=output.gaussians[0],
                camtoworlds=c2ws[0],
                intrinsics=batch.target.intrinsics[0],
                images=batch.target.images[0],
                near=float(batch.target.near),
                far=float(batch.target.far),
                steps=cfg.epa.steps,
                lr=cfg.epa.lr,
            )[None]
        batch.target.worldtocams = torch.inverse(c2ws)

    gaussians = output.gaussians[0]
    target = batch.target
    H, W = target.images.shape[-2:]
    scores = {k: [] for k in METRICS}

    if cfg.save_images:
        image_dir = os.path.join(cfg.output_dir, "images", batch.scene[0])
        os.makedirs(image_dir, exist_ok=True)

    with torch.autocast(device_type="cuda", enabled=False):
        for i in range(0, target.images.shape[1], cfg.chunk_size):
            chunk = slice(i, i + cfg.chunk_size)
            gt = target.images[0, chunk]
            pred = rasterize_splat_deferred(
                gaussians=gaussians,
                worldtocams=target.worldtocams[0, chunk],
                intrinsics=target.intrinsics[0, chunk],
                near_plane=target.near,
                far_plane=target.far,
                image_width=W,
                image_height=H,
                render_mode="RGB",
                squeeze_channel=True,
                normalized_intrinsics=True,
            ).color
            if pose_free:
                pred = pred.clamp(0, 1)  # as in YoNoSplat's eval
            scores["psnr"].append(compute_psnr(gt, pred))
            scores["ssim"].append(compute_ssim(gt, pred))
            scores["lpips"].append(compute_lpips(gt, pred))

            if cfg.save_images:
                for j, image in enumerate(pred):
                    save_image(image, os.path.join(image_dir, f"{i + j + 1:05d}.png"))

    return {k: torch.cat(v).mean().item() for k, v in scores.items()}


def evaluate_dataset(cfg, model, loader, csv_path) -> dict:
    """Writes one CSV row per scene plus a final `mean` row, prints and returns the mean metrics."""
    rows = []
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["scene", *METRICS])
        writer.writeheader()
        for batch in tqdm(islice(loader, cfg.max_scenes or None), total=cfg.max_scenes or None):
            row = {"scene": batch.scene[0], **evaluate_scene(cfg, model, to_cuda(batch))}
            writer.writerow(row)
            f.flush()
            rows.append(row)

        means = {k: float(np.mean([r[k] for r in rows])) for k in METRICS}
        writer.writerow({"scene": "mean", **means})

    print(f"{len(rows)} scenes: " + ", ".join(f"{k} = {v:.4f}" for k, v in means.items()))
    return means
