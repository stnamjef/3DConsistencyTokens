import os
import json

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from easydict import EasyDict
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

from .shims.crop_shim import apply_crop_shim
from .shims.normalize_shim import apply_normalize_shim
from .shims.rescale_shim import apply_rescale_shim
from .read_write_model import qvec2rotmat, read_cameras_binary, read_images_binary, read_next_bytes


# OpenGL (nerfstudio) camera axes -> OpenCV camera axes
OPENGL_TO_OPENCV = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64))


class DatasetColmap(Dataset):
    def __init__(self, cfg: EasyDict, stage: str) -> None:
        super().__init__()

        self.cfg = cfg
        self.stage = stage

        with open(cfg.index_path) as f:
            self.index = json.load(f)
        self.scenes = sorted(self.index)

    def __len__(self) -> int:
        return len(self.scenes)

    def load_cameras(self, scene_dir: str):
        camera_file = self.cfg.camera_file

        if camera_file == "transforms.json":
            # nerfstudio: shared intrinsics; undo applied_transform, then OpenGL -> OpenCV camera axes
            with open(os.path.join(scene_dir, camera_file)) as f:
                meta = json.load(f)
            K = torch.eye(3, dtype=torch.float32)
            K[0, 0] = meta["fl_x"] / meta["w"]
            K[1, 1] = meta["fl_y"] / meta["h"]
            K[0, 2] = meta["cx"] / meta["w"]
            K[1, 2] = meta["cy"] / meta["h"]
            intrinsics = K.expand(len(meta["frames"]), 3, 3).clone()

            applied = torch.eye(4, dtype=torch.float64)
            applied[:3] = torch.tensor(meta["applied_transform"], dtype=torch.float64)
            c2w = torch.tensor([frame["transform_matrix"] for frame in meta["frames"]], dtype=torch.float64)
            c2w = torch.linalg.inv(applied) @ c2w @ OPENGL_TO_OPENCV
            camtoworlds, worldtocams = c2w.float(), torch.linalg.inv(c2w).float()
            names = [os.path.basename(frame["file_path"]) for frame in meta["frames"]]

        elif camera_file == "opencv_cameras.json":
            # Long-LRM: per-frame (undistorted) intrinsics and world-to-camera
            with open(os.path.join(scene_dir, camera_file)) as f:
                frames = json.load(f)["frames"]
            intrinsics = torch.stack([
                torch.from_numpy(
                    np.array([[fr["fx"], 0, fr["cx"]], [0, fr["fy"], fr["cy"]], [0, 0, 1]])
                    / np.array([[fr["w"]], [fr["h"]], [1]])
                ).float()
                for fr in frames
            ])
            worldtocams = torch.tensor([fr["w2c"] for fr in frames], dtype=torch.float32)
            camtoworlds = worldtocams.inverse()
            names = [os.path.basename(fr["file_path"]) for fr in frames]

        elif camera_file == "images.bin":
            # COLMAP: per-camera intrinsics, world-to-camera from qvec / tvec, frames sorted by name
            model_dir = os.path.join(scene_dir, "sparse", "0")
            cameras = read_cameras_binary(os.path.join(model_dir, "cameras.bin"))
            images = sorted(read_images_binary(os.path.join(model_dir, "images.bin")).values(), key=lambda im: im.name)
            intrinsics = torch.stack([self._colmap_intrinsics(cameras[im.camera_id]) for im in images])
            worldtocams = torch.eye(4).repeat(len(images), 1, 1)
            for i, im in enumerate(images):
                worldtocams[i, :3, :3] = torch.from_numpy(qvec2rotmat(im.qvec)).float()
                worldtocams[i, :3, 3] = torch.from_numpy(np.asarray(im.tvec)).float()
            camtoworlds = worldtocams.inverse()
            names = [os.path.basename(im.name) for im in images]

        else:
            raise ValueError(f"Unknown camera file: {camera_file}")

        return camtoworlds, worldtocams, intrinsics, names

    @staticmethod
    def _colmap_intrinsics(camera) -> torch.Tensor:
        if camera.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            fx = fy = camera.params[0]
            cx, cy = camera.params[1], camera.params[2]
        elif camera.model in ("PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE"):
            fx, fy, cx, cy = camera.params[:4]
        else:
            raise NotImplementedError(f"Unsupported COLMAP camera model: {camera.model}")
        K = torch.eye(3, dtype=torch.float32)
        K[0, 0], K[1, 1] = fx / camera.width, fy / camera.height
        K[0, 2], K[1, 2] = cx / camera.width, cy / camera.height
        return K

    def load_images(self, scene_dir: str, scene_name: str, names: list[str], indices: torch.Tensor) -> torch.Tensor:
        images = []
        image_dir = self.cfg.image_dir_per_scene.get(scene_name, self.cfg.image_dir)
        for i in indices.tolist():
            with Image.open(os.path.join(scene_dir, image_dir, names[i])) as image:
                images.append(to_tensor(image.convert("RGB")))
        return torch.stack(images)

    @staticmethod
    def load_points(scene_dir: str):
        model_dir = os.path.join(scene_dir, "sparse", "0")
        xyz, rgb, ids = [], [], []
        with open(os.path.join(model_dir, "points3D.bin"), "rb") as f:
            for _ in range(read_next_bytes(f, 8, "Q")[0]):
                point = read_next_bytes(f, 43, "QdddBBB8x")
                f.seek(8 * read_next_bytes(f, 8, "Q")[0], 1)  # skip the track
                ids.append(point[0])
                xyz.append(point[1:4])
                rgb.append(point[4:7])
        tracks = {
            os.path.basename(im.name): im.point3D_ids[im.point3D_ids != -1]
            for im in read_images_binary(os.path.join(model_dir, "images.bin")).values()
        }
        return np.array(xyz, dtype=np.float64), np.array(rgb), np.array(ids, dtype=np.int64), tracks

    def visible_point_ids(self, xyz, ids, tracks, worldtocams, intrinsics, image_shape) -> torch.Tensor:
        H, W = image_shape
        h_out, w_out = self.cfg.input_image_shape
        row = {pid: i for i, pid in enumerate(ids.tolist())}
        visible = []
        for pids, w2c, K in zip(tracks, worldtocams, intrinsics):
            if len(pids) == 0:
                continue

            # Project into the loaded image; one point per pixel (the last one), in front of the camera
            Kp = K.numpy() * np.array([[W], [H], [1]], dtype=np.float32)
            ext = w2c[:3].numpy()
            uv = (xyz[[row[p] for p in pids]] @ ext[:, :3].T + ext[:, 3:].T) @ Kp.T
            x = np.clip((uv[:, 0] / uv[:, 2]).astype(int), 0, W - 1)
            y = np.clip((uv[:, 1] / uv[:, 2]).astype(int), 0, H - 1)
            keep = len(x) - 1 - np.unique((y * W + x)[::-1], return_index=True)[1]
            keep = keep[uv[keep, 2] > 0]
            y = torch.from_numpy(y[keep]).float()
            x = torch.from_numpy(x[keep]).float()
            pids = torch.from_numpy(pids[keep]).long()

            # Map the pixels to the output image
            if self.cfg.resize == "crop":  # resize to cover, then center crop
                s = max(h_out / H, w_out / W)
                y = ((y + 0.5) * s - 0.5).round().long() - (round(H * s) - h_out) // 2
                x = ((x + 0.5) * s - 0.5).round().long() - (round(W * s) - w_out) // 2
            else:  # rescale
                y = ((y + 0.5) * (h_out / H) - 0.5).round().long()
                x = ((x + 0.5) * (w_out / W) - 0.5).round().long()

            # Keep output pixels hit by exactly one point
            inside = (y >= 0) & (y < h_out) & (x >= 0) & (x < w_out)
            pixels, pids = (y * w_out + x)[inside], pids[inside]
            order = torch.argsort(pixels)
            pixels, pids = pixels[order], pids[order]
            _, counts = torch.unique_consecutive(pixels, return_counts=True)
            first = F.pad(counts, (1, 0)).cumsum(0)[:-1]
            visible.append(pids[first[counts == 1]])

        return torch.cat(visible).unique() if visible else torch.empty(0, dtype=torch.long)

    def __getitem__(self, scene_idx: int) -> dict:
        scene_name = self.scenes[scene_idx]
        scene_dir = os.path.join(self.cfg.root, scene_name)
        cxt_indices = torch.tensor(self.index[scene_name]["context"]).long()
        tgt_indices = torch.tensor(self.index[scene_name]["target"]).long()

        # Cameras and images
        camtoworlds, worldtocams, intrinsics, names = self.load_cameras(scene_dir)
        cxt_images = self.load_images(scene_dir, scene_name, names, cxt_indices)
        tgt_images = self.load_images(scene_dir, scene_name, names, tgt_indices)
        cxt_camtoworlds, tgt_camtoworlds = camtoworlds[cxt_indices], camtoworlds[tgt_indices]

        # Points seen by the context views
        point_xyzs = point_rgbs = None
        if self.cfg.load_points:
            xyz, rgb, ids, tracks = self.load_points(scene_dir)
            visible_ids = self.visible_point_ids(
                xyz, ids,
                [tracks[names[i]] for i in cxt_indices.tolist()],
                worldtocams[cxt_indices], intrinsics[cxt_indices], tuple(cxt_images.shape[-2:]),
            )
            mask = np.isin(ids, visible_ids.numpy())
            point_xyzs = torch.from_numpy(xyz[mask]).float()
            point_rgbs = torch.from_numpy(rgb[mask]).float() / 255.0

        # Normalization (raises DegenerateScene)
        if self.cfg.normalization != "none":
            cxt_camtoworlds, tgt_camtoworlds, point_xyzs = apply_normalize_shim(
                cxt_camtoworlds, tgt_camtoworlds, point_xyzs, self.cfg.normalization
            )

        # Scene bounding box
        if self.cfg.load_points:
            inside = ((point_xyzs >= self.cfg.min_scene_bbox) & (point_xyzs <= self.cfg.max_scene_bbox)).all(-1)
            point_xyzs, point_rgbs = point_xyzs[inside], point_rgbs[inside]
            if len(point_xyzs) < self.cfg.min_num_points:
                raise ValueError(f"{scene_name}: too few points ({len(point_xyzs)} < {self.cfg.min_num_points}).")

        sample = {
            "context": {
                "camtoworlds": cxt_camtoworlds,
                "worldtocams": torch.inverse(cxt_camtoworlds),
                "intrinsics": intrinsics[cxt_indices],
                "images": cxt_images,
            },
            "target": {
                "camtoworlds": tgt_camtoworlds,
                "worldtocams": torch.inverse(tgt_camtoworlds),
                "intrinsics": intrinsics[tgt_indices],
                "images": tgt_images,
            },
            "near": self.cfg.near,
            "far": self.cfg.far,
            "xyz": point_xyzs,
            "rgb": point_rgbs,
            "scene": scene_name,
            "num_total_views": len(names),
        }

        # Resize: rescale (Long-LRM) or resize to cover + center crop (YoNoSplat)
        resize = apply_crop_shim if self.cfg.resize == "crop" else apply_rescale_shim
        return resize(sample, tuple(self.cfg.input_image_shape))
