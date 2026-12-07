"""Undistort the downloaded DL3DV benchmark scenes (scripts/download_dl3dv_benchmark.py), following
Long-LRM's preprocessing: undistort images_4 (960x540) with OpenCV and write the cameras as
opencv_cameras.json (per-frame pinhole intrinsics, OpenCV world-to-camera).

Adds per scene:
    <root>/<scene>/images_undistort/      undistorted 960x540 images
    <root>/<scene>/opencv_cameras.json

Usage: python scripts/undistort_dl3dv.py --root /path/to/dl3dv_benchmark
"""
import argparse
import json
import os

import cv2
import numpy as np


def undistort_scene(scene_dir: str) -> None:
    out_json = os.path.join(scene_dir, "opencv_cameras.json")
    if os.path.isfile(out_json):
        return  # already done
    meta = json.load(open(os.path.join(scene_dir, "transforms.json")))
    distortion = np.asarray([meta["k1"], meta["k2"], meta["p1"], meta["p2"]])
    os.makedirs(os.path.join(scene_dir, "images_undistort"), exist_ok=True)

    frames = []
    for frame in meta["frames"]:
        name = os.path.basename(frame["file_path"])
        image = cv2.imread(os.path.join(scene_dir, "images_4", name), cv2.IMREAD_COLOR)

        # Intrinsics scaled from the original resolution to this image, then undistorted
        h, w = image.shape[:2]
        K = np.asarray([
            [meta["fl_x"] / meta["w"] * w, 0, meta["cx"] / meta["w"] * w],
            [0, meta["fl_y"] / meta["h"] * h, meta["cy"] / meta["h"] * h],
            [0, 0, 1],
        ])
        K_new, _ = cv2.getOptimalNewCameraMatrix(K, distortion, (w, h), 0, (w, h))
        cv2.imwrite(os.path.join(scene_dir, "images_undistort", name), cv2.undistort(image, K, distortion, None, K_new))

        # Pose: nerfstudio camera-to-world (OpenGL axes, nerfstudio world) -> OpenCV world-to-camera
        c2w = np.asarray(frame["transform_matrix"])
        c2w[0:3, 1:3] *= -1
        c2w = c2w[[1, 0, 2, 3], :]
        c2w[2, :] *= -1

        frames.append({
            "file_path": f"images_undistort/{name}",
            "w": w, "h": h,
            "fx": K_new[0, 0], "fy": K_new[1, 1], "cx": K_new[0, 2], "cy": K_new[1, 2],
            "w2c": np.linalg.inv(c2w).tolist(),
        })

    json.dump({"scene_name": os.path.basename(scene_dir), "frames": frames}, open(out_json, "w"), indent=4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--scenes", default="scripts/dl3dv_benchmark_scenes.txt")
    args = parser.parse_args()

    scenes = [line.strip() for line in open(args.scenes) if line.strip()]
    for i, scene in enumerate(scenes):
        print(f"[{i + 1}/{len(scenes)}] {scene}", flush=True)
        undistort_scene(os.path.join(args.root, scene))


if __name__ == "__main__":
    main()
