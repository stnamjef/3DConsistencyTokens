"""Download the DL3DV benchmark test scenes: per scene the 960x540 and 480x270 images, transforms.json and
the COLMAP model. Needs access to the gated dataset (hf auth login).

Output (same for every scene):
    <out>/<scene>/images_4/        960x540
    <out>/<scene>/images_8/        480x270
    <out>/<scene>/transforms.json
    <out>/<scene>/sparse/0/        COLMAP model

Most scenes are 3840x2160 (images_4 / images_8). Lower-resolution scenes (e.g. 07d9f972, 1920x1080) are
downloaded as images_2 / images_4 and renamed to images_4 / images_8, so every scene has the same sizes.

The repository is listed only twice (once for transforms.json, once for the images and COLMAP models of all
scenes), and rate-limited requests (HTTP 429) are retried with backoff. Rerunning resumes the download.

Usage: python scripts/download_dl3dv_benchmark.py --out /path/to/dl3dv_benchmark
"""
import argparse
import json
import os
import shutil
import time

from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError

REPO = "DL3DV/DL3DV-Benchmark"


def download(staging: str, patterns: list[str], max_workers: int, retries: int = 8) -> None:
    """snapshot_download of the given patterns, retried with backoff when rate-limited."""
    for attempt in range(retries):
        try:
            snapshot_download(
                REPO, repo_type="dataset", local_dir=staging, allow_patterns=patterns, max_workers=max_workers
            )
            return
        except HfHubHTTPError as e:
            if e.response is None or e.response.status_code != 429 or attempt == retries - 1:
                raise
            wait = min(30 * 2**attempt, 600)
            print(f"Rate limited (HTTP 429), retrying in {wait} s ...", flush=True)
            time.sleep(wait)


def assemble_scene(scene: str, staging: str, out: str, f960: int, f480: int) -> None:
    """Rename the downloaded folders to the same names for every scene, then move the scene into place."""
    src = os.path.join(staging, scene, "nerfstudio")
    tmp = os.path.join(staging, f"{scene}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    os.rename(os.path.join(src, f"images_{f960}"), os.path.join(tmp, "images_4"))
    os.rename(os.path.join(src, f"images_{f480}"), os.path.join(tmp, "images_8"))
    os.rename(os.path.join(src, "colmap", "sparse"), os.path.join(tmp, "sparse"))
    os.rename(os.path.join(src, "transforms.json"), os.path.join(tmp, "transforms.json"))
    os.rename(tmp, os.path.join(out, scene))
    shutil.rmtree(os.path.join(staging, scene))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--scenes", default="scripts/dl3dv_benchmark_scenes.txt")
    parser.add_argument("--max-workers", type=int, default=4, help="parallel downloads (lower if rate-limited)")
    args = parser.parse_args()

    scenes = [line.strip() for line in open(args.scenes) if line.strip()]
    todo = [s for s in scenes if not os.path.isdir(os.path.join(args.out, s))]
    print(f"{len(scenes) - len(todo)} of {len(scenes)} scenes already done, downloading {len(todo)}", flush=True)
    if not todo:
        return

    # Download into a staging folder (Hugging Face layout); rerunning resumes it
    staging = os.path.join(args.out, ".download")

    # 1. transforms.json of every scene: original width -> the factors giving 960 and 480 pixels wide
    download(staging, [f"{s}/nerfstudio/transforms.json" for s in todo], args.max_workers)
    factors = {}
    for s in todo:
        width = json.load(open(os.path.join(staging, s, "nerfstudio", "transforms.json")))["w"]
        factors[s] = (width // 960, width // 480)

    # 2. Images and COLMAP models of every scene in a single call
    patterns = []
    for s, (f960, f480) in factors.items():
        patterns += [
            f"{s}/nerfstudio/images_{f960}/*",
            f"{s}/nerfstudio/images_{f480}/*",
            f"{s}/nerfstudio/colmap/sparse/0/*.bin",
        ]
    download(staging, patterns, args.max_workers)

    # 3. Same folder names for every scene
    for i, s in enumerate(todo):
        print(f"[{i + 1}/{len(todo)}] {s}", flush=True)
        assemble_scene(s, staging, args.out, *factors[s])


if __name__ == "__main__":
    main()
