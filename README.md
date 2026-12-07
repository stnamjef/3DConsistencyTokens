<div align="center">
<h1>3D Consistency Tokens: Explicit Geometric Anchors for Feedforward 3D Gaussian Splatting</h1>

<!-- TODO: replace # and coming_soon with the arXiv ID once the paper is announced -->
<a href="#"><img src="https://img.shields.io/badge/arXiv-coming_soon-b31b1b" alt="arXiv"></a>
<a href="https://stnamjef.github.io/3DConsistencyTokens/"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>
<a href="https://huggingface.co/stnamjef/3DConsistencyTokens"><img src="https://img.shields.io/badge/Hugging_Face-Checkpoints-yellow" alt="Hugging Face"></a>

[Seungtae Nam](https://github.com/stnamjef)<sup>\*</sup>, [Jungwoo Kim](https://github.com/jungcow)<sup>\*</sup>, [Gyeongjin Kang](https://gynjn.github.io/info/), [Younggeun Lee](https://github.com/Younggeun-L), [Seungkwon Yang](https://github.com/yang-gwon2), [Eunbyung Park](https://silverbottlep.github.io/index.html)<sup>&dagger;</sup>

<sup>\*</sup>Equal contribution &nbsp; <sup>&dagger;</sup>Corresponding author
</div>

Official code for **3D Consistency Tokens: Explicit Geometric Anchors for Feedforward 3D Gaussian Splatting**.

## Installation

Tested with Python 3.10, PyTorch 2.9.0 (CUDA 13.0) and gsplat 1.5.3.

```bash
git clone --recursive https://github.com/stnamjef/3DConsistencyTokens.git
cd 3DConsistencyTokens
bash scripts/setup_env.sh            # creates the conda environment "consistency_tokens"
conda activate consistency_tokens
```

To install into an existing environment instead:

```bash
pip install torch==2.9.0 torchvision==0.24.0 xformers==0.0.33.post1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt      # includes a prebuilt flash-attn wheel for Python 3.10; replace it if your Python/CUDA differ
git submodule update --init --recursive
```

## Checkpoints

Download the checkpoints from [Hugging Face](https://huggingface.co/stnamjef/3DConsistencyTokens) into `pretrained_weights/`:

```bash
hf download stnamjef/3DConsistencyTokens dl3dv_544x960.pt dl3dv_224x224.pt --local-dir pretrained_weights
```

| Checkpoint | Setting | Evaluation configs |
|---|---|---|
| `dl3dv_544x960.pt` | Posed, 544×960, 16–128 context views | `dl3dv_544x960`<br>`tnt_544x960`<br>`mip360_544x960` |
| `dl3dv_224x224.pt` | Posed + Unposed, 224×224, 6–24 context views | `dl3dv_224x224_unposed`<br>`dl3dv_224x224_posed` |

## Data

Each dataset is a folder of scenes in COLMAP-style layout. Set its location with `dataset.root=<path>` on the command line (see [Usage](#usage)), or set `root` in the evaluation config.

### DL3DV benchmark

The DL3DV benchmark is gated on Hugging Face, so log in first (`hf auth login`).

```bash
python scripts/download_dl3dv_benchmark.py --out /path/to/dl3dv_benchmark   # 140 test scenes
python scripts/undistort_dl3dv.py --root /path/to/dl3dv_benchmark           # needed for dl3dv_544x960
```

```
dl3dv_benchmark/
└── <scene>/
    ├── images_4/              # 960×540, distorted
    ├── images_8/              # 480×270, distorted (YoNoSplat protocol)
    ├── images_undistort/      # 960×540, undistorted (MVP protocol, from undistort_dl3dv.py)
    ├── transforms.json        # cameras for the distorted images
    ├── opencv_cameras.json    # cameras for the undistorted images (from undistort_dl3dv.py)
    └── sparse/0/              # COLMAP model
```

### Tanks & Temples

The `train` and `truck` scenes, as released with 3D Gaussian Splatting.

```
tnt/
└── <scene>/
    ├── images/                # about 980×545
    └── sparse/0/              # COLMAP model (cameras.bin, images.bin, points3D.bin)
```

### Mip-NeRF 360

The 9 official scenes (`360_v2`). Each scene uses the smallest image folder that is at least 960×544. That's `images_4` for the outdoor scenes and `images_2` for bonsai, counter, kitchen and room, set through `image_dir_per_scene` in `configs/evaluation/mip360_544x960.yaml`.

```
mipnerf360/
└── <scene>/
    ├── images_2/
    ├── images_4/
    └── sparse/0/              # COLMAP model
```

## Usage

Each run evaluates one setting. Choose the setting with `evaluation=<config>`, the dataset location with `dataset.root=<path>`, the view count with `dataset.index_path=<file>`, and the checkpoint with `ckpt=<file>`.

```bash
# DL3DV, posed, MVP protocol (Table 3)
for V in 16 32 64 128; do
  python main.py evaluation=dl3dv_544x960 dataset.root=/path/to/dl3dv_benchmark dataset.index_path=assets/dl3dv/kmeans_${V}v.json \
    ckpt=pretrained_weights/dl3dv_544x960.pt output_dir=outputs/dl3dv_544x960_${V}v
done

# Tanks & Temples (Table 4)
python main.py evaluation=tnt_544x960 dataset.root=/path/to/tnt dataset.index_path=assets/tnt/kmeans_32v.json \
  ckpt=pretrained_weights/dl3dv_544x960.pt output_dir=outputs/tnt_544x960_32v
# 64 / 128 views: assets/tnt/uniform_64v.json, assets/tnt/uniform_128v.json

# Mip-NeRF 360 (Table 4)
for V in 32 64 128; do
  python main.py evaluation=mip360_544x960 dataset.root=/path/to/mipnerf360 dataset.index_path=assets/mip360/uniform_${V}v.json \
    ckpt=pretrained_weights/dl3dv_544x960.pt output_dir=outputs/mip360_544x960_${V}v
done

# DL3DV, YoNoSplat protocol (Table 1): unposed (DA3 + EPA) and posed (COLMAP + GT cameras)
for V in 6 12 24; do
  python main.py evaluation=dl3dv_224x224_unposed dataset.root=/path/to/dl3dv_benchmark dataset.index_path=assets/dl3dv/ctx_${V}v_tgt_8v.json \
    ckpt=pretrained_weights/dl3dv_224x224.pt output_dir=outputs/dl3dv_224x224_unposed_${V}v
  python main.py evaluation=dl3dv_224x224_posed dataset.root=/path/to/dl3dv_benchmark dataset.index_path=assets/dl3dv/ctx_${V}v_tgt_8v.json \
    ckpt=pretrained_weights/dl3dv_224x224.pt output_dir=outputs/dl3dv_224x224_posed_${V}v
done
```

Useful overrides:

| Override | Effect |
|---|---|
| `dataset.root=<path>` | Dataset location |
| `max_scenes=N` | Evaluate only the first N scenes (quick check) |
| `save_images=true` | Save rendered target views to `<output_dir>/images/<scene>/*.png` |
| `epa=null` | Unposed evaluation without pose alignment |
| `chunk_size=N` | Number of target views rendered and scored at once (lower it to save memory) |

### Outputs

Each run writes the following to `output_dir`:

- `results.csv`: one row per scene (`scene, psnr, ssim, lpips`), then a `mean` row averaged over scenes.
- `main.log`: the run log.
- `.hydra/`: the resolved config (`config.yaml`) and the command-line overrides.

## Repository layout

```
.
├── main.py                    # entry point (Hydra)
├── configs/
│   ├── main.yaml              # global options (seed, ckpt, output_dir, ...)
│   ├── dataset/colmap.yaml    # loader defaults
│   ├── evaluation/*.yaml      # one file per benchmark setting
│   └── model/*.yaml           # posed model, unposed model (with the DA3 backbone)
├── assets/                    # precomputed view indices
│   ├── dl3dv/
│   ├── mip360/
│   └── tnt/
├── scripts/                   # DL3DV download and undistortion
├── src/
│   ├── dataset/               # one COLMAP-style loader for all datasets
│   ├── model/                 # ConsistencyTokens model, DA3 backbone, layers
│   ├── eval/                  # evaluation loop, EPA, model loading
│   └── utils/                 # metrics, rasterization, geometry
└── submodules/
    └── depth-anything-3/
```

## TODO

- [ ] Release the training code

## Citation

```bibtex
@inproceedings{nam2026consistencytokens,
  title     = {3D Consistency Tokens: Explicit Geometric Anchors for Feedforward 3D Gaussian Splatting},
  author    = {Nam, Seungtae and Kim, Jungwoo and Kang, Gyeongjin and Lee, Younggeun and Yang, Seungkwon and Park, Eunbyung},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Acknowledgements

This code builds on [gsplat](https://github.com/nerfstudio-project/gsplat), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), and the evaluation protocols of [Long-LRM](https://github.com/arthurhero/Long-LRM), [MVP](https://github.com/Gynjn/MVP) and [YoNoSplat](https://github.com/cvg/YoNoSplat).
