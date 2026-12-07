import os

import hydra
import torch
from easydict import EasyDict
from omegaconf import DictConfig, OmegaConf

from src.eval import build_loader, evaluate_dataset, load_model


@hydra.main(
    version_base=None,
    config_path="configs",
    config_name="main",
)
def run_evaluation(cfg: DictConfig):
    # Resolve config
    cfg = EasyDict(OmegaConf.to_container(cfg, resolve=True))

    # Set seed
    torch.manual_seed(cfg.seed)
    print(f"Setting seed: {cfg.seed}")

    # Load model
    model = load_model(cfg, cfg.ckpt)
    print(f"Model weights loaded from {cfg.ckpt}")

    # Evaluate and save per-scene metrics
    evaluate_dataset(cfg, model, build_loader(cfg), os.path.join(cfg.output_dir, "results.csv"))


if __name__ == "__main__":
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    run_evaluation()
