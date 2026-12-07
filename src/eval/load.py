"""Config, model and test-data loading for main.py (no Lightning)."""
import torch
from easydict import EasyDict
from torch.utils.data import DataLoader, _utils

from ..dataset import get_dataset
from ..model import get_model


def load_model(cfg: EasyDict, ckpt_path: str) -> torch.nn.Module:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = get_model(cfg.model)
    # Strict, except the frozen pose-free backbone (pretrained weights, not in the checkpoint)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("backbone.")]
    assert not missing and not unexpected, f"missing: {missing}, unexpected: {unexpected}"
    return model.cuda().eval()


def _collate_fn(samples):
    custom = {"pc_xyz_list": [], "pc_rgb_list": []}
    for sample in samples:
        custom["pc_xyz_list"].append(sample.pop("xyz"))
        custom["pc_rgb_list"].append(sample.pop("rgb"))
        near = sample.pop("near")
        far = sample.pop("far")
    batch = _utils.collate.default_collate(samples)
    batch.update(custom)
    batch["context"].update({"near": near, "far": far})
    batch["target"].update({"near": near, "far": far})
    return EasyDict(batch)


def build_loader(cfg: EasyDict) -> DataLoader:
    dataset = get_dataset(cfg.dataset, "test")
    return DataLoader(
        dataset=dataset, 
        batch_size=1, 
        num_workers=cfg.data_loader.num_workers,
        collate_fn=_collate_fn
    )
