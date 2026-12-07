import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

sys.path.append(str(Path(__file__).resolve().parents[3] / "submodules/depth-anything-3/src"))
# The net straight from DA3's config registry (depth_anything_3.api pulls in the export stack)
from depth_anything_3.cfg import create_object, load_config  # noqa: E402
from depth_anything_3.registry import MODEL_REGISTRY  # noqa: E402

from .backbone_base import BaseBackbone, to_4x4  # noqa: E402

HF_REPOS = {
    "da3-giant": "depth-anything/DA3-GIANT-1.1",
}


class BackboneDA3(BaseBackbone):
    """Depth-Anything-3: depth, confidence and cameras from the camera decoder."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.net = create_object(load_config(MODEL_REGISTRY[cfg.model_name]))
        # Unused: camera encoder (no input poses) and Gaussian head
        self.net.cam_enc = None
        self.net.gs_adapter = None
        self.net.gs_head = None
        # ImageNet normalization (done by DA3's input processor, not by the net)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1))

    def load_pretrained(self):
        state = load_file(hf_hub_download(repo_id=HF_REPOS[self.cfg.model_name], filename="model.safetensors"))
        # The checkpoint wraps the net as "model."
        state = {k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.")}
        self.net.load_state_dict(state, strict=False)

    def run_network(self, images):
        output = self.net(
            (images - self.mean) / self.std,
            extrinsics=None,
            intrinsics=None,
            infer_gs=False,
            use_ray_pose=False,
            ref_view_strategy="first",
        )
        depth = output["depth"].float()                         # (B, V, H, W)
        conf = output["depth_conf"].float()                     # (B, V, H, W)
        w2cs = to_4x4(output["extrinsics"].float())             # (B, V, 4, 4)
        K_pixel = output["intrinsics"].float()                  # (B, V, 3, 3), pixel units
        return depth, conf, w2cs, K_pixel
