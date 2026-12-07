import torch

from easydict import EasyDict

from .backbone import get_backbone
from .model_consistency_tokens import ConsistencyTokens


class ConsistencyTokensUnposed(ConsistencyTokens):
    """Unposed ConsistencyTokens: a frozen backbone (DA3) predicts the context cameras and the point
    cloud from the context images, then the ConsistencyTokens decoder runs on them."""

    def __init__(self, cfg: EasyDict):
        super().__init__(cfg)
        self.backbone = get_backbone(cfg.backbone)
        self.backbone.load_pretrained()
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    def forward(self, context: EasyDict, backbone_images=None, **kwargs):
        assert context.images.ndim == 5, "B, V, C, H, W"

        # Context cameras and points from the backbone (context-only pass); the backbone may take
        # its own copy of the context images (e.g. at a higher resolution)
        if backbone_images is None:
            backbone_images = context.images
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=True):
            pc_xyz_list, pc_rgb_list, c2ws, intrinsics = self.backbone(backbone_images)

        # Decoder on the predicted cameras
        context = EasyDict({
            **context,
            "camtoworlds": c2ws.to(context.images),
            "intrinsics": intrinsics.to(context.images),
        })
        output = super().forward(context=context, pc_xyz_list=pc_xyz_list, pc_rgb_list=pc_rgb_list)
        output.update(camtoworlds=c2ws, intrinsics=intrinsics)
        return output
