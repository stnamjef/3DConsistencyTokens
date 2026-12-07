from easydict import EasyDict
from .backbone_da3 import BackboneDA3

BACKBONES = {
    "da3": BackboneDA3,
}


def get_backbone(cfg: EasyDict):
    return BACKBONES[cfg.name](cfg)
