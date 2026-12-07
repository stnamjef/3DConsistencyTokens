from easydict import EasyDict
from .model_consistency_tokens import ConsistencyTokens
from .model_consistency_tokens_unposed import ConsistencyTokensUnposed


MODELS = {
    "consistency_tokens": ConsistencyTokens,
    "consistency_tokens_unposed": ConsistencyTokensUnposed,
}


def get_model(cfg: EasyDict):
    return MODELS[cfg.name](cfg)
