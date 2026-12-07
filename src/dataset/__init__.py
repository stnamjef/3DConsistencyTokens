from .dataset_colmap import DatasetColmap

DATASETS = {
    "colmap": DatasetColmap,
}


def get_dataset(cfg, stage):
    return DATASETS[cfg.name](cfg, stage)
