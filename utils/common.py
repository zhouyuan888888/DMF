from omegaconf import OmegaConf
from torch.utils.data import DataLoader


def load_config(path,
                overrides):

    cfg = OmegaConf.load(path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg


def build_datasets(dataset):
    """(train, val, collate_fn) for 'interhuman' or 'interx'."""
    if dataset == 'interhuman':
        from datasets.interhuman import InterHuman, interhuman_collate
        data_cfg = OmegaConf.load('cfg/datasets/interhuman.yaml')
        return (InterHuman(opt=data_cfg.interhuman, normalize=False),
                InterHuman(opt=data_cfg.interhuman_val, normalize=False),
                interhuman_collate)
    if dataset == 'interx':
        from datasets.interx import InterX, interx_collate
        data_cfg = OmegaConf.load('cfg/datasets/interx.yaml')
        return InterX(opt=data_cfg, split='train'), InterX(opt=data_cfg, split='val'), interx_collate
    raise ValueError(f'Unknown dataset: {dataset}')


def build_loaders(dataset,
                  batch_size,
                  num_workers):
    train_set, val_set, collate = build_datasets(dataset)
    train_loader = DataLoader(train_set,
                              batch_size=batch_size,
                              shuffle=True,
                              num_workers=num_workers,
                              collate_fn=collate)
    val_loader = DataLoader(val_set,
                            batch_size=batch_size,
                            shuffle=False,
                            num_workers=num_workers,
                            collate_fn=collate)
    return train_loader, val_loader

