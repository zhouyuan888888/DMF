import argparse
import os

from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf

from utils.common import load_config, build_loaders
from models.dmf import DMF

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'true')


def num_devices(devices):
    if isinstance(devices, int):
        return devices
    if isinstance(devices, str):
        return len([d for d in devices.split(',') if d.strip()])
    return len(devices)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args, overrides = parser.parse_known_args()
    cfg = load_config(args.config, overrides)
    tc = cfg.dmf.train

    world_size = num_devices(tc.devices) * tc.get('num_nodes', 1)
    if tc.batch_size % world_size != 0:
        raise ValueError(f'Global batch size {tc.batch_size} is not divisible by world size {world_size}.')
    train_loader, val_loader = build_loaders(cfg.dataset.name,
                                             tc.batch_size // world_size,
                                             tc.num_workers)

    out_dir = os.path.join('outputs', cfg.dmf.name)
    os.makedirs(out_dir, exist_ok=True)
    resume = os.path.join(out_dir, 'last.ckpt')
    resume = resume if os.path.exists(resume) else None

    logger = None
    if tc.wandb.enabled:
        logger = WandbLogger(project=tc.wandb.project,
                             entity=tc.wandb.entity,
                             name=cfg.dmf.name,
                             save_dir=out_dir)
        logger.log_hyperparams(
            OmegaConf.to_container(cfg, resolve=True))

    trainer = Trainer(
        default_root_dir=out_dir,
        max_epochs=tc.epochs,
        accelerator='cuda',
        devices=tc.devices,
        num_nodes=tc.get('num_nodes', 1),
        strategy='ddp_find_unused_parameters_false' if world_size > 1 else 'auto',
        check_val_every_n_epoch=tc.check_val_every_n_epoch,
        num_sanity_val_steps=0,
        logger=logger if logger is not None else True,
        callbacks=[
            ModelCheckpoint(dirpath=out_dir,
                            monitor='val/FID',
                            mode='min',
                            save_top_k=3,
                            save_last=True,
                            filename='epoch={epoch}-fid={val/FID:.4f}',
                            auto_insert_metric_name=False,
                            enable_version_counter=False),
            LearningRateMonitor(logging_interval='epoch'),
        ],
    )
    trainer.fit(DMF(cfg),
                train_loader,
                val_loader,
                ckpt_path=resume)


if __name__ == '__main__':
    main()
