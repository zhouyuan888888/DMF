import argparse
import os

from lightning import Callback, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint

from utils.common import load_config, build_loaders
from models.vae import VAE_CLASSES


class ReconstructionFID(Callback):
    def __init__(self, reps):
        super().__init__()
        self.reps = reps

    def on_validation_epoch_end(self,
                                trainer,
                                pl_module):
        if not trainer.sanity_checking:
            pl_module.log('val/FID',
                          pl_module.reconstruction_fid(reps=self.reps),
                          prog_bar=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args, overrides = parser.parse_known_args()
    cfg = load_config(args.config, overrides)
    dataset, tc = cfg.dataset.name, cfg.vae.train

    train_loader, val_loader = build_loaders(dataset, tc.batch_size, tc.num_workers)
    out_dir = os.path.join('outputs', cfg.vae.name)
    resume = os.path.join(out_dir, 'last.ckpt')
    resume = resume if os.path.exists(resume) else None

    if dataset == 'interhuman':
        monitor, filename, callbacks = 'val/joint_loss', 'epoch={epoch}-joint_loss={val/joint_loss:.4f}', []
    else:
        monitor, filename = 'val/FID', 'epoch={epoch}-fid={val/FID:.4f}'
        callbacks = [ReconstructionFID(tc.fid_reps)]
    callbacks.append(ModelCheckpoint(dirpath=out_dir, monitor=monitor, mode='min', save_top_k=3, save_last=True,
                                     filename=filename, auto_insert_metric_name=False,
                                     enable_version_counter=False, save_on_train_epoch_end=False))

    trainer = Trainer(default_root_dir=out_dir, max_epochs=tc.epochs, accelerator='cuda', devices=1,
                      check_val_every_n_epoch=tc.check_val_every_n_epoch, callbacks=callbacks)
    trainer.fit(VAE_CLASSES[dataset](cfg),
                train_loader,
                val_loader,
                ckpt_path=resume)


if __name__ == '__main__':
    main()
