import torch
from omegaconf import OmegaConf

from models.vae.klvae import KLVAE
from models.vae.klvae_interx import KLVAEInterX

VAE_CLASSES = {
    'interhuman': KLVAE,
    'interx': KLVAEInterX,
}


def load_vae(config_path,
             ckpt_path):
    """Load a frozen VAE: the architecture comes from its YAML config, the weights from its checkpoint."""
    cfg = OmegaConf.load(config_path)
    vae = VAE_CLASSES[cfg.dataset.name](cfg)
    vae.load_state_dict(torch.load(ckpt_path,
                                   map_location='cpu',
                                   weights_only=False)['state_dict'])
    vae.freeze()
    return vae
