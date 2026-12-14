import torch
from lightning import LightningModule

from models.vae.encdec import Encoder, Decoder
from models.vae.losses import weighted_l1_loss_1d


class KLVAE(LightningModule):
    """VAE for InterHuman: input [B, T, 262] per-person features."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        v = cfg.vae
        self.name = v.name
        self.encoder = Encoder(input_emb_width=v.d_input,
                               output_emb_width=v.output_emb_width * 2,           # mean and log-variance
                               down_t=v.down_t,
                               stride_t=v.stride_t,
                               width=v.width * 2 if v.is_double else v.width,
                               depth=v.depth,
                               dilation_growth_rate=v.dilation_growth_rate,
                               activation=v.activation,
                               norm=v.norm)
        self.decoder = Decoder(input_emb_width=v.d_input,
                               output_emb_width=v.output_emb_width,
                               down_t=v.down_t,
                               stride_t=v.stride_t,
                               width=v.width,
                               depth=v.depth,
                               dilation_growth_rate=v.dilation_growth_rate,
                               activation=v.activation,
                               norm=v.norm)
        self.d_joint = v.get("d_joint")
        self.d_latent = v.output_emb_width
        self.latent_size = v.latent_size

    # -------------------------------------------------------------- encode / decode

    def _prepare_input(self, motion):
        return motion

    @staticmethod
    def _sample(mu,
                logvar):
        return torch.distributions.Normal(mu, logvar.exp().pow(0.5)).rsample()

    def encode(self, motion):
        latents = self.encoder(self._prepare_input(motion))
        mu, logvar = latents[:, :, :self.d_latent], latents[:, :, self.d_latent:]
        return self._sample(mu, logvar), mu, logvar

    def decode(self, latents):
        return self.decoder(latents)

    def scale_encode(self,
                     motion,
                     scale_factor=1.0):
        """Posterior sample of [B, T, d_input] -> [B, T / 4, d_latent], multiplied by scale_factor."""
        return self.encode(motion)[0] * scale_factor

    def scale_decode(self,
                     latents,
                     scale_factor=1.0):
        return self.decode(latents / scale_factor)

    @staticmethod
    def _kl_div(mu,
                logvar):
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    # -------------------------------------------------------------- training

    def compute_loss(self,
                     motion,
                     length):
        z, mu, logvar = self.encode(motion)
        rec = self.decode(z)
        rec_loss = weighted_l1_loss_1d(rec, motion, length)
        joint_loss = weighted_l1_loss_1d(rec[:, :, :self.d_joint],
                                         motion[:, :, :self.d_joint],
                                         length)
        return {
            'rec_loss': rec_loss,
            'joint_loss': joint_loss,
            'kl_loss': self._kl_div(mu, logvar),
        }

    def _step(self,
              batch,
              stage):
        motion, length = batch['motions'], batch['motion_lens']
        B, T = motion.shape[:2]
        # both persons are treated as independent samples
        motion = motion.reshape(B, T, 2, -1).permute(0, 2, 1, 3).reshape(B * 2,
                                                                         T,
                                                                         -1)
        losses = self.compute_loss(motion, length.repeat_interleave(2))
        loss = losses['rec_loss'] + losses['joint_loss'] + losses['kl_loss'] * self.cfg.vae.beta_kl
        self.log(f'{stage}/loss',
                 loss,
                 prog_bar=True,
                 on_step=True,
                 on_epoch=True)
        for k, v in losses.items():
            self.log(f'{stage}/{k}',
                     v,
                     prog_bar=True,
                     on_step=True,
                     on_epoch=True)
        return loss

    def training_step(self, batch):
        return self._step(batch, 'train')

    def validation_step(self, batch):
        return self._step(batch, 'val')

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(),
                                     lr=self.cfg.vae.train.lr)
        # constant LR for 10 epochs, then halve it every `lr_half_life` epochs
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(optimizer,
                                                  start_factor=1,
                                                  total_iters=1),
                torch.optim.lr_scheduler.ExponentialLR(
                    optimizer, gamma=0.5 ** (1 / self.cfg.vae.train.lr_half_life)),
            ],
            milestones=[10])
        return {
            'optimizer': optimizer,
            'lr_scheduler': scheduler,
        }
