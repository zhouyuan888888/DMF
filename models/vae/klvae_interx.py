import torch

from models.vae.klvae import KLVAE
from models.vae.losses import weighted_l1_loss_1d, SMPLXJointLoss


class KLVAEInterX(KLVAE):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.max_length = cfg.vae.max_length
        # input frames are padded to latent_size * 4 so that the encoder yields latent_size tokens
        self.enc_length = self.latent_size * cfg.vae.stride_t ** cfg.vae.down_t
        self._smpl_loss = None

    @property
    def smpl_loss(self):
        """Built on first use, so that inference does not need the SMPL-X model files."""
        if self._smpl_loss is None:
            self._smpl_loss = SMPLXJointLoss().to(self.device)
        return self._smpl_loss

    def _prepare_input(self, motion):
        """[B, T, 336] -> padded to enc_length frames by repeating the last frame."""
        if motion.shape[1] < self.enc_length:
            motion = torch.cat([
                motion,
                motion[:, -1:].repeat(1,
                                      self.enc_length - motion.shape[1],
                                      1),
            ], dim=1)
        return motion

    def decode(self, latents):
        """[B, L, d_latent] -> [B, max_length, 56, 6]."""
        rec = self.decoder(latents)
        if rec.shape[1] > self.max_length:
            rec = rec[:, :self.max_length]
        elif rec.shape[1] < self.max_length:
            rec = torch.cat([
                rec,
                rec[:, -1:].repeat(1, self.max_length - rec.shape[1], 1),
            ], dim=1)
        return rec.reshape(rec.shape[0], rec.shape[1], -1, 6)

    def compute_loss(self,
                     motion,
                     length):
        z, mu, logvar = self.encode(motion)
        rec = self.decode(z)
        motion = motion.reshape(motion.shape[0], motion.shape[1], -1, 6)
        losses = self.smpl_loss(rec, motion, length)
        losses['kl_loss'] = self._kl_div(mu, logvar)
        losses['rec_loss'] = weighted_l1_loss_1d(rec.flatten(2),
                                                 motion.flatten(2),
                                                 length)
        losses['transl_loss'] = weighted_l1_loss_1d(rec[:, :, -1, :3],
                                                    motion[:, :, -1, :3],
                                                    length)
        return losses

    def _step(self,
              batch,
              stage):
        motion, length = batch['motions'], batch['motion_lens']             # [B, T, 56, 12]
        B, T = motion.shape[:2]
        # both persons are treated as independent samples
        motion = torch.cat([
            motion[..., :6].reshape(B, T, -1),
            motion[..., 6:].reshape(B, T, -1),
        ], dim=0)
        losses = self.compute_loss(motion, length.repeat(2))
        v = self.cfg.vae
        loss = (losses['rec_loss'] * v.beta_rec + losses['body_loss'] * v.beta_body
                + losses['hand_loss'] * v.beta_hand + losses['transl_loss'] * v.beta_transl
                + losses['kl_loss'] * v.beta_kl)
        self.log(f'{stage}/loss',
                 loss,
                 prog_bar=True,
                 on_step=True,
                 on_epoch=True)
        for k, val in losses.items():
            self.log(f'{stage}/{k}',
                     val,
                     prog_bar=True,
                     on_step=True,
                     on_epoch=True)
        return loss

    @torch.no_grad()
    def reconstruction_fid(self,
                           reps=3,
                           split='val'):
        """Reconstruction FID on an InterX split with the InterX evaluator."""
        from eval.interx.evaluator import InterXEvaluator
        vae = self

        class _Reconstruction(torch.nn.Module):
            name = 'vae_reconstruction'

            def forward_test(self,
                             motions,
                             caption,
                             motion_lens):
                B, T = motions.shape[:2]
                x = torch.cat([
                    motions[..., :6].reshape(B, T, -1),
                    motions[..., 6:].reshape(B, T, -1),
                ], dim=0)
                rec = vae.decode(vae.encode(x)[0])[:, :T]
                return torch.cat([
                    rec[:B],
                    rec[B:],
                ], dim=-1)

        was_training = self.training
        self.eval()
        try:
            evaluator = InterXEvaluator(model=_Reconstruction(),
                                        is_mm=False,
                                        split=split)
            result = evaluator.evaluation(replication_times=reps)
        finally:
            if was_training:
                self.train()
        return float(result['FID'])
