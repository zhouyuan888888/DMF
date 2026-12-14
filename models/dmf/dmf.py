import math

import torch
import torch.distributed as dist
from lightning import LightningModule

from models.dmf.dit import causal_mask
from models.dmf.flows import SelfDrivenFlow, PartnerDrivenFlow
from models.dmf.meanflow import MeanFlowLoss, meanflow_sample
from models.dmf.text_encoder import TextEncoder, FROZEN_CLIP_PREFIX
from models.vae import load_vae

FROZEN_PREFIXES = ('vae.', f'text_encoder.{FROZEN_CLIP_PREFIX}')


class DMF(LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        m = cfg.dmf
        self.dataset = cfg.dataset.name                    # 'interhuman' or 'interx'
        self.name = m.name

        self.vae = load_vae(cfg.vae.config, cfg.vae.ckpt)
        self.vae_downsample = self.vae.cfg.vae.stride_t ** self.vae.cfg.vae.down_t
        self.d_model = m.d_model
        self.scale_factor = m.scale_factor
        self.num_steps = m.num_steps

        self.text_encoder = TextEncoder(**m.text_encoder)
        d_text = m.text_encoder.d_text
        self.self_driven = SelfDrivenFlow(m.d_model, d_text, m.nhead, m.d_ffn,
                                          m.self_driven.num_layers, m.self_driven.mlp_layers)
        self.partner_driven = PartnerDrivenFlow(m.d_model, d_text, m.nhead, m.d_ffn,
                                                m.partner_driven.num_layers, m.partner_driven.mlp_layers)
        self.meanflow_loss = MeanFlowLoss(**m.meanflow)

        self.register_buffer('deviation_scale',
                             torch.ones(m.d_model))
        self.register_buffer('deviation_scale_initialized',
                             torch.zeros(1, dtype=torch.bool))

        self.bootstrap_ratio = m.bootstrap.ratio
        self.refine_interval = m.bootstrap.refine_interval

        if self.dataset == 'interhuman':
            from utils.utils import MotionNormalizerTorch
            self.normalizer = MotionNormalizerTorch()

    # ------------------------------------------------------------------ checkpoint I/O

    def on_save_checkpoint(self, checkpoint):
        sd = checkpoint['state_dict']
        for k in [k for k in sd if k.startswith(FROZEN_PREFIXES)]:
            del sd[k]

    def on_load_checkpoint(self, checkpoint):
        sd = checkpoint['state_dict']
        for k, v in self.state_dict().items():
            if k.startswith(FROZEN_PREFIXES):
                sd.setdefault(k, v)

    # ------------------------------------------------------------------ helpers

    def encode_motion(self, motion):
        """[B, T, ...] motion -> [B, L, d] scaled VAE latents."""
        return self.vae.scale_encode(motion.flatten(2),
                                     scale_factor=self.scale_factor)

    def decode_motion(self, latents):
        return self.vae.scale_decode(latents,
                                     scale_factor=self.scale_factor)

    def encode_text(self, text):
        return self.text_encoder(text)                     # [B, d_text]

    def _mask(self, length):
        return causal_mask(length, device=self.device)

    def _self_driven_context(self,
                             history,
                             text_emb):
        n_prev = 0 if history is None else history.shape[1]
        mask = self._mask(n_prev + 1) if n_prev > 0 else None
        return self.self_driven.encode_history(history, text_emb, mask)

    def _action_context(self,
                        actor_emb,
                        text_emb):
        return self.partner_driven.encode_action(actor_emb,
                                                 text_emb,
                                                 self._mask(actor_emb.shape[1]))

    def _partner_cond(self,
                      base,
                      action_ctx):
        """Condition of the partner-driven flow and its null version (action context dropped)."""
        cond = torch.cat([
            base,
            action_ctx,
        ], dim=-1)
        null_cond = cond.clone()
        null_cond[..., self.d_model:] = 0.0
        return cond, null_cond

    def _sample_base(self, context):
        """One base-motion sample per context token. context: [B, L, d] -> h: [B, L, d]."""
        B, L, d = context.shape
        noise = torch.randn(B * L, 1, d, device=context.device)
        h = meanflow_sample(self.self_driven,
                            noise,
                            context.reshape(B * L, 1, d),
                            self.num_steps)
        return h.reshape(B, L, d)

    def _sample_deviation(self,
                          base,
                          action_ctx):
        """base, action_ctx: [B, L, d] -> deviation s: [B, L, d] (in units of deviation_scale)."""
        B, L, d = base.shape
        cond, _ = self._partner_cond(base, action_ctx)
        noise = torch.randn(B * L, 1, d, device=base.device)
        s = meanflow_sample(self.partner_driven,
                            noise,
                            cond.reshape(B * L, 1, -1),
                            self.num_steps)
        return s.reshape(B, L, d)

    # ------------------------------------------------------------------ generation

    @torch.no_grad()
    def generate_latents(self,
                         actor_emb,
                         text_emb):
        B, L, _ = actor_emb.shape
        reaction_cache = self.self_driven.reaction_encoder.new_cache(B,
                                                                     L,
                                                                     actor_emb.device,
                                                                     actor_emb.dtype)
        action_cache = self.partner_driven.action_encoder.new_cache(B,
                                                                    L,
                                                                    actor_emb.device,
                                                                    actor_emb.dtype)
        token = self.self_driven.start_token.expand(B, -1, -1).to(actor_emb.dtype)     # <s>
        frames = []
        for n in range(L):
            context = self.self_driven.encode_history_step(token,
                                                           text_emb,
                                                           reaction_cache)
            action_ctx = self.partner_driven.encode_action_step(actor_emb[:, n:n + 1],
                                                                text_emb,
                                                                action_cache)
            h_n = self._sample_base(context)
            s_n = self._sample_deviation(h_n, action_ctx)
            token = h_n + s_n * self.deviation_scale
            frames.append(token)
        return torch.cat(frames, dim=1)

    @torch.no_grad()
    def bootstrap_history(self,
                          reactor_emb,
                          actor_emb,
                          text_emb,
                          num_refinements):
        B, L, _ = reactor_emb.shape
        action_ctx = self._action_context(actor_emb, text_emb)
        generated = reactor_emb.clone()
        for _ in range(num_refinements):
            base = self._sample_base(
                self._self_driven_context(generated[:, :-1], text_emb))
            generated = base + self._sample_deviation(base, action_ctx) * self.deviation_scale
        replace = torch.rand(B, L) < self.bootstrap_ratio
        mixed = reactor_emb.clone()
        mixed[replace] = generated[replace]
        return mixed

    def forward_test(self, *args):
        """Entry point of the evaluators (signatures differ between InterHuman and InterX)."""
        if self.dataset == 'interhuman':
            return self._forward_test_interhuman(*args)
        return self._forward_test_interx(*args)

    def _forward_test_interhuman(self, batch):
        # batch['motions']: [B, T, 2, 262] (actor, reactor), unnormalized
        actor = batch['motions'][:, :, 0, :].float().to(self.device)
        actor_emb = self.encode_motion(actor)
        text_emb = self.encode_text(batch['text'])
        reactor = self.decode_motion(
            self.generate_latents(actor_emb, text_emb))
        actor, reactor = self.normalizer.forward(actor), self.normalizer.forward(reactor)
        return {'output': torch.cat([
            actor,
            reactor,
        ], dim=-1)}

    def _forward_test_interx(self,
                             motion,
                             text,
                             motion_lens):
        # motion: [B, T, J, 12]; the actor is [..., :6] and the reactor [..., 6:]
        actor = motion[..., :6].float().to(self.device)
        actor_emb = self.encode_motion(actor)
        text_emb = self.encode_text(text)
        reactor = self.decode_motion(
            self.generate_latents(actor_emb, text_emb))   # [B, T, J, 6]
        return torch.cat([
            actor,
            reactor,
        ], dim=-1)

    # ------------------------------------------------------------------ training

    def _shared_step(self,
                     batch,
                     stage):
        actor_emb = self.encode_motion(batch['motion1'].float())
        reactor_emb = self.encode_motion(batch['motion2'].float())
        text_emb = self.encode_text(batch['text'])
        B, L, d = reactor_emb.shape

        latent_lens = (batch['motion_lens'].to(self.device).float() / float(self.vae_downsample))
        latent_lens = latent_lens.ceil().clamp(min=1, max=L).long()
        valid = (torch.arange(L, device=self.device)[None] < latent_lens[:, None]).reshape(B * L)

        num_refinements = self.current_epoch // self.refine_interval + 1
        history = self.bootstrap_history(reactor_emb,
                                         actor_emb,
                                         text_emb,
                                         num_refinements)[:, :-1]

        # L1 (Eq. 11), self-driven flow: regress b_n from the (bootstrapped) history b_{1:n-1}.
        context = self._self_driven_context(history, text_emb)
        loss_self = self.meanflow_loss(self.self_driven,
                                       reactor_emb.reshape(B * L, 1, d),
                                       context.reshape(B * L, 1, d),
                                       valid_mask=valid)

        with torch.no_grad():
            base = self._sample_base(
                self._self_driven_context(history, text_emb))
        action_ctx = self._action_context(actor_emb, text_emb)
        cond, null_cond = self._partner_cond(base, action_ctx)
        deviation = (reactor_emb - base) / self.deviation_scale
        loss_partner = self.meanflow_loss(self.partner_driven,
                                          deviation.reshape(B * L, 1, d),
                                          cond.reshape(B * L, 1, 2 * d),
                                          null_cond=null_cond.reshape(B * L, 1, 2 * d),
                                          valid_mask=valid)

        loss = loss_self + loss_partner
        sync = self._trainer is not None and self._trainer.world_size > 1
        on_step = stage == 'train'
        self.log(f'{stage}/loss',
                 loss,
                 on_step=on_step,
                 on_epoch=True,
                 prog_bar=True,
                 sync_dist=sync)
        self.log(f'{stage}/loss_self_driven',
                 loss_self,
                 on_step=on_step,
                 on_epoch=True,
                 prog_bar=True,
                 sync_dist=sync)
        self.log(f'{stage}/loss_partner_driven',
                 loss_partner,
                 on_step=on_step,
                 on_epoch=True,
                 prog_bar=True,
                 sync_dist=sync)
        return loss

    def training_step(self, batch):
        return self._shared_step(batch, 'train')

    def validation_step(self, batch):
        return self._shared_step(batch, 'val')

    @torch.no_grad()
    def on_train_start(self):
        """Estimate deviation_scale from the training set (skipped when resuming)."""
        if bool(self.deviation_scale_initialized.item()):
            return
        was_training = self.training
        self.eval()
        s1 = torch.zeros(self.d_model, device=self.device)
        s2 = torch.zeros(self.d_model, device=self.device)
        count = torch.zeros(1, device=self.device)
        for batch in self.trainer.train_dataloader:
            z = self.encode_motion(
                batch['motion2'].float().to(self.device))
            x = (z[:, 1:] - z[:, :-1]).reshape(-1, self.d_model)
            s1 = s1 + x.sum(dim=0)
            s2 = s2 + (x * x).sum(dim=0)
            count = count + x.shape[0]
        if dist.is_available() and dist.is_initialized():
            for t in (s1, s2, count):
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
        mean = s1 / count
        std = ((s2 / count) - mean * mean).clamp_min(1e-3).sqrt()
        self.deviation_scale.copy_(std)
        self.deviation_scale_initialized.fill_(True)
        if self.trainer.is_global_zero:
            print(f'deviation_scale initialized: mean={std.mean().item():.4f} '
                  f'min={std.min().item():.4f} max={std.max().item():.4f}')
        if was_training:
            self.train()

    # ------------------------------------------------------------------ evaluation

    def build_evaluator(self,
                        is_mm=False,
                        split='test'):
        if self.dataset == 'interhuman':
            from eval.interhuman.evaluator import InterHumanEvaluator
            return InterHumanEvaluator(model=self,
                                       is_mm=is_mm,
                                       batch_size=96,
                                       split=split)
        from eval.interx.evaluator import InterXEvaluator
        return InterXEvaluator(model=self,
                               is_mm=is_mm,
                               split=split)

    def on_validation_epoch_end(self):
        """Generation metrics on the val split (rank 0), broadcast to all ranks."""
        distributed = dist.is_available() and dist.is_initialized()
        if distributed:
            dist.barrier()
        result = None
        if self.trainer.is_global_zero:
            reps = self.cfg.dmf.train.get('val_replications', 1)
            evaluator = self.build_evaluator(split='val')
            result = evaluator.evaluation(replication_times=reps)
        if distributed:
            payload = [result]
            dist.broadcast_object_list(payload, src=0)
            result = payload[0]
        for k, v in (result or {}).items():
            if k.endswith('_conf') or k.startswith('GT_'):
                continue
            if hasattr(v, '__len__') and len(v) > 1:
                for i, vi in enumerate(v):
                    self.log(f'val/{k}_{i + 1}', float(vi), prog_bar=True)
            else:
                self.log(f'val/{k}', float(v), prog_bar=True)
        if distributed:
            dist.barrier()

    # ------------------------------------------------------------------ optimization

    def configure_optimizers(self):
        tc = self.cfg.dmf.train
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:                        # frozen VAE / CLIP
                continue
            (no_decay if p.ndim < 2 or name.endswith('start_token') else decay).append(p)
        optimizer = torch.optim.AdamW([
            {
                'params': decay,
                'weight_decay': tc.weight_decay,
            },
            {
                'params': no_decay,
                'weight_decay': 0.0,
            },
        ], lr=tc.lr)

        warmup, start = tc.warmup_epochs, tc.warmup_start_factor
        if tc.lr_schedule == 'exponential':
            # linear warm-up, then the LR halves every `lr_half_life` epochs
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[
                    torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=start, end_factor=1.0,
                                                      total_iters=warmup),
                    torch.optim.lr_scheduler.ExponentialLR(optimizer,
                                                           gamma=0.5 ** (1 / tc.lr_half_life)),
                ],
                milestones=[warmup])
        elif tc.lr_schedule == 'wsd':
            # warm-up, constant, then cosine cool-down over the last `decay_ratio` of training
            total = tc.epochs
            decay_start = int(total * (1.0 - tc.decay_ratio))

            def wsd(epoch):
                if epoch < warmup:
                    return start + (1.0 - start) * (epoch + 1) / warmup
                if epoch < decay_start:
                    return 1.0
                t = (epoch - decay_start) / max(1, total - decay_start)
                return tc.lr_min_factor + (1.0 - tc.lr_min_factor) * 0.5 * (1.0 + math.cos(math.pi * t))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, wsd)
        else:
            raise ValueError(f'Unknown lr_schedule: {tc.lr_schedule}')
        return {
            'optimizer': optimizer,
            'lr_scheduler': scheduler,
        }
