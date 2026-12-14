import math

import torch
import torch.nn as nn

from models.dmf.dit import SkipDiT
from models.dmf.mlp import MeanVelocityMLP


class TimestepEmbedder(nn.Module):
    """Sinusoidal features followed by a 2-layer MLP."""

    def __init__(self,
                 d_model: int,
                 frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def sinusoidal(t,
                   dim,
                   max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([
            torch.cos(args),
            torch.sin(args),
        ], dim=-1)
        if dim % 2:
            emb = torch.cat([
                emb,
                torch.zeros_like(emb[:, :1]),
            ], dim=-1)
        return emb

    def forward(self, t):
        return self.mlp(
            self.sinusoidal(t, self.frequency_embedding_size).to(t.dtype))


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding added to a [B, L, d] sequence."""

    def __init__(self,
                 d_model: int,
                 max_len: int = 5000):
        super().__init__()
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe, persistent=False)

    def forward(self,
                x,
                offset: int = 0):
        """offset: position of x's first token in the full sequence."""
        return x + self.pe[offset:offset + x.shape[1]].unsqueeze(0)


class _FlowBase(nn.Module):
    def __init__(self,
                 d_model: int,
                 d_text: int,
                 nhead: int,
                 d_ffn: int):
        super().__init__()
        self.d_model = d_model
        self.r_embedder = TimestepEmbedder(d_model)
        self.t_embedder = TimestepEmbedder(d_model)
        self.pos_enc = PositionalEncoding(d_model)

    def _add_time(self,
                  x,
                  r,
                  t):
        """x + emb(r) + emb(t), with the embeddings broadcast over x's tokens."""
        n = x.shape[0]
        r_emb, t_emb = self.r_embedder(r), self.t_embedder(t)
        if r_emb.shape[0] != n:
            r_emb = r_emb.expand(n, -1)
        if t_emb.shape[0] != n:
            t_emb = t_emb.expand(n, -1)
        return x + r_emb.unsqueeze(1) + t_emb.unsqueeze(1)


class SelfDrivenFlow(_FlowBase):
    def __init__(self,
                 d_model,
                 d_text,
                 nhead,
                 d_ffn,
                 num_layers,
                 mlp_layers):
        super().__init__(d_model, d_text, nhead, d_ffn)
        self.reaction_encoder = SkipDiT(d_model, d_text, nhead, d_ffn, num_layers)
        self.velocity_mlp = MeanVelocityMLP(d_model,
                                            d_cond=d_model,
                                            num_layers=mlp_layers)
        self.start_token = nn.Parameter(torch.randn(1, 1, d_model))

    def encode_history(self,
                       history,
                       text_emb,
                       attn_mask=None):
        seq = self.start_token.expand(text_emb.shape[0], -1, -1)
        if history is not None and history.shape[1] > 0:
            seq = torch.cat([
                seq,
                history,
            ], dim=1)
        return self.reaction_encoder(self.pos_enc(seq),
                                     text_emb,
                                     attn_mask)

    def encode_history_step(self,
                            token,
                            text_emb,
                            cache):
        return self.reaction_encoder(self.pos_enc(token, offset=cache.length),
                                     text_emb,
                                     cache=cache)

    def forward(self,
                z_t,
                r,
                t,
                context):
        """z_t: [N, 1, d] noisy base motion; context: [N, 1, d] -> average velocity [N, 1, d]."""
        return self.velocity_mlp(z_t, self._add_time(context, r, t))


class PartnerDrivenFlow(_FlowBase):
    def __init__(self,
                 d_model,
                 d_text,
                 nhead,
                 d_ffn,
                 num_layers,
                 mlp_layers):
        super().__init__(d_model, d_text, nhead, d_ffn)
        self.action_encoder = SkipDiT(d_model, d_text, nhead, d_ffn, num_layers)
        self.velocity_mlp = MeanVelocityMLP(2 * d_model,
                                            d_cond=d_model,
                                            num_layers=mlp_layers)

    def encode_action(self,
                      actor,
                      text_emb,
                      attn_mask=None):
        """actor: [B, L, d] actor latents; with a causal mask position n only sees a_{1:n}."""
        return self.action_encoder(self.pos_enc(actor),
                                   text_emb,
                                   attn_mask)

    def encode_action_step(self,
                           actor_n,
                           text_emb,
                           cache):
        return self.action_encoder(self.pos_enc(actor_n, offset=cache.length),
                                   text_emb,
                                   cache=cache)

    def forward(self,
                s_t,
                r,
                t,
                cond):
        """s_t: [N, 1, d] noisy deviation; cond: [N, 1, 2d] = [h_n, action context]."""
        d = self.d_model
        base, action_ctx = cond[..., :d], cond[..., d:]
        out = self.velocity_mlp(torch.cat([
            base,
            s_t,
        ], dim=-1), self._add_time(action_ctx, r, t))
        return out[..., d:]
