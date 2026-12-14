import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FFN(nn.Module):
    def __init__(self,
                 d_model: int,
                 d_ffn: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ffn)
        self.act = nn.GELU(approximate='tanh')
        self.fc2 = nn.Linear(d_ffn, d_model)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class SelfAttention(nn.Module):
    def __init__(self,
                 d_model: int,
                 nhead: int):
        super().__init__()
        assert d_model % nhead == 0
        self.nhead, self.head_dim = nhead, d_model // nhead
        self.scale = 0.25 / math.sqrt(self.head_dim)
        self.mat_qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(d_model))
        self.v_bias = nn.Parameter(torch.zeros(d_model))
        self.register_buffer('zero_k_bias',
                             torch.zeros(d_model),
                             persistent=False)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self,
                x,
                attn_mask=None,
                kv=None):
        B, L, C = x.shape
        bias = torch.cat((self.q_bias, self.zero_k_bias, self.v_bias))
        qkv = F.linear(x, self.mat_qkv.weight, bias).view(B,
                                                          L,
                                                          3,
                                                          self.nhead,
                                                          self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)                  # [B, H, L, c]
        if kv is not None:
            k_cache, v_cache, start = kv
            k_cache[:, :, start:start + L] = k
            v_cache[:, :, start:start + L] = v
            k, v = k_cache[:, :, :start + L], v_cache[:, :, :start + L]
        attn = q.mul(self.scale) @ k.transpose(-2, -1)                       # [B, H, L, L_kv]
        if attn_mask is not None:
            attn.add_(attn_mask)
        out = (attn.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, L, C)
        return self.proj(out)


class DiTBlock(nn.Module):
    """Pre-norm Transformer block whose norms are modulated by the condition (AdaLN)."""

    def __init__(self,
                 d_model: int,
                 d_cond: int,
                 nhead: int,
                 d_ffn: int):
        super().__init__()
        self.d_model = d_model
        self.attn = SelfAttention(d_model, nhead)
        self.ffn = FFN(d_model, d_ffn)
        self.norm = nn.LayerNorm(d_model, eps=1e-6, elementwise_affine=False)
        self.ada_lin = nn.Sequential(nn.SiLU(inplace=False),
                                     nn.Linear(d_cond, 6 * d_model))

    def modulation(self, cond):
        return self.ada_lin(cond).view(-1, 1, 6, self.d_model)

    def forward(self,
                x,
                cond,
                attn_mask=None,
                kv=None,
                mod=None):
        """mod: optional precomputed self.modulation(cond)."""
        gamma1, gamma2, scale1, scale2, shift1, shift2 = \
            (self.modulation(cond) if mod is None else mod).unbind(2)
        x = x + self.attn(self.norm(x).mul(scale1.add(1)).add_(shift1),
                          attn_mask,
                          kv).mul_(gamma1)
        x = x + self.ffn(self.norm(x).mul(scale2.add(1)).add_(shift2)).mul(gamma2)
        return x


class FinalAdaLN(nn.Module):
    def __init__(self,
                 d_model: int,
                 d_cond: int):
        super().__init__()
        self.d_model = d_model
        self.norm = nn.LayerNorm(d_model, eps=1e-6, elementwise_affine=False)
        self.ada_lin = nn.Sequential(nn.SiLU(inplace=False),
                                     nn.Linear(d_cond, 2 * d_model))

    def modulation(self, cond):
        return self.ada_lin(cond).view(-1, 1, 2, self.d_model)

    def forward(self,
                x,
                cond,
                mod=None):
        scale, shift = (self.modulation(cond) if mod is None else mod).unbind(2)
        return self.norm(x).mul(scale.add(1)).add_(shift)


class KVCache:
    """Keys and values of every attention layer of a SkipDiT, preallocated for max_len tokens."""

    def __init__(self,
                 num_blocks,
                 batch,
                 max_len,
                 nhead,
                 head_dim,
                 device=None,
                 dtype=None):
        shape = (batch, nhead, max_len, head_dim)
        self.k = [torch.empty(shape, device=device, dtype=dtype) for _ in range(num_blocks)]
        self.v = [torch.empty(shape, device=device, dtype=dtype) for _ in range(num_blocks)]
        self.length = 0                                                      # tokens encoded so far
        self.mods = None             # AdaLN modulation of the condition, computed at the first step


class SkipDiT(nn.Module):
    def __init__(self,
                 d_model: int,
                 d_cond: int,
                 nhead: int,
                 d_ffn: int,
                 num_layers: int):
        super().__init__()
        assert num_layers % 2 == 1, f'num_layers must be odd, got {num_layers}'
        n_side = (num_layers - 1) // 2
        self.in_blocks = nn.ModuleList([DiTBlock(d_model, d_cond, nhead, d_ffn) for _ in range(n_side)])
        self.mid_block = DiTBlock(d_model, d_cond, nhead, d_ffn)
        self.out_blocks = nn.ModuleList([DiTBlock(d_model, d_cond, nhead, d_ffn) for _ in range(n_side)])
        self.skip_linears = nn.ModuleList([nn.Linear(2 * d_model, d_model) for _ in range(n_side)])
        self.final_norm = FinalAdaLN(d_model, d_cond)

    def new_cache(self,
                  batch,
                  max_len,
                  device=None,
                  dtype=None):
        attn = self.mid_block.attn
        return KVCache(2 * len(self.in_blocks) + 1,
                       batch,
                       max_len,
                       attn.nhead,
                       attn.head_dim,
                       device,
                       dtype)

    def forward(self,
                x,
                cond,
                attn_mask=None,
                cache=None):
        n_blocks = 2 * len(self.in_blocks) + 1
        kvs, mods = [None] * n_blocks, [None] * (n_blocks + 1)
        if cache is not None:
            # the condition must stay the same for the whole cached sequence
            if cache.mods is None:
                blocks = list(self.in_blocks) + [self.mid_block] + list(self.out_blocks) + [self.final_norm]
                cache.mods = [block.modulation(cond) for block in blocks]
            mods = cache.mods
            start, L = cache.length, x.shape[1]
            kvs = [(k, v, start) for k, v in zip(cache.k, cache.v)]
            attn_mask = None if L == 1 else torch.full(
                (L, start + L), -torch.inf, device=x.device).triu(start + 1).view(1, 1, L, start + L)
            cache.length += L
        kvs, mods = iter(kvs), iter(mods)
        skips = []
        for block in self.in_blocks:
            x = block(x, cond, attn_mask, next(kvs), next(mods))
            skips.append(x)
        x = self.mid_block(x, cond, attn_mask, next(kvs), next(mods))
        for block, linear in zip(self.out_blocks, self.skip_linears):
            x = linear(torch.cat([
                x,
                skips.pop(),
            ], dim=-1))
            x = block(x, cond, attn_mask, next(kvs), next(mods))
        return self.final_norm(x, cond, next(mods))


def causal_mask(length: int,
                device=None):
    """Additive causal mask [1, 1, L, L]: 0 on and below the diagonal, -inf above."""
    return torch.full((length, length), -torch.inf, device=device).triu(1).view(1,
                                                                                1,
                                                                                length,
                                                                                length)
