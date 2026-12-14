import clip
import torch
import torch.nn as nn

FROZEN_CLIP_PREFIX = 'clip_'


class TextEncoder(nn.Module):
    def __init__(self,
                 clip_version='ViT-L/14@336px',
                 d_text=768,
                 adapter_layers=4,
                 adapter_nhead=8,
                 adapter_ffn=2048,
                 adapter_dropout=0.1,
                 download_root='./deps'):
        super().__init__()
        clip_model, _ = clip.load(clip_version,
                                  device='cpu',
                                  jit=False,
                                  download_root=download_root)
        self.clip_token_embedding = clip_model.token_embedding
        self.clip_transformer = clip_model.transformer
        self.clip_positional_embedding = clip_model.positional_embedding
        self.clip_ln_final = clip_model.ln_final
        self.clip_dtype = clip_model.dtype
        for module in (self.clip_token_embedding, self.clip_transformer, self.clip_ln_final):
            for p in module.parameters():
                p.requires_grad = False
        self.clip_positional_embedding.requires_grad = False

        layer = nn.TransformerEncoderLayer(d_model=d_text,
                                           nhead=adapter_nhead,
                                           dim_feedforward=adapter_ffn,
                                           dropout=adapter_dropout,
                                           activation='gelu',
                                           batch_first=True)
        self.adapter = nn.TransformerEncoder(layer, num_layers=adapter_layers)
        self.adapter_norm = nn.LayerNorm(d_text)

    def forward(self, text):
        """text: list of B strings -> [B, d_text]."""
        device = self.adapter_norm.weight.device
        with torch.no_grad():
            tokens = clip.tokenize(text, truncate=True).to(device)
            x = self.clip_token_embedding(tokens).type(self.clip_dtype)
            x = x + self.clip_positional_embedding.type(self.clip_dtype)
            x = self.clip_transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
            x = self.clip_ln_final(x).type(self.clip_dtype)
        x = self.adapter_norm(self.adapter(x))
        return x[torch.arange(x.shape[0]), tokens.argmax(dim=-1)]
