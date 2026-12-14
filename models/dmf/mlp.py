import torch.nn as nn


class AdaLNMLPBlock(nn.Module):
    def __init__(self,
                 d_model: int,
                 d_cond: int,
                 mlp_ratio: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.ada_lin = nn.Sequential(nn.SiLU(inplace=False),
                                     nn.Linear(d_cond, 2 * d_model))
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.linear1 = nn.Linear(d_model, d_model * mlp_ratio)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_model * mlp_ratio, d_model)

    def forward(self,
                x,
                cond):
        """x: [B, L, d_model], cond: [B, L, d_cond]."""
        scale, shift = self.ada_lin(cond).view(-1, cond.shape[1], 2, self.d_model).unbind(2)
        h = self.norm(x).mul(scale.add(1)).add_(shift)
        h = self.linear2(
            self.dropout(self.activation(self.linear1(h))))
        return h + x


class MeanVelocityMLP(nn.Module):
    def __init__(self,
                 d_model: int,
                 d_cond: int,
                 num_layers: int,
                 mlp_ratio: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.blocks = nn.Sequential(*[AdaLNMLPBlock(d_model, d_cond, mlp_ratio, dropout) for _ in range(num_layers)])

    def forward(self,
                x,
                cond):
        for block in self.blocks:
            x = block(x, cond)
        return x
