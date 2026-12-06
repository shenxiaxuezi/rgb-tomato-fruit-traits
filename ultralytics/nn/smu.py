# @Gnehcouroag
import torch.nn as nn


class SMU(nn.Module):
    def __init__(self, d_model=512, ff_dim=2048, ffn_dropout_p=0.0):
        super().__init__()
        self.gate = nn.Linear(d_model, ff_dim, bias=False)
        self.up = nn.Linear(d_model, ff_dim, bias=False)
        self.down = nn.Linear(ff_dim, d_model, bias=False)
        self.ffn_dropout = nn.Dropout(ffn_dropout_p)
        self.activation = nn.SiLU()

    def forward(self, x):
        return self.ffn_dropout(self.down(self.activation(self.gate(x)) * self.up(x)))
