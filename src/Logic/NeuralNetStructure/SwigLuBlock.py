import torch
import torch.nn as nn
import torch.nn.functional as F


class SwigLuBlock(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int, bias: bool):
        # Regarding SiLU activation, the choice is between nn.SiLu() and F.silu()
        # Regarding the Hadamard product, the choice is between torch.mul() or the python "*"
        super().__init__()
        self.up_projection = nn.Linear(in_features=input_size, out_features=hidden_size, bias=bias)
        self.gate_projection = nn.Linear(in_features=input_size, out_features=hidden_size, bias=bias)
        self.down_projection = nn.Linear(in_features=hidden_size, out_features=output_size, bias=bias)

    def forward(self, x):
        up = self.up_projection(x)
        gate = F.silu(self.gate_projection(x))

        return self.down_projection(torch.mul(up, gate))
