import torch
import torch.nn as nn

from Logic.NeuralNetStructure.SwigLuBlock import SwigLuBlock
from Logic.NeuralNetStructure.config import NetArchitectureConfiguration


class NetArchitecture(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = NetArchitectureConfiguration()

        self.s1 = SwigLuBlock(input_size=self.config.swiglu1_input_size,
                              hidden_size=self.config.swiglu1_hidden_size,
                              output_size=self.config.swiglu1_output_size,
                              bias=True)
        self.norm1 = nn.RMSNorm(normalized_shape=self.config.rmsnorm1_size)

        self.s2 = SwigLuBlock(input_size=self.config.swiglu2_input_size,
                              hidden_size=self.config.swiglu2_hidden_size,
                              output_size=self.config.swiglu2_output_size,
                              bias=True)
        self.norm2 = nn.RMSNorm(normalized_shape=self.config.rmsnorm2_size)

        self.final_linear = nn.Linear(in_features=self.config.rmsnorm2_size,
                                      out_features=self.config.net_output_size,
                                      bias=True)

    def forward(self, x):
        """
        r stands for intermediate result
        n stands for normalized intermediate result
        :param x:
        :return:
        """
        r1 = self.s1(x)
        n1 = self.norm1(torch.add(x, r1))
        r2 = self.s2(n1)
        n2 = self.norm2(r2)
        final_result = self.final_linear(n2)

        # At this point I should softmax in order to get the probabilities, the problem is that
        # the cross entropy loss function doesn't expect a softmax-ed output because it softmax-es
        # by default as a built-in feature. So, when in inference, I need to softmax after the forward pass
        return final_result
