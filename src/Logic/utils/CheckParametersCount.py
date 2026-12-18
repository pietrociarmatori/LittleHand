from Logic.NeuralNetStructure.NetArchitecture import NetArchitecture
import re

neural_net = NetArchitecture()
s1_count = 0
s2_count = 0
norm1_count = 0
norm2_count = 0
final_linear_count = 0
for name, param in neural_net.named_parameters():
    if re.match("s1.\w*.\w*", name):
        s1_count += param.numel()
    if re.match("s2.\w*.\w*", name):
        s2_count += param.numel()
    if re.match("norm1.\w*", name):
        norm1_count += param.numel()
    if re.match("norm2.\w*", name):
        norm2_count += param.numel()
    if re.match("final_linear.\w*", name):
        final_linear_count += param.numel()
    print(f"{name}: {param.numel()} parameters")

print(f"\nLayer counts:\n\t-) SwigLU1: {s1_count}\n\t-) RMSNorm1: {norm1_count}\n\t-) SwigLu2: {s2_count}\n"
      f"\t-) RMSNorm2: {norm2_count}\n\t-) FinalLinearLayer: {final_linear_count}")
print(f"Total parameters: {sum(p.numel() for p in neural_net.parameters())}")
