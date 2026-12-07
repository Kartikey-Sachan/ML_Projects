import torch
import torch.nn as nn

class CustomModel(nn.Module):
        def __init__(self):
                super().__init__()
                self.weight=nn.Parameter(torch.randn(3,2))
                self.bias=nn.Parameter(torch.zeros(2))

        def forward(self, x):
                return x@self.weight + self.bias
        
model=CustomModel()

for name, param in model.named_parameters():
        print(name, param.shape)
