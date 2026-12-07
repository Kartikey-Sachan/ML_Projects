import torch
import torch.nn as nn

# nn.Parameter()
'''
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
'''
# ModuleDict

class MultiHeadModel(nn.Module):
        def __init__(self):
                super().__init__()

                self.shared=nn.Linear(10,64)
                self.heads=nn.ModuleDict({
                        "Classification":nn.Linear(64,3),
                        "Regression":nn.Linear(64,1)
                })
        def forward(self, x, task):
                features=torch.relu(self.shared(x))
                return self.heads[task](features)

model=MultiHeadModel()

x=torch.randn(32,10)

classification_output=model(x,"Classification")
regression_output=model(x,"Regression")

print("classification_output",classification_output.shape)
print("\nregression_output", regression_output.shape)