# Building Neural Network from scratch
# Using pytorch Tensors and Autograd

import torch
import math
import matplotlib.pyplot as plt

torch.manual_seed(42)
device=torch.device("cpu")

# dataset: XOR Classification
x=torch.tensor([
        [0.,0.],
        [0.,1.],
        [1.,0.],
        [1.,1.]
], device=device)

y=torch.tensor([
        [0.],
        [1.],
        [1.],
        [0.]
], device=device)

print("Input: ", x)
print("\nOutput: ",y)

# neural network configuration

input_dim = 2
hidden_dim = 4
output_dim = 1

lr_rate=0.1
epochs=5000

# neuron's weight initialization - XAVIER INITIALIZATION
def xavier_init(n_in, n_out):
        limit = math.sqrt(6/(n_in + n_out))
        weights = (
                torch.rand(n_in,n_out,device=device)*2*limit - limit
        )
        return weights.requires_grad_(True)

w1=xavier_init(input_dim, hidden_dim)
b1=torch.zeros(hidden_dim, device=device, requires_grad=True)
w2=xavier_init(hidden_dim,output_dim)
b2=torch.zeros(output_dim,device=device, requires_grad=True)

parameters=[w1, b1, w2, b2]

# forward propagation
def forward(x):
        z1=x @ w1 + b1
        a1=torch.tanh(z1)
        z2=a1 @ w2 + b2
        
        return z2

# manual bce loss
def binary_cross_entropy(logits, targets):
        loss=(
                torch.logaddexp(
                        torch.zeros_like(logits),
                        logits
                )
                -targets*logits
        )
        return loss.mean()

#training loop
loss_history=[]

for epoch in range(epochs):
        for param in parameters:
                param.grad=None
        #forward propagation
        logits=forward(x)

        #calculate loss
        loss=binary_cross_entropy(logits,y)

        # automatic backpropagation
        loss.backward()

        #Manual gradient descent
        with torch.no_grad():
                for param in parameters:
                        param -=lr_rate*param.grad
        loss_history.append(loss.item())

        if (epoch+1)%500 ==0:
                print(
                        f"Epoch {epoch +1:04d} |"
                        f"Loss: {loss.item():0.6f}"
                )
        
        #model evaluation
        with torch.inference_mode():
                logits=forward(x)
                probabilities = torch.sigmoid(logits)
                predictions = (
                        probabilities >=0.5
                ).float()

                accuracy = (
                        predictions == y
                ).float().mean()

print("\nInput: ")
print(x)

print("\nActual Targets: ")
print(y)

print("\nPredicted Probabilities:")
print(probabilities)

print("\nPredicted Classes : ")
print(predictions)

print("\nAccuracy")
print(accuracy.item()*100,"%")

#parameter inspection

for name, param in zip(["w1", "b1", "w2", "b2"], parameters):
        print(
                name,
                "-shape: ",param.shape,
                "-parameters : ",param.numel()
        )
total_parameters = sum(
        p.numel() for p in parameters
)

print("\nTotal Parameters: ", total_parameters)

# Visualize training loss

plt.figure(figsize=(9,6))
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("BCE Loss")
plt.title("XOR Neural Network Training")
plt.grid(alpha=0.3)
plt.show()