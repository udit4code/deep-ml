import torch
import torch.nn as nn


# Under the hood, if W has shape (in, out), b has shape (1, ) and x has shape (1, in),
# then, all we are doing in forward pass is x @ W.T + b , but without building an autograd graph. 
def single_neuron_forward(x):
    """Forward pass of one fixed linear neuron.

    Args:
        x: torch.Tensor of shape (1, 3).

    Returns:
        Python float, the neuron output.
    """
    # Linear layer has 3 input_features and 1 output_feature
    neuron = nn.Linear(3, 1)
    
    # Modifying parameter tensors inside no_grad() with .copy_() updates their values in place without recording parameter initialization in the autograd graph or replacing the nn.Parameter object.
    with torch.no_grad():
        neuron.weight.copy_(torch.tensor([[0.5, -0.2, 0.3]], dtype=x.dtype, device=x.device))
        neuron.bias.copy_(torch.tensor([0.1], dtype=x.dtype, device=x.device))

    output = neuron(x)

    return float(output.item())
