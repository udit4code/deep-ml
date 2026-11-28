import torch
import torch.nn as nn

def count_params():
    """Build Sequential(Linear(4,8), ReLU, Linear(8,2)) and return trainable param count.

    Returns:
        int: total number of trainable parameters
    """
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    count = 0 
    for param in model.parameters():
        # Consider only trainable parameters.
        # By trainable parameter, we mean a parameter which has a gradient. 
        if param.requires_grad:
            # Each parameter tensor is a multi-dimensional array of scalars under the hood.
            # So, param.numel() gives us how many scalar numbers belong to that parameter tensor
            count += param.numel()
    return count 
