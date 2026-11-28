import torch

def make_tensor():
    """Return a 2x3 float32 tensor [[1, 2, 3], [4, 5, 6]]."""
    data = [[1, 2, 3], [4, 5, 6]] 
    tensor = torch.tensor(data, dtype=torch.float32)

    return tensor
