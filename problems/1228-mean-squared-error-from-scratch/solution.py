import torch

def mse(pred, target):
    """
    Compute mean squared error between pred and target.

    Args:
        pred (torch.Tensor): Predicted values.
        target (torch.Tensor): Ground-truth values (same shape as pred).

    Returns:
        float: Mean of squared differences.
    """
    pred = torch.tensor(pred)
    target = torch.tensor(target, dtype=pred.dtype, device=pred.device)

    squared_error = (pred - target) ** 2

    return float(torch.mean(squared_error).item())
