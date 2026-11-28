import math
import torch


def clip_grad_norm(parameters, max_norm: float, eps: float = 1e-6) -> float:
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0

    # Step 1 & 2: Compute global L2 norm across all gradient tensors
    device = grads[0].device
    norms = torch.stack([torch.linalg.vector_norm(g.detach(), ord=2).to(device) for g in grads])
    total_norm = torch.linalg.vector_norm(norms, ord=2)

    # Step 3: Scale gradients in-place if total_norm exceeds max_norm
    clip_coef = max_norm / (total_norm + eps)
    clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
    for g in grads:
        g.detach().mul_(clip_coef_clamped.to(device=g.device, dtype=g.dtype))

    return float(total_norm.item())