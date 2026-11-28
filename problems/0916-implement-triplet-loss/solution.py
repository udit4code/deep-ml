import torch
import torch.nn.functional as F


def triplet_loss(anchor, positive, negative, margin=1.0):
    anchor = torch.as_tensor(anchor, dtype=torch.float32)
    positive = torch.as_tensor(positive, dtype=torch.float32)
    negative = torch.as_tensor(negative, dtype=torch.float32)

    # Squared L2 distance per sample along the embedding dimension (dim=-1)
    l2_norm = lambda a, p: torch.sum((a - p) ** 2, dim=-1)

    pos_dist = l2_norm(anchor, positive)
    neg_dist = l2_norm(anchor, negative)

    losses = F.relu(pos_dist - neg_dist + margin)
    return losses.mean()
