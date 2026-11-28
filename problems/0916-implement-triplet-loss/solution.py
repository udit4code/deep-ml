import torch
import torch.nn.functional as F

def triplet_loss(anchor, positive, negative, margin=1.0):
    # TODO: mean triplet loss with squared L2 distance
    anchor = torch.Tensor(anchor)
    positive = torch.Tensor(positive)
    negative = torch.Tensor(negative)
    
    # Squared L2 distance per sample along the embedding dimension (dim=-1)
    l2_norm = lambda a, p : torch.sum((a - p) ** 2, dim=-1)

    pos_distance = l2_norm(anchor, positive)
    neg_distance = l2_norm(anchor, negative)

    losses = F.relu(pos_distance - neg_distance + margin)

    return losses.mean()
