import numpy as np

def causal_mask_attention(attn_weights: np.ndarray, method: str = 'tril') -> list:
    """Apply causal masking two ways and return the resulting attention matrix as a nested list."""
    T, _ = attn_weights.shape
    masked = None 
    if method == "tril":
        mask = np.tril(np.ones((T, T)))
        masked = attn_weights * mask
        row_sums = masked.sum(axis=-1, keepdims=True)
        # Re-normalize each row; guard against division by zero if a row sums to 0
        masked = np.divide(masked, row_sums, out=np.zeros_like(masked), where=row_sums != 0)
    elif method == "triu":
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        # Reconstruct pre-softmax-like scores via log (guard against log(0) warnings)
        with np.errstate(divide="ignore"):
            scores = np.log(attn_weights)
        scores = np.where(mask, -np.inf, scores)
        # Numerically stable softmax along the last axis
        shifted = scores - np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(shifted)
        masked = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    else:
        raise ValueError(f"unexpected method: {method}")

    return masked.tolist()
    
