# --- cell 1 ---
import numpy as np

def attention(Q, K, V):
    """
    Compute attention over a sequence.
    
    Args:
        Q: Query matrix, shape (batch_size, query_len, dim)
        K: Key matrix, shape (batch_size, key_len, dim)
        V: Value matrix, shape (batch_size, key_len, dim)
    
    Returns:
        output: Attended values, shape (batch_size, query_len, dim)
    
    The attention mechanism should:
    1. Compute compatibility between queries and keys
    2. Convert to attention weights (non-negative, sum to 1)
    3. Use weights to compute weighted sum of values
    """
    batch_size, query_len, dim = Q.shape
    _, key_len, _ = K.shape

    # Step 1 : Compatibility scores: (B, L_q, D) @ (B, D, L_k) -> (B, L_q, L_k)
    scale = np.sqrt(dim)
    scores = (Q @ np.swapaxes(K, -1, -2)) / scale

    # Step 2 : Numerically stable softmax along key_len axis
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

    # Step 3 : Weighted sum of values: (B, L_q, L_k) @ (B, L_k, D) -> (B, L_q, D)
    output = weights @ V
    return output