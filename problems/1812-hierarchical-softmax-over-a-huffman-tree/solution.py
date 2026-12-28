import heapq
import numpy as np


def build_huffman_tree(freqs):
    """Build a Huffman tree over C classes and return root-to-leaf paths.

    Args:
        freqs: Sequence of length C (>= 2) with class frequencies.

    Returns:
        paths: list of length C, where paths[c] is [(k, bit), ...] from root
            to leaf c. k is internal node index in 0..C-2 (id - C);
            bit is 0 for left, 1 for right.
    """
    C = len(freqs)
    if C < 2:
        raise ValueError("freqs must have at least 2 classes")

    # Min-heap entries: (freq, node_id)
    heap = [(float(f), i) for i, f in enumerate(freqs)]
    heapq.heapify(heap)

    left_child = {}
    right_child = {}
    next_id = C

    while len(heap) > 1:
        f1, id1 = heapq.heappop(heap)  # left child
        f2, id2 = heapq.heappop(heap)  # right child

        parent_id = next_id
        next_id += 1

        left_child[parent_id] = id1
        right_child[parent_id] = id2
        heapq.heappush(heap, (f1 + f2, parent_id))

    root_id = heap[0][1]
    paths = [[] for _ in range(C)]

    # Iterative DFS from root to collect (internal_idx, bit) pairs
    stack = [(root_id, [])]
    while stack:
        node_id, path = stack.pop()
        if node_id < C:
            paths[node_id] = path
            continue

        k = node_id - C
        l_id = left_child[node_id]
        r_id = right_child[node_id]

        stack.append((r_id, path + [(k, 1)]))
        stack.append((l_id, path + [(k, 0)]))

    return paths


def _log_sigmoid(x):
    """Numerically stable log(sigmoid(x)) = -softplus(-x)."""
    return -np.logaddexp(0.0, -x)


def hsoftmax_proba(h, node_weights, paths):
    """Compute probabilities for all C classes via hierarchical softmax.

    At internal node k:
      P(left  | h) = sigmoid(v_k^T h)
      P(right | h) = 1 - sigmoid(v_k^T h) = sigmoid(-v_k^T h)
    """
    h = np.asarray(h, dtype=np.float64)
    node_weights = np.asarray(node_weights, dtype=np.float64)

    logits = node_weights @ h  # shape (C - 1,)
    log_p_left = _log_sigmoid(logits)
    log_p_right = _log_sigmoid(-logits)

    C = len(paths)
    log_probs = np.empty(C, dtype=np.float64)
    for c, path in enumerate(paths):
        lp = 0.0
        for k, bit in path:
            lp += log_p_left[k] if bit == 0 else log_p_right[k]
        log_probs[c] = lp

    return np.exp(log_probs)


def log_prob(h, y, node_weights, paths):
    """Return log p(y | h) touching only the internal nodes along class y's path."""
    h = np.asarray(h, dtype=np.float64)
    node_weights = np.asarray(node_weights, dtype=np.float64)

    lp = 0.0
    for k, bit in paths[y]:
        z = float(node_weights[k] @ h)
        lp += float(_log_sigmoid(z if bit == 0 else -z))
    return lp