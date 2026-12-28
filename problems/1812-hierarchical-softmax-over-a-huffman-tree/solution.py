import heapq
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class TreeNode:
    """A node in the binary Huffman tree.

    Attributes:
        node_id: Unique id (0..C-1 for leaves, C..2C-2 for internal nodes).
        freq: Frequency (weight) of the node.
        left: Left child node (branch bit 0), or None for a leaf.
        right: Right child node (branch bit 1), or None for a leaf.
    """
    node_id: int
    freq: float
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None

    @property
    def is_leaf(self) -> bool:
        """Return True if this node has no children."""
        return self.left is None and self.right is None

    def __lt__(self, other: "TreeNode") -> bool:
        """Min-heap ordering: smallest frequency first, ties broken by smaller id."""
        if self.freq != other.freq:
            return self.freq < other.freq
        return self.node_id < other.node_id


def build_huffman_tree(freqs):
    """Build a Huffman tree over C classes and return root-to-leaf paths.

    Args:
        freqs: Sequence of length C (>= 2) containing class frequencies.

    Returns:
        paths: List of length C, where paths[c] is a list of (k, bit) pairs
            from the root down to leaf c:
            - k is the internal node index in 0..C-2 (node_id - C)
            - bit is 0 for a left turn, 1 for a right turn
    """
    C = len(freqs)
    if C < 2:
        raise ValueError("freqs must have at least 2 classes")

    # Initialize min-heap with leaf nodes (ids 0..C-1 in input order)
    heap = [TreeNode(node_id=i, freq=float(f)) for i, f in enumerate(freqs)]
    heapq.heapify(heap)

    # Repeatedly merge the two smallest nodes into a new internal node
    next_id = C
    while len(heap) > 1:
        left_child = heapq.heappop(heap)   # first removed -> left child (bit 0)
        right_child = heapq.heappop(heap)  # second removed -> right child (bit 1)

        parent = TreeNode(
            node_id=next_id,
            freq=left_child.freq + right_child.freq,
            left=left_child,
            right=right_child,
        )
        next_id += 1
        heapq.heappush(heap, parent)

    root = heap[0]
    paths = [[] for _ in range(C)]

    # Iterative DFS from root to record (internal_node_index, bit) along each path
    stack = [(root, [])]
    while stack:
        node, path = stack.pop()
        if node.is_leaf:
            paths[node.node_id] = path
            continue

        k = node.node_id - C  # map internal node id C..2C-2 to index 0..C-2
        # Push right first so left is processed first (optional, preserves clarity)
        if node.right is not None:
            stack.append((node.right, path + [(k, 1)]))
        if node.left is not None:
            stack.append((node.left, path + [(k, 0)]))

    return paths


def _log_sigmoid(x):
    """Numerically stable log(sigmoid(x)) = -log(1 + exp(-x))."""
    return -np.logaddexp(0.0, -x)


def hsoftmax_proba(h, node_weights, paths):
    """Compute probabilities for all C classes via hierarchical softmax.

    Args:
        h: Hidden vector of shape (H,).
        node_weights: Weight matrix of shape (C - 1, H); row k is for node k.
        paths: Output of build_huffman_tree(freqs).

    Returns:
        probs: Array of shape (C,) with the probability of each class.
    """
    h = np.asarray(h, dtype=np.float64)
    node_weights = np.asarray(node_weights, dtype=np.float64)

    # Precompute log P(left | h) and log P(right | h) for every internal node
    logits = node_weights @ h  # shape (C - 1,)
    log_p_left = _log_sigmoid(logits)
    log_p_right = _log_sigmoid(-logits)  # since 1 - sigmoid(z) = sigmoid(-z)

    # Sum log-probabilities along each class's path, then exponentiate
    C = len(paths)
    log_probs = np.empty(C, dtype=np.float64)
    for c, path in enumerate(paths):
        lp = 0.0
        for k, bit in path:
            lp += log_p_left[k] if bit == 0 else log_p_right[k]
        log_probs[c] = lp

    return np.exp(log_probs)


def log_prob(h, y, node_weights, paths):
    """Return log p(y | h), touching only the internal nodes on class y's path.

    Args:
        h: Hidden vector of shape (H,).
        y: Target class index in 0..C-1.
        node_weights: Weight matrix of shape (C - 1, H).
        paths: Output of build_huffman_tree(freqs).

    Returns:
        float: Log-probability log p(y | h).
    """
    h = np.asarray(h, dtype=np.float64)
    node_weights = np.asarray(node_weights, dtype=np.float64)

    lp = 0.0
    for k, bit in paths[y]:
        z = float(node_weights[k] @ h)
        # bit == 0 -> log sigmoid(z); bit == 1 -> log sigmoid(-z)
        lp += float(_log_sigmoid(z if bit == 0 else -z))
    return lp