import numpy as np

def bigram_avg_nll(P, words, stoi):
    """Average negative log-likelihood of words under a bigram model."""
    # Check if the list of words is empty
    if not words:
        return 0.0

    # Initialize accumulators OUTSIDE the loop to aggregate across all words
    total_log_likelihood = 0.0
    total_bigram_count = 0

    for word in words:
        # Step 1: Pad the word with start and end boundary tokens
        padded_sequence = '.' + word + '.'
        
        # Number of consecutive pairs (bigrams) in this padded word
        num_bigrams = len(padded_sequence) - 1
        total_bigram_count += num_bigrams

        # Step 2: Iterate over each consecutive character pair (c1, c2)
        for idx in range(num_bigrams):
            c1_idx = stoi[padded_sequence[idx]]
            c2_idx = stoi[padded_sequence[idx + 1]]
            
            # Look up P(c2 | c1) and accumulate its natural log
            p = P[c1_idx, c2_idx]
            total_log_likelihood += np.log(p)

    # Guard against edge cases where no bigrams were counted
    if total_bigram_count == 0:
        return 0.0

    # Step 3 & 4: Compute average negative log-likelihood and round to 4 decimals
    avg_nll = -total_log_likelihood / total_bigram_count
    return float(round(avg_nll, 4))
