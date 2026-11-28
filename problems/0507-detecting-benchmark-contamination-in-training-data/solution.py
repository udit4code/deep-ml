def tokenize(text: str) -> list[str]:
    """Lowercase text and split on whitespace."""
    if not text:
        return []
    return text.lower().split()


def extract_ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    """Return the set of contiguous n-grams from a token list."""
    if n < 1 or len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def build_corpus_ngrams(training_docs: list[str], n: int) -> set[tuple[str, ...]]:
    """Collect all n-grams across all training documents."""
    corpus_ngrams: set[tuple[str, ...]] = set()
    for doc in training_docs:
        tokens = tokenize(doc)
        corpus_ngrams.update(extract_ngrams(tokens, n))
    return corpus_ngrams


def score_example(
    example: str,
    corpus_ngrams: set[tuple[str, ...]],
    n: int,
) -> float:
    """Compute unrounded n-gram overlap score for a single benchmark example."""
    example_ngrams = extract_ngrams(tokenize(example), n)
    if not example_ngrams:
        return 0.0

    matched = example_ngrams & corpus_ngrams
    return len(matched) / len(example_ngrams)


def detect_contamination(
    training_docs: list,
    benchmark_examples: list,
    n: int = 8,
    threshold: float = 0.8,
) -> dict:
    """
    Detect benchmark contamination by measuring n-gram overlap
    between training data and benchmark examples.

    Args:
        training_docs: list of strings (training documents)
        benchmark_examples: list of strings (benchmark test examples)
        n: n-gram size for overlap detection
        threshold: score at or above which an example is flagged

    Returns:
        dict with 'scores', 'flagged', and 'contamination_rate'
    """
    if n < 1:
        raise ValueError("n must be a positive integer.")

    corpus_ngrams = build_corpus_ngrams(training_docs, n)

    scores: list[float] = []
    flagged: list[bool] = []

    for example in benchmark_examples:
        raw_score = score_example(example, corpus_ngrams, n)
        scores.append(round(raw_score, 4))
        flagged.append(raw_score >= threshold)

    contamination_rate = (
        round(sum(flagged) / len(flagged), 4) if flagged else 0.0
    )

    return {
        "scores": scores,
        "flagged": flagged,
        "contamination_rate": contamination_rate,
    }

