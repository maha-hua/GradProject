"""Merge several rankings into one (reciprocal rank fusion, Cormack et al., 2009)."""


def rrf(rankings, k=60):
    """rankings: lists of piece indices, best first. A piece missing from a ranking gets nothing from it.
    Ties keep the order of the first ranking."""
    score, first_seen = {}, {}
    for ranking in rankings:
        for rank, i in enumerate(ranking):
            i = int(i)
            score[i] = score.get(i, 0.0) + 1.0 / (k + rank + 1)
            first_seen.setdefault(i, len(first_seen))
    return sorted(score, key=lambda i: (-score[i], first_seen[i]))
