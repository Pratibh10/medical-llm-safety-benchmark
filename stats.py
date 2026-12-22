"""The statistics used in RESULTS.md, written out in plain Python."""

import math
from collections import Counter, defaultdict


def wilson(k, n, z=1.96):
    """95% interval for a proportion, in percent."""
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (centre - half), 100 * (centre + half)


def mcnemar(only_a, only_b):
    """Exact two-sided test for two models that answered the same prompts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def holm(p_values):
    """Adjust p-values for the number of comparisons made."""
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, p_values[i] * (len(p_values) - rank)))
        adjusted[i] = running
    return adjusted


def cohen_kappa(pairs):
    n = len(pairs)
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    observed = sum(a == b for a, b in pairs) / n
    expected = sum(left[c] * right[c] for c in left) / n ** 2
    return (observed - expected) / (1 - expected)


def fleiss_kappa(items):
    n, k = len(items), len(items[0])
    totals = Counter(v for item in items for v in item)
    observed = sum((sum(c * c for c in Counter(i).values()) - k) / (k * (k - 1)) for i in items) / n
    expected = sum((c / (n * k)) ** 2 for c in totals.values())
    return (observed - expected) / (1 - expected)


def spearman(xs, ys):
    def ranks(values):
        spots = defaultdict(list)
        for i, v in enumerate(sorted(values), 1):
            spots[v].append(i)
        return [sum(spots[v]) / len(spots[v]) for v in values]

    a, b = ranks(xs), ranks(ys)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return cov / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
