"""Toy model of top-K rollout support and group reward contrast.

Toy illustration on synthetic data only. Inspired by Li et al., Adaptive
Decoding Methods for Token-Efficient Reinforcement Learning (arXiv:2610.25860).
Nothing here models a real language model or a real training run. Every
number below (vocabulary size, number of key steps, group size, rank law)
is a choice of this toy.

Pure Python 3 standard library, so the demo runs without numpy.

Setup
  * A prompt is solved only if a rollout samples the correct token at each of
    L key steps. All other tokens of a completion are treated as fixed.
  * At every key step the toy policy ranks V tokens with Zipf weights
    p_i proportional to i ** (-a). A larger exponent a means a sharper policy.
  * Each prompt has a difficulty d in [0, 1). At each key step the correct
    token sits at rank r (1 = most likely), drawn from a geometric law whose
    mean grows with d and shrinks as toy training progress s goes from 0 to 1.
  * Top-K rollout support keeps the K highest ranked tokens and renormalises.
  * A group of G rollouts carries reward contrast only if it is mixed, meaning
    it has at least one success and at least one failure.
"""
import math
import random
from bisect import bisect_right
from itertools import accumulate

V = 1000               # toy vocabulary size
L = 3                  # key steps that must all be right
G = 8                  # rollouts per group
MEAN_RANK_SCALE = 30.0  # how far down the ranking a hard prompt's token sits


def sharpness(s):
    """Zipf exponent of the toy policy at training progress s in [0, 1]."""
    return 1.1 + 0.6 * s


def mean_rank(d, s):
    """Mean rank of the correct token for difficulty d at progress s."""
    return 1.0 + MEAN_RANK_SCALE * d * d * (1.0 - 0.75 * s)


def make_prompts(n, seed):
    """Draw prompt difficulties and the fixed uniforms used for their ranks.

    The same uniforms are reused at every progress level (common random
    numbers), so each prompt's ranks improve smoothly as s grows.
    """
    rng = random.Random(seed)
    d = [rng.random() for _ in range(n)]
    u = [tuple(1.0 - rng.random() for _ in range(L)) for _ in range(n)]
    return d, u  # u values lie in (0, 1]


def _geometric_rank(p, u):
    """Inverse CDF of a geometric law on {1, 2, ...}, clipped to 1..V."""
    if p >= 1.0:
        return 1
    steps = math.floor(math.log(u) / math.log1p(-p))
    return int(min(max(1.0 + steps, 1.0), float(V)))


def correct_ranks(d, u, s):
    """Rank of the correct token at each key step: list of L-tuples in 1..V."""
    out = []
    for di, ui in zip(d, u):
        p = 1.0 / mean_rank(di, s)
        out.append(tuple(_geometric_rank(p, x) for x in ui))
    return out


def zipf_weights(a, k=V):
    """Unnormalised Zipf weights for ranks 1..k."""
    return [i ** (-a) for i in range(1, k + 1)]


def support_probs(a, k):
    """Next-token probabilities for ranks 1..k after keeping only the top k."""
    w = zipf_weights(a, k)
    total = math.fsum(w)
    return [x / total for x in w]


def tail_mass(a, k):
    """Probability mass that full support puts beyond rank k."""
    w = zipf_weights(a)
    return math.fsum(w[k:]) / math.fsum(w)


def success_prob(r, q):
    """Chance that one rollout hits every correct token, given support q."""
    k = len(q)
    prob = 1.0
    for x in r:
        if x > k:
            return 0.0
        prob *= q[x - 1]
    return prob


def exact_stats(ranks, a, k):
    """Closed form mixed-group rate and unreachable share over all prompts.

    A prompt's success chance S is the product over key steps of the
    probability of its correct token. A group of G is mixed with chance
    1 - S**G - (1 - S)**G.
    """
    q = support_probs(a, k)
    mixed = []
    unreachable = 0
    for r in ranks:
        if max(r) > k:
            unreachable += 1
        p = success_prob(r, q)
        mixed.append(1.0 - p ** G - (1.0 - p) ** G)
    n = len(ranks)
    return math.fsum(mixed) / n, unreachable / n


def sampled_mixed_rate(ranks, a, k, groups, rng):
    """Estimate the mixed-group rate by sampling actual tokens.

    Draws `groups` groups of G rollouts per prompt. Each rollout samples token
    ranks at the key steps from the top-k support and stops at the first
    wrong token, since the rollout has then already failed. Counts groups
    with both a success and a failure.
    """
    cdf = list(accumulate(support_probs(a, k)))
    cdf[-1] = 1.0  # guard against rounding so every draw lands in 1..k
    draw = rng.random
    n_mixed = 0
    for r in ranks:
        for _ in range(groups):
            n_ok = 0
            for _ in range(G):
                for target in r:
                    if bisect_right(cdf, draw()) + 1 != target:
                        break
                else:
                    n_ok += 1
            if 0 < n_ok < G:
                n_mixed += 1
    return n_mixed / (len(ranks) * groups)
