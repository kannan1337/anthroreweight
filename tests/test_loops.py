"""Check the package against a second, plain-loop implementation.

The functions below follow docs/method.md one step at a time, with nested
loops and scalar arithmetic. They are slow and plain; the package must agree
with them record for record, including on ties.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from anthroreweight import reweight, weighted_quantile


def _dist(a, b, s):
    acc = 0.0
    for j in range(len(s)):
        q = (a[j] - b[j]) / s[j]
        acc = acc + q * q
    return math.sqrt(acc)


def _nearest(x, rows, s):
    """Index of the nearest row; the lowest index wins a tie."""
    best = math.inf
    idx = -1
    for i, row in enumerate(rows):
        dd = _dist(x, row, s)
        if dd < best:
            best = dd
            idx = i
    return idx


def loop_reweight(D, R, v, s):
    n_d, n_r = len(D), len(R)
    # Step 1: nearest detailed record for every reference record.
    m = [_nearest(R[i], D, s) for i in range(n_r)]
    matched = [False] * n_d
    for i in range(n_r):
        matched[m[i]] = True
    # Steps 2 and 3: matched records seed bins; the rest join the bin of their
    # nearest matched detailed record.
    b = list(range(n_d))
    seeds = [k for k in range(n_d) if matched[k]]  # ascending index order
    for k in range(n_d):
        if not matched[k]:
            b[k] = seeds[_nearest(D[k], [D[j] for j in seeds], s)]
    # Steps 4 and 5: share each bin's reference weight among its records.
    w = [0.0] * n_d
    for g in range(n_d):
        if not matched[g]:
            continue
        count = 0
        for k in range(n_d):
            if b[k] == g:
                count += 1
        total = 0.0
        for i in range(n_r):
            if m[i] == g:
                total = total + v[i]
        for k in range(n_d):
            if b[k] == g:
                w[k] = total / count
    return m, b, w


def loop_quantile(x, w, p):
    pairs = [(xi, wi) for xi, wi in zip(x, w, strict=True) if wi > 0]
    order = sorted(range(len(pairs)), key=lambda i: pairs[i][0])  # stable
    xs = [pairs[i][0] for i in order]
    ws = [pairs[i][1] for i in order]
    total = 0.0
    for wi in ws:
        total += wi
    pos = []
    cum = 0.0
    for wi in ws:
        cum += wi
        pos.append((cum - wi / 2) / total)
    if p <= pos[0]:
        return xs[0]
    if p >= pos[-1]:
        return xs[-1]
    for i in range(1, len(xs)):
        if p <= pos[i]:
            frac = (p - pos[i - 1]) / (pos[i] - pos[i - 1])
            return xs[i - 1] + frac * (xs[i] - xs[i - 1])
    raise AssertionError("unreachable")


def _case(seed):
    """A small problem built to produce ties and duplicate records."""
    rng = np.random.default_rng(seed)
    d = int(rng.integers(1, 5))
    n_d = int(rng.integers(1, 70))
    n_r = int(rng.integers(2, 70))
    # Values on a 0.1 grid over a narrow span, as in rounded survey data.
    span = int(rng.integers(3, 40))
    D = rng.integers(0, span, size=(n_d, d)) / 10.0 + 150.0
    R = rng.integers(0, span, size=(n_r, d)) / 10.0 + 150.0
    # Guarantee a non-zero range in every reference column.
    R[0, :] = 150.0
    R[1, :] = 150.0 + span / 10.0
    if seed % 3 == 0 and n_d > 2:  # exact duplicates in the detailed sample
        D[-1] = D[0]
    if seed % 4 == 0 and n_r > 3:  # exact duplicates in the reference
        R[-1] = R[2]
    v = rng.uniform(0.5, 50000.0, size=n_r)
    s = R.max(axis=0) - R.min(axis=0)
    return D, R, v, s


@pytest.mark.parametrize("seed", range(240))
def test_matches_loops(seed):
    D, R, v, s = _case(seed)
    m, b, w = loop_reweight(D.tolist(), R.tolist(), v.tolist(), s.tolist())
    res = reweight(D, R, reference_weights=v)

    assert res.match_of_reference.tolist() == m
    assert res.bin_of_detailed.tolist() == b
    np.testing.assert_allclose(res.weights, w, rtol=1e-12, atol=0.0)

    # Properties stated in docs/method.md section 4.
    assert np.all(res.weights > 0)
    np.testing.assert_allclose(res.weights.sum(), v.sum(), rtol=1e-12)
    assert res.n_bins == len(set(m))


@pytest.mark.parametrize("seed", range(60))
def test_explicit_scale_matches_loops(seed):
    D, R, v, _ = _case(1000 + seed)
    rng = np.random.default_rng(seed)
    s = rng.uniform(0.2, 30.0, size=D.shape[1])
    m, b, w = loop_reweight(D.tolist(), R.tolist(), v.tolist(), s.tolist())
    res = reweight(D, R, reference_weights=v, scale=s)
    assert res.match_of_reference.tolist() == m
    assert res.bin_of_detailed.tolist() == b
    np.testing.assert_allclose(res.weights, w, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("seed", range(60))
def test_quantile_matches_loops(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 80))
    x = rng.integers(0, 30, size=n) / 10.0  # many tied values
    w = rng.uniform(0.0, 5.0, size=n)
    w[rng.random(n) < 0.1] = 0.0  # some zero weights
    if not np.any(w > 0):
        w[0] = 1.0
    for p in [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]:
        expected = loop_quantile(x.tolist(), w.tolist(), p)
        got = weighted_quantile(x, p, weights=w)
        assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)
