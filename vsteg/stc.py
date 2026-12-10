"""Syndrome-Trellis Codes (Filler, Judas & Fridrich, IEEE TIFS 2011).

Binary STC: given cover bits x (n), per-element costs rho (n) and message m (len m),
find stego bits y minimising sum(rho[i] * [x_i != y_i]) subject to  H y = m,
where H is the banded parity-check matrix built from a small h x w submatrix H_hat.

Conventions
-----------
* Message bit j is "owned" by a block of `widths[j]` consecutive cover elements
  (widths sum to n, so arbitrary rates m/n are supported, not just 1/w).
* Column k of H_hat is stored as an h-bit integer; bit t of the column touches
  message row j+t when it is used inside block j.
* Trellis state bit 0 == current row j, bit t == row j+t.  After block j the row-j
  bit must equal m_j; we keep those states and shift right by one.
* Rows that would fall beyond m at the end are simply truncated: the encoder takes
  the argmin over the final states and the decoder stops after m bits, so both sides
  agree without any explicit masking.

The receiver only needs (y, m, h, H_hat seed); costs are never needed for extraction.
"""
from __future__ import annotations

import numpy as np

try:  # numba gives ~100x over the numpy fallback
    from numba import njit

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (a and callable(a[0])) else a[0]

HHAT_SEED = 0x5354_4321  # public; part of the scheme, not of the key
# Fixed segment size: embedder and extractor MUST split identically on every machine.
# 96 MiB of back-pointers per segment = 98,304 samples at h = 10.
SEGMENT_BYTES = 96 << 20
INF = np.inf


def block_widths(n: int, m: int) -> np.ndarray:
    if not 0 < m <= n:
        raise ValueError(f"need 0 < m <= n (got m={m}, n={n})")
    edges = (np.arange(m + 1, dtype=np.int64) * n) // m
    return np.diff(edges)


def make_hhat(h: int, w: int, seed: int = HHAT_SEED) -> np.ndarray:
    """Random h-bit columns with top and bottom bit set (standard good choice)."""
    rng = np.random.default_rng(seed + 1000 * h + w)
    cols = rng.integers(0, 1 << h, size=w, dtype=np.int64)
    cols |= 1 | (1 << (h - 1))
    return cols


@njit(cache=True, nogil=True)
def _viterbi(x, rho, msg, widths, hhat, h):
    n = x.shape[0]
    m = msg.shape[0]
    S = 1 << h
    half = S >> 1
    path = np.zeros((n, S), dtype=np.uint8)
    w = np.full(S, np.inf)
    w[0] = 0.0
    nw = np.empty(S)
    i = 0
    for j in range(m):
        for k in range(widths[j]):
            col = hhat[k]
            r = rho[i]
            if x[i] == 1:
                c0 = r      # y=0 means changing a 1
                c1 = 0.0
            else:
                c0 = 0.0
                c1 = r      # y=1 means changing a 0
            for s in range(S):
                a = w[s] + c0
                b = w[s ^ col] + c1
                if b < a:
                    nw[s] = b
                    path[i, s] = 1
                else:
                    nw[s] = a
            for s in range(S):
                w[s] = nw[s]
            i += 1
        mj = msg[j]
        for s in range(half):
            nw[s] = w[2 * s + mj]
        for s in range(half, S):
            nw[s] = np.inf
        for s in range(S):
            w[s] = nw[s]

    best = 0
    for s in range(1, S):
        if w[s] < w[best]:
            best = s
    total = w[best]

    y = np.empty(n, dtype=np.uint8)
    state = best
    i = n - 1
    for j in range(m - 1, -1, -1):
        state = (state << 1) | msg[j]
        for k in range(widths[j] - 1, -1, -1):
            bit = path[i, state]
            y[i] = bit
            if bit:
                state ^= hhat[k]
            i -= 1
    return y, total


@njit(cache=True, nogil=True)
def _syndrome(y, widths, hhat, m):
    out = np.empty(m, dtype=np.uint8)
    state = 0
    i = 0
    for j in range(m):
        for k in range(widths[j]):
            if y[i] & 1:
                state ^= hhat[k]
            i += 1
        out[j] = state & 1
        state >>= 1
    return out


def stc_embed(x_bits, rho, msg_bits, h: int = 10):
    """Return (y_bits, distortion). x_bits, msg_bits: 0/1 arrays; rho: float costs (inf = wet)."""
    x = np.ascontiguousarray(x_bits, dtype=np.uint8) & 1
    r = np.ascontiguousarray(rho, dtype=np.float64)
    msg = np.ascontiguousarray(msg_bits, dtype=np.uint8)
    n, m = x.size, msg.size
    widths = block_widths(n, m)
    hhat = make_hhat(h, int(widths.max()))
    y, total = _viterbi(x, r, msg, widths, hhat, h)
    if not np.isfinite(total):
        raise RuntimeError("STC: no feasible solution (too many wet elements or rate too high)")
    return y, float(total)


def stc_extract(y_bits, m: int, h: int = 10) -> np.ndarray:
    y = np.ascontiguousarray(y_bits, dtype=np.uint8) & 1
    widths = block_widths(y.size, m)
    hhat = make_hhat(h, int(widths.max()))
    return _syndrome(y, widths, hhat, m)


# --------------------------------------------------------------------------- #
# Chunked front-end: long covers are split into independent STC segments so the
# Viterbi back-pointer table (n_chunk * 2^h bytes) stays within a memory budget.
# --------------------------------------------------------------------------- #

def chunk_plan(n: int, m: int, h: int, mem_bytes: int = SEGMENT_BYTES):
    max_chunk = max(1024, mem_bytes // (1 << h))
    k = max(1, -(-n // max_chunk))
    c_edges = (np.arange(k + 1, dtype=np.int64) * n) // k
    m_edges = (c_edges * m) // n
    return c_edges, m_edges


def _workers() -> int:
    import os
    return max(1, min(4, os.cpu_count() or 1))  # <= 4 x 96 MiB in flight


def stc_embed_long(x_bits, rho, msg_bits, h: int = 10):
    """Segments are independent, so they run in parallel threads (numba releases the GIL).
    Memory: one back-pointer table of n_chunk * 2^h bytes per running thread."""
    from concurrent.futures import ThreadPoolExecutor
    n, m = len(x_bits), len(msg_bits)
    workers = _workers()
    c_edges, m_edges = chunk_plan(n, m, h, mem_bytes=SEGMENT_BYTES)
    y = np.array(x_bits, dtype=np.uint8, copy=True) & 1
    jobs = [(a, b, ma, mb) for a, b, ma, mb in
            zip(c_edges[:-1], c_edges[1:], m_edges[:-1], m_edges[1:]) if mb > ma]

    def run(j):
        a, b, ma, mb = j
        return stc_embed(x_bits[a:b], rho[a:b], msg_bits[ma:mb], h)

    total = 0.0
    if workers == 1 or len(jobs) == 1:
        results = map(run, jobs)
    else:
        pool = ThreadPoolExecutor(max_workers=workers)
        results = pool.map(run, jobs)
    for (a, b, _, _), (yy, d) in zip(jobs, results):
        y[a:b] = yy
        total += d
    if workers > 1 and len(jobs) > 1:
        pool.shutdown()
    return y, total


def stc_extract_long(y_bits, m: int, h: int = 10) -> np.ndarray:
    c_edges, m_edges = chunk_plan(len(y_bits), m, h, mem_bytes=SEGMENT_BYTES)
    out = np.empty(m, dtype=np.uint8)
    for a, b, ma, mb in zip(c_edges[:-1], c_edges[1:], m_edges[:-1], m_edges[1:]):
        if mb > ma:
            out[ma:mb] = stc_extract(y_bits[a:b], int(mb - ma), h)
    return out


def binary_entropy_inverse_bound(alpha: float) -> float:
    """Upper bound on embedding efficiency e = alpha / H^{-1}(alpha) (bits per change)."""
    lo, hi = 1e-12, 0.5
    for _ in range(100):
        mid = (lo + hi) / 2
        Hb = -mid * np.log2(mid) - (1 - mid) * np.log2(1 - mid)
        lo, hi = (mid, hi) if Hb < alpha else (lo, mid)
    return alpha / lo
