"""Content-adaptive embedding costs for the luma (Y) plane of video frames.

spatial  : HILL (Li et al., ICIP 2014). High-pass KB residual -> local |R| average ->
           reciprocal -> wide low-pass spreading. Texture is cheap, flat/smooth is expensive.
temporal : Temporal masking term. Steganalysers for video look at inter-frame
           differences; +-1 noise in a static region shows up as flicker in the
           frame difference, while in moving regions it is masked. So costs are divided
           by (1 + beta * T_norm), where T is the smoothed |Y_t - Y_{t-1}|.

           rho_t = rho_HILL_t / (1 + beta * T_t / mean(T_t))

Modes: "adaptive" (HILL x temporal), "hill" (spatial only), "uniform" (rho = 1,
i.e. plain STC-coded +-1 embedding: the non-adaptive baseline).

Standard image baselines, applied frame by frame (reimplemented after the authors' reference
code; same filters and parameters):
  "wow"      : WOW (Holub & Fridrich, WIFS 2012). Three directional Daubechies-8 wavelet
               residuals R_k; xi_k = |R_k| * rot180|F_k|; rho = (sum_k xi_k^p)^(-1/p), p = -1.
  "suniward" : S-UNIWARD (Holub, Fridrich & Denemark, EURASIP JIS 2014), spatial version.
               rho = sum_k (1 / (sigma + |R_k|)) * rot180|F_k|, sigma = 1.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve, convolve1d, uniform_filter

KB = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float64) / 4.0
WET = 1e10


def hill_cost(Y: np.ndarray) -> np.ndarray:
    X = Y.astype(np.float64)
    R = convolve(X, KB, mode="reflect")
    L1 = uniform_filter(np.abs(R), size=3, mode="reflect")
    rho = 1.0 / (L1 + 1e-10)
    rho = uniform_filter(rho, size=15, mode="reflect")
    return np.minimum(rho, WET)


# Daubechies-8 decomposition filters (= MATLAB wfilters('db8') / pywt 'db8'), used by WOW and
# S-UNIWARD. The three 2-D directional filters are separable: (column filter, row filter).
_HPDF = np.array([-0.0544158422, 0.3128715909, -0.6756307363, 0.5853546837, 0.0158291053,
                  -0.2840155430, -0.0004724846, 0.1287474266, 0.0173693010, -0.0440882539,
                  -0.0139810279, 0.0087460940, 0.0048703530, -0.0003917404, -0.0006754494,
                  -0.0001174768])
_LPDF = ((-1.0) ** np.arange(16)) * _HPDF[::-1]
_WAVELET_FILTERS = [(_LPDF, _HPDF), (_HPDF, _LPDF), (_HPDF, _HPDF)]  # LH, HL, HH


def _sep(X, col, row):
    """2-D convolution with the separable kernel outer(col, row), symmetric padding."""
    return convolve1d(convolve1d(X, col, axis=0, mode="reflect"), row, axis=1, mode="reflect")


def _wavelet_terms(Y, f):
    """For each directional filter F_k: f(|residual_k|) convolved with rot180(|F_k|)."""
    X = Y.astype(np.float64)
    for col, row in _WAVELET_FILTERS:
        R = _sep(X, col, row)
        yield _sep(f(np.abs(R)), np.abs(col)[::-1], np.abs(row)[::-1])


def wow_cost(Y: np.ndarray, p: float = -1.0) -> np.ndarray:
    agg = sum(xi ** p for xi in _wavelet_terms(Y, lambda a: a))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = agg ** (-1.0 / p)
    return np.nan_to_num(np.minimum(rho, WET), nan=WET, posinf=WET)


def suniward_cost(Y: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    rho = sum(_wavelet_terms(Y, lambda a: 1.0 / (sigma + a)))
    return np.nan_to_num(np.minimum(rho, WET), nan=WET, posinf=WET)


SPATIAL = {"hill": hill_cost, "wow": wow_cost, "suniward": suniward_cost}


def temporal_activity(Y: np.ndarray, Y_ref: np.ndarray | None) -> np.ndarray:
    if Y_ref is None:
        return np.zeros(Y.shape, dtype=np.float64)
    D = np.abs(Y.astype(np.float64) - Y_ref.astype(np.float64))
    return uniform_filter(D, size=7, mode="reflect")


def frame_costs(frames: np.ndarray, mode: str = "adaptive", beta: float = 1.0,
                prev: np.ndarray | None = None, gamma: float = 0.0,
                tau: float = 1.0) -> np.ndarray:
    """frames: (K, H, W) uint8 luma. prev: luma of the frame before frames[0] (or None).

    adaptive cost:  rho = rho_HILL * (1 + gamma * exp(-T / tau)) / (1 + beta * T / mean(T))
      beta  : discount for moving regions (temporal masking)
      gamma : penalty for static regions; exp(-T/tau) is ~1 where the pixel does not
              change between frames and ~0 where it moves. gamma = 0 reproduces v0.1.
    """
    K = frames.shape[0]
    if mode == "uniform":
        return np.ones(frames.shape, dtype=np.float64)
    out = np.empty(frames.shape, dtype=np.float64)
    if mode != "adaptive" and mode not in SPATIAL:
        raise ValueError(f"unknown cost mode {mode!r}")
    spatial = SPATIAL.get(mode, hill_cost)
    for t in range(K):
        rho = spatial(frames[t])
        if mode == "adaptive":
            ref = frames[t - 1] if t > 0 else prev
            if ref is None and K > 1:
                ref = frames[1]
            T = temporal_activity(frames[t], ref)
            rho = rho / (1.0 + beta * T / (T.mean() + 1e-6))
            if gamma and ref is not None:
                rho = rho * (1.0 + gamma * np.exp(-T / tau))
        out[t] = rho
    return out
