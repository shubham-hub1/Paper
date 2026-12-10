"""Embedding / extraction pipeline.

Layout (format v2)
------------------
frame 0      : 28-byte masked header, STC-embedded (h = 10) at rate 1/64 into pixels chosen by
               a permutation seeded from the locator key (passphrase only), so the receiver
               can always find it. It records the payload's STC height, so extraction needs
               no settings.
frames 1..K  : AES-GCM packet, STC-embedded into all luma pixels of these frames.
               K is the smallest number of frames that keeps the relative payload <= alpha
               bits per luma pixel; it is stored in the header.

Frames 1..K are processed in groups of about 8 M pixels (82 CIF frames, 4 frames of 1080p).
Each group gets its share of the message bits in proportion to its size, and its pixels
are visited in a pseudo-random order seeded by SHA-256(path seed || group index). Memory
therefore stays bounded (~0.3 GB) for videos of any length or resolution.

Each STC-flipped LSB is realised as +-1 (LSB matching; +1 at 0, -1 at 255), so every
change moves a sample by exactly one grey level.

Two interfaces:
* embed_luma / extract_luma   - luma arrays in memory (tests, experiments)
* embed_video / extract_video - files, streamed frame by frame (CLI and GUI)
"""
from __future__ import annotations

import hashlib
import math
import os
import secrets
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import crypto
from .costs import frame_costs
from .stc import stc_embed, stc_embed_long, stc_extract, stc_extract_long

HEADER_BITS = crypto.HEADER_LEN * 8
HEADER_INV_RATE = 64
HEADER_COVER = HEADER_BITS * HEADER_INV_RATE  # 14 336 pixels of frame 0
HEADER_H = 10
GROUP_PIXELS = 1 << 23
OVERHEAD = crypto.NONCE_LEN + crypto.TAG_LEN + 3  # + len(file name)

Progress = Callable[[float, str], None]


class CapacityError(ValueError):
    pass


class Cancelled(Exception):
    pass


# ------------------------------------------------------------------------- capacity

def max_packet_bytes(width: int, height: int, frames: int, alpha: float) -> int:
    """Largest packet (bytes) that fits in frames 1..F-1 at alpha bits per luma pixel."""
    return max(0, math.floor(alpha * (frames - 1) * width * height / 8))


def max_file_bytes(width: int, height: int, frames: int, alpha: float, name: str = "") -> int:
    """Largest file (bytes, after compression) that fits, including the stored file name."""
    return max(0, max_packet_bytes(width, height, frames, alpha) - OVERHEAD
               - len(name.encode("utf-8")))


def capacity_bytes(shape, alpha: float) -> int:
    """Capacity of a (F, H, W) luma array (file name not counted)."""
    F, H, W = shape
    return max_file_bytes(W, H, F, alpha)


def frames_needed(packet_len: int, npix: int, alpha: float) -> int:
    return math.ceil(packet_len * 8 / (alpha * npix))


# ------------------------------------------------------------------------- internals

@dataclass
class EmbedConfig:
    alpha: float = 0.1
    mode: str = "adaptive"
    beta: float = 1.0
    gamma: float = 10.0
    h: int = 10

    def check(self):
        if not 0 < self.alpha <= 0.5:
            raise ValueError("alpha (bits per pixel) must be in (0, 0.5]")
        if not 4 <= self.h <= 14:
            raise ValueError("STC height h must be between 4 and 14")


@dataclass
class EmbedStats:
    frames_used: int
    payload_bits: int
    cover_pixels: int
    rate_bpp: float
    changes: int
    distortion: float
    header_changes: int
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def change_rate(self) -> float:
        return self.changes / self.cover_pixels

    @property
    def efficiency(self) -> float:
        return self.payload_bits / max(self.changes, 1)

    @property
    def psnr(self) -> float:
        """Luma PSNR over the payload frames (each change is exactly +-1)."""
        return 10 * math.log10(255 ** 2 / self.change_rate) if self.changes else float("inf")


def _rng(seed: bytes) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(int.from_bytes(seed, "big")))


def _group_seed(perm_seed: bytes, g: int) -> bytes:
    return hashlib.sha256(b"vsteg/v2/group" + perm_seed + g.to_bytes(4, "big")).digest()


def _groups(K: int, npix: int, m: int):
    """[(first_frame, end_frame, bit_start, bit_end)] covering frames 1..K."""
    G = max(1, GROUP_PIXELS // npix)
    starts = list(range(1, K + 1, G))
    out = []
    for a in starts:
        b = min(a + G, K + 1)
        n_before, n_upto = (a - 1) * npix, (b - 1) * npix
        out.append((a, b, n_before * m // (K * npix), n_upto * m // (K * npix)))
    return out


def _apply_pm1(vals: np.ndarray, target_lsb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = vals.astype(np.int16)
    idx = np.flatnonzero((out & 1) != target_lsb)
    sign = rng.choice(np.array([-1, 1], dtype=np.int16), size=idx.size)
    v = out[idx]
    sign[v == 0] = 1
    sign[v == 255] = -1
    out[idx] = v + sign
    return out.astype(np.uint8)


def _embed_group(frames, prev, bits, seed, cfg: EmbedConfig, noise):
    """Embed `bits` into a (n, H, W) group of cover frames. Returns (stego, changes, dist)."""
    if bits.size == 0:
        return frames, 0, 0.0
    rho = frame_costs(frames, mode=cfg.mode, beta=cfg.beta, gamma=cfg.gamma, prev=prev)
    rho = rho.astype(np.float32).ravel()
    perm = _rng(seed).permutation(frames.size)
    x = frames.ravel()[perm]
    y, dist = stc_embed_long(x & 1, rho[perm], bits, cfg.h)
    del rho
    xs = _apply_pm1(x, y, noise)
    flat = frames.ravel().copy()
    flat[perm] = xs
    return flat.reshape(frames.shape), int(np.count_nonzero(xs != x)), dist


def _extract_group(frames, m, seed, h):
    if m == 0:
        return np.zeros(0, dtype=np.uint8)
    perm = _rng(seed).permutation(frames.size)
    return stc_extract_long(frames.ravel()[perm] & 1, m, h)


def _embed_header(Y0, Y1, masked_hdr, loc_key, cfg: EmbedConfig, noise):
    H, W = Y0.shape
    hpos = _rng(loc_key).permutation(H * W)[:HEADER_COVER]
    rho = frame_costs(np.stack([Y0, Y1]), mode=cfg.mode, beta=cfg.beta, gamma=cfg.gamma)[0]
    x = Y0.ravel()[hpos]
    hbits = np.unpackbits(np.frombuffer(masked_hdr, dtype=np.uint8))
    y, _ = stc_embed(x & 1, rho.ravel()[hpos], hbits, HEADER_H)
    xs = _apply_pm1(x, y, noise)
    f0 = Y0.ravel().copy()
    f0[hpos] = xs
    return f0.reshape(H, W), int(np.count_nonzero(xs != x))


def _read_header(Y0, passphrase):
    H, W = Y0.shape
    if H * W < HEADER_COVER:
        raise crypto.AuthError("video too small to hold a header")
    loc = crypto.locator_key(passphrase)
    hpos = _rng(loc).permutation(H * W)[:HEADER_COVER]
    hbits = stc_extract(Y0.ravel()[hpos] & 1, HEADER_BITS, HEADER_H)
    return crypto.open_header(passphrase, np.packbits(hbits).tobytes())


def _seal(passphrase, data, name, npix, frames, cfg: EmbedConfig, min_frames=2):
    if frames < min_frames:
        raise CapacityError("the video needs at least 2 frames")
    if npix < HEADER_COVER:
        raise CapacityError("the video resolution is too small")

    def n_frames_fn(packet_len):
        K = frames_needed(packet_len, npix, cfg.alpha)
        if K > frames - 1:
            raise CapacityError(
                f"the file needs {K} frames at {cfg.alpha} bpp but the video has {frames - 1} "
                f"usable; it can hold at most {max_packet_bytes(1, npix, frames, cfg.alpha) - OVERHEAD - len(name.encode())} "
                f"bytes after compression")
        return K

    masked, packet, keys = crypto.seal(passphrase, data, name, n_frames_fn, cfg.h)
    return masked, packet, keys, frames_needed(len(packet), npix, cfg.alpha)


# ------------------------------------------------------------------- array interface

def embed_luma(Y: np.ndarray, data: bytes, passphrase: str, *, name: str = "",
               alpha: float = 0.1, mode: str = "adaptive", beta: float = 1.0,
               gamma: float = 0.0, h: int = 10) -> tuple[np.ndarray, EmbedStats]:
    """Embed into a (F, H, W) uint8 luma array. Returns (stego luma, stats)."""
    cfg = EmbedConfig(alpha, mode, beta, gamma, h)
    cfg.check()
    t0 = time.time()
    F, H, W = Y.shape
    npix = H * W
    masked, packet, keys, K = _seal(passphrase, data, name, npix, F, cfg)
    msg = np.unpackbits(np.frombuffer(packet, dtype=np.uint8))
    noise = np.random.default_rng(secrets.randbits(128))
    S = Y.copy()
    changes, dist = 0, 0.0
    for g, (a, b, ma, mb) in enumerate(_groups(K, npix, msg.size)):
        S[a:b], c, d = _embed_group(Y[a:b], Y[a - 1], msg[ma:mb], _group_seed(keys.perm_seed, g),
                                    cfg, noise)
        changes += c
        dist += d
    S[0], hc = _embed_header(Y[0], Y[1], masked, crypto.locator_key(passphrase), cfg, noise)
    return S, EmbedStats(K, msg.size, K * npix, msg.size / (K * npix), changes, dist, hc,
                         time.time() - t0)


def extract_luma(S: np.ndarray, passphrase: str, *, h: int | None = None) -> tuple[bytes, str]:
    """Recover (data, file name) from a (F, H, W) luma array. `h` is read from the header."""
    F, H, W = S.shape
    npix = H * W
    header, salt, packet_len, K, h = _read_header(S[0], passphrase)
    if not 1 <= K <= F - 1 or packet_len * 8 > K * npix:
        raise crypto.AuthError("corrupt header")
    keys = crypto.derive_keys(passphrase, salt)
    m = packet_len * 8
    bits = np.concatenate([_extract_group(S[a:b], mb - ma, _group_seed(keys.perm_seed, g), h)
                           for g, (a, b, ma, mb) in enumerate(_groups(K, npix, m))])
    return crypto.open_packet(keys, header, np.packbits(bits).tobytes())


# -------------------------------------------------------------------- file interface

def _tick(progress, frac, msg, cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled("cancelled")
    if progress:
        progress(min(max(frac, 0.0), 1.0), msg)


def embed_video(cover_path: str, out_path: str, data: bytes, passphrase: str, *,
                name: str = "", cfg: EmbedConfig | None = None, info=None,
                progress: Progress | None = None, cancel=None) -> EmbedStats:
    """Hide `data` in a video file and write a lossless FFV1 .mkv. Streams frame by frame."""
    from . import video_io
    cfg = cfg or EmbedConfig()
    cfg.check()
    if os.path.abspath(cover_path) == os.path.abspath(out_path):
        raise ValueError("the output file must be different from the cover video")
    t0 = time.time()
    _tick(progress, 0.0, "Reading video information", cancel)
    info = info or video_io.probe(cover_path)
    W, H, F = info.width, info.height, info.frames
    npix = W * H
    _tick(progress, 0.01, "Compressing and encrypting the file", cancel)
    masked, packet, keys, K = _seal(passphrase, data, name, npix, F, cfg)
    msg = np.unpackbits(np.frombuffer(packet, dtype=np.uint8))
    noise = np.random.default_rng(secrets.randbits(128))
    groups = _groups(K, npix, msg.size)

    tmp = out_path + ".part"
    reader = video_io.FrameReader(cover_path, info)
    writer = video_io.FrameWriter(tmp, info, audio_src=cover_path)
    changes, dist, hc = 0, 0.0, 0
    try:
        first = reader.read()
        if first is None:
            raise CapacityError("could not decode the cover video")
        prev = first[0]
        for g, (a, b, ma, mb) in enumerate(groups):
            frames = []
            for _ in range(b - a):
                f = reader.read()
                if f is None:
                    raise CapacityError("the video ended earlier than its reported length")
                frames.append(f)
            Yg = np.stack([f[0] for f in frames])
            if g == 0:  # header goes into frame 0; its cost uses frame 1 as the reference
                Y0s, hc = _embed_header(first[0], Yg[0], masked, crypto.locator_key(passphrase),
                                        cfg, noise)
                writer.write(Y0s, first[1], first[2])
            Sg, c, d = _embed_group(Yg, prev, msg[ma:mb], _group_seed(keys.perm_seed, g), cfg, noise)
            changes += c
            dist += d
            prev = Yg[-1]
            for t, f in enumerate(frames):
                writer.write(Sg[t], f[1], f[2])
            _tick(progress, 0.02 + 0.88 * b / (K + 1),
                  f"Hiding data: frame {b - 1} of {K}", cancel)
        done, rest = K + 1, max(F - K - 1, 1)
        while True:
            f = reader.read()
            if f is None:
                break
            writer.write(*f)
            done += 1
            if done % 25 == 0:
                _tick(progress, 0.90 + 0.09 * (done - K - 1) / rest,
                      f"Copying the remaining frames ({done} of {F})", cancel)
        reader.close()
        _tick(progress, 0.99, "Finishing the lossless video file", cancel)
        writer.close()
        os.replace(tmp, out_path)
    except BaseException:
        reader.close()
        writer.abort()
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    stats = EmbedStats(K, msg.size, K * npix, msg.size / (K * npix), changes, dist, hc,
                       time.time() - t0)
    _tick(progress, 1.0, "Done", None)
    return stats


def extract_video(stego_path: str, passphrase: str, *, progress: Progress | None = None,
                  cancel=None) -> tuple[bytes, str]:
    """Recover (data, file name) from a stego video. Reads only the frames it needs."""
    from . import video_io
    _tick(progress, 0.0, "Reading the header", cancel)
    info = video_io.probe(stego_path, count_frames=False)
    npix = info.width * info.height
    with video_io.FrameReader(stego_path, info) as reader:
        first = reader.read()
        if first is None:
            raise crypto.AuthError("could not decode the video")
        header, salt, packet_len, K, h = _read_header(first[0], passphrase)
        if K < 1 or packet_len * 8 > K * npix:
            raise crypto.AuthError("corrupt header")
        keys = crypto.derive_keys(passphrase, salt)
        m = packet_len * 8
        parts = []
        for g, (a, b, ma, mb) in enumerate(_groups(K, npix, m)):
            frames = []
            for _ in range(b - a):
                f = reader.read()
                if f is None:
                    raise crypto.AuthError("the video is shorter than the hidden data "
                                           "(it was cut or re-encoded)")
                frames.append(f[0])
            parts.append(_extract_group(np.stack(frames), mb - ma, _group_seed(keys.perm_seed, g), h))
            _tick(progress, 0.05 + 0.9 * b / (K + 1), f"Reading hidden data: frame {b - 1} of {K}",
                  cancel)
    _tick(progress, 0.97, "Decrypting and verifying", cancel)
    out = crypto.open_packet(keys, header, np.packbits(np.concatenate(parts)).tobytes())
    _tick(progress, 1.0, "Done", None)
    return out
