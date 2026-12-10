import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vsteg import AuthError, CapacityError, embed_luma, extract_luma  # noqa: E402
from vsteg.stc import (binary_entropy_inverse_bound, stc_embed, stc_embed_long,  # noqa: E402
                       stc_extract, stc_extract_long)


@pytest.mark.parametrize("n,m,h", [(1000, 500, 7), (5000, 1000, 10), (12345, 617, 8), (64, 64, 4)])
def test_stc_roundtrip(n, m, h):
    rng = np.random.default_rng(n + m)
    x = rng.integers(0, 2, n).astype(np.uint8)
    msg = rng.integers(0, 2, m).astype(np.uint8)
    y, d = stc_embed(x, rng.random(n) + 0.1, msg, h)
    assert np.array_equal(stc_extract(y, m, h), msg)


def test_stc_long_roundtrip():
    rng = np.random.default_rng(1)
    n, m = 300_000, 30_000
    x = rng.integers(0, 2, n).astype(np.uint8)
    msg = rng.integers(0, 2, m).astype(np.uint8)
    y, _ = stc_embed_long(x, np.ones(n), msg, 10)
    assert np.array_equal(stc_extract_long(y, m, 10), msg)


def test_stc_efficiency_near_bound():
    """Uniform costs: random-H_hat STC with h=10 reaches ~86-90% of the rate-distortion
    bound (optimised H_hat tables from Filler et al. would add a few percent)."""
    rng = np.random.default_rng(2)
    n = 100_000
    for alpha in (0.1, 0.5):
        m = int(alpha * n)
        x = rng.integers(0, 2, n).astype(np.uint8)
        y, _ = stc_embed(x, np.ones(n), rng.integers(0, 2, m).astype(np.uint8), 10)
        e = m / np.count_nonzero(x != y)
        assert e > 0.84 * binary_entropy_inverse_bound(alpha), (alpha, e)


def test_stc_respects_wet():
    rng = np.random.default_rng(3)
    n, m = 4000, 400
    x = rng.integers(0, 2, n).astype(np.uint8)
    rho = np.ones(n)
    wet = rng.random(n) < 0.5
    rho[wet] = np.inf
    y, _ = stc_embed(x, rho, rng.integers(0, 2, m).astype(np.uint8), 10)
    assert not np.any((x != y) & wet)


def _textured_clip(F=6, H=128, W=160, seed=0):
    rng = np.random.default_rng(seed)
    base = np.full((H, W), 120.0)
    base[:, W // 2:] += rng.normal(0, 25, (H, W - W // 2))  # right half textured, left flat
    frames = [np.clip(np.roll(base, t, axis=0), 0, 255) for t in range(F)]
    return np.stack(frames).astype(np.uint8)


def test_pipeline_roundtrip_and_adaptivity():
    Y = _textured_clip()
    data = os.urandom(600)
    S, st = embed_luma(Y, data, "correct horse", name="s.bin", alpha=0.2)
    out, name = extract_luma(S, "correct horse")
    assert out == data and name == "s.bin"
    assert np.abs(S.astype(int) - Y.astype(int)).max() == 1
    diff = S != Y
    W = Y.shape[2]
    assert diff[:, :, W // 2:].sum() > 5 * diff[:, :, :W // 2].sum()  # changes go to texture


def test_wrong_passphrase_and_tamper():
    Y = _textured_clip(seed=1)
    S, st = embed_luma(Y, b"top secret" * 20, "pw", alpha=0.2)
    with pytest.raises(AuthError):
        extract_luma(S, "not-pw")
    T = S.copy()
    T[1:st.frames_used + 1] ^= 1  # flip every LSB of the payload frames
    with pytest.raises(AuthError):
        extract_luma(T, "pw")


def test_capacity_error():
    Y = _textured_clip(F=2, H=32, W=32)
    with pytest.raises(CapacityError):
        embed_luma(Y, os.urandom(500), "pw", alpha=0.1)


def test_video_file_roundtrip(tmp_path):
    from vsteg import video_io
    cover = tmp_path / "cover.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "mandelbrot=size=176x144:rate=10", "-frames:v", "8",
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", str(cover)], check=True)
    secret = tmp_path / "msg.txt"
    secret.write_bytes(b"hello from the trellis\n" * 30)
    stego = tmp_path / "stego.mkv"
    env = dict(os.environ, VSTEG_PASSPHRASE="pw")
    root = os.path.join(os.path.dirname(__file__), "..")
    run = lambda *a: subprocess.run([sys.executable, "-m", "vsteg", *a], cwd=root, env=env,
                                    check=True, capture_output=True, text=True)
    run("embed", "-i", str(cover), "-o", str(stego), "-f", str(secret), "--alpha", "0.2")
    run("extract", "-i", str(stego), "-d", str(tmp_path / "out"))
    assert (tmp_path / "out" / "msg.txt").read_bytes() == secret.read_bytes()
    # lossy re-encode must break it (and be detected, not silently corrupt)
    lossy = tmp_path / "lossy.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(stego), "-c:v", "libx264", "-crf", "18",
                    str(lossy)], check=True)
    with pytest.raises(AuthError):
        extract_luma(video_io.read_video(str(lossy)).Y, "pw")


# ----------------------------------------------------------------- v0.2: streaming engine

def _make_video(path, frames=40, size="320x240", audio=False):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"mandelbrot=size={size}:rate=10"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000"]
    cmd += ["-frames:v", str(frames), "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "12"]
    if audio:
        cmd += ["-c:a", "aac", "-shortest"]
    subprocess.run(cmd + [str(path)], check=True)


def test_file_streaming_multigroup_roundtrip(tmp_path, monkeypatch):
    """Several frame groups, untouched tail frames copied, audio kept, h read from header."""
    import vsteg.core as core
    from vsteg import video_io
    monkeypatch.setattr(core, "GROUP_PIXELS", 320 * 240 * 3)  # 3 frames per group
    cover = tmp_path / "cover.mp4"
    _make_video(cover, frames=40, audio=True)
    data = os.urandom(9000)
    out = tmp_path / "stego.mkv"
    cfg = core.EmbedConfig(alpha=0.1, gamma=10, h=7)
    seen = []
    st = core.embed_video(str(cover), str(out), data, "pw", name="x.bin", cfg=cfg,
                          progress=lambda f, m: seen.append(f))
    assert st.frames_used > 6 and seen[-1] == 1.0 and all(b >= a for a, b in zip(seen, seen[1:]))
    info_c, info_s = video_io.probe(str(cover)), video_io.probe(str(out))
    assert info_s.frames == info_c.frames and info_s.has_audio
    assert core.extract_video(str(out), "pw") == (data, "x.bin")
    # array interface reads the same file (h comes from the header, not the caller)
    assert core.extract_luma(video_io.read_video(str(out)).Y, "pw") == (data, "x.bin")
    # only frames 0..K were touched
    C, S = video_io.read_video(str(cover)).Y, video_io.read_video(str(out)).Y
    assert np.array_equal(C[st.frames_used + 1:], S[st.frames_used + 1:])
    assert np.abs(C.astype(int) - S.astype(int)).max() == 1


def test_capacity_is_exact(tmp_path):
    import vsteg.core as core
    Y = _textured_clip(F=4, H=128, W=160, seed=3)
    cap = core.max_file_bytes(160, 128, 4, 0.1, name="f")
    S, _ = core.embed_luma(Y, os.urandom(cap), "pw", name="f", alpha=0.1)  # exactly fits
    assert len(core.extract_luma(S, "pw")[0]) == cap
    with pytest.raises(CapacityError):
        core.embed_luma(Y, os.urandom(cap + 1), "pw", name="f", alpha=0.1)


def test_cancel_leaves_no_output(tmp_path):
    import threading
    import vsteg.core as core
    cover = tmp_path / "c.mp4"
    _make_video(cover, frames=12)
    out = tmp_path / "s.mkv"
    ev = threading.Event()
    ev.set()
    with pytest.raises(core.Cancelled):
        core.embed_video(str(cover), str(out), b"hello" * 100, "pw", cancel=ev)
    assert not out.exists() and not (tmp_path / "s.mkv.part").exists()


def test_wrong_passphrase_file(tmp_path):
    import vsteg.core as core
    cover = tmp_path / "c.mp4"
    _make_video(cover, frames=8)
    out = tmp_path / "s.mkv"
    core.embed_video(str(cover), str(out), b"secret", "right")
    with pytest.raises(AuthError):
        core.extract_video(str(out), "wrong")


def test_thread_count_does_not_change_the_format(monkeypatch):
    """A video embedded on a 1-core machine must extract on a many-core one, and vice versa."""
    import vsteg.stc as stc
    rng = np.random.default_rng(9)
    n, m = 400_000, 40_000  # several segments
    x = rng.integers(0, 2, n).astype(np.uint8)
    msg = rng.integers(0, 2, m).astype(np.uint8)
    outs = []
    for w in (1, 3):
        monkeypatch.setattr(stc, "_workers", lambda w=w: w)
        y, _ = stc.stc_embed_long(x, rng.random(n) + 0.1, msg, 8)
        outs.append(y)
    for y in outs:
        assert np.array_equal(stc.stc_extract_long(y, m, 8), msg)


def test_gui_module_imports():
    """The GUI module must at least import (Tk itself is optional on headless machines)."""
    pytest.importorskip("tkinter")
    import vsteg.gui as gui
    assert gui.human(2.5 * 1024 ** 2) == "2.5 MB" and len(gui.METHODS) == 6


@pytest.mark.parametrize("mode", ["wow", "suniward"])
def test_standard_baselines(mode):
    """WOW and S-UNIWARD: finite positive costs, texture cheaper than flat, exact round trip."""
    from vsteg.costs import SPATIAL
    Y = _textured_clip(seed=5)
    rho = SPATIAL[mode](Y[0])
    W = Y.shape[2]
    assert np.isfinite(rho).all() and (rho > 0).all()
    assert np.median(rho[:, W // 2 + 16:-16]) < np.median(rho[:, 16:W // 2 - 16])
    data = os.urandom(500)
    S, _ = embed_luma(Y, data, "pw", alpha=0.2, mode=mode)
    assert extract_luma(S, "pw")[0] == data
