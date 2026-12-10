"""Evaluation harness: adaptive vs HILL-only vs uniform costs over a range of payloads.

    python eval.py                      # synthetic mandelbrot-zoom CIF clip
    python eval.py --video foreman_cif.y4m --frames 31

Metrics (computed over the payload frames 1..K, luma only):
  psnr, ssim            fidelity
  change_rate           fraction of pixels modified (each by +-1)
  efficiency            payload bits per change (STC quality)
  flat_share            share of changes that land in the flattest 50% of pixels
                        (local variance) -- lower = more content-adaptive
  flicker_static        mean |delta(stego frame difference)| in static regions,
                        a proxy for temporal-steganalysis features -- lower = better
  size_increase_pct     growth of the lossless FFV1 file caused by embedding
  vmaf                  perceptual quality (0-100), only if ffmpeg was built with libvmaf
Writes <out>/metrics.csv and <out>/fig_eval.png (default out folder: results).
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import tempfile
import time

import numpy as np
from scipy.ndimage import uniform_filter
from skimage.metrics import structural_similarity

from vsteg import capacity_bytes, embed_luma, extract_luma, video_io

MODES = ["adaptive", "hill", "wow", "suniward", "uniform"]
ALPHAS = [0.05, 0.1, 0.2, 0.4]
COLORS = {"adaptive": "#2a78d6", "hill": "#eb6834", "wow": "#008300", "suniward": "#6250d6", "uniform": "#1baf7a"}
MARKERS = {"adaptive": "o", "hill": "s", "wow": "P", "suniward": "X", "uniform": "^"}
LABELS = {"adaptive": "Adaptive (HILL + temporal)", "hill": "HILL only", "wow": "WOW", "suniward": "S-UNIWARD", "uniform": "Uniform (non-adaptive)"}


def synthetic_clip(frames: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "c.mkv")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "mandelbrot=size=352x288:rate=25", "-frames:v", str(frames),
                        "-pix_fmt", "yuv420p", "-c:v", "ffv1", p], check=True)
        return video_io.read_video(p).Y


def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 10 * np.log10(255 ** 2 / mse) if mse else float("inf")


def metrics(C, S, K):
    c, s = C[1:K + 1].astype(float), S[1:K + 1].astype(float)
    ch = c != s
    var = np.stack([uniform_filter(f ** 2, 5) - uniform_filter(f, 5) ** 2 for f in c])
    flat = var <= np.median(var)
    dc, ds = np.diff(C[:K + 1].astype(float), axis=0), np.diff(S[:K + 1].astype(float), axis=0)
    static = np.stack([uniform_filter(np.abs(d), 7) for d in dc]) < 0.5
    return {
        "psnr": psnr(c, s),
        "ssim": float(np.mean([structural_similarity(a, b, data_range=255) for a, b in zip(c, s)])),
        "flat_share": float(ch[flat].sum() / max(ch.sum(), 1)),
        "flicker_static": float(np.abs(ds - dc)[static].mean()) if static.any() else float("nan"),
    }


def _write_ffv1(Y, path):
    """Luma frames -> yuv420p FFV1 with neutral chroma (so cover and stego differ only in Y)."""
    F, H, W = Y.shape
    U = np.full((F, (H + 1) // 2, (W + 1) // 2), 128, np.uint8)
    video_io.write_video(path, video_io.Video(Y, U, U.copy(), "25/1", False))


def has_vmaf() -> bool:
    out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    return any(line.split()[1:2] == ["libvmaf"] for line in out.splitlines() if line.strip())


def file_metrics(C, S, vmaf: bool) -> dict:
    """FFV1 size increase (%) caused by embedding, and VMAF if ffmpeg has libvmaf."""
    with tempfile.TemporaryDirectory() as d:
        pc, ps = os.path.join(d, "c.mkv"), os.path.join(d, "s.mkv")
        _write_ffv1(C, pc)
        _write_ffv1(S, ps)
        r = {"size_increase_pct": 100 * (os.path.getsize(ps) / os.path.getsize(pc) - 1)}
        r["vmaf"] = float("nan")
        if vmaf:
            # Run inside d with a bare file name: Windows paths ("C:\...") break
            # ffmpeg's filter-argument parsing (':' and '\' are special there).
            log = os.path.join(d, "v.json")
            subprocess.run(["ffmpeg", "-v", "error", "-i", "s.mkv", "-i", "c.mkv", "-lavfi",
                            "[0:v][1:v]libvmaf=log_fmt=json:log_path=v.json", "-f", "null", "-"],
                           check=True, cwd=d)
            import json
            r["vmaf"] = json.load(open(log))["pooled_metrics"]["vmaf"]["mean"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--frames", type=int, default=21)
    ap.add_argument("--h", type=int, default=10)
    ap.add_argument("--out", default="results")
    ap.add_argument("--beta", type=float, default=1.0, help="moving-region discount (adaptive)")
    ap.add_argument("--gamma", type=float, default=0.0, help="static-region penalty (adaptive)")
    ap.add_argument("--modes", default=",".join(MODES), help="e.g. adaptive  or  adaptive,uniform")
    ap.add_argument("--alphas", default=",".join(map(str, ALPHAS)), help="e.g. 0.1,0.2")
    ap.add_argument("--no-vmaf", action="store_true", help="skip VMAF (faster sweeps)")
    a = ap.parse_args()
    modes = a.modes.split(",")
    alphas = [float(x) for x in a.alphas.split(",")]
    Y = video_io.read_video(a.video, a.frames).Y if a.video else synthetic_clip(a.frames)
    os.makedirs(a.out, exist_ok=True)
    vmaf = has_vmaf() and not a.no_vmaf
    print(f"clip {Y.shape[2]}x{Y.shape[1]}, {Y.shape[0]} frames | beta={a.beta} gamma={a.gamma} | "
          f"VMAF {'enabled' if vmaf else 'off'}")
    rows = []
    for alpha in alphas:
        data = os.urandom(capacity_bytes(Y.shape, alpha))
        for mode in modes:
            t = time.time()
            S, st = embed_luma(Y, data, "eval", alpha=alpha, mode=mode, beta=a.beta,
                               gamma=a.gamma, h=a.h)
            dt = time.time() - t
            assert extract_luma(S, "eval", h=a.h)[0] == data
            r = {"mode": mode, "alpha": alpha, "beta": a.beta, "gamma": a.gamma,
                 "frames": st.frames_used, "rate_bpp": st.rate_bpp,
                 "change_rate": st.change_rate, "efficiency": st.efficiency, "embed_s": dt,
                 **metrics(Y, S, st.frames_used), **file_metrics(Y, S, vmaf)}
            rows.append(r)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows, os.path.join(a.out, "fig_eval.png"))


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    panels = [("psnr", "PSNR, luma (dB)"), ("flat_share", "Share of changes in flat regions"),
              ("flicker_static", "Temporal flicker in static regions"), ("efficiency", "Bits per change")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), facecolor="#fcfcfb")
    for ax, (key, title) in zip(axes, panels):
        ax.set_facecolor("#fcfcfb")
        for mode in MODES:
            rr = [r for r in rows if r["mode"] == mode]
            if not rr:
                continue
            ax.plot([r["alpha"] for r in rr], [r[key] for r in rr], color=COLORS[mode], lw=2,
                    marker=MARKERS[mode], ms=6, mec="#fcfcfb", mew=1.5, label=LABELS[mode])
        ax.set_title(title, fontsize=9.5, loc="left", color="#0b0b0b")
        ax.set_xlabel("Payload (bits per luma pixel)")
        ax.set_xscale("log", base=2)
        xs = sorted({r["alpha"] for r in rows})
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.minorticks_off()
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
