"""Steganalysis experiment: how detectable is each cost setting?

    python steg_detect.py --videos videos                 # full run (all settings, 3 payloads)
    python steg_detect.py --videos videos --alphas 0.4 --clips-per-video 6   # quick smoke test

Protocol
--------
1. Each video is cut into non-overlapping clips of --clip-len frames (default 11:
   1 header frame + 10 payload frames). Every clip is embedded at full capacity for the
   given payload, once per setting, with a fresh random message and key.
2. Features, per payload frame t (frames 1..10 of the clip):
     spatial  SPAM-686  : 2nd-order Markov transitions of clipped (T=3) first-order pixel
                          differences in 8 directions (Pevny, Bas & Fridrich, TIFS 2010)
     temporal SPAM-686  : the same Markov transitions computed directly on the clipped
                          frame difference E_t = Y_t - Y_{t-1}, i.e. inter-frame noise
   -> 1372-D vector. Cover and stego features come from the same frames (paired).
3. Detector: Fisher-linear-discriminant ensemble with random subspaces and bootstrap
   (Kodovsky, Fridrich & Holub, TIFS 2012), the standard baseline in steganalysis.
4. Evaluation: leave-one-video-out cross-validation (train on the other videos, test on
   the held-out one), so frames from the same video never appear in both train and test.
   Headline: P_E,min = min over thresholds of (P_FA + P_MD)/2 on the held-out video's
   ensemble vote counts (the detector's best case, so a conservative number for the
   stego scheme). Also reported: fixed-threshold P_E at the majority vote, which
   additionally suffers from cover-source mismatch between videos.
   Also reported: P_E,min under a random 50/50 split by clip (5 repeats), the common
   protocol in video-steganalysis papers and stronger for the detector.
   0.5 = undetectable (random guessing), 0 = always detected.

Outputs (--out, default results_detect/): pe.csv, pe_folds.csv, fig_pe.png, and cached
feature files feat_*.npz so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from vsteg import capacity_bytes, embed_luma, extract_luma, video_io

SETTINGS = {  # name: (cost mode, gamma[, beta]); beta defaults to 1
    "uniform": ("uniform", 0.0),
    "hill": ("hill", 0.0),
    "wow": ("wow", 0.0),
    "suniward": ("suniward", 0.0),
    "adaptive_g0": ("adaptive", 0.0),
    "adaptive_g10": ("adaptive", 10.0),
    "adaptive_g20": ("adaptive", 20.0),
    # beta ablation (motion discount) at gamma = 10; beta = 1 is "adaptive_g10"
    "beta0_g10": ("adaptive", 10.0, 0.0),
    "beta0.5_g10": ("adaptive", 10.0, 0.5),
    "beta2_g10": ("adaptive", 10.0, 2.0),
    "beta4_g10": ("adaptive", 10.0, 4.0),
}
LABELS = {"uniform": "Uniform", "hill": "HILL only", "wow": "WOW", "suniward": "S-UNIWARD", "adaptive_g0": "Adaptive, γ = 0",
          "adaptive_g10": "Adaptive, γ = 10", "adaptive_g20": "Adaptive, γ = 20"}
COLORS = {"uniform": "#2a78d6", "hill": "#eb6834", "wow": "#008300", "suniward": "#6250d6", "adaptive_g0": "#1baf7a",
          "adaptive_g10": "#eda100", "adaptive_g20": "#e87ba4"}
MARKERS = {"uniform": "o", "hill": "s", "wow": "P", "suniward": "X", "adaptive_g0": "^", "adaptive_g10": "D", "adaptive_g20": "v"}
T = 3

# ----------------------------------------------------------------------------- features

_HV = [lambda X: X, lambda X: X[:, ::-1], lambda X: X.T, lambda X: X.T[:, ::-1]]       # → ← ↓ ↑
_DG = [lambda X: X, lambda X: X[::-1, ::-1], lambda X: X[::-1], lambda X: X[:, ::-1]]  # ↘ ↖ ↗ ↙


def _markov(a, b, c):
    idx = ((a + T) * 7 + (b + T)) * 7 + (c + T)
    cnt = np.bincount(idx.ravel(), minlength=343).astype(np.float64).reshape(49, 7)
    return (cnt / np.maximum(cnt.sum(1, keepdims=True), 1)).ravel()


def spam(X: np.ndarray, residual: bool = False) -> np.ndarray:
    """SPAM-686. residual=False: X is an image (differences are taken).
    residual=True: X already is a residual (e.g. a frame difference)."""
    X = X.astype(np.int16)
    f_hv = np.zeros(343)
    f_dg = np.zeros(343)
    for o in _HV:
        Y = o(X)
        D = np.clip(Y if residual else Y[:, :-1] - Y[:, 1:], -T, T)
        f_hv += _markov(D[:, :-2], D[:, 1:-1], D[:, 2:])
    for o in _DG:
        Y = o(X)
        D = np.clip(Y if residual else Y[:-1, :-1] - Y[1:, 1:], -T, T)
        f_dg += _markov(D[:-2, :-2], D[1:-1, 1:-1], D[2:, 2:])
    return np.concatenate([f_hv, f_dg]) / 4.0


def clip_features(Y: np.ndarray) -> np.ndarray:
    """(L, H, W) clip -> (L-1, 1372) features for payload frames 1..L-1."""
    Yi = Y.astype(np.int16)
    return np.stack([np.concatenate([spam(Yi[t]), spam(Yi[t] - Yi[t - 1], residual=True)])
                     for t in range(1, len(Y))]).astype(np.float32)


def _job(args):
    clip, setting, alpha, verify = args
    if setting is None:
        return clip_features(clip)
    mode, gamma, *rest = SETTINGS[setting]
    beta = rest[0] if rest else 1.0
    data = os.urandom(capacity_bytes(clip.shape, alpha))
    S, _ = embed_luma(clip, data, "detect", alpha=alpha, mode=mode, gamma=gamma, beta=beta)
    if verify:
        assert extract_luma(S, "detect")[0] == data, "embedding round-trip failed"
    return clip_features(S)

# --------------------------------------------------------------------------- classifier


class FLDEnsemble:
    """Kodovsky-style ensemble: L Fisher linear discriminants on random feature subspaces,
    each trained on a bootstrap sample of cover/stego pairs, combined by majority vote."""

    def __init__(self, n_learners=51, d_sub=300, seed=0):
        self.L, self.d_sub, self.rng = n_learners, d_sub, np.random.default_rng(seed)

    def fit(self, X0, X1):  # X0 cover, X1 stego, row-aligned pairs
        self.mu = np.concatenate([X0, X1]).mean(0)
        sd = np.concatenate([X0, X1]).std(0)
        self.sd = np.where(sd > 1e-9, sd, 1.0)
        X0, X1 = (X0 - self.mu) / self.sd, (X1 - self.mu) / self.sd
        n, d = X0.shape
        k = min(self.d_sub, d, max(10, n // 2))  # keep subspace well below sample count
        self.learners = []
        for _ in range(self.L):
            sub = self.rng.choice(d, k, replace=False)
            b = self.rng.integers(0, n, n)
            A, B = X0[b][:, sub].astype(np.float64), X1[b][:, sub].astype(np.float64)
            Sw = np.cov(A, rowvar=False) + np.cov(B, rowvar=False)
            Sw += (1e-3 * np.trace(Sw) / k + 1e-10) * np.eye(k)
            w = np.linalg.solve(Sw, B.mean(0) - A.mean(0))
            pa, pb = A @ w, B @ w
            # threshold that minimises training (P_FA + P_MD) / 2
            s = np.sort(np.concatenate([pa, pb]))
            cand = (s[:-1] + s[1:]) / 2
            pe = [(np.mean(pa > c) + np.mean(pb <= c)) / 2 for c in cand[:: max(1, len(cand) // 200)]]
            thr = cand[:: max(1, len(cand) // 200)][int(np.argmin(pe))]
            self.learners.append((sub, w, thr))
        return self

    def votes(self, X):
        X = (X - self.mu) / self.sd
        return sum((X[:, sub] @ w > thr).astype(int) for sub, w, thr in self.learners)

    def predict(self, X):
        return self.votes(X) > self.L / 2


def pe_min(s0, s1):
    """min over thresholds of (P_FA + P_MD)/2 for scores s0 (cover) and s1 (stego)."""
    best = 0.5
    for c in np.unique(np.concatenate([s0, s1])):
        best = min(best, (np.mean(s0 >= c) + np.mean(s1 < c)) / 2)
    return best


def pe_lovo(F0, F1, groups, **kw):
    """Leave-one-video-out evaluation. Returns (mean, std, per-fold P_E,min, per-fold fixed P_E).

    P_E,min : best threshold on the held-out video's ensemble vote counts (detector's best
              case; robust to calibration shift between videos) -- the headline number.
    P_E     : majority-vote decision fixed at training time (includes cover-source mismatch).
    """
    vids = np.unique(groups)
    folds, fixed = [], []
    if len(vids) < 2:  # fallback: random 50/50 split by clip
        rng = np.random.default_rng(1)
        m = rng.random(len(F0)) < 0.5
        splits = [(m, ~m)]
    else:
        splits = [(groups != v, groups == v) for v in vids]
    for tr, te in splits:
        clf = FLDEnsemble(**kw).fit(F0[tr], F1[tr])
        v0, v1 = clf.votes(F0[te]), clf.votes(F1[te])
        folds.append(pe_min(v0, v1))
        fixed.append((np.mean(v0 > clf.L / 2) + np.mean(v1 <= clf.L / 2)) / 2)
    return float(np.mean(folds)), float(np.std(folds)), folds, fixed


def pe_clipsplit(F0, F1, clip_ids, repeats=5, **kw):
    """Random 50/50 split by clip (clips of the same video may be in train and test).
    The common protocol in video-steganalysis papers; stronger for the detector than
    leave-one-video-out. Returns (mean, std) of P_E,min over `repeats` splits."""
    ids = np.unique(clip_ids)
    out = []
    for r in range(repeats):
        rng = np.random.default_rng(100 + r)
        tr_ids = rng.choice(ids, len(ids) // 2, replace=False)
        tr = np.isin(clip_ids, tr_ids)
        clf = FLDEnsemble(seed=r, **kw).fit(F0[tr], F1[tr])
        out.append(pe_min(clf.votes(F0[~tr]), clf.votes(F1[~tr])))
    return float(np.mean(out)), float(np.std(out))

# --------------------------------------------------------------------------------- main


def load_clips(folder, clip_len, per_video):
    paths = sorted(glob.glob(os.path.join(folder, "*.y4m")) + glob.glob(os.path.join(folder, "*.mkv"))
                   + glob.glob(os.path.join(folder, "*.mp4")))
    if not paths:
        raise SystemExit(f"no .y4m/.mkv/.mp4 videos found in {folder}")
    clips, groups, names = [], [], []
    for vi, p in enumerate(paths):
        Y = video_io.read_video(p).Y
        n = len(Y) // clip_len
        if per_video:
            n = min(n, per_video)
        for c in range(n):
            clips.append(Y[c * clip_len:(c + 1) * clip_len].copy())
            groups.append(vi)
        names.append(os.path.splitext(os.path.basename(p))[0])
        print(f"  {names[-1]}: {n} clips")
    return clips, np.array(groups), names


def features_for(clips, groups, setting, alpha, out, workers):
    tag = "cover" if setting is None else f"{setting}_a{alpha}"
    path = os.path.join(out, f"feat_{tag}.npz")
    if os.path.exists(path):
        return np.load(path)["F"]
    t = time.time()
    jobs = [(c, setting, alpha, i == 0) for i, c in enumerate(clips)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        feats = list(ex.map(_job, jobs, chunksize=2))
    F = np.concatenate(feats)
    np.savez_compressed(path, F=F)
    print(f"  features {tag:22s} {F.shape}  {time.time() - t:6.1f}s")
    return F


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.8), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    alphas = sorted({r["alpha"] for r in rows})
    for s in SETTINGS:
        rr = sorted([r for r in rows if r["setting"] == s], key=lambda r: r["alpha"])
        if not rr:
            continue
        ax.errorbar([r["alpha"] for r in rr], [r["pe_mean"] for r in rr],
                    yerr=[r["pe_std"] for r in rr], color=COLORS.get(s, "#8a8984"), marker=MARKERS.get(s, "."), ms=6,
                    lw=2, capsize=3, mec="#fcfcfb", mew=1.2, label=LABELS.get(s, s))
    ax.axhline(0.5, color="#52514e", lw=0.8, ls="--")
    ax.text(alphas[0], 0.505, "undetectable", fontsize=8, color="#52514e", va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks(alphas, [str(a) for a in alphas])
    ax.minorticks_off()
    ax.set_ylim(0, 0.55)
    ax.set_xlabel("Payload (bits per luma pixel)")
    ax.set_title("Detection error P_E,min (higher = more secure)", loc="left", fontsize=10)
    ax.grid(alpha=0.25, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--out", default="results_detect")
    ap.add_argument("--alphas", default="0.1,0.2,0.4")
    ap.add_argument("--settings", default=",".join(SETTINGS))
    ap.add_argument("--clip-len", type=int, default=11)
    ap.add_argument("--clips-per-video", type=int, default=0, help="0 = all")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--learners", type=int, default=51)
    ap.add_argument("--d-sub", type=int, default=300)
    a = ap.parse_args()
    alphas = [float(x) for x in a.alphas.split(",")]
    settings = a.settings.split(",")
    os.makedirs(a.out, exist_ok=True)

    print("loading videos")
    clips, groups, names = load_clips(a.videos, a.clip_len, a.clips_per_video)
    fgroups = np.repeat(groups, a.clip_len - 1)
    clip_ids = np.repeat(np.arange(len(clips)), a.clip_len - 1)
    n_emb = len(clips) * len(settings) * len(alphas)
    print(f"{len(clips)} clips from {len(names)} videos | {n_emb} embeddings | {a.workers} workers")

    F0 = features_for(clips, groups, None, None, a.out, a.workers)
    rows, fold_rows = [], []
    for alpha in alphas:
        for s in settings:
            F1 = features_for(clips, groups, s, alpha, a.out, a.workers)
            m, sd, folds, fixed = pe_lovo(F0, F1, fgroups, n_learners=a.learners, d_sub=a.d_sub)
            cm, csd = pe_clipsplit(F0, F1, clip_ids, n_learners=a.learners, d_sub=a.d_sub)
            rows.append({"setting": s, "alpha": alpha, "pe_mean": m, "pe_std": sd,
                         "pe_fixed_mean": float(np.mean(fixed)),
                         "pe_clipsplit_mean": cm, "pe_clipsplit_std": csd})
            for i, (f, fx) in enumerate(zip(folds, fixed)):
                fold_rows.append({"setting": s, "alpha": alpha,
                                  "held_out": names[i] if len(names) > 1 else "random_split",
                                  "pe_min": f, "pe_fixed": fx})
            print(f"  {s:14s} alpha={alpha:<5}  P_E,min leave-one-video-out {m:.3f} ± {sd:.3f} | "
                  f"clip split {cm:.3f} ± {csd:.3f} | fixed-threshold {np.mean(fixed):.3f}")
            with open(os.path.join(a.out, "pe.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            with open(os.path.join(a.out, "pe_folds.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(fold_rows[0]))
                w.writeheader()
                w.writerows(fold_rows)
    plot(rows, os.path.join(a.out, "fig_pe.png"))
    for key, title in (("pe_mean", "leave-one-video-out"), ("pe_clipsplit_mean", "clip split")):
        print(f"\nP_E,min, {title} (higher = harder to detect; 0.5 = undetectable)")
        print("setting        " + "".join(f"  a={x:<6}" for x in alphas))
        for s in settings:
            print(f"{s:14s} " + "".join(
                f"  {next(r[key] for r in rows if r['setting'] == s and r['alpha'] == x):.3f}   "
                for x in alphas))
    print(f"\nwrote {a.out}/pe.csv, pe_folds.csv, fig_pe.png")


if __name__ == "__main__":  # required on Windows for multiprocessing
    main()
