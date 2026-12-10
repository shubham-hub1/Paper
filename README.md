# VSteg — Content-Adaptive Video Steganography with STC and AES-256-GCM

Hide any file inside a video so that people cannot see it, detection software has a hard
time finding it, and nobody can read or alter it without the password.

* **Encryption:** AES-256-GCM; keys from one password via scrypt + HKDF.
* **Where to hide:** a content-adaptive cost (texture × motion × static penalty) scores every
  pixel; Syndrome-Trellis Codes hide the data with the fewest, safest ±1 changes.
* **Output:** a lossless FFV1 `.mkv`; audio is kept.
* **Use it three ways:** desktop app, command line, or Python library.

---

## 1. Install (Windows)

1. **Python 3.10+** from python.org. Tick *“Add python.exe to PATH”* during setup.
2. **ffmpeg:** download the *full* build from gyan.dev, extract it (e.g. to `C:\ffmpeg`), and
   add `C:\ffmpeg\bin` to PATH (*Edit the system environment variables → Path → New*).
3. Unzip this project and double-click **`INSTALL.bat`** (once).
4. Double-click **`VSteg.bat`** to open the app.

On macOS/Linux: `pip install -r requirements.txt`, install ffmpeg, then `python -m vsteg gui`.

## 2. Desktop app

**Hide a file**

1. Choose the cover video. The app shows its resolution, length and the **allowed capacity
   for each security level**.
2. Pick a security level (*Recommended* is a good default).
3. Choose the file to hide. The app compresses it, then shows whether it **fits**, how much of
   the space it uses, the estimated time, and the output size.
4. Enter a password twice, choose where to save, and click **Hide file**.

![Hide tab: capacity per security level and fit check](docs/gui_hide.png)

When a file is too big, every level shows whether it would fit, and the app says what to change:

![File too large](docs/gui_too_big.png)

**Extract a file:** choose the `.mkv`, enter the password, and click **Extract file**. The file
comes back byte-for-byte, and its integrity is verified. With a wrong password or a modified
video, nothing is returned.

| Security level | Bits / pixel | 10 s of 1080p holds | When to use |
|---|---|---|---|
| Maximum security | 0.05 | ~3.9 MB | calm, static videos; highest secrecy |
| **Recommended** | 0.1 | ~7.7 MB | default |
| Balanced | 0.2 | ~15 MB | busy, moving videos |
| High capacity | 0.4 | ~31 MB | easier for detectors to spot |

> **Keep the stego video exactly as it is.** Converting, trimming, editing, or uploading it to a
> site that compresses video (YouTube, WhatsApp, Instagram…) destroys the hidden file. Send
> it as a file (cloud storage, USB drive, file transfer). The lossless `.mkv` is much larger
> than a typical `.mp4`.

## 3. Command line

```bash
python -m vsteg capacity -i cover.mp4                       # capacity per security level
python -m vsteg embed    -i cover.mp4 -o stego.mkv -f secret.pdf [--alpha 0.1] [--h 7]
python -m vsteg extract  -i stego.mkv -d recovered/
python -m vsteg gui
```
Password: `-p`, the `VSTEG_PASSPHRASE` variable, or a prompt. Embed options:
`--mode adaptive|hill|wow|suniward|uniform`, `--beta` (motion discount, default 1), `--gamma` (static
penalty, default 10), and `--h` (STC height: 10 = best, 7 = ~3× faster). Extraction needs no
options, because the settings are stored in the hidden header.

## 4. Project layout

| Path | What it is |
|---|---|
| `vsteg/stc.py` | Syndrome-Trellis Codes: Viterbi encoder (numba, multi-threaded), syndrome decoder |
| `vsteg/crypto.py` | scrypt → HKDF key schedule, AES-256-GCM, 28-byte masked header |
| `vsteg/costs.py` | HILL texture cost × motion discount (β) × static penalty (γ); standard baselines WOW and S-UNIWARD |
| `vsteg/core.py` | Frame layout, group-wise embedding, capacity, streaming `embed_video` / `extract_video` |
| `vsteg/video_io.py` | ffmpeg pipes: frame-by-frame reading, lossless FFV1 writing, frame counting |
| `vsteg/gui.py` | Desktop app (Tkinter) |
| `vsteg/__main__.py` | Command line |
| `tests/` | 19 tests: STC, crypto, capacity limits, streaming, audio, cancellation |
| `eval.py` | Fidelity benchmark: PSNR, SSIM, VMAF, file size, flicker |
| `steg_detect.py` | Security benchmark: SPAM-1372 + FLD ensemble, clip split and leave-one-video-out |
| `figures/` | Architecture diagrams (screen and print versions) and the scripts that draw them |
| `results_*` | All experimental results (CSV) and figures |
| `paper/` | IEEE conference paper: LaTeX source, figures, compiled PDF |

## 5. How it works

```
secret file ─► zlib ─► AES-256-GCM ─────────────► packet bits
password ─► scrypt ─► HKDF ─► AES key, path seed        │
cover video ─► luma Y ─► cost ρ ─► key-seeded order ─► STC (Viterbi) ─► ±1 changes ─► FFV1
```
* **Frame 0** carries a 28-byte header (salt, payload size, frame count, STC height). It is
  masked to look random and located by a password-derived key.
* **Frames 1…K** carry the packet. K is the fewest frames that keep the payload at or below
  the chosen bits per pixel; the remaining frames are copied untouched.
* Frames are processed in groups of about 8 M pixels, each with its own key-derived order.
  Memory stays around 0.5 GB for any video length or resolution.
* The receiver needs only the password: STC extraction does not need the costs.
* GCM binds the header to the ciphertext, so any change or a wrong password is detected.
* The cost is `ρ = HILL × (1 + γ·e^(−T/τ)) / (1 + β·T/mean T)`, where T is local frame-to-frame
  activity. Textured, moving pixels are cheap; flat or static ones are expensive.

## 6. Research results (20 Xiph CIF sequences)

| at 0.1 bpp | Uniform | HILL | Proposed (γ = 10) |
|---|---|---|---|
| Detection error P_E, clip split (↑ = more secure) | 0.241 | 0.328 | **0.373** |
| Detection error P_E, static scenes, LOVO | 0.221 | 0.249 | **0.349** |
| Static-region flicker | 0.030 | 0.051 | **0.002** |
| Luma PSNR / SSIM / VMAF | 66.3 / 0.9999 / 99.19 | 64.9 / 0.9999 / 99.18 | 63.8 / 0.9999 / 99.17 |

The full tables and figures are in `results_*/` and `paper/`. To reproduce them:
`python eval.py --video videos/foreman_cif.y4m --frames 31` and
`python steg_detect.py --videos videos --clips-per-video 20`.

The experiments were run with format v1, which used one global embedding order instead of
per-group orders and a 27-byte header. The embedding statistics are equivalent, but v1 files
cannot be read by v0.2.

## 7. Comparison with standard methods

`steg_detect.py` and `eval.py` also run the standard adaptive-steganography costs, applied frame
by frame with the same STC, payload, videos and detector, which is the accepted way to compare:

* **HILL** (Li et al., ICIP 2014)
* **WOW** (Holub & Fridrich, WIFS 2012)
* **S-UNIWARD** (Holub, Fridrich & Denemark, EURASIP JIS 2014)

```bash
python steg_detect.py --videos videos --clips-per-video 20 --settings uniform,hill,wow,suniward,adaptive_g0,adaptive_g10
python eval.py --video videos/foreman_cif.y4m --frames 31 --modes wow,suniward
```
WOW and S-UNIWARD are reimplemented from the authors' published design (Daubechies-8 directional
filters; WOW with Hölder p = −1, S-UNIWARD with σ = 1). Published results from other video schemes
(compressed-domain, deep learning) are not directly comparable: they use different payload units,
domains and detectors.

### Ablation of β (motion discount)

On Windows, double-click **`RUN_BETA_SWEEP.bat`** (about 1–1.5 hours). It measures fidelity on 6 sequences
and detectability on 20 sequences for β ∈ {0, 0.5, 1, 2, 4} at γ = 10, and collects the results in
`SEND_TO_CLAUDE_BETA/`. The detection settings are `beta0_g10`, `beta0.5_g10`, `beta2_g10` and
`beta4_g10`; β = 1 is `adaptive_g10`.

## 8. Limitations

* The stego video must stay lossless (see the warning above). GCM detects damage but cannot
  repair it.
* Security was measured against a SPAM + ensemble detector. Stronger detectors (rich models,
  CNNs) will do better, so treat the numbers as upper bounds.
* Embedding is CPU-heavy: about 1–3 minutes per MB hidden at the best setting on a 4-core PC,
  and roughly 3× faster with `--h 7` or *Faster* in the app.
