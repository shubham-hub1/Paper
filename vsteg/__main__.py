"""Command-line interface.

  python -m vsteg gui                                   # open the desktop app
  python -m vsteg capacity -i cover.mp4                 # how much fits, per security level
  python -m vsteg embed    -i cover.mp4 -o stego.mkv -f secret.pdf [--alpha 0.1]
  python -m vsteg extract  -i stego.mkv -d out_dir/

Passphrase: --passphrase, $VSTEG_PASSPHRASE, or an interactive prompt.
"""
from __future__ import annotations

import argparse
import getpass
import os
import sys

from . import LEVELS, core, video_io
from .crypto import AuthError


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _passphrase(args, confirm=False) -> str:
    p = args.passphrase or os.environ.get("VSTEG_PASSPHRASE")
    if p:
        return p
    p = getpass.getpass("Passphrase: ")
    if confirm and getpass.getpass("Repeat: ") != p:
        sys.exit("passphrases differ")
    return p


def _bar(frac, msg):
    n = int(frac * 30)
    sys.stderr.write(f"\r[{'#' * n}{'.' * (30 - n)}] {frac:4.0%}  {msg[:50]:<50}")
    sys.stderr.flush()


def cmd_capacity(a):
    info = video_io.probe(a.input)
    print(f"{info.width}x{info.height}, {info.frames} frames, {info.duration_s:.1f} s")
    print("Largest file you can hide (after compression):")
    for alpha, label, _ in LEVELS:
        cap = core.max_file_bytes(info.width, info.height, info.frames, alpha)
        print(f"  {label:<20} {alpha:>5} bpp   {human(cap):>10}")


def cmd_embed(a):
    data = open(a.file, "rb").read()
    cfg = core.EmbedConfig(a.alpha, a.mode, a.beta, a.gamma, a.h)
    st = core.embed_video(a.input, a.output, data, _passphrase(a, True),
                          name=os.path.basename(a.file), cfg=cfg, progress=_bar)
    sys.stderr.write("\n")
    print(f"hid {human(len(data))} in {st.frames_used + 1} frames | "
          f"{st.change_rate:.2%} of pixels changed by 1 | PSNR {st.psnr:.1f} dB | "
          f"{st.seconds:.1f} s")
    print(f"wrote {a.output} (lossless FFV1 - do not re-encode or upload it to a platform "
          f"that compresses video)")


def cmd_extract(a):
    try:
        data, name = core.extract_video(a.input, _passphrase(a), progress=_bar)
    except AuthError as e:
        sys.stderr.write("\n")
        sys.exit(f"extraction failed: {e}")
    sys.stderr.write("\n")
    os.makedirs(a.dir, exist_ok=True)
    out = os.path.join(a.dir, os.path.basename(name) or "payload.bin")
    open(out, "wb").write(data)
    print(f"recovered {human(len(data))} -> {out} (authenticated)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vsteg", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gui", help="open the desktop app")
    for name in ("embed", "extract", "capacity"):
        p = sub.add_parser(name)
        p.add_argument("-i", "--input", required=True)
        if name != "capacity":
            p.add_argument("-p", "--passphrase")
        if name == "embed":
            p.add_argument("-o", "--output", required=True)
            p.add_argument("-f", "--file", required=True)
            p.add_argument("--alpha", type=float, default=0.1, help="bits per luma pixel")
            p.add_argument("--mode", choices=["adaptive", "hill", "wow", "suniward", "uniform"], default="adaptive")
            p.add_argument("--beta", type=float, default=1.0, help="motion discount")
            p.add_argument("--gamma", type=float, default=10.0, help="static-pixel penalty")
            p.add_argument("--h", type=int, default=10, help="STC height: 10 best, 7 faster")
        if name == "extract":
            p.add_argument("-d", "--dir", default=".")
    a = ap.parse_args(argv)
    if not video_io.ffmpeg_available():
        sys.exit("ffmpeg/ffprobe not found. Install ffmpeg and add it to PATH.")
    if a.cmd == "gui":
        from .gui import main as gui_main
        return gui_main()
    {"embed": cmd_embed, "extract": cmd_extract, "capacity": cmd_capacity}[a.cmd](a)


if __name__ == "__main__":
    main()
