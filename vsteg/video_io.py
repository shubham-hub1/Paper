"""Video I/O via ffmpeg pipes (raw yuv420p in, lossless FFV1 out).

STC extraction needs the exact stego samples, so the stego video MUST be stored losslessly.
FFV1 (level 3, intra-only) in Matroska is used; any lossy re-encode destroys the payload
(GCM then reports an authentication failure instead of returning corrupted data).

Two interfaces:
* read_video / write_video  - whole clip in memory (tests, experiments on short clips)
* FrameReader / FrameWriter - one frame at a time (real videos of any length)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np

# On Windows, keep ffmpeg from opening a console window when called from the GUI.
_NOWIN = {"creationflags": 0x08000000} if os.name == "nt" else {}


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: str
    frames: int
    has_audio: bool

    @property
    def fps_float(self) -> float:
        a, _, b = self.fps.partition("/")
        try:
            return float(a) / float(b or 1)
        except (ValueError, ZeroDivisionError):
            return 0.0

    @property
    def duration_s(self) -> float:
        f = self.fps_float
        return self.frames / f if f else 0.0


@dataclass
class Video:
    Y: np.ndarray  # (F, H, W) uint8
    U: np.ndarray  # (F, ceil(H/2), ceil(W/2))
    V: np.ndarray
    fps: str
    has_audio: bool


def _run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, **_NOWIN, **kw)


def probe(path: str, count_frames: bool = True) -> VideoInfo:
    """Resolution, frame rate, audio flag and the exact number of frames.
    Frames are counted from packets (fast: no decoding) when the container lacks nb_frames."""
    out = _run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", path],
               text=True).stdout
    streams = json.loads(out)["streams"]
    v = next(s for s in streams if s["codec_type"] == "video")
    frames = int(v.get("nb_frames") or 0)
    if count_frames and frames <= 0:
        out = _run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                    "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path],
                   text=True).stdout.strip().split(",")[0]
        frames = int(out) if out.isdigit() else 0
    return VideoInfo(int(v["width"]), int(v["height"]), v.get("r_frame_rate", "25/1"), frames,
                     any(s["codec_type"] == "audio" for s in streams))


def _sizes(W, H):
    cw, ch = (W + 1) // 2, (H + 1) // 2
    return cw, ch, W * H + 2 * cw * ch


class FrameReader:
    """Iterate (Y, U, V) frames of a video without loading it all into memory."""

    def __init__(self, path: str, info: VideoInfo | None = None):
        self.info = info or probe(path, count_frames=False)
        W, H = self.info.width, self.info.height
        self.cw, self.ch, self.fsz = _sizes(W, H)
        self.proc = subprocess.Popen(
            # fps_mode passthrough: hand over exactly the decoded frames. Without it ffmpeg may
            # duplicate or drop frames to match timestamps (e.g. when an audio track starts
            # earlier), which would shift the payload frames and break extraction.
            ["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
             "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            bufsize=self.fsz, **_NOWIN)

    def read(self):
        """Next frame as (Y, U, V), or None at the end."""
        buf = self.proc.stdout.read(self.fsz)
        if len(buf) < self.fsz:
            return None
        W, H = self.info.width, self.info.height
        a = np.frombuffer(buf, dtype=np.uint8)
        Y = a[:W * H].reshape(H, W).copy()
        U = a[W * H:W * H + self.cw * self.ch].reshape(self.ch, self.cw).copy()
        V = a[W * H + self.cw * self.ch:].reshape(self.ch, self.cw).copy()
        return Y, U, V

    def close(self):
        try:
            self.proc.stdout.close()
        except OSError:
            pass
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FrameWriter:
    """Write (Y, U, V) frames to a lossless FFV1 .mkv, copying audio from `audio_src`."""

    def __init__(self, path: str, info: VideoInfo, audio_src: str | None = None):
        W, H = info.width, info.height
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p",
               "-s", f"{W}x{H}", "-r", info.fps, "-i", "-"]
        if audio_src and info.has_audio:
            cmd += ["-i", audio_src, "-map", "0:v", "-map", "1:a?", "-c:a", "copy"]
        cmd += ["-c:v", "ffv1", "-level", "3", "-g", "1", "-slicecrc", "1", "-f", "matroska", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, **_NOWIN)

    def write(self, Y, U, V):
        self.proc.stdin.write(Y.tobytes())
        self.proc.stdin.write(U.tobytes())
        self.proc.stdin.write(V.tobytes())

    def close(self):
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed while writing the stego video: {err.strip()}")

    def abort(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        self.proc.kill()
        self.proc.wait()


# ---------------------------------------------------------------- whole-clip helpers

def read_video(path: str, max_frames: int | None = None) -> Video:
    info = probe(path, count_frames=False)
    frames = []
    with FrameReader(path, info) as r:
        while max_frames is None or len(frames) < max_frames:
            f = r.read()
            if f is None:
                break
            frames.append(f)
    if not frames:
        raise ValueError("no frames decoded")
    Y, U, V = (np.stack(c) for c in zip(*frames))
    return Video(Y, U, V, info.fps, info.has_audio)


def write_video(path: str, vid: Video, audio_src: str | None = None) -> None:
    F, H, W = vid.Y.shape
    w = FrameWriter(path, VideoInfo(W, H, vid.fps, F, vid.has_audio), audio_src)
    try:
        for t in range(F):
            w.write(vid.Y[t], vid.U[t], vid.V[t])
    except BaseException:
        w.abort()
        raise
    w.close()
