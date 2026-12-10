"""VSteg desktop app (Tkinter, included with Python on Windows).

Run with:  python -m vsteg gui      (or double-click VSteg.bat on Windows)

Hide tab    : pick a cover video -> see how much each security level can hold; pick a file ->
              see whether it fits (after compression); set a password; hide.
Extract tab : pick a stego video, enter the password, get the file back (authenticated).
Long jobs run in a background thread; the window stays responsive and can cancel them.
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import LEVELS, __version__, core, crypto, video_io
from .crypto import AuthError

VIDEO_TYPES = [("Video files", "*.mp4 *.mkv *.avi *.mov *.webm *.y4m *.m4v *.wmv *.flv"),
               ("All files", "*.*")]
METHODS = [  # (label, cost mode, gamma)
    ("Proposed: texture + motion + static penalty", "adaptive", 10.0),
    ("Texture + motion (no static penalty)", "adaptive", 0.0),
    ("HILL: texture only", "hill", 0.0),
    ("WOW: texture only (standard baseline)", "wow", 0.0),
    ("S-UNIWARD: texture only (standard baseline)", "suniward", 0.0),
    ("Uniform: not adaptive (for comparison)", "uniform", 0.0),
]
SPEEDS = [("Best security (h = 10)", 10), ("Faster, ~3x (h = 7)", 7)]
GOOD, BAD, MUTED = "#1a7f37", "#c62828", "#5f6368"


def human(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def duration(sec: float) -> str:
    if sec < 60:
        return "under a minute"
    m = round(sec / 60)
    return f"about {m} minute{'s' if m != 1 else ''}" if m < 90 else f"about {sec / 3600:.1f} hours"


def open_folder(path: str):
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except OSError:
        pass


class Worker:
    """Runs one job in a thread; reports progress, result or error through a queue."""

    def __init__(self, root, on_progress, on_done):
        self.root, self.on_progress, self.on_done = root, on_progress, on_done
        self.q: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.thread = None

    @property
    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, fn):
        self.cancel.clear()

        def run():
            try:
                self.q.put(("done", fn(lambda f, m: self.q.put(("progress", (f, m))), self.cancel)))
            except BaseException as e:  # noqa: BLE001 - reported to the user
                self.q.put(("error", e))

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        self._poll()

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "progress":
                    self.on_progress(*val)
                else:
                    self.on_done(kind, val)
                    return
        except queue.Empty:
            pass
        self.root.after(80, self._poll)


class Section(ttk.LabelFrame):
    def __init__(self, parent, title):
        super().__init__(parent, text=f"  {title}  ", padding=(12, 6, 12, 10))
        self.columnconfigure(1, weight=1)


class HideTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=14)
        self.app = app
        self.info = None          # VideoInfo of the cover
        self.data = None          # secret file bytes
        self.packet_len = None    # exact packet size after compression + encryption
        self.columnconfigure(0, weight=1)
        self.level = tk.IntVar(value=1)
        self.method = tk.StringVar(value=METHODS[0][0])
        self.speed = tk.StringVar(value=SPEEDS[0][0])
        self._build()
        self.worker = Worker(app.root, self._progress, self._finished)

    # ------------------------------------------------------------------ layout
    def _build(self):
        r = 0
        s = Section(self, "1. Cover video")
        s.grid(row=r, column=0, sticky="ew", pady=(0, 8)); r += 1
        self.cover = tk.StringVar()
        ttk.Entry(s, textvariable=self.cover, state="readonly").grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Button(s, text="Browse...", command=self.pick_cover).grid(row=0, column=2, padx=(8, 0))
        self.cover_info = ttk.Label(s, text="Choose the video that will carry the hidden file.",
                                    foreground=MUTED)
        self.cover_info.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))
        s.columnconfigure(0, weight=1)

        s = Section(self, "2. Security level and allowed capacity")
        s.grid(row=r, column=0, sticky="ew", pady=(0, 8)); r += 1
        for c, h in enumerate(["Level", "Bits / pixel", "Largest file", "Your file", ""]):
            ttk.Label(s, text=h, style="Head.TLabel").grid(row=0, column=c, sticky="w", padx=(0, 14), pady=(0, 4))
        self.cap_labels, self.fit_labels = [], []
        for i, (alpha, name, advice) in enumerate(LEVELS):
            ttk.Radiobutton(s, text=name, value=i, variable=self.level,
                            command=self.refresh).grid(row=i + 1, column=0, sticky="w", padx=(0, 14))
            ttk.Label(s, text=f"{alpha}").grid(row=i + 1, column=1, sticky="w")
            cap = ttk.Label(s, text="-", style="Num.TLabel")
            cap.grid(row=i + 1, column=2, sticky="w", padx=(0, 14))
            fit = ttk.Label(s, text="")
            fit.grid(row=i + 1, column=3, sticky="w", padx=(0, 14))
            ttk.Label(s, text=advice, foreground=MUTED).grid(row=i + 1, column=4, sticky="w")
            self.cap_labels.append(cap)
            self.fit_labels.append(fit)
        s.columnconfigure(4, weight=1)
        self.capacity_big = ttk.Label(s, text="Allowed capacity: choose a cover video", style="Big.TLabel")
        self.capacity_big.grid(row=6, column=0, columnspan=5, sticky="w", pady=(10, 0))

        s = Section(self, "3. File to hide")
        s.grid(row=r, column=0, sticky="ew", pady=(0, 8)); r += 1
        self.secret = tk.StringVar()
        ttk.Entry(s, textvariable=self.secret, state="readonly").grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Button(s, text="Browse...", command=self.pick_secret).grid(row=0, column=2, padx=(8, 0))
        s.columnconfigure(0, weight=1)
        self.secret_info = ttk.Label(s, text="Any file type: documents, images, archives, audio...",
                                     foreground=MUTED)
        self.secret_info.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 2))
        self.usage = ttk.Progressbar(s, maximum=100, mode="determinate")
        self.usage.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(2, 2))
        self.fit_msg = ttk.Label(s, text="", wraplength=640)
        self.fit_msg.grid(row=3, column=0, columnspan=3, sticky="w")

        s = Section(self, "4. Password")
        s.grid(row=r, column=0, sticky="ew", pady=(0, 8)); r += 1
        self.pw1, self.pw2 = tk.StringVar(), tk.StringVar()
        ttk.Label(s, text="Password").grid(row=0, column=0, sticky="w")
        self.e1 = ttk.Entry(s, textvariable=self.pw1, show="•")
        self.e1.grid(row=0, column=1, sticky="ew", padx=(10, 0))
        ttk.Label(s, text="Repeat").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.e2 = ttk.Entry(s, textvariable=self.pw2, show="•")
        self.e2.grid(row=1, column=1, sticky="ew", padx=(10, 0), pady=(6, 0))
        self.show = tk.BooleanVar()
        ttk.Checkbutton(s, text="Show", variable=self.show, command=self._toggle_show).grid(row=0, column=2, padx=(8, 0))
        self.pw_msg = ttk.Label(s, text="The receiver needs this exact password. It cannot be recovered.",
                                foreground=MUTED)
        self.pw_msg.grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))
        for v in (self.pw1, self.pw2):
            v.trace_add("write", lambda *_: self._check_pw())

        s = Section(self, "5. Save as")
        s.grid(row=r, column=0, sticky="ew", pady=(0, 8)); r += 1
        self.out = tk.StringVar()
        ttk.Entry(s, textvariable=self.out).grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Button(s, text="Save as...", command=self.pick_out).grid(row=0, column=2, padx=(8, 0))
        s.columnconfigure(0, weight=1)
        self.adv_btn = ttk.Button(s, text="Advanced options  ▸", command=self._toggle_adv, style="Link.TButton")
        self.adv_btn.grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.adv = ttk.Frame(s)
        ttk.Label(self.adv, text="Method").grid(row=0, column=0, sticky="w")
        ttk.Combobox(self.adv, textvariable=self.method, values=[m[0] for m in METHODS],
                     state="readonly", width=44).grid(row=0, column=1, sticky="w", padx=(10, 0))
        ttk.Label(self.adv, text="Speed").grid(row=1, column=0, sticky="w", pady=(6, 0))
        sp = ttk.Combobox(self.adv, textvariable=self.speed, values=[x[0] for x in SPEEDS],
                          state="readonly", width=44)
        sp.grid(row=1, column=1, sticky="w", padx=(10, 0), pady=(6, 0))
        sp.bind("<<ComboboxSelected>>", lambda *_: self.refresh())

        bar = ttk.Frame(self)
        bar.grid(row=r, column=0, sticky="ew", pady=(4, 0)); r += 1
        bar.columnconfigure(0, weight=1)
        self.prog = ttk.Progressbar(bar, maximum=1000, style="Job.Horizontal.TProgressbar")
        self.prog.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.go = ttk.Button(bar, text="Hide file", style="Accent.TButton", command=self.start)
        self.go.grid(row=0, column=1)
        self.stop = ttk.Button(bar, text="Cancel", command=lambda: self.worker.cancel.set(), state="disabled")
        self.stop.grid(row=0, column=2, padx=(8, 0))
        self.status = ttk.Label(self, text="", foreground=MUTED, wraplength=700)
        self.status.grid(row=r, column=0, sticky="w", pady=(6, 0))

    def _toggle_show(self):
        ch = "" if self.show.get() else "•"
        self.e1.configure(show=ch)
        self.e2.configure(show=ch)

    def _toggle_adv(self):
        if self.adv.winfo_ismapped():
            self.adv.grid_remove()
            self.adv_btn.configure(text="Advanced options  ▸")
        else:
            self.adv.grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))
            self.adv_btn.configure(text="Advanced options  ▾")

    def _check_pw(self):
        a, b = self.pw1.get(), self.pw2.get()
        if not a:
            self.pw_msg.configure(text="The receiver needs this exact password. It cannot be recovered.",
                                  foreground=MUTED)
        elif b and a != b:
            self.pw_msg.configure(text="The passwords do not match.", foreground=BAD)
        elif len(a) < 10:
            self.pw_msg.configure(text="Weak: use at least 10 characters, ideally a few unrelated words.",
                                  foreground=BAD if len(a) < 6 else "#b26a00")
        else:
            self.pw_msg.configure(text="Strong enough." if a == b else "Now repeat it below.",
                                  foreground=GOOD if a == b else MUTED)

    # ------------------------------------------------------------------ choices
    def pick_cover(self):
        p = filedialog.askopenfilename(title="Choose the cover video", filetypes=VIDEO_TYPES)
        if p:
            self.load_cover(p)

    def load_cover(self, p):
        self.cover.set(p)
        self.cover_info.configure(text="Reading video...", foreground=MUTED)
        self.app.root.update_idletasks()
        try:
            self.info = video_io.probe(p)
            if self.info.frames < 2:
                raise ValueError("the video has fewer than 2 frames")
            if self.info.width * self.info.height < core.HEADER_COVER:
                raise ValueError("the video resolution is too small")
        except Exception as e:  # noqa: BLE001
            self.info = None
            self.cover_info.configure(text=f"Cannot use this video: {e}", foreground=BAD)
            self.refresh()
            return
        i = self.info
        self.cover_info.configure(
            text=f"{i.width} × {i.height}   ·   {i.frames} frames   ·   {i.duration_s:.1f} s at "
                 f"{i.fps_float:.3g} fps   ·   {'with audio' if i.has_audio else 'no audio'}",
            foreground="")
        stem, _ = os.path.splitext(p)
        self.out.set(stem + "_stego.mkv")
        self.refresh()

    def pick_secret(self):
        p = filedialog.askopenfilename(title="Choose the file to hide")
        if p:
            self.load_secret(p)

    def load_secret(self, p):
        size = os.path.getsize(p)
        if size > 2 * 1024 ** 3:
            messagebox.showerror("File too large", "Files over 2 GB are not supported.")
            return
        self.secret.set(p)
        self.data, self.packet_len = None, None
        self.secret_info.configure(text=f"{os.path.basename(p)}  ·  {human(size)}  ·  calculating "
                                        f"size after compression...", foreground=MUTED)
        self.refresh()

        def work(_progress, _cancel):
            data = open(p, "rb").read()
            return data, crypto.packet_len_for(data, os.path.basename(p))

        def done(kind, res):
            if self.secret.get() != p:
                return  # the user picked another file meanwhile
            if kind != "done":
                self.secret_info.configure(text=f"Cannot read file: {res}", foreground=BAD)
                return
            self.data, self.packet_len = res
            comp = self.packet_len - core.OVERHEAD - len(os.path.basename(p).encode())
            note = (f"{human(comp)} after compression" if comp < len(self.data) * 0.97
                    else "already compressed, no further saving")
            self.secret_info.configure(text=f"{os.path.basename(p)}  ·  {human(len(self.data))}  ·  {note}",
                                       foreground="")
            self.refresh()

        # Tk is not thread-safe: the thread only computes; results come back through the
        # Worker's queue, which the main loop polls.
        Worker(self.app.root, lambda *_: None, done).start(work)

    def pick_out(self):
        p = filedialog.asksaveasfilename(title="Save the stego video as", defaultextension=".mkv",
                                         filetypes=[("Lossless Matroska video", "*.mkv")],
                                         initialfile=os.path.basename(self.out.get() or "stego.mkv"))
        if p:
            self.out.set(p)

    # ------------------------------------------------------------------ capacity
    def _speed_h(self):
        return dict(SPEEDS)[self.speed.get()]

    def refresh(self):
        i, lvl = self.info, self.level.get()
        name = os.path.basename(self.secret.get())
        for k, (alpha, _, _) in enumerate(LEVELS):
            if i is None:
                self.cap_labels[k].configure(text="-")
                self.fit_labels[k].configure(text="")
                continue
            cap = core.max_file_bytes(i.width, i.height, i.frames, alpha, name)
            self.cap_labels[k].configure(text=human(cap))
            if self.packet_len is not None:
                ok = self.packet_len <= core.max_packet_bytes(i.width, i.height, i.frames, alpha)
                self.fit_labels[k].configure(text="✓ fits" if ok else "✗ too big",
                                             foreground=GOOD if ok else BAD)
            else:
                self.fit_labels[k].configure(text="")
        if i is None:
            self.capacity_big.configure(text="Allowed capacity: choose a cover video")
            self.usage["value"] = 0
            self.fit_msg.configure(text="")
            return
        alpha, lname, _ = LEVELS[lvl]
        cap = core.max_file_bytes(i.width, i.height, i.frames, alpha, name)
        self.capacity_big.configure(text=f"Allowed capacity at “{lname}”:  {human(cap)}")
        if self.packet_len is None:
            self.usage["value"] = 0
            self.fit_msg.configure(text="")
            return
        maxp = core.max_packet_bytes(i.width, i.height, i.frames, alpha)
        frac = self.packet_len / maxp if maxp else 9
        self.usage["value"] = min(100, frac * 100)
        self.usage.configure(style="Good.Horizontal.TProgressbar" if frac <= 1 else "Bad.Horizontal.TProgressbar")
        if frac <= 1:
            K = core.frames_needed(self.packet_len, i.width * i.height, alpha)
            px = K * i.width * i.height
            sec = px * (6.0e-6 if self._speed_h() >= 10 else 1.8e-6) / min(4, os.cpu_count() or 1)
            raw = 1.5 * i.width * i.height * i.frames
            self.fit_msg.configure(
                text=f"✓ Fits: uses {frac:.0%} of the space ({K} of {i.frames - 1} frames). "
                     f"Estimated time: {duration(sec)}. The output is a lossless video of roughly "
                     f"{human(raw * 0.35)}–{human(raw * 0.7)}.", foreground=GOOD)
        else:
            better = [n for (a, n, _) in LEVELS
                      if self.packet_len <= core.max_packet_bytes(i.width, i.height, i.frames, a)]
            hint = (f"It fits at “{better[0]}” (less secure)." if better else
                    "Use a longer or higher-resolution video, or split/compress the file.")
            self.fit_msg.configure(text=f"✗ Too large for this level: needs {frac:.1f}× the space. {hint}",
                                   foreground=BAD)

    # ------------------------------------------------------------------ run
    def start(self):
        i = self.info
        if i is None:
            return messagebox.showwarning("Missing video", "Choose a cover video first.")
        if self.data is None:
            return messagebox.showwarning("Missing file", "Choose the file to hide (and wait until "
                                                          "its size has been calculated).")
        alpha, lname, _ = LEVELS[self.level.get()]
        if self.packet_len > core.max_packet_bytes(i.width, i.height, i.frames, alpha):
            return messagebox.showwarning("Too large", "The file does not fit at this security level.")
        if not self.pw1.get():
            return messagebox.showwarning("Missing password", "Enter a password.")
        if self.pw1.get() != self.pw2.get():
            return messagebox.showwarning("Passwords differ", "The two passwords do not match.")
        out = self.out.get().strip()
        if not out:
            return messagebox.showwarning("Missing output", "Choose where to save the stego video.")
        if os.path.abspath(out) == os.path.abspath(self.cover.get()):
            return messagebox.showwarning("Same file", "The output must be a different file.")
        if os.path.exists(out) and not messagebox.askyesno("Replace file?", f"{out}\nalready exists. Replace it?"):
            return
        m = next(x for x in METHODS if x[0] == self.method.get())
        cfg = core.EmbedConfig(alpha=alpha, mode=m[1], gamma=m[2], h=self._speed_h())
        cover, data, pw, name = self.cover.get(), self.data, self.pw1.get(), os.path.basename(self.secret.get())
        self._busy(True)
        self.worker.start(lambda prog, cancel: core.embed_video(
            cover, out, data, pw, name=name, cfg=cfg, info=i, progress=prog, cancel=cancel))

    def _busy(self, on):
        self.go.configure(state="disabled" if on else "normal")
        self.stop.configure(state="normal" if on else "disabled")
        self.app.set_busy(on)

    def _progress(self, frac, msg):
        self.prog["value"] = frac * 1000
        self.status.configure(text=msg, foreground=MUTED)

    def _finished(self, kind, val):
        self._busy(False)
        if kind == "done":
            st = val
            self.prog["value"] = 1000
            msg = (f"Done in {st.seconds:.0f} s. The file is hidden in {st.frames_used + 1} frames; "
                   f"{st.change_rate:.2%} of their pixels changed by 1 brightness level "
                   f"(PSNR {st.psnr:.1f} dB, invisible).")
            self.status.configure(text=msg, foreground=GOOD)
            if messagebox.askyesno("File hidden", msg + "\n\nKeep the output as it is: converting, "
                                   "trimming or uploading it to a site that compresses video destroys "
                                   "the hidden file.\n\nOpen the folder?"):
                open_folder(os.path.dirname(os.path.abspath(self.out.get())))
        elif isinstance(val, core.Cancelled):
            self.prog["value"] = 0
            self.status.configure(text="Cancelled. No output file was written.", foreground=MUTED)
        else:
            self.prog["value"] = 0
            self.status.configure(text=f"Failed: {val}", foreground=BAD)
            messagebox.showerror("Could not hide the file", str(val))


class ExtractTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=14)
        self.app = app
        self.columnconfigure(0, weight=1)
        self.result_dir = None
        r = 0
        s = Section(self, "1. Video with the hidden file")
        s.grid(row=r, column=0, sticky="ew", pady=(0, 8)); r += 1
        self.video = tk.StringVar()
        ttk.Entry(s, textvariable=self.video, state="readonly").grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Button(s, text="Browse...", command=self.pick_video).grid(row=0, column=2, padx=(8, 0))
        s.columnconfigure(0, weight=1)
        self.info = ttk.Label(s, text="Choose the .mkv video you received.", foreground=MUTED)
        self.info.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))

        s = Section(self, "2. Password")
        s.grid(row=r, column=0, sticky="ew", pady=(0, 8)); r += 1
        self.pw = tk.StringVar()
        self.e = ttk.Entry(s, textvariable=self.pw, show="•")
        self.e.grid(row=0, column=0, columnspan=2, sticky="ew")
        s.columnconfigure(0, weight=1)
        self.show = tk.BooleanVar()
        ttk.Checkbutton(s, text="Show", variable=self.show,
                        command=lambda: self.e.configure(show="" if self.show.get() else "•")
                        ).grid(row=0, column=2, padx=(8, 0))

        s = Section(self, "3. Save the recovered file in")
        s.grid(row=r, column=0, sticky="ew", pady=(0, 8)); r += 1
        self.folder = tk.StringVar()
        ttk.Entry(s, textvariable=self.folder).grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Button(s, text="Choose...", command=self.pick_folder).grid(row=0, column=2, padx=(8, 0))
        s.columnconfigure(0, weight=1)

        bar = ttk.Frame(self)
        bar.grid(row=r, column=0, sticky="ew", pady=(4, 0)); r += 1
        bar.columnconfigure(0, weight=1)
        self.prog = ttk.Progressbar(bar, maximum=1000, style="Job.Horizontal.TProgressbar")
        self.prog.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.go = ttk.Button(bar, text="Extract file", style="Accent.TButton", command=self.start)
        self.go.grid(row=0, column=1)
        self.stop = ttk.Button(bar, text="Cancel", command=lambda: self.worker.cancel.set(), state="disabled")
        self.stop.grid(row=0, column=2, padx=(8, 0))
        self.status = ttk.Label(self, text="", wraplength=700)
        self.status.grid(row=r, column=0, sticky="w", pady=(10, 0)); r += 1
        self.open_btn = ttk.Button(self, text="Open folder", command=lambda: open_folder(self.result_dir))
        self.worker = Worker(app.root, self._progress, self._finished)

    def pick_video(self):
        p = filedialog.askopenfilename(title="Choose the video with the hidden file",
                                       filetypes=[("Stego video", "*.mkv"), *VIDEO_TYPES])
        if p:
            self.load_video(p)

    def load_video(self, p):
        self.video.set(p)
        if not self.folder.get():
            self.folder.set(os.path.dirname(p))
        try:
            i = video_io.probe(p, count_frames=False)
            self.info.configure(text=f"{i.width} × {i.height}   ·   {os.path.splitext(p)[1].lower()} file",
                                foreground="")
        except Exception as e:  # noqa: BLE001
            self.info.configure(text=f"Cannot read this video: {e}", foreground=BAD)

    def pick_folder(self):
        p = filedialog.askdirectory(title="Save the recovered file in")
        if p:
            self.folder.set(p)

    def start(self):
        v, pw, folder = self.video.get(), self.pw.get(), self.folder.get().strip()
        if not v:
            return messagebox.showwarning("Missing video", "Choose the video first.")
        if not pw:
            return messagebox.showwarning("Missing password", "Enter the password.")
        if not folder or not os.path.isdir(folder):
            return messagebox.showwarning("Missing folder", "Choose an existing folder for the file.")
        self.open_btn.grid_remove()
        self.go.configure(state="disabled")
        self.stop.configure(state="normal")
        self.app.set_busy(True)
        self.worker.start(lambda prog, cancel: core.extract_video(v, pw, progress=prog, cancel=cancel))

    def _progress(self, frac, msg):
        self.prog["value"] = frac * 1000
        self.status.configure(text=msg, foreground=MUTED)

    def _finished(self, kind, val):
        self.go.configure(state="normal")
        self.stop.configure(state="disabled")
        self.app.set_busy(False)
        if kind == "done":
            data, name = val
            name = os.path.basename(name) or "recovered.bin"
            folder = self.folder.get()
            base, ext = os.path.splitext(name)
            path, n = os.path.join(folder, name), 1
            while os.path.exists(path):  # never overwrite an existing file
                path = os.path.join(folder, f"{base} ({n}){ext}")
                n += 1
            with open(path, "wb") as f:
                f.write(data)
            self.result_dir = folder
            self.prog["value"] = 1000
            self.status.configure(text=f"✓ Recovered {os.path.basename(path)} ({human(len(data))}). "
                                       f"Its integrity was verified: it is exactly the file that was hidden.",
                                  foreground=GOOD)
            self.open_btn.grid(row=6, column=0, sticky="w", pady=(8, 0))
        elif isinstance(val, core.Cancelled):
            self.prog["value"] = 0
            self.status.configure(text="Cancelled.", foreground=MUTED)
        else:
            self.prog["value"] = 0
            if isinstance(val, AuthError):
                msg = ("No hidden file could be recovered. Either the password is wrong, this video has "
                       "no hidden file, or the video was changed (converted, trimmed or re-compressed) "
                       "after the file was hidden.")
            else:
                msg = f"Failed: {val}"
            self.status.configure(text="✗ " + msg, foreground=BAD)


class App:
    def __init__(self, root):
        self.root = root
        root.title(f"VSteg {__version__}: hide files in videos")
        root.minsize(760, 640)
        self._style()
        head = ttk.Frame(root, padding=(16, 12, 16, 0))
        head.pack(fill="x")
        ttk.Label(head, text="VSteg", style="Title.TLabel").pack(side="left")
        ttk.Label(head, text="   Content-adaptive video steganography · STC · AES-256-GCM",
                  foreground=MUTED).pack(side="left", pady=(6, 0))
        self.nb = ttk.Notebook(root)
        self.nb.pack(fill="both", expand=True, padx=12, pady=10)
        self.hide = HideTab(self.nb, self)
        self.extract = ExtractTab(self.nb, self)
        self.nb.add(self.hide, text="  Hide a file  ")
        self.nb.add(self.extract, text="  Extract a file  ")
        self.nb.add(self._about(), text="  About  ")
        self.busy = False
        root.protocol("WM_DELETE_WINDOW", self.close)
        if not video_io.ffmpeg_available():
            root.after(300, lambda: messagebox.showerror(
                "ffmpeg not found", "VSteg needs ffmpeg and ffprobe.\n\nInstall ffmpeg (on Windows: the "
                "'full' build from gyan.dev), add its bin folder to PATH, and restart VSteg."))

    def _style(self):
        st = ttk.Style(self.root)
        if sys.platform.startswith("win") and "vista" in st.theme_names():
            st.theme_use("vista")
        elif "clam" in st.theme_names():
            st.theme_use("clam")
        base = ("Segoe UI", 10) if sys.platform.startswith("win") else ("DejaVu Sans", 10)
        # Fonts are set per ttk style only: a global "*Font" option would override them.
        st.configure(".", font=base)
        st.configure("Title.TLabel", font=(base[0], 18, "bold"))
        st.configure("Big.TLabel", font=(base[0], 12, "bold"))
        st.configure("Head.TLabel", font=(base[0], 9, "bold"), foreground=MUTED)
        st.configure("Num.TLabel", font=(base[0], 10, "bold"))
        st.configure("Accent.TButton", font=(base[0], 10, "bold"), padding=(14, 6))
        st.configure("Link.TButton", padding=(0, 2), relief="flat", borderwidth=0)
        st.configure("TLabelframe.Label", font=(base[0], 10, "bold"))
        for name, col in (("Good", GOOD), ("Bad", BAD), ("Job", "#2a78d6")):  # usage bar colours (native themes may ignore)
            st.configure(f"{name}.Horizontal.TProgressbar", background=col, troughcolor="#e6e6e6",
                         bordercolor="#c8c8c8", lightcolor=col, darkcolor=col)

    def _about(self):
        f = ttk.Frame(self.nb, padding=20)
        text = (
            "How it works\n\n"
            "1. Your file is compressed and encrypted with AES-256-GCM. Without the password it "
            "looks like random noise and cannot be read or changed unnoticed.\n\n"
            "2. Every pixel of the video gets a 'risk' score: busy textures and moving areas are safe; "
            "flat areas and still backgrounds are risky.\n\n"
            "3. Syndrome-Trellis Codes hide the encrypted data with the fewest, safest changes. Each "
            "change alters a pixel's brightness by only 1 of 255 levels, which is invisible.\n\n"
            "4. The result is saved as a lossless .mkv video. The receiver opens it in the Extract tab "
            "with the same password.\n\n"
            "Important\n\n"
            "• Keep the output file exactly as it is. Converting, trimming, editing or uploading it to "
            "a site that compresses video (YouTube, WhatsApp, Instagram...) destroys the hidden file. "
            "Send it as a file (cloud storage, USB drive, file transfer).\n"
            "• Lower security levels hold more data but are easier for detection software to spot, "
            "especially in calm videos. 'Recommended' is a good default; busy, moving videos hide best.\n"
            "• There is no password recovery.")
        lbl = ttk.Label(f, text=text, wraplength=680, justify="left")
        lbl.pack(anchor="w")
        return f

    def set_busy(self, on):
        self.busy = on

    def close(self):
        if self.busy and not messagebox.askyesno("Job running", "A job is still running. Cancel it and quit?"):
            return
        for w in (self.hide.worker, self.extract.worker):
            w.cancel.set()
        self.root.destroy()


def main():
    if sys.platform.startswith("win"):
        try:  # crisp text on high-DPI screens
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
