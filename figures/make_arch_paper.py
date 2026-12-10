"""Single combined architecture figure (sender and receiver in one diagram)
for a two-column IEEE paper. Compact architecture figure for a two-column IEEE paper (figure*, full text width).
Canvas 1400 px wide -> ~0.37 scale at 516 pt, so 21 px titles print at ~7.8 pt."""
W = 1420
STY = {"crypto": ("#eef3fb", "#2a78d6", 1.6), "coding": ("#ecf7f1", "#1baf7a", 1.6),
       "io": ("#f3f2ef", "#8a8984", 1.6), "contrib": ("#fdeee3", "#eb6834", 3.0)}
BW, BH = 190, 74
out = []


def box(x, y, title, sub, kind, w=BW):
    f, s, sw = STY[kind]
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{BH}" rx="9" fill="{f}" stroke="{s}" stroke-width="{sw}"/>')
    out.append(f'<text x="{x+w/2}" y="{y+32}" class="t">{title}</text>')
    out.append(f'<text x="{x+w/2}" y="{y+56}" class="s">{sub}</text>')


def pill(x, y, label, w=150, h=BH):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h/2}" fill="#fff" stroke="#0b0b0b" stroke-width="1.6"/>')
    out.append(f'<text x="{x+w/2}" y="{y+h/2+7}" class="t">{label}</text>')


def path(pts, dashed=False):
    d = "M" + " L".join(f"{a},{b}" for a, b in pts)
    dash = ' stroke-dasharray="7 6"' if dashed else ""
    out.append(f'<path d="{d}" fill="none" stroke="#3d3c39" stroke-width="2"{dash} marker-end="url(#ah)"/>')


def lab(x, y, s, anchor="middle", cls="l"):
    out.append(f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{s}</text>')


c = [20, 200, 410, 620, 830, 1040]      # columns: inputs, then 5 box columns
OUTX = 1254
mid = lambda i: c[i] + BW / 2

# ---------------- sender (top three rows) ----------------
A, K, V, R = 22, 150, 292, 530
BUS = 478                                # shared-passphrase line to the receiver
pill(c[0], A, "Secret file")
box(c[2], A, "Encrypt", "zlib + AES-256-GCM", "crypto")
path([(c[0] + 150, A + 37), (c[2] - 3, A + 37)])

pill(c[0], K, "Passphrase")
box(c[2], K, "Key derivation", "scrypt + HKDF-SHA256", "crypto")
box(650, K, "Header (28 B)", "salt ‖ len ‖ K, masked", "crypto", w=180)
path([(c[0] + 150, K + 37), (c[2] - 3, K + 37)])
path([(mid(2), K), (mid(2), A + BH + 3)]); lab(mid(2) - 10, K - 22, "AES key", "end")
path([(c[2] + BW, K + 37), (647, K + 37)]); lab(625, K - 8, "locator key")

pill(c[0], V, "Cover video")
box(c[1], V, "Decode luma Y", "ffmpeg, yuv420p", "io")
box(c[2], V, "Cost map ρ", "Eq. (3)", "contrib")
box(c[3], V, "Permute", "key-seeded order", "coding")
box(c[4], V, "STC encoder", "h = 10, ±1 changes", "coding")
box(c[5], V, "Write FFV1", "lossless", "io")
pill(OUTX, V, "Stego video", w=140)
path([(c[0] + 150, V + 37), (c[1] - 3, V + 37)])
for i in range(1, 5):
    path([(c[i] + BW, V + 37), (c[i + 1] - 3, V + 37)])
path([(c[5] + BW, V + 37), (OUTX - 3, V + 37)])
path([(c[2] + BW, A + 37), (975, A + 37), (975, V - 3)])
lab(800, A + 27, "packet: nonce ‖ ciphertext ‖ tag")
lab(985, V - 30, "frames 1…K", "start")
path([(830, K + 37), (890, K + 37), (890, V - 3)])
lab(880, V - 30, "frame 0", "end")
path([(mid(2), K + BH), (mid(2), V - 42), (mid(3), V - 42), (mid(3), V - 3)])
lab((mid(2) + mid(3)) / 2, V - 50, "path seed")
path([(mid(1), V + BH), (mid(1), V + 104), (mid(5), V + 104), (mid(5), V + BH + 3)], dashed=True)
lab((mid(1) + mid(5)) / 2, V + 128, "chroma and audio copied unchanged", cls="s2")

# ---------------- receiver (bottom row, right to left) ----------------
# stego video travels to the receiver as a file
path([(OUTX + 70, V + BH), (OUTX + 70, R + 37), (c[5] + BW + 3, R + 37)])
lab(OUTX + 80, (V + BH + R + 37) / 2 + 6, "lossless", "start", "s2")
lab(OUTX + 80, (V + BH + R + 37) / 2 + 26, "transfer", "start", "s2")
box(c[5], R, "Read header", "frame 0, locator key", "crypto")
box(c[4], R, "Derive keys", "salt → AES key, seed", "crypto")
box(c[3], R, "Permute", "same order", "coding")
box(c[2], R, "STC syndrome", "m = Hy, no costs", "coding")
box(c[1], R, "Decrypt + verify", "AES-256-GCM", "crypto")
for i in range(5, 1, -1):
    path([(c[i], R + 37), (c[i - 1] + BW + 3, R + 37)])
# same passphrase feeds the receiver
path([(c[0], K + 37), (4, K + 37), (4, BUS), (mid(4), BUS), (mid(4), R - 3)], dashed=True)
path([(mid(4), BUS), (mid(5), BUS), (mid(5), R - 3)], dashed=True)
lab(30, BUS - 8, "same passphrase at the receiver", "start", "s2")
pill(c[0], R - 14, "Secret file", w=140, h=46)
pill(c[0], R + 42, "Rejected", w=140, h=46)
path([(c[1], R + 37), (180, R + 37), (180, R + 9), (163, R + 9)])
path([(180, R + 37), (180, R + 65), (163, R + 65)])

# ---------------- legend ----------------
LY = R + BH + 46
for i, (k, name) in enumerate([("contrib", "proposed cost"), ("crypto", "cryptography"),
                               ("coding", "STC embedding"), ("io", "video I/O")]):
    f, s, sw = STY[k]
    x = 200 + i * 250
    out.append(f'<rect x="{x}" y="{LY}" width="30" height="20" rx="4" fill="{f}" stroke="{s}" stroke-width="{sw}"/>')
    lab(x + 42, LY + 16, name, "start", "s2")
H = LY + 34

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="-12 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">
<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 z" fill="#3d3c39"/></marker>
<style>.t{{font-size:21px;font-weight:700;fill:#0b0b0b;text-anchor:middle}}
.s{{font-size:17px;fill:#3d3c39;text-anchor:middle}} .s2{{font-size:17px;fill:#3d3c39}}
.l{{font-size:17px;fill:#0b0b0b}} .h{{font-size:21px;font-weight:700;fill:#0b0b0b}}</style></defs>
<rect x="-12" width="{W}" height="{H}" fill="#fff"/>
{chr(10).join(out)}
</svg>'''
import sys
open(sys.argv[1] if len(sys.argv) > 1 else "architecture_paper.svg", "w").write(svg)
