"""Turns a solved mask into a clip and a still. Every frame is propagated by shero.

    python tools/film.py out/trio.holo out/trio.mp4
    python tools/film.py out/flap.holo out/flap.mp4 --flip 3
"""
import argparse
import struct
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "build" / "shero.exe"
if not EXE.exists():
    EXE = ROOT / "build" / "shero"
W, H, FPS = 1920, 1080, 60
SCREEN, MASK = 880, 440
SX, SY = W - SCREEN - 90, 50
MX, MY = 120, 50 + (SCREEN - MASK) // 2
TX0, TX1, TY = 120, W - 90, 985


def font(size):
    for f in ("segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def read_holo(path):
    b = Path(path).read_bytes()
    assert b[:8] == b"SHERO001", "not a shero file"
    n, levels, k = struct.unpack_from("<3i", b, 8)
    z = np.frombuffer(b, "<f8", k, 36)
    return n, z, np.frombuffer(b, "<f4", n * n, 36 + 16 * k).reshape(n, n)


def palette():
    a = np.arange(256) / 255.0
    rgb = np.stack([a**3, a**0.9, 0.55 * a**2 + 0.45 * a**3], 1)
    return (255 * rgb).astype(np.uint8)


def frames(holo, zs, size=1024):
    """Yields what the screen shows at each distance."""
    p = subprocess.Popen([str(EXE), "sweep", str(holo), "--size", str(size)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    import threading

    def feed():
        p.stdin.write(("\n".join(f"{z:.6f}" for z in zs) + "\n").encode())
        p.stdin.close()

    threading.Thread(target=feed, daemon=True).start()
    for _ in zs:
        b = p.stdout.read(size * size)
        assert len(b) == size * size, "shero stopped early"
        yield np.frombuffer(b, np.uint8).reshape(size, size)
    p.wait()


def path_between(stops, hold, move):
    """Rest on each picture, glide to the next, and come home at the end."""
    out = []
    order = list(stops) + [stops[0]]
    for a, b in zip(order, order[1:]):
        out += [a] * int(hold * FPS)
        m = int(move * FPS * (1.35 if abs(b - a) > 1.5 * abs(stops[1] - stops[0]) else 1))
        t = (np.arange(m) + 1) / m
        out += list(a + (b - a) * (t * t * (3 - 2 * t)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("holo")
    ap.add_argument("out")
    ap.add_argument("--flip", type=int, default=0, metavar="TIMES", help="step quickly through the planes and back, like a flip book")
    ap.add_argument("--hold", type=float, default=1.1)
    ap.add_argument("--move", type=float, default=1.9)
    a = ap.parse_args()

    n, z, phi = read_holo(a.holo)
    stops = sorted(z)
    if a.flip:
        zs = []
        there_and_back = stops + stops[-2:0:-1]
        for u, v in zip(there_and_back, there_and_back[1:] + stops[:1]):
            t = np.arange(1, 6) / 5
            zs += [u] * 6 + list(u + (v - u) * t * t * (3 - 2 * t))
        zs = zs * a.flip + [stops[0]] * 30
    else:
        zs = path_between(stops, a.hold, a.move)

    pal = palette()
    turns = phi / (2 * np.pi)
    grey = (255 * (turns - np.floor(turns))).astype(np.uint8)
    base = Image.new("RGB", (W, H))
    base.paste(Image.fromarray(grey[:: n // 512, :: n // 512]).resize((MASK, MASK), Image.NEAREST).convert("RGB"), (MX, MY))
    d = ImageDraw.Draw(base)
    small, big = font(28), font(34)
    d.text((MX + MASK / 2, MY + MASK + 34), "the mask. it never changes", font=small, fill=(190, 190, 190), anchor="mm")
    d.line((TX0, TY, TX1, TY), fill=(80, 80, 80), width=3)
    where = lambda v: TX0 + (v - stops[0]) / (stops[-1] - stops[0]) * (TX1 - TX0)
    for s in stops:
        d.line((where(s), TY - 9, where(s), TY + 9), fill=(120, 120, 120), width=3)
    base = np.asarray(base)

    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(a.out)],
        stdin=subprocess.PIPE)
    for v, px in zip(zs, frames(a.holo, zs)):
        f = base.copy()
        shot = np.asarray(Image.fromarray(px).resize((SCREEN, SCREEN), Image.BOX))
        f[SY : SY + SCREEN, SX : SX + SCREEN] = pal[shot]
        im = Image.fromarray(f)
        d = ImageDraw.Draw(im)
        x = where(v)
        d.ellipse((x - 13, TY - 13, x + 13, TY + 13), fill=(255, 255, 255))
        d.text((min(max(x, TX0 + 120), TX1 - 120), TY + 46), f"screen at {v:.1f} mm", font=big, fill=(255, 255, 255), anchor="mm")
        ff.stdin.write(im.tobytes())
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")

    # A still: the mask, and up to four of the pictures it holds.
    pick = [stops[round(i)] for i in np.linspace(0, len(stops) - 1, min(4, len(stops)))]
    c = 620
    sheet = Image.new("RGB", (c * (len(pick) + 1) + 40 * (len(pick) + 2), c + 150))
    d = ImageDraw.Draw(sheet)
    tiles = [(Image.fromarray(grey[:: n // 512, :: n // 512]).resize((c, c), Image.NEAREST).convert("RGB"), "one mask")]
    for v, px in zip(pick, frames(a.holo, pick)):
        tiles.append((Image.fromarray(pal[np.asarray(Image.fromarray(px).resize((c, c), Image.BOX))]), f"{v:.0f} mm away"))
    for i, (im, label) in enumerate(tiles):
        x = 40 + i * (c + 40)
        sheet.paste(im, (x, 40))
        d.text((x + c / 2, c + 92), label, font=big, fill=(230, 230, 230), anchor="mm")
    sheet.save(Path(a.out).with_suffix(".png"))
    print(f"{len(zs)} frames, {len(zs) / FPS:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
