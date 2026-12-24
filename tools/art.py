"""Draws the demo pictures: saturn, a butterfly, a name, and a flapping butterfly.

    python tools/art.py [--name cintu] [--frames 12]
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ART = Path(__file__).resolve().parent.parent / "art"
S = 1024   # output size
A = 3      # supersampling


def save(img, name):
    img.resize((S, S), Image.LANCZOS).save(ART / name)


def star(d, x, y, r, v=255):
    pts = []
    for i in range(8):
        a, q = i * np.pi / 4, r if i % 2 == 0 else r * 0.16
        pts.append((x + q * np.sin(a), y - q * np.cos(a)))
    d.polygon(pts, fill=v)


def saturn():
    n = S * 2
    y, x = np.mgrid[0:n, 0:n] / n * 2 - 1
    c, s = np.cos(-0.32), np.sin(-0.32)
    u, v = c * x - s * y, s * x + c * y          # tilted frame, rings along u
    R, open_ = 0.44, 0.27
    r2 = u * u + v * v
    ball = r2 < R * R
    z = np.sqrt(np.maximum(R * R - r2, 0)) / R
    lat = (v / R) * np.cos(0.27) + z * np.sin(0.27)
    bands = 0.80 + 0.13 * np.sin(17 * lat + 0.7) + 0.09 * np.sin(39 * lat)
    light = np.clip(0.72 * z - 0.50 * u / R - 0.42 * v / R, 0, 1) ** 0.7
    planet = np.clip(0.10 + 0.95 * bands * light, 0, 1)
    rho = np.hypot(u, v / open_)
    ring = np.zeros_like(rho)
    for a, b, g in ((0.555, 0.64, 0.42), (0.65, 0.775, 0.95), (0.805, 0.875, 0.7), (0.888, 0.905, 0.5)):
        ring = np.where((rho > a) & (rho < b), g * (0.88 + 0.12 * np.sin(rho * 260)), ring)
    front = v > 0
    # The planet's shadow falls across the far side of the rings.
    ring = np.where(~front & (np.abs(v / open_ * 0.35 + u - 0.12) < 0.30), ring * 0.25, ring)
    img = np.where(ball, planet, 0.0)
    img = np.where(ring > 0, np.where(ball & ~front, img, ring), img)
    out = Image.fromarray((255 * np.clip(img, 0, 1)).astype(np.uint8)).resize((S * A, S * A), Image.LANCZOS)
    d = ImageDraw.Draw(out)
    for x, y, r in ((0.13, 0.17, .034), (0.86, 0.80, .034), (0.80, 0.11, .02), (0.22, 0.86, .022), (0.50, 0.07, .012), (0.07, 0.55, .012), (0.93, 0.50, .012), (0.62, 0.92, .012)):
        star(d, x * S * A, y * S * A, r * S * A)
    save(out, "saturn.png")


def curve(p, n=60):
    """Closed Catmull-Rom curve through p."""
    p = np.asarray(p, float)
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = []
    for i in range(len(p)):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    return np.concatenate(out)


UPPER = [(0.02, 0.00), (0.10, -0.16), (0.30, -0.42), (0.58, -0.60), (0.80, -0.62), (0.82, -0.46), (0.72, -0.22), (0.56, -0.03), (0.30, 0.05)]
LOWER = [(0.02, 0.03), (0.30, 0.08), (0.52, 0.10), (0.60, 0.24), (0.52, 0.42), (0.40, 0.50), (0.35, 0.66), (0.28, 0.52), (0.16, 0.40), (0.06, 0.20)]


def butterfly(name, open_=1.0):
    n = S * A
    img = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(img)
    for side in (-1, 1):
        def T(q):
            q = np.asarray(q, float).reshape(-1, 2)
            lift = (1 - open_) * 0.16 * np.abs(q[:, 0])   # wing tips rise as they close
            x = 0.5 + side * 0.56 * open_ * q[:, 0]
            y = 0.52 + 0.56 * q[:, 1] - lift
            return [tuple(k) for k in np.stack([x, y], 1) * n]

        for shape, root, spots in ((UPPER, (0.04, -0.02), [((0.62, -0.44), 0.070)]), (LOWER, (0.05, 0.08), [((0.42, 0.27), 0.062)])):
            c = curve(shape)
            mid = c.mean(0)
            d.polygon(T(c), fill=255)
            d.polygon(T(mid + (c - mid) * 0.90), fill=0)
            inner = mid + (c - mid) * 0.80
            d.polygon(T(inner), fill=165)
            for k in range(0, len(inner), len(inner) // 9):
                d.line(T([root, inner[k]]), fill=0, width=int(0.007 * n))
            for (sx, sy), r in spots:
                ang = np.linspace(0, 2 * np.pi, 60)
                ringpts = lambda q: T(np.stack([sx + q * np.cos(ang), sy + q * np.sin(ang)], 1))
                d.polygon(ringpts(r * 1.5), fill=0)
                d.polygon(ringpts(r), fill=255)
        t = np.linspace(0, 1, 40)
        d.line(T(np.stack([0.015 / max(open_, .3) + 0.20 * t**1.6 / max(open_, .3) * 0.8, -0.14 - 0.30 * t], 1)), fill=255, width=int(0.007 * n))
        ex, ey = T([(0.015 / max(open_, .3) + 0.16 / max(open_, .3), -0.44)])[0]
        d.ellipse((ex - .011 * n, ey - .011 * n, ex + .011 * n, ey + .011 * n), fill=255)
    d.ellipse((0.482 * n, 0.43 * n, 0.518 * n, 0.68 * n), fill=255)
    d.ellipse((0.478 * n, 0.405 * n, 0.522 * n, 0.455 * n), fill=255)
    save(img, name)


def word(text):
    n = S * A
    img = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(img)
    for face in ("COOPBL.TTF", "georgiaz.ttf", "DejaVuSerif-BoldItalic.ttf"):
        try:
            size = 100
            f = ImageFont.truetype(face, size)
            break
        except OSError:
            continue
    w = d.textlength(text, font=f)
    f = ImageFont.truetype(face, int(size * 0.84 * n / w))
    d.text((n / 2, n / 2), text, font=f, fill=255, anchor="mm")
    for x, y, r in ((0.84, 0.24, .055), (0.74, 0.17, .026), (0.16, 0.77, .040), (0.27, 0.84, .018)):
        star(d, x * n, y * n, r * n)
    save(img, "name.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cintu")
    ap.add_argument("--frames", type=int, default=12)
    a = ap.parse_args()
    ART.mkdir(exist_ok=True)
    saturn()
    butterfly("butterfly.png")
    word(a.name)
    for i in range(a.frames):   # one full flap, so the ends meet
        butterfly(f"flap{i:02d}.png", 0.62 + 0.38 * np.cos(2 * np.pi * i / a.frames))
