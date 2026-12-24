"""Artwork for the case films, drawn from nothing: no photographs, no real people.

    python tools/evidence.py [--only print|map|note|eye|hall]
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter, zoom
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent.parent / "art" / "case"
W, H = 4096, 2304


def save(a, name):
    if not isinstance(a, Image.Image):
        a = Image.fromarray((255 * np.clip(a, 0, 1) + .5).astype(np.uint8))
    a.save(OUT / f"{name}.png", compress_level=1)


def smooth(rng, shape, s):
    n = gaussian_filter(rng.normal(size=shape), s)
    return n / n.std()


def grid(w=W, h=H):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return (x - w / 2) / (h / 2), (y - h / 2) / (h / 2)


def fingerprint():
    """Ridges grown the way SFinGe does it: noise, filtered again and again along
    a whorl's direction field until it settles into lines, forks and endings."""
    rng = np.random.default_rng(11)
    n = 640
    y, x = np.mgrid[0:n, 0:n] / n - 0.5
    core, delta = [(-.012, -.075), (.012, -.015)], [(-.30, .27), (.31, .25)]
    th = sum(0.5 * np.arctan2(y - b, x - a) for a, b in core) - sum(0.5 * np.arctan2(y - b, x - a) for a, b in delta)
    th += np.pi / 2 * 0 + 0.05 * smooth(rng, (n, n), 60)
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    f0, K = 1 / 11.5, 24
    bank = []
    for k in range(K):
        a = np.pi * k / K                        # ridge direction; frequency is across it
        u, v = -np.sin(a) * fx + np.cos(a) * fy, np.cos(a) * fx + np.sin(a) * fy
        bank.append(np.exp(-((np.abs(u) - f0) ** 2) / (2 * .017**2) - v**2 / (2 * .020**2)))
    pick = np.round((th % np.pi) / np.pi * K).astype(int) % K
    img = rng.normal(size=(n, n))
    for _ in range(26):
        F = np.fft.fft2(img)
        out = np.empty_like(img)
        for k in range(K):
            m = pick == k
            if m.any():
                out[m] = np.fft.ifft2(F * bank[k]).real[m]
        img = np.tanh(2.2 * out / out.std())
    big = zoom(img, H * 1.06 / n, order=3)
    m = big.shape[0]
    y, x = np.mgrid[0:m, 0:m] / m - 0.5
    edge = 1 - ((np.abs(x) / .345) ** 2.3 + (np.abs(y + .01) / .47) ** 2.3)
    press = np.clip(edge * 5 + .35 * smooth(rng, (m // 16 + 1,) * 2, 6).repeat(16, 0).repeat(16, 1)[:m, :m], 0, 1)
    press = gaussian_filter(press, 14)
    pores = np.clip(smooth(rng, (m // 4 + 1,) * 2, 1.6).repeat(4, 0).repeat(4, 1)[:m, :m] * .16, -.3, .3)
    a = np.clip((gaussian_filter(big, 2) + .12 - pores) * 2.6, 0, 1) * press
    full = np.zeros((H, W))
    o, c = (m - H) // 2, (W - m) // 2
    full[:, c : c + m] = a[o : o + H]
    save(full, "print")


def street_map():
    rng = np.random.default_rng(5)
    x, y = grid()
    q = np.stack([(x + .10 * np.sin(2.1 * y)).ravel(), (y + .07 * np.sin(2.6 * x + 1)).ravel()], 1)

    def streets(step, jitter, seed):
        r = np.random.default_rng(seed)
        gx, gy = np.meshgrid(np.arange(-2.2, 2.2, step), np.arange(-1.4, 1.4, step * .72))
        p = np.stack([gx.ravel(), gy.ravel()], 1)
        p += r.uniform(-jitter, jitter, p.shape) * step
        d, i = cKDTree(p).query(q, k=2, workers=-1)
        a, b = p[i[:, 0]], p[i[:, 1]]            # true distance to the wall between two blocks
        return ((((a + b) / 2 - q) * (b - a)).sum(1) / np.linalg.norm(b - a, axis=1)).reshape(H, W)

    line = lambda d, w: np.clip((w - np.abs(d)) / .0016 + .5, 0, 1)
    img = .42 * line(streets(.17, .30, 1), .0042)
    img = np.maximum(img, .80 * line(streets(.62, .34, 3), .0085))
    bend = y - (.42 * np.sin(1.5 * x + .5) + .20 * x + .30)      # a river, and no streets in it
    img *= np.clip((np.abs(bend) - .085) / .004, 0, 1)
    img = np.maximum(img, .62 * line(np.abs(bend) - .085, .0035))
    for k, (s, c0) in enumerate(((-.55, -.35), (.9, .55))):       # two bridges
        img = np.maximum(img, .9 * line((y - s * x - c0) / np.hypot(1, s), .0075) * (np.abs(bend) < .12))
    im = Image.fromarray((255 * np.clip(img, 0, 1)).astype(np.uint8))
    d = ImageDraw.Draw(im)
    P = lambda a, b: (W / 2 + a * H / 2, H / 2 + b * H / 2)

    def hand(points, width):                     # marker pen: a wobbly line with round ends
        for p, r in zip(points, width):
            d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=255)

    cx, cy = .46, -.26
    X0, Y0 = P(cx, cy)
    d.ellipse((X0 - 330, Y0 - 300, X0 + 330, Y0 + 300), fill=0)
    t = np.linspace(0, 1, 2600)
    ang = -1.9 + t * 2 * np.pi * 1.13
    r = 292 + 26 * t + 11 * np.sin(3 * ang + 1)
    hand(np.stack([X0 + r * 1.08 * np.cos(ang), Y0 + r * np.sin(ang)], 1), 15 + 4 * np.sin(5 * ang))
    for a, b in (((-150, -160), (165, 150)), ((158, -150), (-160, 172))):
        s = t[:, None]
        hand(np.array([X0, Y0]) + np.array(a) * (1 - s) + np.array(b) * s + np.stack([9 * np.sin(5 * t), 7 * np.sin(4 * t + 1)], 1), 27 - 8 * t)
    pins = [(-1.25, -.62), (-.72, .10), (-1.10, .66), (1.28, .42)]
    for p in pins:
        a, b = np.array(P(*p)), np.array([X0, Y0])
        v = (b - a) / np.linalg.norm(b - a)
        d.line([tuple(a), tuple(b - v * 345)], fill=255, width=7)
        d.ellipse((a[0] - 40, a[1] - 40, a[0] + 40, a[1] + 40), fill=0)
        d.ellipse((a[0] - 28, a[1] - 28, a[0] + 28, a[1] + 28), fill=255)
    save(im, "map")


def note(lines=("MOVE", "CLOSER"), name="note"):
    """Letters cut from different papers."""
    rng = np.random.default_rng(23)
    faces = [f for f in ("georgiab.ttf", "impact.ttf", "courbd.ttf", "COOPBL.TTF", "LTYPEB.TTF", "timesbd.ttf", "arialbd.ttf", "georgiaz.ttf") if (Path("C:/Windows/Fonts") / f).exists()] or ["DejaVuSans-Bold.ttf"]
    im = Image.new("L", (W, H))
    for row, word in enumerate(lines):
        size = int(min(W * .82 / len(word), H * .40))
        x = (W - size * len(word)) / 2
        for i, ch in enumerate(word):
            f = ImageFont.truetype(faces[(i * 3 + row * 5) % len(faces)], int(size * rng.uniform(.80, .98)))
            invert = rng.random() < .28
            s = size * 2
            tile, cut = Image.new("L", (s, s), 0), Image.new("L", (s, s), 0)
            w, h = size * rng.uniform(.43, .49), size * rng.uniform(.47, .55)
            c = np.array([(-w, -h), (0, -h * 1.02), (w, -h), (w, h), (0, h * .98), (-w, h)]) + rng.uniform(-.045, .045, (6, 2)) * size
            poly = [tuple(p + s / 2) for p in c]
            ImageDraw.Draw(cut).polygon(poly, fill=255)
            d = ImageDraw.Draw(tile)
            d.rectangle((0, 0, s, s), fill=60 if invert else int(rng.uniform(205, 255)))
            d.text((s / 2, s / 2), ch if rng.random() < .8 else ch.lower(), font=f, fill=255 if invert else 0, anchor="mm")
            a = rng.uniform(-9, 9)
            tile, cut = tile.rotate(a, Image.BICUBIC), cut.rotate(a, Image.BICUBIC)
            at = (int(x + size / 2 - s / 2), int(H * (.5 + (row - (len(lines) - 1) / 2) * .43) - s / 2 + rng.uniform(-.05, .05) * size))
            im.paste(tile, at, cut)
            x += size
    save(im, name)


def eye():
    rng = np.random.default_rng(3)
    x, y = grid()
    x, y = x * .86, y * .86 + .03
    up = -.50 * np.clip(1 - np.abs((x + .04) / 1.22) ** 2.1, 0, None) ** .82 - .03 * x
    lo = .36 * np.clip(1 - np.abs((x - .04) / 1.22) ** 2.2, 0, None) ** .95 - .03 * x
    soft = lambda v, s: 1 / (1 + np.exp(-np.clip(v / s, -40, 40)))
    inside = soft(y - up, .006) * soft(lo - y, .006)
    r, a = np.hypot(x, y + .06), np.arctan2(y + .06, x)
    R = .405
    # Iris fibres: noise stretched along the radius.
    fib = np.zeros((256, 4096))
    for s, g in ((3, 1), (8, .9), (20, .6)):
        fib += g * smooth(rng, (256, 4096), (26, s))
    ia, ir = ((a + np.pi) / (2 * np.pi) * 4095).astype(int), (np.clip(r / R, 0, 1) * 255).astype(int)
    fibre = np.clip(.5 + .24 * fib[ir, ia], 0, 1)
    k = r / R
    iris = (.20 + .75 * fibre) * np.interp(k, [0, .36, .42, .60, .85, .96, 1.02], [1, 1.0, 1.05, .80, .62, .18, .05])
    iris *= .62 + .55 * soft(y + .10, .12)
    white = .60 * np.exp(-((x / 1.05) ** 2) * 1.1) * (1 - .55 * soft(up + .17 - y, .05))
    veins = np.clip(smooth(rng, (H // 4, W // 4), 5).repeat(4, 0).repeat(4, 1), 0, 9)
    white *= 1 - .10 * np.clip(1 - np.abs(veins - .6) * 8, 0, 1)
    ball = np.where(k < 1.0, iris, white * np.interp(k, [1, 1.10], [.35, 1]))
    ball *= 1 - soft(.158 - r, .006)                                # pupil
    ball *= .30 + .70 * soft(y - up - .085, .035)                   # shade under the lid
    skin = .16 * np.exp(-((y - up) / .16) ** 2) * (y < up) + .13 * np.exp(-((y - lo) / .12) ** 2) * (y > lo)
    fold = .30 * np.exp(-((y - up + .125 + .03 * x * x) / .012) ** 2) * (np.abs(x) < 1.15)
    img = ball * inside + (skin + fold) * (1 - inside) * np.exp(-(x / 1.15) ** 4)
    rim = .75 * np.exp(-((y - lo) / .010) ** 2) * (np.abs(x) < 1.1) * np.exp(-(x / .9) ** 4)
    img = np.maximum(img, rim)
    im = Image.fromarray((255 * np.clip(img, 0, 1)).astype(np.uint8))
    d = ImageDraw.Draw(im)
    S = H / 2 / .86
    for i in range(74):                                            # lashes, cut out dark over the ball, lit above it
        u = -1.02 + 2.0 * i / 73 + rng.uniform(-.008, .008)
        j = int(np.clip(W / 2 + u * S, 0, W - 1))
        y0 = up[H // 2, j]
        L, lean = rng.uniform(.15, .25) * (1 - .35 * abs(u)), .42 * u
        t = np.linspace(0, 1, 30)
        px, py = u + lean * L * 1.5 * t**1.4, y0 - L * (t - .34 * t**2 * (1 - abs(u)))
        for q, (lx, ly) in enumerate(zip(px, py)):
            w = 8.5 * (1 - t[q]) + 1.2
            cx, cy = W / 2 + lx * S, H / 2 + (ly - .03) * S
            d.ellipse((cx - w, cy - w, cx + w, cy + w), fill=150)
    g = np.asarray(im, np.float32) / 255
    for gx, gy, gr in ((-.115, -.175, .058), (.10, .06, .020)):     # window light
        g = np.maximum(g, soft(gr - np.maximum(np.abs(x - gx) * (1 + .5 * (gr > .05)), np.abs(y - gy)), .004))
    save(g, "eye")


def figure(d, cx, foot, h, fill):
    """A standing person as a plain outline, long coat, arms down."""
    p = lambda pts: [(cx + a * h, foot - b * h) for a, b in pts]
    side = [(.035, .845), (.050, .822), (.125, .795), (.150, .755), (.158, .62), (.160, .47), (.150, .405), (.128, .400), (.122, .47), (.118, .40), (.130, .20), (.098, .195), (.092, .03), (.112, .0), (.030, .0), (.022, .19)]
    d.polygon(p(side + [(-a, b) for a, b in side[::-1]]), fill=fill)
    d.ellipse((cx - .058 * h, foot - 1.0 * h, cx + .058 * h, foot - .845 * h), fill=fill)
    d.rectangle((cx - .032 * h, foot - .87 * h, cx + .032 * h, foot - .80 * h), fill=fill)


def hall(n=8):
    """The same corridor every time. Only the person in it moves."""
    x, y = grid()
    y = y - .06
    dw, top, bot = .135, -.26, .235                                  # the lit doorway at the far end
    horizon = -.095                                                  # eye level, ours and theirs
    for i in range(n):
        u = i / (n - 1)
        # Even steps towards us, so size goes as one over the distance left. Their
        # eyes stay on the horizon the whole way: they are looking at us.
        h = .357 / (1 - .91 * u)
        foot = horizon + .925 * h
        room = np.zeros((H, W), np.float32)
        door = (np.abs(x) < dw) & (y > top) & (y < bot)
        spill = np.exp(-np.maximum(np.abs(x) - dw, 0) * 5.0) * np.exp(-np.maximum(y - bot, 0) * 1.7) * (y > bot)
        cone = np.abs(x) < dw + (y - bot) * .75
        room += .62 * spill * cone
        for sx in (-1, 1):                                           # edges where walls meet floor and ceiling
            for y0, sl in ((bot, .62), (top, -.311)):
                e = np.abs(y - (y0 + sl * (sx * x - dw)))
                far = sx * x - dw
                room = np.maximum(room, .55 * np.clip((.006 + .004 * far - e) / .003, 0, 1) * (far > 0) * np.exp(-far * .8))
            for q in (.55, 1.15):                                    # door frames along the walls
                X = dw + q * .72
                for k, w in ((X, .010), (X + .20 * (1 + q), .016)):
                    hi, lo = top - .311 * (k - dw), bot + .62 * (k - dw)
                    room = np.maximum(room, .34 * (np.abs(sx * x - k) < w * .5) * (y > hi) * (y < lo) / (1 + .6 * q))
        room = np.where(door, 1.0, room)
        im = Image.fromarray((255 * np.clip(room, 0, 1)).astype(np.uint8))
        P = lambda b: H / 2 + (b + .06) * H / 2
        lit = Image.new("L", (W, H))                                 # the light catches their edges
        figure(ImageDraw.Draw(lit), W / 2, P(foot), h * H / 2, 255)
        rim = Image.fromarray((np.asarray(lit.filter(ImageFilter.GaussianBlur(9 + 10 * u)), np.float32) * (.9 - .1 * u)).astype(np.uint8))
        im = Image.fromarray(np.maximum(np.asarray(im), np.where(np.asarray(lit) > 0, 0, np.clip(np.asarray(rim, np.float32) * 1.9, 0, 255)).astype(np.uint8)))
        im.paste(0, (0, 0), lit)
        if i == n - 1:                                               # near enough to see it look back
            d = ImageDraw.Draw(im)
            hh = h * H / 2
            for s in (-1, 1):
                ex, ey = W / 2 + s * .0235 * hh, P(foot) - .925 * hh
                d.ellipse((ex - .0075 * hh, ey - .0034 * hh, ex + .0075 * hh, ey + .0034 * hh), fill=255)
        save(im, f"hall{i}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, job in {"print": fingerprint, "map": street_map, "note": note, "eye": eye, "hall": hall}.items():
        if a.only in ("", name):
            job()
