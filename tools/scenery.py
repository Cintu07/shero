"""Draws the pictures for the reels.

    python tools/scenery.py moon   moon_color.tif moon_dem.tif
    python tools/scenery.py wave   wave.jpg
    python tools/scenery.py forest            needs art/horse
    python tools/scenery.py smoke             needs torch
    python tools/scenery.py gates             needs art/moon
    python tools/scenery.py cathedral
    python tools/scenery.py city              needs a japanese font for the signs

The moon maps are NASA's CGI Moon Kit, https://svs.gsfc.nasa.gov/4720 (lroc_color_poles_8k,
ldem_16_uint). The wave is LACMA's print of Hokusai's Great Wave, 5007 x 3358,
https://commons.wikimedia.org/wiki/File:The_Great_Wave_off_Kanagawa_LACMA_M.81.91.2_(1_of_2).jpg
Both are in the public domain.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

Image.MAX_IMAGE_PIXELS = None
ART = Path(__file__).resolve().parent.parent / "art"
W, H = 4096, 2304


def save(a, name, i):
    (ART / name).mkdir(parents=True, exist_ok=True)
    Image.fromarray((255 * np.clip(a, 0, 1) + .5).astype(np.uint8)).save(ART / name / f"{i:02d}.png", compress_level=1)


def moon(color, dem, count=7, radius=760):
    """The near side, lit from the side the sun is on. Crescent, full, crescent."""
    tone = np.asarray(Image.open(color).convert("L"), float) / 255
    high = np.asarray(Image.open(dem), float) / 2                                 # metres
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1] / radius
    r2 = x * x + y * y
    z = np.sqrt(np.maximum(1 - r2, 0))
    lat, lon = np.arcsin(np.clip(-y, -1, 1)), np.arctan2(x, z)

    def look(m, lat, lon):
        h, w = m.shape
        return map_coordinates(m, [(.5 - lat / np.pi) * h - .5, (.5 + lon / (2 * np.pi)) * w - .5], order=1, mode="nearest")

    d = 1.6 * np.pi / 2880
    lift = 2.2 / 1737400                                                          # slopes a little steeper than life
    east = (look(high, lat, lon + d) - look(high, lat, lon - d)) / (2 * d * np.maximum(np.cos(lat), .05)) * lift
    north = (look(high, lat + d, lon) - look(high, lat - d, lon)) / (2 * d) * lift
    up = np.stack([x, -y, z], -1)
    e = np.stack([np.cos(lon), 0 * lon, -np.sin(lon)], -1)
    n = np.cross(up, e)
    normal = up - e * east[..., None] - n * north[..., None]
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    skin = look(tone, lat, lon)
    skin = np.clip((skin - .22) / .5, 0, 1) ** 1.25 * .86 + .14
    edge = np.clip((1 - np.sqrt(r2)) * radius / 2, 0, 1)
    for i, a in enumerate(np.radians(np.linspace(138, -138, count))):
        sun = np.array([np.sin(a), 0, np.cos(a)])
        m0, m = np.clip(normal @ sun, 0, 1), np.clip(up @ sun + .06, 0, 1)
        light = np.where(m > 0, 2 * m0 / (m0 + z + 1e-3) * .75 + .25 * m0, 0) * np.clip(m / .06, 0, 1)
        out = np.zeros((H, W))
        cy, cx = H // 2 + 120, W // 2
        out[cy - radius : cy + radius + 1, cx - radius : cx + radius + 1] = np.clip(skin * light * 1.05, 0, 1) * edge
        save(out, "moon", i)


def smoke(count=24):
    """A plume, simulated. The pictures are equal steps in time."""
    import torch
    import torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    h, w, up = 288, 512, 4
    CURL, LIFT = .05, .022
    torch.manual_seed(5)
    Y, X = torch.meshgrid(torch.arange(h, device=dev).float(), torch.arange(w, device=dev).float(), indexing="ij")
    ky, kx = torch.meshgrid(torch.fft.fftfreq(2 * h, device=dev), torch.fft.rfftfreq(w, device=dev), indexing="ij")
    k2 = (2 * np.pi) ** 2 * (kx**2 + ky**2)
    k2[0, 0] = 1
    soft = torch.exp(-((kx**2 + ky**2) / .32**2) ** 2)                            # keeps the grid's own ripple out
    vel, heat = torch.zeros(1, 2, h, w, device=dev), torch.zeros(1, 1, h, w, device=dev)
    dye = torch.zeros(1, 1, h * up, w * up, device=dev)

    def carry(f, v, dt, mode="bicubic"):
        H2, W2 = f.shape[2:]
        s = H2 // h
        if s > 1:
            v = F.interpolate(v, size=(H2, W2), mode="bilinear", align_corners=False)
        yy, xx = torch.meshgrid(torch.arange(H2, device=dev).float(), torch.arange(W2, device=dev).float(), indexing="ij")

        def at(q, vx, vy):
            g = torch.stack([(xx - dt * s * vx + .5) / W2 * 2 - 1, (yy - dt * s * vy + .5) / H2 * 2 - 1], -1)[None]
            return F.grid_sample(q, g, mode=mode, padding_mode="zeros", align_corners=False)

        return at(f, v[0, 0], v[0, 1])

    grab = np.linspace(70, 560, count).round().astype(int)
    k = 0
    for step in range(grab[-1] + 1):
        sway = 4 * np.sin(step * .043) + 3 * np.sin(step * .101)
        src = torch.exp(-(((X - w / 2 - sway) / 7) ** 2 + ((Y - h + 14) / 5) ** 2))
        heat[0, 0] = torch.maximum(heat[0, 0] * .9985, src)
        big = F.interpolate(src[None, None], scale_factor=up, mode="bilinear", align_corners=False)
        dye = torch.maximum(dye * .9992, big)
        c = torch.zeros_like(X)
        u, v = vel[0]
        c[1:-1, 1:-1] = (v[1:-1, 2:] - v[1:-1, :-2] - u[2:, 1:-1] + u[:-2, 1:-1]) / 2
        gy, gx = torch.gradient(c.abs())
        m = torch.sqrt(gx**2 + gy**2) + 1e-4
        vel[0, 0] += CURL * gy / m * c
        vel[0, 1] += -CURL * gx / m * c - LIFT * heat[0, 0]
        # Mirror the field below the floor, so nothing flows through it.
        full = torch.cat([vel[0], torch.stack([vel[0, 0].flip(0), -vel[0, 1].flip(0)])], 1)
        fu, fv = torch.fft.rfft2(full[0]), torch.fft.rfft2(full[1])
        ix, iy = 2j * np.pi * kx, 2j * np.pi * ky
        p = (ix * fu + iy * fv) / k2
        vel[0, 0] = torch.fft.irfft2(soft * (fu + ix * p), s=(2 * h, w))[:h]
        vel[0, 1] = torch.fft.irfft2(soft * (fv + iy * p), s=(2 * h, w))[:h]
        vel = carry(vel, vel, 1., "bilinear") * .9995
        heat, dye = carry(heat, vel, 1.).clamp(0, 1), carry(dye, vel, 1.).clamp(0, 1)
        while k < count and step == grab[k]:
            a = F.interpolate(dye, size=(H, W), mode="bicubic", align_corners=False)[0, 0].clamp(0, 1).cpu().numpy()
            save(np.clip(a * 1.15, 0, 1) ** .8, "smoke", k)
            k += 1


def wave(path):
    a = np.asarray(Image.open(path).convert("RGB"), float) / 255
    top, side = 250, 70                                                          # inside the paper's border
    h = round((a.shape[1] - 2 * side) * H / W)
    a = a[top : top + h, side:-side]
    ink = 1 - (.55 * a[..., 0] + .35 * a[..., 1] + .10 * a[..., 2])               # blue is the ink, and red light sees it best
    ink = np.asarray(Image.fromarray((ink * 65535).astype(np.uint16)).resize((W, H), Image.LANCZOS), float) / 65535
    ink = gaussian_filter(ink, 1.2)
    lo, hi = np.percentile(ink, (42, 99))
    out = np.clip((ink - lo) / (hi - lo), 0, 1) ** 1.05
    save(out, "wave", 0)


def pine(d, r, x, base, tall, tone):
    """One conifer: a trunk, and strokes that droop from it."""
    d.line((x, base, x + r.normal() * .01 * tall, base - tall), fill=int(tone * .8), width=max(3, int(tall * .012)))
    rows = int(26 + tall / 45)
    for i in range(rows):
        u = i / rows                                                              # 0 at the top
        y, reach = base - tall * (1 - .92 * u), tall * (.012 + .21 * u**.85) * r.uniform(.72, 1.1)
        for side in (-1, 1):
            q = reach * r.uniform(.75, 1.1)
            pts = [(x + side * q * t, y + q * (.10 * t + .34 * t * t) - q * .10 * np.sin(3 * t)) for t in np.linspace(0, 1, 7)]
            d.line(pts, fill=int(tone * r.uniform(.75, 1)), width=max(2, int(tall * .0045)), joint="curve")
            for t in np.linspace(.12, 1, max(5, int(q / 9))):                    # needles hang off the branch
                px, py = x + side * q * t, y + q * (.10 * t + .34 * t * t) - q * .10 * np.sin(3 * t)
                n = q * .20 * (1.15 - t) + tall * .008
                d.line((px, py, px + side * n * r.uniform(.2, .8), py + n * r.uniform(.7, 1.3)), fill=int(tone * r.uniform(.5, 1)), width=max(2, int(tall * .0028)))


def bare(d, r, x, y, ang, size, width, tone, depth):
    """A leafless tree, by halves."""
    if depth == 0 or width < 1.5:
        return
    for _ in range(4):
        nx, ny = x + size / 4 * np.sin(ang), y - size / 4 * np.cos(ang)
        d.line((x, y, nx, ny), fill=tone, width=max(2, int(width)))
        d.ellipse((nx - width / 2, ny - width / 2, nx + width / 2, ny + width / 2), fill=tone)
        x, y, ang, width = nx, ny, ang + r.normal() * .07, width * .955
    for s in (-1, 1):
        bare(d, r, x, y, ang + s * r.uniform(.22, .55), size * r.uniform(.68, .84), width * r.uniform(.55, .74), tone, depth - 1)


def forest():
    """Eight sheets of a wood, near to far: bare trees, pines, and a rider in the clearing."""
    r = np.random.default_rng(11)
    base = H - 40
    gap = [1150, 1050, 950, 900, 820, 700, 620, 480]                             # half width kept clear, in pixels
    for i in range(8):
        im = Image.new("L", (W, H))
        d = ImageDraw.Draw(im)
        if i < 2:
            for side in (-1, 1):
                bare(d, r, W / 2 + side * (1430 + 190 * i), base, -side * .05, 720 - 90 * i, 74 - 14 * i, 235, 9)
        elif i == 5:
            rider = np.asarray(Image.open(ART / "horse/00.png"), np.uint8)
            rider = Image.fromarray(rider).resize((int(W * .40), int(H * .40)), Image.LANCZOS)
            rider = rider.point(lambda v: min(255, int(v * 1.6)))
            im.paste(rider, (W // 2 - rider.width // 2, base - rider.height + 16))
            for x in (520, 830, W - 460, W - 900):
                pine(d, r, x, base, r.uniform(1000, 1500), 215)
        else:
            n, tall = [0, 0, 5, 6, 8, 0, 12, 22][i], [0, 0, 1900, 1750, 1500, 0, 1050, 640][i]
            for _ in range(n):
                while abs((x := r.uniform(60, W - 60)) - W / 2) < gap[i]:
                    pass
                pine(d, r, x, base, tall * r.uniform(.62, 1.05), int(r.uniform(180, 240)))
        a = np.asarray(im, float) / 255
        save(gaussian_filter(a, 1.1), "forest", i)


def person(d, x, base, h, tone, umbrella=0):
    """Someone in a long coat, from behind."""
    def shape(*p):
        d.polygon([(x + h * u, base - h * v) for u, v in p] + [(x - h * u, base - h * v) for u, v in reversed(p)], fill=tone)
    shape((.03, .90), (.045, .84), (.115, .815), (.135, .77), (.125, .55), (.10, .50), (.155, .27))
    for s in (-1, 1):
        d.polygon([(x + s * h * u, base - h * v) for u, v in ((.015, .30), (.10, .30), (.075, .03), (.10, 0), (.025, 0))], fill=tone)
    d.ellipse((x - .058 * h, base - 1.01 * h, x + .058 * h, base - .87 * h), fill=tone)
    if umbrella:
        r, top = .43 * h, base - 1.30 * h
        d.pieslice((x - r, top, x + r, top + 1.15 * r), 180, 360, fill=umbrella)
        for u in (-.62, 0, .62):                                                  # ribs
            d.arc((x - abs(u) * r - 3, top, x + abs(u) * r + 3, top + 1.15 * r), 180 if u <= 0 else 270, 270 if u <= 0 else 360, fill=20, width=6)
        for u in np.linspace(-.8, .8, 5):                                         # scalloped edge
            d.ellipse((x + u * r - .2 * r, top + .53 * r, x + u * r + .2 * r, top + .68 * r), fill=0)
        d.line((x, top - 12, x, top + 12), fill=umbrella, width=8)


def finish(im, name, i):
    save(gaussian_filter(np.asarray(im, float) / 255, 1.1), name, i)


def gates(count=11):
    """A path under shrine gates, and someone in front of the moon at the end of it."""
    r, base, c = np.random.default_rng(5), H - 40, W / 2
    for i in range(count - 1):
        im = Image.new("L", (W, H))
        d = ImageDraw.Draw(im)
        for s in (-1, 1):
            foot, head = c + s * 1330, c + s * 1230
            for k in range(-62, 63, 2):                                           # a round post, lit from the path
                lit = .30 + .70 * max(0, np.cos((k / 62 + .55 * s) * 1.5)) ** 1.5
                d.line((foot + k * 1.12, base, head + k, 330), fill=int(225 * lit * r.uniform(.86, 1)), width=3)
            d.rectangle((foot - 98, base - 150, foot + 98, base), fill=95)
            d.rectangle((foot - 98, base - 150, foot + 98, base - 138), fill=235)
            d.polygon([(head + s * 60, 590), (head + s * 330, 590), (head + s * 330, 690), (head + s * 60, 690)], fill=165)     # the lower beam sticks out
        d.rectangle((c - 1180, 590, c + 1180, 690), fill=165)
        d.rectangle((c - 1560, 590, c + 1560, 600), fill=245)
        u = np.linspace(-1, 1, 200)
        sag = lambda y, half, lift: [(c + half * v, y - lift * abs(v) ** 2.6) for v in u]
        d.polygon(sag(250, 1700, 120) + sag(372, 1640, 120)[::-1], fill=185)      # the two top beams bend up at the ends
        d.polygon(sag(165, 1840, 135) + sag(262, 1760, 125)[::-1], fill=120)
        d.line(sag(165, 1840, 135), fill=255, width=14)
        d.line(sag(262, 1730, 122), fill=30, width=8)
        d.rectangle((c - 105, 372, c + 105, 590), fill=60, outline=235, width=12)
        if i % 3 == 1:                                                            # a rope with paper on it
            rope = [(c + 1190 * v, 760 + 130 * (1 - v * v)) for v in u]
            d.line(rope, fill=230, width=34)
            for v in (-.66, -.22, .22, .66):
                x, y = c + 1190 * v, 775 + 130 * (1 - v * v)
                for k in range(4):
                    d.polygon([(x + 34 * (k % 2) - 40, y + 52 * k), (x + 34 * (k % 2) + 30, y + 52 * k), (x + 34 * (k % 2) + 14, y + 52 * k + 60), (x + 34 * (k % 2) - 56, y + 52 * k + 60)], fill=250)
        if i % 3 == 2:                                                            # hanging lanterns
            for s in (-1, 1):
                x, y = c + s * 760, 820
                d.line((x, 690, x, y), fill=150, width=8)
                d.ellipse((x - 105, y, x + 105, y + 290), fill=250)
                for k in range(1, 8):
                    d.line((x - 105, y + 36 * k, x + 105, y + 36 * k), fill=120, width=5)
                d.rectangle((x - 55, y - 8, x + 55, y + 18), fill=90)
                d.rectangle((x - 55, y + 274, x + 55, y + 300), fill=90)
        finish(im, "gates", i)
    disc = Image.open(ART / "moon/03.png").convert("L")
    box = disc.point(lambda v: 255 * (v > 12)).getbbox()
    disc = disc.crop(box).resize((1560, 1560), Image.LANCZOS).point(lambda v: min(255, int(v * 1.25)))
    im = Image.new("L", (W, H))
    im.paste(disc, (int(c) - 780, base - 1760))
    person(ImageDraw.Draw(im), c, base, 760, 0)
    d = ImageDraw.Draw(im)
    d.rectangle((0, base - 10, W, H), fill=0)
    finish(im, "gates", count - 1)


def arch(c, half, spring, radius, n=60):
    """The outline of a pointed arch, left foot to right foot."""
    a = np.linspace(0, np.arccos((radius - half) / radius), n)
    x, y = c + radius - half - radius * np.cos(a), spring - radius * np.sin(a)
    return list(zip(x, y)) + list(zip(2 * c - x[::-1], y[::-1]))


def cathedral(count=11):
    """The middle of a gothic church, bay after bay, up to the round window."""
    base, c = H - 40, W / 2
    def shaft(d, x, top, w, tone=1.):
        for k in range(-w, w + 1, 2):
            d.line((x + k, base - 90, x + k, top), fill=int(tone * (45 + 205 * max(0, 1 - (k / w + .25) ** 2) ** 2)), width=2)
        for y, e, t in ((top, 16, 26), (top + 60, 8, 12), (base - 130, 10, 14), (base - 90, 24, 90)):
            d.rectangle((x - w - e, y, x + w + e, y + t), fill=int(215 * tone))
    for i in range(count - 1):
        im = Image.new("L", (W, H))
        d = ImageDraw.Draw(im)
        spring = base - 1060
        for e, w, t in ((0, 26, 250), (52, 16, 130), (96, 30, 215), (150, 12, 120)):                                      # mouldings
            d.line(arch(c, 1060 + e, spring, 1160 + e), fill=t, width=w, joint="curve")
        for s in (-1, 1):
            for x, w in ((1090, 34), (1170, 44), (1262, 34)):
                shaft(d, c + s * x, spring, w)
            m = c + s * 1640                                                      # side aisle
            for e, w, t in ((0, 20, 220), (44, 12, 120)):
                d.line(arch(m, 300 + e, base - 850, 380 + e), fill=t, width=w, joint="curve")
            shaft(d, c + s * 1975, base - 850, 34, .8)
            for k in range(-1, 2):                                                # a row of small arches above it
                a = arch(m + 200 * k + s * 40, 72, 800, 90)
                d.polygon(a + [(a[-1][0], 960), (a[0][0], 960)], fill=70, outline=225, width=9)
            d.line((c + s * 1330, 985, c + s * 2047, 985), fill=200, width=16)
            if i % 2 == 0:                                                        # candles by the pillars
                x = c + s * 830
                d.line((x, base, x, base - 430), fill=150, width=16)
                d.polygon([(x - 80, base), (x + 80, base), (x, base - 70)], fill=150)
                d.rectangle((x - 130, base - 442, x + 130, base - 426), fill=190)
                for k, h in ((-105, 90), (-52, 130), (0, 170), (52, 130), (105, 90)):
                    d.rectangle((x + k - 10, base - 442 - h, x + k + 10, base - 442), fill=120)
                    y = base - 450 - h
                    d.polygon([(x + k, y - 74), (x + k + 17, y - 22), (x + k, y), (x + k - 17, y - 22)], fill=255)
        if i % 3 == 1:                                                            # a ring of lights
            d.line((c, 90, c - 330, 640), fill=110, width=6)
            d.line((c, 90, c + 330, 640), fill=110, width=6)
            d.ellipse((c - 350, 600, c + 350, 720), outline=220, width=14)
            for a in np.linspace(0, 2 * np.pi, 14, endpoint=False):
                x, y = c + 350 * np.cos(a), 660 + 60 * np.sin(a)
                d.polygon([(x, y - 92), (x + 15, y - 40), (x, y - 14), (x - 15, y - 40)], fill=255)
        finish(im, "cathedral", i)
    im = Image.new("L", (W, H))
    d = ImageDraw.Draw(im)
    y0, R = 800, 640
    disk = lambda x, y, r, **k: d.ellipse((x - r, y - r, x + r, y + r), **k)
    disk(c, y0, R, outline=235, width=22)
    for ring, n, r, t in ((.86, 24, 62, 235), (.60, 12, 118, 215), (.27, 12, 40, 235)):
        for a in 2 * np.pi * (np.arange(n) + .5 * (n == 24)) / n:
            x, y = c + ring * R * np.cos(a), y0 + ring * R * np.sin(a)
            disk(x, y, r, fill=t)
            if r > 100:
                for b in np.arange(6) * np.pi / 3 + a:                            # tracery inside each petal
                    d.line((x, y, x + r * np.cos(b), y + r * np.sin(b)), fill=0, width=9)
                disk(x, y, 40, fill=255, outline=0, width=9)
    disk(c, y0, 100, fill=255)
    for k in range(8):
        a = k * np.pi / 4
        d.line((c, y0, c + 100 * np.cos(a), y0 + 100 * np.sin(a)), fill=0, width=8)
    for k in range(-2, 3):                                                        # five tall windows under it
        x, tall = c + 250 * k, 520 - 50 * abs(k)
        a = arch(x, 88, base - 180 - tall + 130, 120)
        d.polygon(a + [(a[-1][0], base - 180), (a[0][0], base - 180)], fill=205)
        for y in range(int(base - 180 - tall), base - 180, 62):
            d.line((x - 90, y, x + 90, y), fill=0, width=7)
        d.line((x, base - 180 - tall - 60, x, base - 180), fill=0, width=9)
    person(d, c, base, 560, 0)
    finish(im, "cathedral", count - 1)


def city(count=11):
    """A wet street at night with shops on both sides, and someone under an umbrella."""
    r, base, c = np.random.default_rng(23), H - 40, W / 2
    signs = ["ラーメン", "酒場", "喫茶", "ホテル", "薬", "カラオケ", "寿司", "本", "電気", "写真"]
    font = lambda px: ImageFont.truetype("YuGothB.ttc", px)
    order = list(r.permutation(len(signs) * 2) % len(signs))
    for i in range(count):
        im = Image.new("L", (W, H))
        d = ImageDraw.Draw(im)
        if i < count - 1:
            for s in (-1, 1):
                inner = r.uniform(1020, 1330) - 22 * i                            # where the front wall starts
                top = r.uniform(120, 760)
                X = lambda u: c + s * (inner + u)
                box = lambda u0, y0, u1, y1, **k: d.rectangle((min(X(u0), X(u1)), y0, max(X(u0), X(u1)), y1), **k)
                deep = W / 2 - inner
                d.line((X(0), base, X(0), top, X(deep), top), fill=200, width=12)
                box(-26, top - 26, deep, top - 10, fill=150)
                cw, ch = r.integers(88, 130), r.integers(120, 165)
                for row, y in enumerate(np.arange(top + 60, base - 470, ch)):
                    dark = r.random() < .15
                    for u in np.arange(52, deep - 20, cw):
                        on = 0 if dark or r.random() < .45 else r.uniform(105, 235)
                        if on:
                            box(u, y, u + cw * .66, y + ch * .62, fill=int(on))
                            d.line((X(u + cw * .33), y, X(u + cw * .33), y + ch * .62), fill=0, width=6)
                        else:
                            box(u, y, u + cw * .66, y + ch * .62, outline=48, width=5)
                u = 30                                                            # shops, each its own width
                while u < deep - 60:
                    wide = r.uniform(240, 430)
                    glow = r.uniform(.45, 1)
                    d.polygon([(X(u), base - 440), (X(u + wide), base - 440), (X(u + wide + 14), base - 372), (X(u - 14), base - 372)], fill=int(150 * glow))
                    d.line((X(u - 14), base - 372, X(u + wide + 14), base - 372), fill=int(250 * glow), width=9)
                    door = u + wide * r.choice([.08, .66])
                    box(u + 12, base - 340, u + wide - 12, base - 120, outline=int(190 * glow), width=9)
                    for y in range(int(base) - 332, int(base) - 126, 5):          # the inside gets darker towards the ground
                        box(u + 22, y, u + wide - 22, y + 4, fill=int(glow * (175 - 120 * (y - base + 332) / 206)))
                    for k in range(r.integers(2, 5)):                             # things on a shelf
                        q = u + r.uniform(40, wide - 70)
                        box(q, base - 160 - r.uniform(20, 90), q + r.uniform(18, 40), base - 128, fill=20)
                    box(door, base - 352, door + wide * .26, base - 4, fill=int(70 * glow), outline=int(230 * glow), width=8)
                    u += wide + r.uniform(20, 60)
                word = signs[order[(2 * i + (s > 0)) % len(order)]]               # a sign hanging over the street
                px = 150
                y = max(top + 90, r.uniform(420, 820))
                h = len(word) * (px + 12) + 50
                y = min(y, base - 560 - h)
                box(-230, y, -34, y + h, fill=22, outline=250, width=13)
                for k, g in enumerate(word):
                    d.text((X(-132), y + 32 + (px + 12) * (k + .5)), "|" if g == "ー" else g, font=font(px), fill=255, anchor="mm")
                for q in (y + 40, y + h - 40):
                    d.line((X(-34), q, X(0), q), fill=140, width=9)
                if i % 2 == (s > 0):                                              # street lamp
                    x = -330
                    d.line((X(x), base, X(x), base - 1000), fill=125, width=18)
                    d.line((X(x), base - 1000, X(x - 170), base - 1040), fill=125, width=14)
                    d.ellipse((X(x - 170) - 62, base - 1062, X(x - 170) + 62, base - 1006), fill=255)
            if i % 2:
                for y0, y1, drop in ((300, 420, 190), (360, 330, 240), (520, 470, 160)):                                  # wires
                    u = np.linspace(0, 1, 80)
                    d.line(list(zip(u * W, y0 + (y1 - y0) * u + drop * 4 * u * (1 - u))), fill=95, width=6)
            if i == count - 4:
                person(d, c - 430, base, 800, 215, 255)
        else:
            x = lambda h: 40 + 330 * (1 - h) ** 2.1                               # a lattice tower over the end of the street
            tall, lev = 2060, 1 - (1 - np.linspace(0, 1, 19)) ** 1.25
            p = lambda s, h: (c + s * x(h), base - tall * h)
            for a, b in zip(lev, lev[1:]):
                for s in (-1, 1):
                    d.line((*p(s, a), *p(s, b)), fill=250, width=22)
                    d.line((*p(s, a), *p(-s, b)), fill=175, width=11)
                d.line((*p(-1, b), *p(1, b)), fill=215, width=12)
            for h, e in ((.42, 70), (.74, 44)):
                d.rectangle((c - x(h) - e, base - tall * h - 58, c + x(h) + e, base - tall * h + 14), fill=255)
            d.line((c, base - tall, c, 40), fill=255, width=16)
        finish(im, "city", i)


if __name__ == "__main__":
    {"moon": moon, "smoke": smoke, "wave": wave, "forest": forest, "gates": gates, "cathedral": cathedral, "city": city}[sys.argv[1]](*sys.argv[2:])
