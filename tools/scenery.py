"""Draws the pictures for the reels: a moon, smoke, a forest and a wave.

    python tools/scenery.py moon   moon_color.tif moon_dem.tif
    python tools/scenery.py wave   wave.jpg
    python tools/scenery.py forest            needs art/horse
    python tools/scenery.py smoke             needs torch

The moon maps are NASA's CGI Moon Kit, https://svs.gsfc.nasa.gov/4720 (lroc_color_poles_8k,
ldem_16_uint). The wave is LACMA's print of Hokusai's Great Wave, 5007 x 3358,
https://commons.wikimedia.org/wiki/File:The_Great_Wave_off_Kanagawa_LACMA_M.81.91.2_(1_of_2).jpg
Both are in the public domain.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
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


if __name__ == "__main__":
    {"moon": moon, "smoke": smoke, "wave": wave, "forest": forest}[sys.argv[1]](*sys.argv[2:])
