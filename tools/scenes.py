"""The same pictures as art.py, laid out 16:9 at 4096 x 2304 for the 4K film.

    python tools/scenes.py [--name cintu] [--poses 8] [--only saturn]
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import art

OUT = Path(__file__).resolve().parent.parent / "art" / "wide"
W, H = 4096, 2304


def widen(square, scale=1.0):
    """Centre a square drawing in the wide frame."""
    side = int(H * scale)
    im = Image.new("L", (W, H))
    im.paste(square.resize((side, side), Image.LANCZOS), ((W - side) // 2, (H - side) // 2))
    return im


def drawn(job):
    """Run one of art.py's drawings and catch it before it is shrunk."""
    got = []
    keep, art.save = art.save, lambda img, name: got.append(img)
    try:
        job()
    finally:
        art.save = keep
    return got[0]


def stars(im, spots):
    d = ImageDraw.Draw(im)
    for x, y, r in spots:
        art.star(d, x * W, y * H, r * H)
    return im


def saturn():
    im = widen(drawn(art.saturn), 1.42)
    return stars(im, [(.06, .20, .050), (.09, .74, .034), (.04, .52, .016), (.94, .30, .034), (.95, .80, .050), (.90, .10, .018), (.17, .92, .018)])


def word(text):
    im = Image.new("L", (W, H))
    d = ImageDraw.Draw(im)
    for face in ("COOPBL.TTF", "georgiaz.ttf", "DejaVuSerif-BoldItalic.ttf"):
        try:
            f = ImageFont.truetype(face, 400)
            break
        except OSError:
            continue
    f = ImageFont.truetype(face, int(min(400 * 0.78 * W / d.textlength(text, font=f), H * 0.7)))
    d.text((W / 2, H / 2), text, font=f, fill=255, anchor="mm")
    return stars(im, [(.90, .18, .100), (.83, .10, .045), (.09, .82, .080), (.16, .91, .034), (.05, .24, .026), (.95, .86, .030), (.50, .09, .020)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cintu")
    ap.add_argument("--poses", type=int, default=8)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    art.S = 2304            # draw at full size, not at the small demo's
    art.A = 2
    jobs = {"saturn": saturn, "name": lambda: word(a.name), "butterfly": lambda: widen(drawn(lambda: art.butterfly("")), 1.18)}
    for i in range(a.poses):    # half a wingbeat, the film plays it there and back
        o = 0.62 + 0.38 * np.cos(np.pi * i / (a.poses - 1))
        jobs[f"flap{i}"] = lambda o=o: widen(drawn(lambda: art.butterfly("", o)), 1.18)
    for name, job in jobs.items():
        if name.startswith(a.only):
            job().save(OUT / f"{name}.png", compress_level=1)
