"""Cuts the twelve horses out of Muybridge's 1878 plate, "The Horse in Motion".

    python tools/horse.py plate.jpg

The plate is in the public domain. The 5694 x 3510 scan this expects is
https://commons.wikimedia.org/wiki/File:The_Horse_in_Motion_high_res.jpg
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_opening, distance_transform_edt, gaussian_filter, label

Image.MAX_IMAGE_PIXELS = None
OUT = Path(__file__).resolve().parent.parent / "art" / "horse"
W, H = 4096, 2304
S = 5694 / 1900                                  # the boxes below were read off a 1900 px copy
COLS, ROWS = (44, 501, 957, 1412), (72, 370, 668)
GROUND = ((298, 299, 298, 300), (599, 599, 599, 600), (895, 895, 895, 895))
PW = 432
SCALE = 9.0 / S                                  # plate pixels to mask pixels


def cut(plate, r, c):
    x0, y0, y1 = COLS[c] + 6, ROWS[r], GROUND[r][c]
    a = plate[int(y0 * S) : int((y1 + 1) * S), int(x0 * S) : int((x0 + PW - 12) * S)]
    dark = gaussian_filter(a, 1.2) < 88
    solid = binary_opening(dark, iterations=5)                 # the ruled lines are thinner than a leg
    lab, _ = label(binary_dilation(solid, iterations=2))
    size = np.bincount(lab.ravel())
    size[0] = 0
    body = lab == size.argmax()
    return (body & dark).astype(float)


def main():
    plate = np.asarray(Image.open(sys.argv[1]).convert("L"), float)
    assert plate.shape == (3510, 5694), "wrong scan"
    OUT.mkdir(parents=True, exist_ok=True)
    order = [(2, 3)] + [(r, c) for r in range(3) for c in range(4)][:11]          # standing, then the gallop
    for i, (r, c) in enumerate(order):
        m = cut(plate, r, c)
        # Hold the rider still: the middle of the top third is the head and back.
        top = m[: m.shape[0] // 3]
        cx = (top.sum(0) * np.arange(m.shape[1])).sum() / top.sum() - 56 * S
        w, h = round(m.shape[1] * SCALE), round(m.shape[0] * SCALE)
        big = np.asarray(Image.fromarray((255 * m).astype(np.uint8)).resize((w, h), Image.BICUBIC), float) / 255
        big = np.clip((gaussian_filter(big, 5) - .5) * 5 + .5, 0, 1)
        d = distance_transform_edt(big > .5)
        light = .62 + .38 * np.exp(-d / 26)                     # brighter along the outline
        out = np.zeros((H, W))
        x, y = round(W / 2 - cx * SCALE), H - 40 - h
        sx, sy = max(0, -x), max(0, -y)
        part = (big * light)[sy:, sx : sx + W - max(0, x)]
        out[max(0, y) : max(0, y) + part.shape[0], max(0, x) : max(0, x) + part.shape[1]] = part
        Image.fromarray((255 * out).astype(np.uint8)).save(OUT / f"{i:02d}.png", compress_level=1)
    print(f"12 pictures in {OUT}")


if __name__ == "__main__":
    main()
