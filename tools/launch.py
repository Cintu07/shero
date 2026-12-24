"""The launch film: Muybridge's twelve photographs of 1878, all in one mask.

    python tools/horse.py plate.jpg
    build/shero solve out/horse.holo (the command is in the readme)
    python tools/launch.py out/launch.mp4 [--sheet preview.png]

One take. It starts on a screen in front of the mask, then the camera leaves the axis
and the other distances are lit too. `shero fly` does the light and the camera.
"""
import argparse
import subprocess
import threading

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

import doc
from film import EXE, ROOT, read_holo

FPS = doc.FPS
HOLO = ROOT / "out/horse.holo"
Z = np.array(sorted(read_holo(HOLO)[1]))
K = len(Z)
BACK = 13.3                      # a 34 degree lens this far from a screen just sees all of it

STILL, SLIDE, RUN, OUT, END = 2.8, 4.6, 8.3, 9.0, 28.4

# seconds: camera, what it looks at, lens, focus, depth of field
KEYS = [
    (OUT,   (0, 0, Z[1] - BACK), (0, 0, Z[1]),    34, 13.3, .00),
    (11.6,  (-10, .9, 24),       (1.0, 0, 62),    42, 29,   .08),
    (14.4,  (-31, 6.2, 20),      (1, .4, 82),     32, 56,   .14),
    (16.8,  (-20, 2.4, 58),      (1, .1, 92),     33, 34,   .14),
    (20.0,  (-14, .8, 122),      (1, -.1, 150),   37, 25,   .10),
    (22.0,  (-19, 2.6, 184),     (0, -.1, 146),   36, 34,   .08),
    (23.8,  (3, 3.8, 222),       (0, .2, 125),    33, 62,   .10),
    (25.6,  (14, 3.4, 142),      (0, .3, 30),     28, 118,  .12),
    (END,   (6.5, 1.3, 40),      (0, .5, 0),      24, 41,   .06),
]


def ease(t, a, b):
    u = np.clip((t - a) / (b - a), 0, 1)
    return u * u * u * (u * (6 * u - 15) + 10)


T = [k[0] for k in KEYS]
EYE, LOOK, LENS = (PchipInterpolator(T, [k[i] if i < 3 else k[3:] for k in KEYS]) for i in (1, 2, 3))


def pose(t):
    """Which of the eleven galloping pictures is lit. A stride takes 22 frames."""
    f = round(t * FPS) - round(SLIDE * FPS)
    return 1 + f // 2 % (K - 1)


def camera(t, zs):
    if t < OUT:
        push = .9 * ease(t, 0, STILL + 1)
        return (0, 0, zs - BACK - 1.1 + push), (0, 0, zs), (34, BACK, 0)
    t = min(t, END)
    return EYE(t), LOOK(t), LENS(t)


def line(i):
    t = i / FPS
    w = np.zeros(K)
    if t < SLIDE:
        zs = Z[0] + (Z[1] - Z[0]) * ease(t, STILL, SLIDE)
        ws = 1.
    else:
        k, ws = pose(t), 0.
        zs = Z[k]
        if t < RUN:
            w[k] = 1
        else:                                    # stop following the screen, and light the rest
            k = 1 + int(max(0, t - OUT - .5) * 9) % (K - 1)
            zs = Z[k]
            # The standing horse is right in front of the lens until the camera has backed away.
            on = np.array([ease(t, OUT + .1 * j, OUT + .8 + .1 * j) for j in range(K)])
            on[0] = ease(t, 11.6, 13.0)
            glow = np.exp(-.5 * ((np.arange(K) - k) / .45) ** 2)
            w = .55 * on + glow * (1 - .1 * on)
            w[0] *= on[0]
            # From the far end the horses go out one after another, until only the glass is left.
            off = np.array([1 - ease(t, 26.3 - .13 * j, 27.1 - .13 * j) for j in range(K)])
            w = w * off
    e0, l0, lens = camera(t, zs)
    e1, l1, _ = camera(t + .5 / FPS, zs)
    fade = min(1, t / .9) ** 2 * (1 - ease(t, END + .6, END + 2.2))
    air = ease(t, 11.0, 13.4) * fade
    floor = 1.
    fov, focus, blur = lens
    nums = [zs, ws * fade, *e0, *l0, *e1, *l1, fov, blur, focus, .0011 * air, 1.25 * air, floor, *(w * fade)]
    return " ".join(f"{v:.6f}" for v in nums)


class Take:
    captions = ()

    def __init__(self, frames, w=doc.W, h=doc.H, samples=40):
        self.lines, self.w, self.h, self.samples = [line(i) for i in frames], w, h, samples

    def frames(self):
        p = subprocess.Popen([str(EXE), "fly", str(HOLO), "--width", str(self.w), "--height", str(self.h), "--size", str(self.samples)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        threading.Thread(target=lambda: (p.stdin.write(("\n".join(self.lines) + "\n").encode()), p.stdin.close()), daemon=True).start()
        for _ in self.lines:
            buf = p.stdout.read(self.w * self.h)
            assert len(buf) == self.w * self.h, "shero stopped early"
            yield np.frombuffer(buf, np.uint8).reshape(self.h, self.w)
        p.wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sheet", action="store_true", help="a contact sheet, one picture every 0.9 s")
    a = ap.parse_args()
    total = round((END + 2.3) * FPS)
    if a.sheet:
        pal = (255 * np.stack(doc.ramp(), 1)).astype(np.uint8)
        got = [pal[f] for f in Take(range(12, total, 22), 640, 360, 48).frames()]
        got += [np.zeros_like(got[0])] * (-len(got) % 4)
        Image.fromarray(np.vstack([np.hstack(got[i : i + 4]) for i in range(0, len(got), 4)])).save(a.out)
    else:
        doc.render([Take(range(total))], a.out)
        for f in (ROOT / "out").glob(f"_ramp{doc.os.getpid()}.cube"):
            f.unlink()
