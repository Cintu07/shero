"""Four short films, each from one mask. The pictures come from tools/scenery.py.

    python tools/reels.py moon out/moon.mp4
    python tools/reels.py moon out/moon.png --sheet     a contact sheet

moon, forest and smoke fly a camera through the light with `shero fly`. wave shows
every step of its solve, from random glass to the picture, then slides the screen away.
"""
import argparse
import subprocess

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

import doc
from doc import Take, ease
from film import EXE, ROOT, read_holo

FPS = doc.FPS


class Reel:
    """Keys are (seconds, eye, look, lens, focus, blur). Everything else is a function of time."""
    fog, floor, beam = .0011, 1., ()
    window = False

    def __init__(self, name):
        self.z = np.array(sorted(read_holo(ROOT / f"out/{name}.holo")[1]))
        self.k = len(self.z)
        t = [k[0] for k in self.keys()]
        self.path = [PchipInterpolator(t, [k[i] if i < 3 else k[3:] for k in self.keys()]) for i in (1, 2, 3)]
        self.end = t[-1]

    def camera(self, t):
        t = float(np.clip(t, 0, self.end))
        return [p(t) for p in self.path]

    def screen(self, t):                               # where the moving screen is, and how bright
        return self.z[0], 0.

    def passing(self, w, eye, near):                   # a screen dims just before the camera goes through it
        return w * np.clip((np.abs(self.z - eye[2]) - .3) / near, 0, 1) ** 1.5

    def line(self, i):
        t = i / FPS
        zs, ws = self.screen(t)
        (e0, l0, lens), (e1, l1, _) = self.camera(t), self.camera(t + .5 / FPS)
        fade = min(1, (t + .05) / .9) ** 2 * (1 - ease(t, self.end - 1.5, self.end - .1))
        w = self.lit(t, e0) * fade
        air = self.air(t) * fade
        nums = [zs, ws * fade, *e0, *l0, *e1, *l1, lens[0], lens[2], lens[1], self.fog * air, 1.2 * air * self.glass(t), self.floor, *w]
        return " ".join(f"{v:.6f}" for v in nums)

    def air(self, t):
        return 1.

    def glass(self, t):
        return 1.


class Moon(Reel):
    """The screen goes from new moon to new moon, then all seven stay lit."""
    Y = -.24                                           # the moon hangs a little below the middle
    A, B, C, D = 1.2, 5.2, 6.4, 10.2                   # leave, reach full, leave, reach the last

    def keys(self):
        z = self.z
        near, mid = (0, self.Y, z[-1] - 10.4), (0, self.Y, z[-1])
        return [(0, near, mid, 34, 10.4, 0), (self.D + .7, near, mid, 34, 10.4, 0),
                (13.8, (-12, 1.0, 192), (0, -.3, 132), 30, 50, .08), (17.0, (-13.5, .3, 160), (0, -.4, 104), 30, 45, .08),
                (20.6, (-9.5, -.5, 138), (-.2, -.3, 100), 28, 33, .07), (23.8, (-5.4, -1.0, 124), (-.3, -.25, 104), 28, 19, .05)]

    def screen(self, t):
        z = self.z
        at = z[0] + (z[self.k // 2] - z[0]) * ease(t, self.A, self.B) + (z[-1] - z[self.k // 2]) * ease(t, self.C, self.D)
        return at, 1 - ease(t, self.D + .7, self.D + 1.5)

    def camera(self, t):
        e, l, n = super().camera(t)
        if t < self.D + .7:                            # ride along with the screen
            zs = self.screen(t)[0]
            back = 11.2 - .8 * ease(t, 0, self.A + 1)
            return np.array([0, self.Y, zs - back]), np.array([0, self.Y, zs]), np.array([34, back, 0])
        return e, l, n

    def lit(self, t, eye):
        on = np.array([ease(t, self.D + .6 + .07 * (self.k - 1 - i), self.D + 1.6 + .07 * (self.k - 1 - i)) for i in range(self.k)])
        return self.passing(.95 * on, eye, 4)

    def air(self, t):
        return .6 * ease(t, self.D + 1, 13)


class Forest(Reel):
    """Eight sheets of a wood, with a rider in the clearing."""
    fog, window = .0010, True

    def keys(self):
        return [(0, (0, -1.1, 11), (0, -.2, 90), 40, 30, .03), (4, (-.5, -1.35, 34), (0, -.5, 100), 40, 30, .04), (9, (.5, -1.55, 62), (0, -.75, 110), 38, 37, .04),
                (13.5, (-.6, -1.6, 80), (0, -.75, 116), 36, 19, .03), (18.5, (-.95, -1.65, 86.5), (.05, -.62, 112), 34, 12.6, .03)]

    def lit(self, t, eye):
        on = np.array([ease(t, .25 * (self.k - 1 - i) * .8, 1.6 + .25 * (self.k - 1 - i) * .8) for i in range(self.k)])
        return self.passing(np.where(np.arange(self.k) == 5, 1.6, .75) * on, eye, 7)

    def glass(self, t):
        return 0.


class Street(Reel):
    """A walk down the middle of a place, with something at the end of it."""
    fog, window = .0010, True
    tone, last = .85, 1.1                              # light on the sheets, and on the one at the end

    def lit(self, t, eye):
        far = np.arange(self.k)[::-1]
        on = np.array([ease(t, .16 * f, 1.8 + .16 * f) for f in far])
        return self.passing(np.where(far == 0, self.last, self.tone) * on, eye, 6)

    def glass(self, t):
        return 0.


class Gates(Street):
    """Under the shrine gates, and out of the last one to the moon."""

    def keys(self):
        return [(0, (0, -1.2, 9), (0, -.2, 80), 36, 30, .03), (5, (-.35, -1.45, 44), (.05, -.4, 110), 36, 26, .04), (10, (.35, -1.55, 80), (0, -.45, 130), 38, 28, .04),
                (14, (.1, -1.6, 104), (0, -.35, 160), 42, 45, .03), (18, (0, -1.6, 134), (0, -.45, 160), 40, 26, .02), (21, (0, -1.65, 146), (0, -.55, 160), 38, 14, .01)]


class Cathedral(Street):
    """Up the nave to the round window."""

    def keys(self):
        return [(0, (.3, -.2, 9), (0, .1, 80), 34, 30, .03), (5, (-.5, -.9, 44), (.05, 0, 110), 34, 26, .04), (10, (.35, -1.4, 80), (0, .1, 130), 34, 28, .04),
                (14, (.05, -1.6, 104), (0, .2, 160), 38, 45, .03), (18, (0, -1.7, 134), (0, 0, 160), 37, 26, .02), (21, (0, -1.7, 145.5), (0, -.1, 160), 36, 14.5, .01)]


class City(Street):
    """Down a wet street to someone waiting, with a tower far behind."""
    tone, last = 1.15, 1.6

    def keys(self):
        return [(0, (.2, -.9, 9), (0, 0, 80), 36, 30, .03), (5, (.5, -1.4, 38), (.1, -.3, 107), 36, 26, .04), (10, (.05, -1.6, 62), (0, -.4, 112), 38, 28, .04),
                (14.5, (.1, -1.75, 76), (-.25, -.4, 110), 40, 24, .03), (19, (.15, -1.85, 84), (-.4, -.25, 108), 38, 16, .02)]


class Smoke(Reel):
    """One screen moves back and the plume climbs. Then every moment of it at once."""
    fog = .0016
    A, B = .8, 9.6

    def keys(self):
        z = self.z
        return [(0, (0, 0, z[0] - 14.3), (0, 0, z[0]), 34, 14.3, 0), (self.B, (0, 0, z[-1] - 13.3), (0, 0, z[-1]), 34, 13.3, 0), (self.B + .6, (0, 0, z[-1] - 13.3), (0, 0, z[-1]), 34, 13.3, 0),
                (12.8, (-11, 1.5, 93), (0, -.3, 64), 28, 26, .06), (16.0, (-15.5, .6, 84), (0, -.4, 62), 28, 21, .06), (19.6, (-10, -.7, 88), (0, -.4, 66), 26, 19, .05)]

    def screen(self, t):
        u = np.clip((t - self.A) / (self.B - self.A), 0, 1)
        u = u + .08 * np.sin(2 * np.pi * u) / (2 * np.pi)
        return self.z[0] + (self.z[-1] - self.z[0]) * u, 1 - ease(t, self.B + .6, self.B + 1.6)

    def camera(self, t):
        if t < self.B + .6:
            zs = self.screen(t)[0]
            back = 14.3 - ease(t, 0, 6)
            return np.array([0, 0, zs - back]), np.array([0, 0, zs]), np.array([34, back, 0])
        return super().camera(t)

    def lit(self, t, eye):
        return self.passing(np.full(self.k, .85) * ease(t, self.B + .5, self.B + 2), eye, 3)

    def air(self, t):
        return ease(t, self.B + .5, self.B + 2.4)


class Learn:
    """One film frame for each step of the solve, with a slow learning rate."""
    captions = ()
    STEPS, HOLD, AWAY = 288, 60, 84

    def __init__(self, w=doc.W, h=doc.H, every=1):
        self.w, self.h, self.every = w, h, every

    def frames(self):
        n, size = self.w * self.h, ["--width", str(self.w), "--height", str(self.h)]
        p = subprocess.Popen([str(EXE), "learn", str(ROOT / "out/wave.holo"), str(ROOT / "art/wave/00.png") + "@60", "--n", "4096", "--wide", "--lambda", "638", "--light", "30",
                              "--lr", ".0045", "--iters", str(self.STEPS), *size], stdout=subprocess.PIPE)
        for i in range(self.STEPS):
            f = np.frombuffer(p.stdout.read(n), np.uint8).reshape(self.h, self.w)
            if i % self.every == 0:
                yield (f * min(1, (i + 1) / 20)).astype(np.uint8)
        assert p.wait() == 0
        z = [60.] * self.HOLD + list(60 + 26 * np.linspace(0, 1, self.AWAY) ** 2.2)
        rows = [f"{v:.5f} {1 - ease(i, self.HOLD + self.AWAY - 26, self.HOLD + self.AWAY - 2):.5f} 1 0 0" for i, v in enumerate(z)][:: self.every]
        p = subprocess.Popen([str(EXE), "sweep", str(ROOT / "out/wave.holo"), *size], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        p.stdin.write(("\n".join(rows) + "\n").encode())
        p.stdin.close()
        for _ in rows:
            yield np.frombuffer(p.stdout.read(n), np.uint8).reshape(self.h, self.w)
        assert p.wait() == 0


REELS = {"moon": Moon, "forest": Forest, "smoke": Smoke, "gates": Gates, "cathedral": Cathedral, "city": City}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("film", choices=[*REELS, "wave"])
    ap.add_argument("out")
    ap.add_argument("--sheet", action="store_true", help="a contact sheet instead of the film")
    a = ap.parse_args()
    if a.film == "wave":
        take = Learn(640, 360, 20) if a.sheet else Learn()
    else:
        reel, holo = REELS[a.film](a.film), ROOT / f"out/{a.film}.holo"
        n = round(reel.end * FPS)
        take = Take(holo, map(reel.line, range(8, n, n // 20)), 640, 360, 64, reel.window) if a.sheet else Take(holo, map(reel.line, range(n)), wide=reel.window)
    if a.sheet:
        pal = (255 * np.stack(doc.ramp(), 1)).astype(np.uint8)
        got = [pal[f] for f in take.frames()]
        got += [np.zeros_like(got[0])] * (-len(got) % 4)
        Image.fromarray(np.vstack([np.hstack(got[i : i + 4]) for i in range(0, len(got), 4)])).save(a.out)
    else:
        doc.render([take], a.out)
        for f in (ROOT / "out").glob(f"_ramp{doc.os.getpid()}.cube"):
            f.unlink()
