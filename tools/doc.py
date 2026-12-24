"""The case films. Everything on screen is light propagated from a solved mask by
shero, then graded like a print coming up under a darkroom lamp.

    python tools/doc.py exhibit out/exhibit_a.mp4
    python tools/doc.py hallway out/hallway.mp4
    python tools/doc.py first   out/first_red.mp4
    python tools/doc.py photos  out/photos.mp4      your own pictures, from out/photos.holo
    ... --stills        a contact sheet instead of the film

A film is a list of shots. A shot is a mask, one distance per frame, and captions.
"""
import argparse
import os
import socket
import subprocess
import threading
from pathlib import Path
from queue import Queue

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from film import EXE, ROOT, read_holo

W, H, FPS = 3840, 2160, 24
rng = np.random.default_rng(1)


# ---------------------------------------------------------------- moves in depth
def hold(z, s):
    return [z] * round(s * FPS)


def go(a, b, s):
    n = round(s * FPS)
    t = np.arange(1, n + 1) / n
    return list(a + (b - a) * t * t * t * (t * (6 * t - 15) + 10))


# ---------------------------------------------------------------- captions
def typeface(size, bold=False):
    for f in (("LTYPEB.TTF", "courbd.ttf") if bold else ("LTYPE.TTF", "cour.ttf")) + ("DejaVuSansMono.ttf",):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


class Caption:
    """Typed out letter by letter, held, then cut. Times are seconds into the shot."""

    def __init__(self, text, start, end, where="low", size=62, speed=22):
        self.lines, self.start, self.end, self.where, self.speed = text.split("\n"), start, end, where, speed
        self.font = typeface(size, bold=where == "title")
        self.lead = int(size * 1.55)
        self.cache = {}

    def draw(self, t):
        if not self.start <= t < self.end:
            return None
        total = sum(map(len, self.lines))
        n = min(total, int((t - self.start) * self.speed) + 1)
        blink = n < total or int(t * 2.2) % 2 == 0
        key = (n, blink)
        if key not in self.cache:
            im = Image.new("L", (W, H))
            d = ImageDraw.Draw(im)
            tall = self.lead * len(self.lines)
            wide = max(d.textlength(s, font=self.font) for s in self.lines)
            x = 190 if self.where != "title" else (W - wide) / 2
            y = H - 190 - tall if self.where == "low" else (H - tall) / 2 if self.where == "title" else 170
            left = n
            for s in self.lines:
                part = s[: max(left, 0)]
                d.text((x, y), part, font=self.font, fill=255)
                if 0 < left <= len(s) and blink:
                    cx = x + d.textlength(part, font=self.font) + 8
                    d.rectangle((cx, y + self.lead * .08, cx + self.font.size * .52, y + self.lead * .62), fill=215)
                left -= len(s)
                y += self.lead
            a = np.asarray(im.filter(ImageFilter.GaussianBlur(1.3)), np.float32)
            wear = np.asarray(Image.fromarray((rng.random((H // 6, W // 6)) * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32) / 255
            a = np.clip(a * (.72 + .42 * wear), 0, 255).astype(np.uint8)
            self.cache = {key: a}
        return self.cache[key]


# ---------------------------------------------------------------- shots
class Shot:
    def __init__(self, holo, zs, captions=(), zoom=(1.0, 1.05), gain=1.0, fin=0, fout=0, flicker=.02, tag=True):
        self.holo, self.zs, self.captions, self.zoom, self.gain = holo, zs, list(captions), zoom, gain
        self.fin, self.fout, self.flicker, self.tag = fin, fout, flicker, tag

    def frames(self):
        n = len(self.zs)
        if self.holo is None:
            for _ in range(n):
                yield np.zeros((H, W), np.uint8)
            return
        weave = np.cumsum(rng.normal(size=(n, 2)), 0)
        weave = weave - np.array([np.convolve(w, np.ones(25) / 25, "same") for w in weave.T]).T     # a loose film gate
        rows = []
        for i, z in enumerate(self.zs):
            u = i / max(n - 1, 1)
            zoom = self.zoom[0] + (self.zoom[1] - self.zoom[0]) * u
            g = self.gain if np.isscalar(self.gain) else self.gain[i]
            g *= 1 + self.flicker * rng.normal()
            if self.fin:
                g *= min(1, (i + 1) / self.fin) ** 1.5
            if self.fout:
                g *= min(1, (n - 1 - i) / self.fout) ** 1.5
            dx, dy = 1.1 * weave[i]
            rows.append(f"{z:.6f} {g:.5f} {zoom:.6f} {dx:.3f} {dy:.3f}")
        p = subprocess.Popen([str(EXE), "sweep", str(self.holo), "--width", str(W), "--height", str(H)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

        def feed():
            p.stdin.write(("\n".join(rows) + "\n").encode())
            p.stdin.close()

        threading.Thread(target=feed, daemon=True).start()
        for _ in rows:
            buf = np.empty(W * H, np.uint8)
            view, got = memoryview(buf), 0
            while got < W * H:
                k = p.stdout.readinto(view[got:])
                assert k, "shero stopped early"
                got += k
            yield buf.reshape(H, W)
        p.wait()


def ease(t, a, b):
    u = np.clip((t - a) / (b - a), 0, 1)
    return u * u * u * (u * (6 * u - 15) + 10)


class Take:
    """A shot from a camera that can go anywhere. Each line is one frame for `shero fly`."""
    captions = ()

    def __init__(self, holo, lines, w=W, h=H, samples=40, wide=False):
        self.lines, self.w, self.h = list(lines), w, h
        self.cmd = [str(EXE), "fly", str(holo), "--width", str(w), "--height", str(h), "--size", str(samples)] + ["--wide"] * wide

    def frames(self):
        p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        threading.Thread(target=lambda: (p.stdin.write(("\n".join(self.lines) + "\n").encode()), p.stdin.close()), daemon=True).start()
        for _ in self.lines:
            buf = p.stdout.read(self.w * self.h)
            assert len(buf) == self.w * self.h, "shero stopped early"
            yield np.frombuffer(buf, np.uint8).reshape(self.h, self.w)
        p.wait()


def broken(src, dst, keep, gap=16, seed=4, pieces=26):
    """Copy a mask with pieces knocked out of it. Returns the share left.

    The glass cracks along the borders between random points. keep picks the pieces
    that survive. Missing glass is a phase of NaN, which the engine lets nothing through."""
    from scipy.spatial import cKDTree
    raw = bytearray(Path(src).read_bytes())
    n, _, k = np.frombuffer(raw, "<i4", 3, 8)
    r = np.random.default_rng(seed)
    p = r.random((pieces, 2)) * n
    p = p + .35 * (np.array([.44, .47]) * n - p) * r.random((pieces, 1))     # finer near the blow
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    q = np.stack([x.ravel(), y.ravel()], 1)
    d, i = cKDTree(p).query(q, k=2, workers=-1)
    a, b = p[i[:, 0]], p[i[:, 1]]
    wall = (((a + b) / 2 - q) * (b - a)).sum(1) / np.linalg.norm(b - a, axis=1)
    order = np.argsort(np.hypot(*(p - np.array([.44, .47]) * n).T))
    alive = np.zeros(pieces, bool)
    alive[order[keep(pieces)]] = True
    ok = alive[i[:, 0]] & (wall > gap / 2)
    phi = np.frombuffer(raw, "<f4", n * n, 36 + 16 * k).copy()
    phi[~ok] = np.nan
    raw[36 + 16 * k :] = phi.tobytes()
    # The picture's own field falls with the area left, so open the lens to match.
    share = ok.mean()
    scale = np.frombuffer(raw, "<f8", k, 36 + 8 * k) / share**.5
    raw[36 + 8 * k : 36 + 16 * k] = scale.tobytes()
    Path(dst).write_bytes(raw)
    return float(share)


# ---------------------------------------------------------------- the films
def exhibit():
    case = ROOT / "out/case.holo"
    a, b, c, d = sorted(read_holo(case)[1])
    left = {}
    for name, keep in (("half", lambda n: np.arange(0, n, 2)), ("shard", lambda n: np.arange(0, 4))):
        left[name] = broken(case, ROOT / f"out/_case_{name}.holo", keep, gap=16)
    pct = {k: round(100 * v) for k, v in left.items()}
    C = Caption
    yield Shot(None, hold(0, 3.4), [C("EXHIBIT A", .5, 3.2, "title", 120, 14)])
    yield Shot(case, hold(a + 17, 1.0) + go(a + 17, a, 3.2) + hold(a, 3.0), [C("one sheet of glass.\nto the eye, it is blank.", .5, 3.6), C("then someone moved the screen.", 4.5, 7.2)], (1.0, 1.06), fin=30)
    yield Shot(case, go(a, b, 2.6) + hold(b, 3.0), [C(f"{b:.0f} mm", 2.7, 5.6)], (1.06, 1.0))
    yield Shot(case, go(b, c, 2.4) + hold(c, 2.6), [C(f"{c:.0f} mm", 2.5, 5.0)], (1.0, 1.05))
    yield Shot(case, go(c, d, 2.8) + hold(d, 2.8), [C(f"{d:.0f} mm", 2.9, 5.6)], (1.05, 1.16))
    yield Shot(None, hold(0, 3.0), [C("so they broke it.", .5, 2.8, "title", 76, 20)])
    yield Shot(ROOT / "out/_case_half.holo", go(d - 5, d, 1.6) + hold(d, 2.2), [C(f"{pct['half']}% of the glass left", .4, 3.7)], (1.0, 1.04), flicker=.05)
    yield Shot(ROOT / "out/_case_shard.holo", go(d - 6, d, 2.0) + hold(d, 4.4), [C(f"{pct['shard']}% left.", .4, 3.2), C("it is still watching.", 3.7, 6.3)], (1.04, 1.16), fout=22, flicker=.05)


def hallway():
    m = ROOT / "out/hall.holo"
    z = sorted(read_holo(m)[1])
    C = Caption
    yield Shot(None, hold(0, 3.0), [C("nothing in this glass moves.\nonly the screen does.", .4, 2.9, "title", 76, 24)])
    path, marks = hold(z[0], 2.6), []
    for i, (u, v) in enumerate(zip(z, z[1:])):
        path += go(u, v, .42)
        marks.append(len(path) / FPS)
        path += hold(v, [1.5, 1.3, 1.15, 1.0, .85, .7, 0][i])
    path += hold(z[-1], 2.4)
    caps = [C(f"{z[0]:.0f} mm", .3, 2.5)] + [C(f"{v:.0f} mm", t, t + .8, speed=60) for v, t in zip(z[1:-1], marks)]
    # The room gets darker as they block the door, so the lens opens up.
    open_up = np.interp(path, [z[0], z[3], z[-1]], [1.1, 1.35, 2.1])
    yield Shot(m, path, caps, (1.0, 1.09), gain=open_up, fin=20, flicker=.035)
    yield Shot(None, hold(0, 1.6), [])


def first():
    m, beat = ROOT / "out/wide_red.holo", ROOT / "out/beat_red.holo"
    a, b, c = sorted(read_holo(m)[1])
    z = sorted(read_holo(beat)[1])
    C = Caption
    yield Shot(m, hold(a, 2.0) + go(a, b, 1.9) + hold(b, 1.9) + go(b, c, 1.9) + hold(c, 2.4), [C(f"{a:.0f} mm", .3, 1.9), C(f"{b:.0f} mm", 3.95, 5.7), C(f"{c:.0f} mm", 7.75, 10.0)], (1.0, 1.07), fout=8)
    loop, path = z + z[-2:0:-1], hold(z[0], .6)
    for _ in range(3):
        for v in loop[1:] + loop[:1]:
            path += [v] * 4
    yield Shot(beat, path + hold(z[0], .9), [], (1.0, 1.05), fin=8, fout=14)


def album():
    """Any mask, no captions: rest on each picture, then move to the next."""
    m = ROOT / "out/photos.holo"
    z = sorted(read_holo(m)[1])
    path = hold(z[0], 2.2)
    for a, b in zip(z, z[1:]):
        path += go(a, b, 2.0) + hold(b, 2.2)
    yield Shot(m, path + hold(z[-1], 1.2), [], (1.0, 1.07), fin=14, fout=20)


# ---------------------------------------------------------------- the look
def ramp():
    """Safelight: black, dried blood, lamp red, then paper."""
    x = [0, .10, .34, .62, .84, 1]
    r, g, b = [.012, .070, .43, .80, .955, .985], [.007, .012, .035, .15, .60, .90], [.008, .014, .032, .085, .43, .79]
    t = np.arange(256) / 255
    return [np.interp(t, x, c) for c in (r, g, b)]


def grade(tmp):
    """ffmpeg filter graph: tone, halation, vignette, captions, grain."""
    # The ramp as a 3D lookup is overkill for one channel, so it goes in as a 1D .cube.
    r, g, b = ramp()
    cube = tmp / f"_ramp{os.getpid()}.cube"
    cube.write_text("LUT_1D_SIZE 256\n" + "\n".join(f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in zip(r, g, b)) + "\n")
    lut = cube.relative_to(ROOT).as_posix()
    return (
        f"[0:v]format=gbrp,lut1d=file={lut}:interp=linear,split[s][h];"
        # Film halation: bright areas bleed red through the base.
        "[h]scale=480:270:flags=area,colorlevels=rimin=0.30:gimin=0.5:bimin=0.6,gblur=sigma=9,scale=3840:2160:flags=bilinear,colorchannelmixer=rr=0.62:gg=0.16:bb=0.10,format=gbrp[glow];"
        "[s][glow]blend=all_mode=screen,vignette=angle=0.62:mode=forward,format=gbrp[pic];"
        "[1:v]format=gbrp,colorchannelmixer=rr=0.93:gg=0.86:bb=0.76[cap];"
        "[pic][cap]blend=all_mode=screen[t];"
        "[t]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,noise=c0s=11:c0f=t[out]")


def render(shots, out):
    tmp = ROOT / "out"
    # Two raw streams, picture and captions, each on its own pipe. Windows has no
    # /dev/fd, so the captions go through a local socket.
    srv = socket.create_server(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    raw = ["-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", str(FPS), "-thread_queue_size", "8"]
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", *raw, "-i", "-", *raw, "-i", f"tcp://127.0.0.1:{port}", "-filter_complex", grade(tmp), "-map", "[out]",
         "-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", "20", "-b:v", "0", "-maxrate", "95M", "-bufsize", "190M", "-profile:v", "high",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE, cwd=ROOT)
    q, blank, total = Queue(8), np.zeros((H, W), np.uint8), 0

    def captions():
        conn, _ = srv.accept()
        with conn:
            while (a := q.get()) is not None:
                conn.sendall(memoryview(a).cast("B"))

    side = threading.Thread(target=captions, daemon=True)
    side.start()
    for shot in shots:
        for i, f in enumerate(shot.frames()):
            cap = blank
            for c in shot.captions:
                got = c.draw(i / FPS)
                cap = got if got is not None else cap
            q.put(np.ascontiguousarray(cap))
            ff.stdin.write(memoryview(np.ascontiguousarray(f)).cast("B"))
            total += 1
    q.put(None)
    side.join()
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    print(f"{total} frames, {total / FPS:.1f} s -> {out}")


def stills(shots, out):
    """The last held frame of every shot, through the same ramp."""
    pal = (255 * np.stack(ramp(), 1)).astype(np.uint8)
    tiles = []
    for s in shots:
        if s.holo is None:
            continue
        s.zs = [s.zs[-1]]
        s.fin = s.fout = 0
        f = next(s.frames())
        tiles.append(Image.fromarray(pal[f]).resize((960, 540), Image.BOX))
    sheet = Image.new("RGB", (3 * 960, (len(tiles) + 2) // 3 * 540))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i % 3 * 960, i // 3 * 540))
    sheet.save(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("film", choices=["exhibit", "hallway", "first", "photos"])
    ap.add_argument("out")
    ap.add_argument("--stills", action="store_true")
    a = ap.parse_args()
    shots = {"exhibit": exhibit, "hallway": hallway, "first": first, "photos": album}[a.film]()
    (stills if a.stills else render)(shots, a.out)
    for t in [*(ROOT / "out").glob("_case_*.holo"), *(ROOT / "out").glob(f"_ramp{os.getpid()}.cube")]:
        t.unlink()
