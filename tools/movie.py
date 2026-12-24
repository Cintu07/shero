"""The 4K film: only what the screen shows, 16:9.

    python tools/movie.py out/movie_4k.mp4 [--check]

out/wide.holo is one mask holding the three pictures and out/beat.holo is one
holding the wingbeat. Every frame is propagated from them by shero.
--check writes a contact sheet of key moments instead of the film.
"""
import argparse
import subprocess
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from film import EXE, FPS, ROOT, palette, read_holo

W, H = 3840, 2160


def light(holo, zs):
    """One grey W x H frame per distance."""
    p = subprocess.Popen([str(EXE), "sweep", str(holo), "--width", str(W), "--height", str(H)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

    def feed():
        p.stdin.write(("\n".join(f"{z:.6f}" for z in zs) + "\n").encode())
        p.stdin.close()

    threading.Thread(target=feed, daemon=True).start()
    for _ in zs:
        buf = np.empty(W * H, np.uint8)
        view, got = memoryview(buf), 0
        while got < W * H:
            k = p.stdout.readinto(view[got:])
            assert k, "shero stopped early"
            got += k
        yield buf
    p.wait()


def shot(name, zs):
    """Grey frames. Repeated distances are only propagated once."""
    keep = [i for i in range(len(zs)) if i == 0 or zs[i] != zs[i - 1]]
    runs = [b - a for a, b in zip(keep, keep[1:] + [len(zs)])]
    for n, frame in zip(runs, light(ROOT / f"out/{name}.holo", [zs[i] for i in keep])):
        for _ in range(n):
            yield frame


def ease(a, b, seconds):
    t = np.arange(1, int(seconds * FPS) + 1) / int(seconds * FPS)
    return list(a + (b - a) * t * t * (3 - 2 * t))


def scenes():
    """(mask, distances, frames to fade in, frames to fade out)"""
    rest = lambda z, s: [z] * int(s * FPS)
    a, b, c = sorted(read_holo(ROOT / "out/wide.holo")[1])
    z = sorted(read_holo(ROOT / "out/beat.holo")[1])
    yield "wide", rest(a, 1.7) + ease(a, b, 1.5) + rest(b, 1.7) + ease(b, c, 1.5) + rest(c, 2.0), 1, 18
    loop = z + z[-2:0:-1]
    beat = rest(z[0], 0.7)
    for _ in range(3):
        for u, v in zip(loop, loop[1:] + loop[:1]):
            beat += ease(u, v, 5 / FPS) + [v] * 6
    yield "beat", beat + rest(z[0], 0.8), 18, 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        g = sorted(read_holo(ROOT / "out/wide.holo")[1])
        z = sorted(read_holo(ROOT / "out/beat.holo")[1])
        tiles = list(shot("wide", [g[0], g[0] + 9, g[1], g[2]])) + list(shot("beat", [z[2], z[5]]))
        sheet = Image.new("RGB", (3 * 960, 2 * 540))
        for i, f in enumerate(tiles):
            im = Image.fromarray(palette()[f.reshape(H, W)])
            if i == 0:
                im.crop((1400, 600, 2360, 1140)).save(Path(a.out).with_name("detail.png"))
            sheet.paste(im.resize((960, 540), Image.BOX), (i % 3 * 960, i // 3 * 540))
        sheet.save(a.out)
        return
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-vf", "format=gbrp,lutrgb=r=255*pow(val/255\\,3):g=255*pow(val/255\\,0.9):b=255*(0.55*pow(val/255\\,2)+0.45*pow(val/255\\,3)),"
                "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
         "-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", "21", "-b:v", "0", "-maxrate", "90M", "-bufsize", "180M",
         "-profile:v", "high", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", a.out],
        stdin=subprocess.PIPE)
    total = 0
    for name, zs, fin, fout in scenes():
        for i, f in enumerate(shot(name, zs)):
            k = min(1.0, (i + 1) / fin, (len(zs) - i) / fout)
            ff.stdin.write(f if k == 1 else (f * np.float32(k)).astype(np.uint8))
        total += len(zs)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    print(f"{total} frames, {total / FPS:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
