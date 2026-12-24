"""A hologram for an ordinary laser printer: black dots on clear film.

    python tools/card.py out/card.pdf --test out/card_test.png
    python tools/card.py out/mine.pdf --name "hello" --pictures a.png b.png c.png

Each patch hides one picture. Shine a laser pointer through it at a wall a few metres
away and the picture appears beside the bright spot, with an upside-down twin on the
other side. A printed dot can only block light, so the twin cannot be avoided.

The wall is in the far field, so a patch repeats one small tile and it does not matter
where on the patch the beam lands.
"""
import argparse
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parent.parent
DPI = 1200                       # raster of the page
N = 128                          # tile, in cells
BOX = (6, 60, -48, 48)           # where the picture lands: rows above centre, columns
LAMBDA = 650e-9
BEAM = 3.5e-3                    # 1/e^2 diameter of a laser pointer
CELL = 2 * 25.4e-3 / DPI         # normal cell: 2 x 2 printer dots, 42 um


def word(text):
    """The name as a picture that fills the box: thick letters survive a rough print."""
    f = ImageFont.truetype("ariblk.ttf", 400)
    b = f.getbbox(text)
    im = Image.new("L", (b[2] - b[0] + 20, b[3] - b[1] + 20))
    ImageDraw.Draw(im).text((10 - b[0], 10 - b[1]), text, 255, f)
    return im


def load(pic):
    if isinstance(pic, Image.Image):
        return pic, False
    im = Image.open(pic).convert("L")
    im = im.crop(im.point(lambda v: 255 * (v > 90)).getbbox())       # fill the box
    return im, im.height > im.width


def target(pic):
    r0, r1, c0, c1 = BOX
    im, tall = load(pic)
    if tall:                     # solved lying down, then the tile is turned upright
        im = im.transpose(Image.ROTATE_90)
    im.thumbnail((c1 - c0, r1 - r0), Image.BOX)
    a = np.asarray(im, float) / 255
    t = np.zeros((N, N))
    y = N // 2 - (r0 + r1) // 2 - a.shape[0] // 2
    x = N // 2 + (c0 + c1) // 2 - a.shape[1] // 2
    t[y : y + a.shape[0], x : x + a.shape[1]] = a
    return t                     # centred, row 0 at the top of the wall


def window(cell, n=N):
    x = (np.arange(n) - n / 2) * cell
    g = np.exp(-(x / (BEAM / 2)) ** 2)
    return np.outer(g, g)


def solve(path, cell=CELL, iters=500, share=.05, seed=0):
    """Finds a 0/1 tile. Every step tests it with the beam in new places."""
    rng = np.random.default_rng(seed)
    t = np.fft.ifftshift(np.sqrt(target(path)))
    r0, r1, c0, c1 = BOX
    care = np.zeros((N, N))
    care[N // 2 - r1 - 2 : N // 2 - r0 + 2, N // 2 + c0 - 4 : N // 2 + c1 + 4] = 1
    care = np.fft.ifftshift(care)
    w = window(cell)
    t *= np.sqrt(share * (w**2).sum() * N * N / (t**2).sum())
    th = rng.normal(0, .3, (N, N))
    m1 = m2 = np.zeros((N, N))
    for i in range(1, iters + 1):
        beta = 2 * 15 ** (i / iters)
        m = 1 / (1 + np.exp(-np.clip(beta * th, -40, 40)))
        g = np.zeros((N, N))
        for _ in range(3):
            s = tuple(rng.integers(0, N, 2))
            f = np.fft.fft2(np.roll(m, s, (0, 1)) * w)
            a = np.abs(f) + 1e-9
            g += np.roll(w * np.fft.ifft2(care * (a - t) * f / a).real, (-s[0], -s[1]), (0, 1))
        g *= beta * m * (1 - m)
        g /= np.sqrt((g**2).mean()) + 1e-30
        m1 = .9 * m1 + .1 * g
        m2 = .99 * m2 + .01 * g * g
        th = np.clip(th - .03 * (m1 / (1 - .9**i)) / (np.sqrt(m2 / (1 - .99**i)) + 1e-6), -1, 1)
    return np.rot90(th > 0, -1) if load(path)[1] else th > 0


def wall(page, x, y, gain=0., blur=0., holes=0., leak=0., spread=0., seed=0, over=3):
    """What a laser at (x, y) mm on the page puts on the wall, for a print with faults.

    gain: how far toner spreads past each edge (m). blur: softness of the edges (m).
    holes: share of the toner that is missing. leak: light through solid black.
    spread: how much the beam itself opens up, full angle (rad).
    Returns the share of the beam per pixel; the field is LAMBDA / CELL wide.
    """
    rng = np.random.default_rng(seed)
    k = 512                                                # printer dots, 10.8 mm
    a, b = (round(v / 25.4 * DPI) - k // 2 for v in (y, x))
    fine = np.kron(page[a : a + k, b : b + k], np.ones((over, over)))
    px = 25.4e-3 / DPI / over
    if blur or gain:
        s = max(blur, .5 * gain, px) / px
        fine = gaussian_filter(fine.astype(float), s)
        fine = np.clip((fine - ndtr(gain / px / s)) * 3 + .5, 0, 1)
    if holes:
        spots = gaussian_filter(rng.normal(size=fine.shape), 5e-6 / px)
        fine = np.maximum(fine, spots > np.quantile(spots[::7, ::7], 1 - holes))
    amp = np.sqrt(leak) + (1 - np.sqrt(leak)) * fine
    g = np.exp(-((np.arange(k * over) - k * over / 2) * px / (BEAM / 2)) ** 2)
    f = np.fft.fftshift(np.fft.fft2(amp * np.outer(g, g)))
    c = k * over // 2
    I = np.abs(f[c - N : c + N, c - N : c + N]) ** 2 / (np.outer(g, g) ** 2).sum() / (k * over) ** 2
    return gaussian_filter(I, spread / 4 / (LAMBDA / (k * over * px))) if spread else I


def score(I, pic):
    """Likeness to the picture (1 is perfect) and the share of the beam that forms it."""
    # Sampled on a grid centred on pixel N, so turn about that pixel.
    if load(pic)[1]:
        I = np.roll(np.rot90(I), 1, 0)
    I = I.reshape(N, 2, N, 2).sum((1, 3))
    r0, r1, c0, c1 = BOX
    s = np.s_[N // 2 - r1 : N // 2 - r0, N // 2 + c0 : N // 2 + c1]
    a, b = gaussian_filter(I, .8)[s], gaussian_filter(target(pic), .8)[s]
    return np.corrcoef(a.ravel(), b.ravel())[0, 1], I[s].sum()


FAULTS = {
    "perfect print": {},
    "good print": dict(gain=4e-6, blur=5e-6, holes=.01, leak=.01, spread=2.5e-4),
    "poor print": dict(gain=9e-6, blur=8e-6, holes=.04, leak=.05, spread=2.5e-4),
    "good print, pointer without focus": dict(gain=4e-6, blur=5e-6, holes=.01, leak=.01, spread=1e-3),
}


class Sheet:
    """An A4 page at 1200 dpi, True where the film stays clear."""

    def __init__(self):
        # A hair under A4, so the page is a whole number of points as well as of dots.
        self.dots = np.ones((14000, 9900), bool)

    def patch(self, tile, x, y, w, h, dots=2):
        a, b, h, w = (round(v / 25.4 * DPI) for v in (y, x, h, w))
        big = np.kron(tile, np.ones((dots, dots), bool))
        reps = (h // big.shape[0] + 1, w // big.shape[1] + 1)
        self.dots[a : a + h, b : b + w] = np.tile(big, reps)[:h, :w]

    def text(self, s, x, y, mm=3.):
        f = ImageFont.truetype("arial.ttf", round(mm / 25.4 * DPI))
        b = f.getbbox(s)
        im = Image.new("1", (b[2] + 4, b[3] + 4), 1)
        ImageDraw.Draw(im).text((0, 0), s, 0, f)
        a, c = (round(v / 25.4 * DPI) for v in (y, x))
        self.dots[a : a + im.height, c : c + im.width] &= np.asarray(im)

    def pdf(self, path):
        h, w = self.dots.shape
        data = zlib.compress(np.packbits(self.dots, axis=1).tobytes(), 6)
        pw, ph = w * 72 // DPI, h * 72 // DPI
        draw = f"q {pw} 0 0 {ph} 0 0 cm /I Do Q".encode()
        parts = [
            b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw} {ph}] /Contents 4 0 R "
            "/Resources << /XObject << /I 5 0 R >> >> >>".encode(),
            b"<< /Length %d >>\nstream\n" % len(draw) + draw + b"\nendstream",
            f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray "
            f"/BitsPerComponent 1 /Interpolate false /Filter /FlateDecode /Length {len(data)} >>\nstream\n".encode()
            + data + b"\nendstream",
        ]
        out, at = bytearray(b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n"), []
        for i, body in enumerate(parts, 1):
            at.append(len(out))
            out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
        x = len(out)
        out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % a for a in at)
        out += b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % x
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(out)


def _solve(job):
    return solve(job[0], job[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--name", default="cintu")
    art = ROOT / "art"
    ap.add_argument("--pictures", nargs=3, default=[art / "wide/saturn.png", art / "wide/butterfly.png", art / "case/eye.png"])
    ap.add_argument("--test", help="png of what the wall should show, simulated from the finished page")
    a = ap.parse_args()

    name = word(a.name)
    # Every pose keeps the same crop, or the butterfly would jump about as it flaps.
    poses = [Image.open(art / f"wide/flap{i}.png").convert("L") for i in range(8)]
    b = np.array([im.point(lambda v: 255 * (v > 90)).getbbox() for im in poses])
    poses = [im.crop((*b[:, :2].min(0).tolist(), *b[:, 2:].max(0).tolist())) for im in poses]
    dot = 25.4e-3 / DPI
    jobs = [(name, 2 * dot)] + [(p, 2 * dot) for p in a.pictures] + [(name, dot), (name, 4 * dot)]
    jobs += [(p, 2 * dot) for p in poses]
    with ProcessPoolExecutor(8) as ex:
        tiles = list(ex.map(_solve, jobs))
    flap = tiles[6:]

    s = Sheet()
    s.text("Print at actual size (100%), 1200 dpi, black only, on clear laser film. This side up.", 9, 9)
    s.text("A   the name", 9, 18)
    s.patch(tiles[0], 9, 23, 192, 50)
    s.text("B   three pictures", 9, 78)
    for i in range(3):
        s.patch(tiles[1 + i], 9 + 66 * i, 83, 60, 45)
    s.text("C   slide the film sideways through the beam", 9, 133)
    order = [*range(8), *range(6, 0, -1)]
    for i in range(24):
        s.patch(flap[order[i % 14]], 9 + 8 * i, 138, 8, 40)
    s.text("D   size test, the name again: fine, normal, coarse dots", 9, 183)
    for i, (t, d) in enumerate(((tiles[4], 1), (tiles[0], 2), (tiles[5], 4))):
        s.patch(t, 9 + 66 * i, 188, 60, 45, d)
    s.text("Point the laser at a wall, never at a person, a mirror or a window. Never look into the beam.", 9, 240)
    s.pdf(a.out)
    print(f"{a.out}: {Path(a.out).stat().st_size / 1e6:.1f} MB")

    if a.test:
        spots = [("A", name, 100, 45)] + [("B", p, 39 + 66 * i, 105) for i, p in enumerate(a.pictures)]
        spots += [("C", poses[order[i]], 13 + 8 * i, 158) for i in (0, 3, 5, 7)]
        sheet = Image.new("L", (len(FAULTS) * 400, len(spots) * 400))
        # A hand is never still, and the eye averages the grain as the film moves.
        steps = np.random.default_rng(5).uniform(-1, 1, (6, 2))                  # mm

        def look(job):
            (row, pic, x, y), f = job
            return np.mean([wall(s.dots, x + dx, y + dy, **f) for dx, dy in steps], 0)

        jobs = [(spot, f) for spot in spots for f in FAULTS.values()]
        with ThreadPoolExecutor(6) as ex:
            for i, I in enumerate(ex.map(look, jobs)):
                (row, pic, _, _), label = jobs[i][0], list(FAULTS)[i % len(FAULTS)]
                like, share = score(I, pic)
                print(f"  {row} {label:34s} likeness {like:.2f}   {100 * share:.1f}% of the beam")
                v = np.clip(I / np.quantile(I, .985), 0, 1) ** .7
                im = Image.fromarray((255 * v).astype(np.uint8))
                sheet.paste(im.resize((400, 400), Image.BICUBIC), (i % len(FAULTS) * 400, i // len(FAULTS) * 400))
        sheet.save(a.test)


if __name__ == "__main__":
    main()
