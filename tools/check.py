"""Checks a solved mask with numpy alone, in complex128, from the textbook formula.

Shares nothing with the engine: its own FFT, the plain sqrt transfer function, its
own idea of where the mask sits.   python tools/check.py out/trio.holo
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from film import EXE, read_holo

path = sys.argv[1]
n, zs, phi = read_holo(path)
raw = Path(path).read_bytes()
pitch, lam = np.frombuffer(raw, "<f8", 2, 20)
m = 2 * n
field = np.zeros((m, m), complex)
o = n // 2                                   # centred here, in the corner in the engine
field[o : o + n, o : o + n] = np.exp(1j * phi.astype(float))
spec = np.fft.fft2(field)
f = np.fft.fftfreq(m, pitch)
root = 2 * np.pi * np.sqrt(np.maximum(1 / lam**2 - f[:, None] ** 2 - f[None] ** 2, 0))
bad = 0
picks = [zs[0], zs[len(zs) // 2], 0.37 * zs[0] + 0.63 * zs[-1]]  # two pictures and somewhere between
with tempfile.TemporaryDirectory() as t:
    for z in picks:
        lim = 1 / (lam * np.sqrt(1 + (2 * z / (m * pitch)) ** 2))
        keep = (np.abs(f[:, None]) <= lim) & (np.abs(f[None]) <= lim)
        want = np.abs(np.fft.ifft2(spec * np.exp(1j * z * root) * keep)[o : o + n, o : o + n]) ** 2
        out = Path(t) / "i.f32"
        subprocess.run([str(EXE), "dump", path, repr(float(z)), str(out)], check=True)
        got = np.fromfile(out, "<f4").reshape(n, n)
        err = np.linalg.norm(got - want) / np.linalg.norm(want)
        bad += err > 5e-6
        print(f"  {z:7.3f} mm   intensity differs from numpy by {err:.1e}   {'ok' if err <= 5e-6 else 'FAIL'}")
sys.exit(int(bad > 0))
