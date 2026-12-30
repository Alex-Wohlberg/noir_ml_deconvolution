#!/usr/bin/env python3
"""Is the training PSF the same kernel as the measured PSF, per band?

The conditional prior learned p(ideal | observed) with observed = psf_train * ideal.
At inference we hand it a real frame blurred by psf_meas. If the two kernels differ
the conditioning channel is out of distribution -- and, more to the point for a CMD,
a per-band difference in aperture throughput is a per-band magnitude offset, whose
DIFFERENCE is a spurious colour.

Everything here is measured at fixed EUCLIDEAN radius, not index offset -- the
mistake that produced the "cross-shaped PSF" wrong turn (CLAUDE.md 2.2).
"""
import numpy as np
from astropy.io import fits
import os, sys

ML = os.environ.get("ML_DECON", "/home/alex/noir_ml/global/ml-decon")
MY = os.environ.get("MYCODE", "/home/alex/noir_ml/mycode")


def load(path):
    for root in (MY, f"{ML}/data/m32_measured", f"{ML}/data/m32_sim", f"{ML}/data"):
        p = os.path.join(root, path)
        if os.path.exists(p):
            k = fits.getdata(p).astype(np.float64)
            return k / k.sum(), p
    raise SystemExit(f"not found: {path}")


def recentre(k, n=31):
    """Cut an n x n stamp about the brightest pixel, unit sum."""
    j, i = np.unravel_index(np.argmax(k), k.shape)
    h = n // 2
    out = np.zeros((n, n))
    y0, y1 = max(0, j - h), min(k.shape[0], j + h + 1)
    x0, x1 = max(0, i - h), min(k.shape[1], i + h + 1)
    out[h - (j - y0):h + (y1 - j), h - (i - x0):h + (x1 - i)] = k[y0:y1, x0:x1]
    return out / out.sum()


def radii(n):
    c = n // 2
    y, x = np.mgrid[:n, :n]
    return np.hypot(y - c, x - c)


def encircled(k, r):
    """Encircled energy at true Euclidean radius r."""
    return k[radii(k.shape[0]) <= r].sum()


def r_at(k, frac):
    rr = radii(k.shape[0])
    order = np.argsort(rr.ravel())
    cum = np.cumsum(k.ravel()[order])
    return np.interp(frac, cum, rr.ravel()[order])


def fwhm(k):
    """FWHM from the azimuthally averaged profile."""
    rr = radii(k.shape[0]).ravel()
    v = k.ravel()
    edges = np.arange(0, k.shape[0] // 2 + 1, 0.5)
    prof, rc = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (rr >= a) & (rr < b)
        if m.sum():
            prof.append(v[m].mean()); rc.append(0.5 * (a + b))
    prof, rc = np.array(prof), np.array(rc)
    half = prof[0] / 2.0
    below = np.where(prof < half)[0]
    if not len(below):
        return np.nan
    i = below[0]
    r = np.interp(half, [prof[i], prof[i - 1]], [rc[i], rc[i - 1]]) if i else rc[0]
    return 2 * r


def mtf(k, n=256):
    """Radially averaged MTF on a common grid; returns (freq/Nyquist, |K|)."""
    K = np.abs(np.fft.fftshift(np.fft.fft2(k, s=(n, n))))
    c = n // 2
    y, x = np.mgrid[:n, :n]
    rr = np.hypot(y - c, x - c)
    edges = np.arange(0, c + 1, 1.0)
    f, m = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (rr >= a) & (rr < b)
        if sel.sum():
            f.append(0.5 * (a + b) / c); m.append(K[sel].mean())
    return np.array(f), np.array(m)


def box_frac(k, n=3):
    """Fraction of a point source's flux inside an n x n box -- the aperture the
    scorer actually uses. A ratio between two PSFs is directly a magnitude offset."""
    c = k.shape[0] // 2
    h = n // 2
    return k[c - h:c + h + 1, c - h:c + h + 1].sum()


BANDS = {
    "F435W (B, l160)": ("psf_m32sim_f435w.fits", "psf_m32_v2_centred.fits"),
    "F555W (V, l640)": ("psf_m32sim_f555w.fits", "psf_m32v_v2_centred.fits"),
}

print("=" * 78)
print("TRAINING PSF vs MEASURED PSF")
print("=" * 78)

store = {}
for band, (ftrain, fmeas) in BANDS.items():
    kt, pt = load(ftrain)
    km, pm = load(fmeas)
    kt, km = recentre(kt), recentre(km)
    store[band] = (kt, km)
    print(f"\n### {band}")
    print(f"  train: {pt}")
    print(f"  meas : {pm}")
    print(f"  {'':24s} {'train':>10s} {'measured':>10s} {'meas/train':>11s}")
    rows = [
        ("FWHM (px)", fwhm(kt), fwhm(km)),
        ("r50 (px)", r_at(kt, 0.50), r_at(km, 0.50)),
        ("r90 (px)", r_at(kt, 0.90), r_at(km, 0.90)),
        ("peak pixel", kt.max(), km.max()),
        ("3x3 box fraction", box_frac(kt, 3), box_frac(km, 3)),
        ("5x5 box fraction", box_frac(kt, 5), box_frac(km, 5)),
        ("EE(r=2px)", encircled(kt, 2), encircled(km, 2)),
        ("EE(r=5px)", encircled(kt, 5), encircled(km, 5)),
    ]
    for name, a, b in rows:
        print(f"  {name:24s} {a:10.4f} {b:10.4f} {b / a:11.4f}")

    ft, mt = mtf(kt); fm, mm = mtf(km)
    i2 = np.argmin(np.abs(ft - 0.5))
    print(f"  {'MTF at Nyquist/2':24s} {mt[i2]:10.4f} {mm[i2]:10.4f} {mm[i2] / mt[i2]:11.4f}")
    i4 = np.argmin(np.abs(ft - 0.25))
    print(f"  {'MTF at Nyquist/4':24s} {mt[i4]:10.4f} {mm[i4]:10.4f} {mm[i4] / mt[i4]:11.4f}")

    # L2 difference of the kernels themselves
    print(f"  {'||meas-train||/||train||':24s} {'':10s} {'':10s} "
          f"{np.linalg.norm(km - kt) / np.linalg.norm(kt):11.4f}")

print()
print("=" * 78)
print("WHAT A COLOUR ACTUALLY SEES: the DIFFERENTIAL")
print("=" * 78)
print("""
A per-band aperture-throughput error is a per-band magnitude zeropoint error.
Colour = m_B - m_V, so only the DIFFERENCE between the bands survives.
""")
dm = {}
for band, (kt, km) in store.items():
    for nbox in (3, 5):
        d = -2.5 * np.log10(box_frac(km, nbox) / box_frac(kt, nbox))
        dm.setdefault(nbox, {})[band] = d

for nbox, d in dm.items():
    b, v = list(d.values())
    kb, kv = list(d.keys())
    print(f"  {nbox}x3 aperture" if nbox == 3 else f"  {nbox}x{nbox} aperture")
    print(f"    delta mag {kb:18s} {b:+8.4f}")
    print(f"    delta mag {kv:18s} {v:+8.4f}")
    print(f"    -> spurious COLOUR offset  {b - v:+8.4f} mag")
    print()

print("=" * 78)
print("IS THE MISMATCH DIFFERENTIAL OR COMMON-MODE?")
print("=" * 78)
print("""
If both bands are mismatched the SAME way, a shared prior cancels it in colour
(this is the mechanism already measured in noir-ml-two-band-cmd). If they are
mismatched DIFFERENTLY, nothing cancels and the colour carries the residue.
""")
names = list(store)
for name in names:
    kt, km = store[name]
    f, mt = mtf(kt); _, mm = mtf(km)
    sel = (f > 0.05) & (f < 0.6)
    print(f"  {name:18s} median MTF ratio meas/train over f in [0.05,0.6] = "
          f"{np.median(mm[sel] / mt[sel]):.4f}")
