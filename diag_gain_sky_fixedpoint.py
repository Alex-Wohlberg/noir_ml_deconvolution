"""Is there any headroom in jointly optimizing (gain, sky) inside the ADMM?

The proposal is to stop fixing the forward model's calibration
`b = g*(psf*x) + s` at values fitted up front, and instead alternate a
(g, s) update with the x/z/u updates. Given z, that update is a closed-form
2-parameter least squares -- `a = psf*z`, then `g = cov(a,b)/var(a)` and
`s = mean(b) - g*mean(a)` -- and `psf*z` is already computed every iteration
for the `||Az-b||` log, so the step would cost two dot products.

Before writing it, this asks the only question that decides whether it can do
anything: **take a FINISHED run and solve that same least squares against its
final z.** The alternating scheme's (g, s) update at the end of such a run is
exactly this fit. So:

  * if the fit lands on the values the run assumed, the joint update is a
    FIXED POINT and the whole scheme is a no-op -- no code needed;
  * if it lands somewhere else, the offset's SIGN says whether freeing the
    calibration would push the reconstruction's background floor up or down.

That second point is the one that matters, because the sky direction is an
exact flat direction of the data term: with a unit-sum kernel,

    x -> x + f  ,  s -> s - g*f      leaves  g*(psf*x) + s  unchanged.

A fixed s is therefore the only thing in the data term penalizing a constant
pedestal in x. Freeing s deletes that force, so this script also converts the
fitted sky offset into the equivalent x-floor `f = -ds/g` and reports it
against the floor the reconstruction actually carries.

Dependency-free by design (numpy only): reads the PSF with a minimal FITS
reader so it runs in any environment the solver's outputs land in.

    python3 diag_gain_sky_fixedpoint.py --run admm_fft_best
"""

import argparse
import json
from pathlib import Path

import numpy as np


def read_fits_image(path):
    """Minimal single-HDU FITS image reader (no astropy).

    Enough for the PSF stamps in this project: primary HDU, 2-D, real BITPIX.
    """
    hdr, raw = {}, b""
    with open(path, "rb") as fh:
        while True:
            block = fh.read(2880)
            if not block:
                raise ValueError(f"{path}: header ended without END")
            raw += block
            for c in range(0, len(block), 80):
                card = block[c:c + 80].decode("ascii", "replace")
                key = card[:8].strip()
                if key == "END":
                    hdr["_done"] = True
                elif "=" in card:
                    hdr[key] = card.split("=", 1)[1].split("/")[0].strip()
            if hdr.get("_done"):
                break
        bitpix = int(hdr["BITPIX"])
        naxis = int(hdr["NAXIS"])
        dims = [int(hdr[f"NAXIS{i}"]) for i in range(1, naxis + 1)]
        dtype = {-64: ">f8", -32: ">f4", 16: ">i2", 32: ">i4"}[bitpix]
        n = int(np.prod(dims))
        data = np.frombuffer(fh.read(n * abs(bitpix) // 8), dtype=dtype, count=n)
    # FITS is Fortran-ordered: NAXIS1 varies fastest.
    return data.reshape(dims[::-1]).astype(np.float64)


class Norm:
    """asinh/linear normalization, matching TorchNorm in red_pnp_deconvolve.py.

    The stored .npy patches are in the MODEL domain, and `observed` and `ideal`
    carry DIFFERENT asinh parameters. `val_recon.npy` is in physical flux. All
    three must be decoded to flux before any of them are compared, or the fit
    silently absorbs a per-patch, brightness-dependent scale factor.

    float64 throughout: `inverse` is median + beta*sinh(y*span + lo_s) with
    span ~13.3, so the derivative grows exponentially at the bright end.
    """

    def __init__(self, params):
        self.method = params["method"]
        self.p = {k: float(v) for k, v in params.items() if k != "method"}

    def inverse(self, y):
        p, y = self.p, np.asarray(y, dtype=np.float64)
        if self.method == "asinh":
            s = y * (p["hi_s"] - p["lo_s"]) + p["lo_s"]
            return p["median"] + p["beta"] * np.sinh(s)
        return y * (p["hi"] - p["lo"]) + p["lo"]


def make_otf(kernel, shape):
    """Zero-pad and centre a kernel into an OTF, matching the solver's convention."""
    H, W = shape
    kh, kw = kernel.shape
    pad = np.zeros((H, W), dtype=np.float64)
    pad[:kh, :kw] = kernel
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.rfft2(pad)


def fit_gain_sky(a, b):
    """Least squares b ~ g*a + s over the flattened pair. Returns (g, s)."""
    a, b = a.ravel(), b.ravel()
    va = a.var()
    if va <= 0:
        return float("nan"), float(b.mean())
    g = float(((a - a.mean()) * (b - b.mean())).mean() / va)
    return g, float(b.mean() - g * a.mean())


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="solver output dir with "
                   "val_recon.npy and config.json")
    p.add_argument("--recon", default=None, help="override the recon .npy")
    p.add_argument("--crop", type=int, default=None,
                   help="drop this many border pixels before fitting. The "
                        "convolution is circular, so the border carries "
                        "wraparound; default is the run's own --crop.")
    args = p.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    recon = np.load(args.recon or (run / "val_recon.npy")).astype(np.float64)
    if recon.ndim == 4:
        recon = recon[:, 0]

    data_dir = Path(cfg["data_dir"])
    split = cfg.get("split", "val")
    obs = np.load(data_dir / f"{split}_observed.npy", mmap_mode="r")
    ideal = np.load(data_dir / f"{split}_ideal.npy", mmap_mode="r")

    lo, hi = (int(v) for v in str(cfg.get("indices", "0:16")).split(":"))
    # DECODE to physical flux. The forward operator is linear only there, and
    # the two stored channels use different asinh norms.
    norms = json.loads((data_dir / "norm.json").read_text())
    obs = Norm(norms["observed"]).inverse(obs[lo:hi, 0])
    ideal = Norm(norms["ideal"]).inverse(ideal[lo:hi, 0])
    assert obs.shape == recon.shape, f"{obs.shape} vs {recon.shape}"
    B, H, W = recon.shape

    # The values the run ASSUMED. These keys postdate some runs; absent means
    # the script defaulted, which is the pure-convolution model.
    g0 = float(cfg.get("gain", 1.0))
    s0_raw = cfg.get("sky", 0.0)
    s0 = None if str(s0_raw).lower() == "auto" else float(s0_raw)

    psf_path = cfg.get("psf_file")
    kernel = read_fits_image(psf_path if Path(psf_path).exists()
                             else Path.cwd() / psf_path)
    kernel = kernel / kernel.sum()
    K = make_otf(kernel, (H, W))
    # Correlation area of the PSF: pixels are not independent, so the naive
    # least-squares errorbar understates by roughly sqrt(this).
    corr_area = float(1.0 / (kernel ** 2).sum())

    c = cfg.get("crop", 4) if args.crop is None else args.crop
    sl = np.s_[c:H - c, c:W - c] if c else np.s_[:, :]
    npix = (H - 2 * c) * (W - 2 * c) if c else H * W

    # ---- domain guard ---------------------------------------------------
    # The single easiest way to get this wrong is to compare arrays that are
    # not all in physical flux. Reproducing the run's OWN flux_ratio from the
    # decoded arrays proves the decode, the index alignment and the crop are
    # all right before a single calibration number is printed.
    mcsv = run / "metrics.csv"
    if mcsv.exists():
        import csv
        rep = [float(r["flux_ratio"]) for r in
               csv.DictReader(mcsv.open()) if "flux_ratio" in r]
        c_ = cfg.get("crop", 4)
        sl_ = np.s_[c_:H - c_, c_:W - c_]
        mine = [recon[i][sl_].sum() / ideal[i][sl_].sum() for i in range(B)]
        err = max(abs(a - b) for a, b in zip(rep, mine)) if rep else float("nan")
        print(f"[check] flux_ratio reproduced from decoded arrays: "
              f"max|delta| = {err:.2e}")
        if err > 1e-4:
            raise SystemExit(
                f"[check] FAILED (max|delta| = {err:.3g}). The decoded arrays "
                f"do not reproduce this run's own metrics.csv, so they are not "
                f"the ones it solved -- check norm.json, --indices and --crop. "
                f"Refusing to report calibration numbers from a mismatched "
                f"domain.")

    print(f"[run]  {run}   {B} patches {H}x{W}   psf={psf_path}")
    print(f"[run]  assumed forward model: b = {g0:g} * (psf*x) + "
          f"{'auto' if s0 is None else f'{s0:g}'}")
    print(f"[fit]  crop={c} -> {npix} px/patch; psf correlation area "
          f"{corr_area:.2f} px -> effective N ~ {npix / corr_area:.0f}")
    print()

    hdr = (f"{'#':>3} {'g|recon':>9} {'s|recon':>10} {'+-s':>9} "
           f"{'g|truth':>9} {'s|truth':>10} {'resid':>8} {'->fit':>8} "
           f"{'f=-ds/g':>9} {'bg(z)':>9}")
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for i in range(B):
        b = obs[i][sl]
        az = np.fft.irfft2(np.fft.rfft2(recon[i]) * K, s=(H, W))[sl]
        at = np.fft.irfft2(np.fft.rfft2(ideal[i]) * K, s=(H, W))[sl]

        g_z, s_z = fit_gain_sky(az, b)
        g_t, s_t = fit_gain_sky(at, b)

        s0_i = s0 if s0 is not None else float(np.median(b))
        r_now = float(np.linalg.norm(g0 * az + s0_i - b))
        r_fit = float(np.linalg.norm(g_z * az + s_z - b))

        # Errorbar on s, inflated by the PSF correlation length.
        sigma = r_fit / np.sqrt(max(npix - 2, 1))
        n_eff = npix / corr_area
        var_a = az.var()
        s_err = sigma * np.sqrt(corr_area * (1.0 / npix + az.mean() ** 2
                                             / (npix * max(var_a, 1e-30))))

        ds = s_z - s0_i
        floor_shift = -ds / max(g_z, 1e-30)
        bg_z = float(np.median(recon[i][sl]))

        # The truth's OWN data residual, in the same absolute units. This is
        # the floor to MATCH, not to beat: the operator does not explain the
        # measurement perfectly, so a refit that pushes the residual below this
        # row is fitting model error, not calibration.
        # Score the truth under its OWN best calibration, not the assumed one:
        # on a run whose assumed (g, s) is wrong, charging the truth for that
        # same error makes any refit look like an improvement.
        r_truth = float(np.linalg.norm(g_t * at + s_t - b))

        rows.append((g_z, s_z, s_err, g_t, s_t, r_now, r_fit, floor_shift,
                     bg_z, n_eff, r_truth))
        print(f"{i:3d} {g_z:9.4f} {s_z:10.4g} {s_err:9.3g} {g_t:9.4f} "
              f"{s_t:10.4g} {r_now:8.3g} {r_fit:8.3g} {floor_shift:9.4g} "
              f"{bg_z:9.4g}")

    a = np.array(rows)
    print("-" * len(hdr))
    print(f"{'med':>3} {np.median(a[:,0]):9.4f} {np.median(a[:,1]):10.4g} "
          f"{np.median(a[:,2]):9.3g} {np.median(a[:,3]):9.4f} "
          f"{np.median(a[:,4]):10.4g} {np.median(a[:,5]):8.3g} "
          f"{np.median(a[:,6]):8.3g} {np.median(a[:,7]):9.4g} "
          f"{np.median(a[:,8]):9.4g}")
    print()

    # ---- the verdict ----------------------------------------------------
    dg = np.median(a[:, 0]) - g0
    ds = np.median(a[:, 1]) - (s0 if s0 is not None else 0.0)
    s_err = np.median(a[:, 2])
    n_sig = abs(ds) / max(s_err, 1e-30)
    gain_drop = 1.0 - np.median(a[:, 6]) / max(np.median(a[:, 5]), 1e-30)

    print("=== verdict " + "=" * (len(hdr) - 12))
    print(f"gain   assumed {g0:.4f}  ->  fitted {np.median(a[:,0]):.4f}   "
          f"(offset {dg:+.4f}, {100*dg/max(g0,1e-30):+.2f}%)")
    print(f"sky    assumed {0.0 if s0 is None else s0:.4g}  ->  fitted "
          f"{np.median(a[:,1]):.4g}   (offset {ds:+.4g} = {n_sig:.1f} sigma)")
    r_now, r_fit, r_truth = (np.median(a[:, 5]), np.median(a[:, 6]),
                             np.median(a[:, 10]))
    print(f"data residual  {r_now:.4g} -> {r_fit:.4g}"
          f"  ({100*gain_drop:.2f}% of ||Az-b|| removed by the refit)")
    print(f"               the TRUTH's own residual is {r_truth:.4g}"
          f"  <- the row to MATCH, not to beat")
    if r_fit < r_truth:
        print(f"               !! the refit lands {r_truth/max(r_fit,1e-30):.2f}x "
              f"BELOW the truth: it is absorbing model error, not calibration")
    print()
    print(f"equivalent x-floor the free sky would absorb: "
          f"{np.median(a[:,7]):+.4g}")
    print(f"the reconstruction's own background median:   "
          f"{np.median(a[:,8]):.4g}")
    print(f"truth's calibration for reference: g={np.median(a[:,3]):.4f} "
          f"s={np.median(a[:,4]):.4g}")


if __name__ == "__main__":
    main()
