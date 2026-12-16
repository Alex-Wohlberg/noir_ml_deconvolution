"""
cmd_two_band.py

Build two-band catalogues from the F435W/F555W ADMM reconstructions and from
the rival deconvolutions (l160/l640), cross-match them, and draw the
colour-magnitude diagram.

WHAT MAKES THIS WELL-POSED
--------------------------
The two HST frames sit on the IDENTICAL pixel grid -- cross-correlating a
256^2 central block gives best offset (0,0) at correlation 0.876 -- and both
band datasets were cut from the same `--region` with the same patch/stride. So
patch k of the B dataset and patch k of the V dataset cover exactly the same
sky, and cross-matching is pixel matching with no registration step. If either
of those stops being true this script is silently wrong, so it re-checks the
corner lists agree and refuses otherwise.

PHOTOMETRY
----------
Both the reconstruction and the stored rival live in the same per-band "flux
domain", flux = a*(counts - med_o) + c. A source's 3x3 box sum MINUS the local
sky is a pure difference, so the additive terms cancel and

    counts = flux / a

with `a` from that band's meta.json. Then STMAG, with the zeropoint built from
the header's own PHOTFLAM/PHOTZPT (no external calibration table):

    STMAG = -2.5*log10(counts / EXPTIME) + ZP,  ZP = -2.5*log10(PHOTFLAM) + PHOTZPT
    ZP = 24.575 (F435W), 25.200 (F555W);  EXPTIME = 1279 s

**The magnitudes carry an unknown common zeropoint offset** and are NOT
absolute. Both checkpoints are GroupNorm, which destroys absolute scale
(std_in 3.99 -> std_out 1.00 at the first block), so the recovered flux scale
is not trustworthy in an absolute sense. The two bands are run through
identically-built GroupNorm priors, so the error is largely common-mode and
should cancel in the COLOUR; the vertical axis is the untrustworthy one. Read
the shape of the sequences, not their absolute placement.

APERTURE -- a known asymmetry between the two panels
----------------------------------------------------
Flux is the 3x3 box sum, the house convention, applied identically to every
catalogue. But our reconstruction is far more concentrated than the reference
(measured concentration ~0.6-0.7 against ~0.24-0.34), so a 3x3 box captures a
LARGER fraction of our flux than of the reference's. That biases the reference
faint in an absolute sense, and part of any vertical offset between the two
panels is this aperture effect rather than a photometric disagreement.

It is close to harmless for the COLOUR, which is what the CMD is read on: the
effect applies to both of the reference's bands alike, so it largely cancels
in the difference. The clump measurement confirms this -- the two panels put
the clump 0.4 mag apart in F555W but only 0.08 mag apart in colour.

DEPTH -- why the dchi2 cut and not a per-image threshold
--------------------------------------------------------
`benchmark_eval.detect_and_measure` thresholds at N*sigma of the image's OWN
background. That is a trap when comparing methods (a solver that emits mostly
zeros collapses its own sigma and awards itself a deeper cut -- L1 once bought
1.57 magnitudes that way), and there is no truth image here to supply a common
absolute threshold.

The statistic that IS common to both methods is the noise of the OBSERVED
frame, which is fixed for the whole field:

    dchi2 = f^2 * sum(psf^2) / sigma_b^2        (matched-filter SNR^2)

So: detect generously in each image on its own background, then impose depth
with a dchi2 cut against the observed noise, applied identically to every
catalogue. On m32_sim this took purity 28.1% -> 71.0% and the LF ratio
3.11x -> 1.10x. Purity matters more here than in a luminosity function: a
spurious source in B that chance-matches a spurious source in V becomes a
point in the CMD cloud that no amount of downstream care removes.

Usage:
    python cmd_two_band.py --run-dir cmd_bands --out-dir cmd_out
    python cmd_two_band.py --run-dir cmd_bands --min-dchi2 9 --out-dir cmd_out_k9
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, "/home/alex/noir_ml/mycode")
from benchmark_eval import detect_and_measure, sky_stats  # noqa: E402
from red_pnp_deconvolve import TorchNorm, load_kernel     # noqa: E402

ML = Path("/home/alex/noir_ml/global/ml-decon")
BANDS = ("f435w", "f555w")
PSF = {"f435w": "psf_m32_v2_centred.fits", "f555w": "psf_m32v_v2_centred.fits"}

def resolve_prefix(spec, band):
    """Dataset prefix for one band, from a single value or a B,V pair.

    The `matched` arms normalize each band into ITS OWN prior's domain, so B
    lives in m32_bm_* while V lives in m32_wide_* -- one prefix cannot cover
    both. Accepts "m32_wide" (both bands) or "m32_bm,m32_wide" (B,V).
    Getting this wrong does not crash: it silently scores one band against
    another band's normalization, which is a ~1.5x flux error that looks like
    a colour offset.
    """
    parts = [p.strip() for p in str(spec).split(",")]
    if len(parts) == 1:
        return parts[0]
    if len(parts) != len(BANDS):
        raise SystemExit(f"--data-prefix wants 1 or {len(BANDS)} values, got {spec!r}")
    return parts[BANDS.index(band)]



def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, default=Path("cmd_bands"),
                   help="holds <band>/val_recon.npy from run_cmd_bands.sh")
    p.add_argument("--out-dir", type=Path, default=Path("cmd_out"))
    p.add_argument("--data-prefix", default="m32_band",
                   help="dataset family under ml-decon/data; one value, or a "
                        "comma-separated B,V pair when the bands were "
                        "normalized into different priors' domains "
                        "(the `matched` arms). m32_band = the "
                        "64-px per-band datasets; m32_wide = the 128-px ones "
                        "normalized into the shared wide prior's domain. This "
                        "MUST match the --run-dir: the corner list comes from "
                        "the dataset and the reconstruction cube from the run, "
                        "and mismatched patch counts index straight off the "
                        "end rather than failing quietly.")
    p.add_argument("--nsigma", type=float, default=3.0,
                   help="detection threshold in units of each image's OWN "
                        "background sigma. Deliberately generous -- depth is "
                        "imposed by --min-dchi2, which is common to all "
                        "catalogues. Raising this re-introduces the "
                        "per-image-threshold bias.")
    p.add_argument("--min-dchi2", type=float, default=4.0,
                   help="matched-filter SNR^2 against the OBSERVED noise. "
                        "4 = 2 sigma (the value measured on m32_sim: purity "
                        "28->71%%). 9 = 3 sigma, stricter.")
    p.add_argument("--with-observed", action="store_true", default=False,
                   help="add a third panel built from the RAW OBSERVED frames "
                        "-- the seeing-limited catalogue, i.e. what the CMD "
                        "looks like with no deconvolution at all. This is the "
                        "'what does the method buy' panel. Off by default so "
                        "the primary figure stays a two-panel comparison.")
    p.add_argument("--zp-shift", default="0,0", metavar="D435,D555",
                   help="empirical zeropoint corrections added to the two "
                        "magnitudes. THE DEFAULT 0,0 IS AN INSTRUMENTAL "
                        "SCALE, NOT A CALIBRATED ONE. The header's "
                        "EXPTIME=1279 with NCOMBINE=1 is inherited from a "
                        "single _flt, but the frame is 2048^2 at HRC's native "
                        "0.0265 arcsec/px = a 54.3 arcsec field, twice the "
                        "27.2 arcsec HRC detector -- so it is a mosaic of many "
                        "dithered exposures and 1279 s is not its effective "
                        "exposure time. Measured consequence: sources come "
                        "out ~57x too bright (4.4 mag). Both bands share "
                        "EXPTIME and the same programme (J9H9), so the error "
                        "is probably common-mode and cancels in the colour -- "
                        "but that is an assumption, and the red-clump position "
                        "printed below is the way to test it.")
    p.add_argument("--marker-size", type=float, default=7.0, metavar="S",
                   help="scatter marker area. Bigger reads better in a talk, "
                        "but it CANNOT change the scatter -- and in a "
                        "multi-panel comparison it interacts with the point "
                        "count, because the panel with more stars blurs "
                        "together sooner and so looks tighter for a reason "
                        "that is purely cosmetic. The size is therefore forced "
                        "IDENTICAL across panels, and each panel is annotated "
                        "with its MEASURED colour MAD so the figure's claim "
                        "rests on the number rather than on the rendering.")
    p.add_argument("--edge", type=int, default=4,
                   help="ignore detections this close to a patch border. The "
                        "solve is per-patch with periodic FFT boundaries, so "
                        "the outer few pixels wrap.")
    p.add_argument("--match-radius", type=float, default=1.0,
                   help="B<->V cross-match radius in pixels. The frames share "
                        "the grid exactly, so this only has to absorb "
                        "centroiding differences between the two solves. "
                        "Measured: both catalogues' B-V offsets peak sharply "
                        "at (0,0) with mean |shift| < 0.07 px, so there is no "
                        "registration error to absorb. 1.0 rather than 1.5 "
                        "because the chance-match floor scales as radius^2 -- "
                        "going 1.5 -> 1.0 takes the reference catalogue's "
                        "coincidence fraction 35%% -> 26%% of the matched set "
                        "and ours 14%% -> 10%%, for ~12%% fewer real pairs.")
    return p.parse_args(argv)


def band_catalogue(band, run_dir, a):
    """Detect and measure in one band, for both our recon and the rival.

    Returns dict of name -> record array with global (x, y), flux in COUNTS,
    and dchi2 against the observed noise.
    """
    d = ML / f"data/{resolve_prefix(a.data_prefix, band)}_{band}"
    meta = json.loads((d / "meta.json").read_text())
    norm = json.loads((d / "norm.json").read_text())
    corners = [tuple(c) for c in meta["corners"]]
    scale_a = meta["normalization"]["scale_a"]

    rec = np.load(run_dir / band / "val_recon.npy")
    rec = rec[:, 0] if rec.ndim == 4 else rec
    rival = np.load(d / "val_ideal.npy")[:, 0]
    obs = TorchNorm(norm["observed"]).inverse(
        torch.from_numpy(np.load(d / "val_observed.npy")).to(torch.float64)
    ).numpy()[:, 0]

    psf = np.asarray(load_kernel(PSF[band]), np.float64)
    psf = psf / psf.sum()
    npsf2 = float(np.sum(psf ** 2))           # matched-filter normalisation

    out = {}
    for name, cube in (("ours", rec), ("rival", rival), ("observed", obs)):
        rows = []
        for k, (y0, x0) in enumerate(corners):
            # sigma of the OBSERVED patch: the fixed, method-independent noise
            _, sig_b = sky_stats(obs[k])
            pos, flx = detect_and_measure(cube[k], a.nsigma, a.edge, 3)
            for (x, y), f in zip(pos, flx):
                rows.append((x0 + x, y0 + y, f / scale_a,
                             f ** 2 * npsf2 / sig_b ** 2))
        out[name] = np.array(
            rows, dtype=[("x", "f8"), ("y", "f8"), ("counts", "f8"),
                         ("dchi2", "f8")])
    return out, meta, corners


def match(bcat, vcat, radius):
    """Nearest-neighbour cross-match, each V source used at most once.

    Brightest-first so that when two B sources compete for the same V source
    the brighter one wins, which is the same convention benchmark_eval uses.
    """
    if len(bcat) == 0 or len(vcat) == 0:
        return np.empty((0, 2), int)
    from scipy.spatial import cKDTree
    # A KD-tree rather than the obvious N_B x N_V distance loop: the
    # catalogues run to ~10^4 each and the chance-match estimate re-matches
    # six more times per panel, so the quadratic version dominates the run.
    # k=8 is generous -- at radius 1.0 px on an integer grid at most a handful
    # of V sources can ever be in range.
    tree = cKDTree(np.column_stack([vcat["x"], vcat["y"]]))
    # `distance_upper_bound` is STRICT (<, not <=), so passing `radius`
    # silently drops every pair at exactly the radius. Both frames sit on the
    # same integer pixel grid, so separations of exactly 1.00 px are the
    # COMMON case -- this halved the matched counts before it was caught.
    # Widen the bound and apply the real <= test below.
    dist, idx = tree.query(np.column_stack([bcat["x"], bcat["y"]]),
                           k=min(8, len(vcat)),
                           distance_upper_bound=radius * (1.0 + 1e-9))
    dist = np.atleast_2d(dist.T).T
    idx = np.atleast_2d(idx.T).T
    used = np.zeros(len(vcat), bool)
    pairs = []
    for i in np.argsort(bcat["counts"])[::-1]:         # brightest first
        for d, j in zip(dist[i], idx[i]):
            if not np.isfinite(d) or j >= len(vcat) or d > radius:
                break                                   # no more in range
            if not used[j]:
                used[j] = True
                pairs.append((i, j))
                break
    return np.array(pairs, int).reshape(-1, 2)


def cmd_mode(colour, mag, bins=(60, 60), smooth=1.0, broad=6.0):
    """Strongest LOCAL overdensity of the CMD -- the red clump, for an old
    population like M32's.

    Not the global mode: source counts rise steeply toward the faint limit, so
    the global mode just finds the faint-end pileup (measured: F555W 23.4,
    where the clump is visibly at 21.1). Instead unsharp-mask the density --
    divide the lightly-smoothed histogram by a heavily-smoothed copy -- which
    is what makes a compact feature stand out from the smooth background of
    the giant branch.

    The clump's absolute magnitude and colour are known independently, so this
    is the landmark that tests whether the instrumental zeropoint is offset
    and, more usefully, whether it is offset by the SAME amount in both bands
    -- which is what decides if the colour axis survives.
    """
    from scipy.ndimage import gaussian_filter
    if len(colour) < 200:
        return float("nan"), float("nan")
    cl, ch = np.percentile(colour, [1, 99])
    ml, mh = np.percentile(mag, [1, 99])
    H, xe, ye = np.histogram2d(colour, mag, bins=bins, range=[[cl, ch], [ml, mh]])
    fine = gaussian_filter(H, smooth)
    back = gaussian_filter(H, broad)
    # only trust the excess where there are enough stars to mean anything
    excess = np.where(fine > 0.25 * fine.max(), fine / np.maximum(back, 1e-9), 0.0)
    i, j = np.unravel_index(np.argmax(excess), excess.shape)
    return float(0.5 * (xe[i] + xe[i + 1])), float(0.5 * (ye[j] + ye[j + 1]))


def chance_match_rate(bcat, vcat, radius, region, shifts=(37, -37, 61, -61, 89, -89)):
    """What fraction of B<->V matches would happen by coincidence?

    Same idea as the artificial-star chance-match floor: at this source
    density a B source that has no V counterpart still lands within `radius`
    of SOME V source a good fraction of the time, and those coincidences are
    scattered uniformly in colour -- they are exactly the cloud that would be
    mistaken for photometric scatter.

    Estimated by re-matching against a V catalogue rigidly SHIFTED by a
    distance far larger than the match radius. A shift preserves the V
    catalogue's own clustering, which a uniform randomisation would destroy
    and so would under-estimate the floor.
    """
    y0, y1, x0, x1 = region
    rates = []
    for s in shifts:
        v = vcat.copy()
        v["x"] = (v["x"] - x0 + s) % (x1 - x0) + x0
        v["y"] = (v["y"] - y0 + s) % (y1 - y0) + y0
        rates.append(len(match(bcat, v, radius)) / max(len(bcat), 1))
    return float(np.mean(rates)), float(np.std(rates))


def main(argv=None):
    a = parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    cats, metas, corner_ref = {}, {}, None
    for band in BANDS:
        cats[band], metas[band], corners = band_catalogue(band, a.run_dir, a)
        if corner_ref is None:
            corner_ref = corners
        elif corners != corner_ref:
            raise SystemExit(
                "REFUSING: the two bands were cut from different corners, so "
                "patch k is not the same sky in both and pixel cross-matching "
                "is invalid. Rebuild both with the same --region.")
        reg = metas[band]["region"]
        print(f"[{band}] region {reg}  a={metas[band]['normalization']['scale_a']:.6f}  "
              f"ZP={metas[band]['photometry']['stmag_zp']:.4f}")
        for name in ("ours", "rival", "observed"):
            c = cats[band][name]
            keep = c["dchi2"] >= a.min_dchi2
            print(f"   {name:5s}: {len(c):6d} detections -> {keep.sum():6d} "
                  f"survive dchi2>={a.min_dchi2:g} ({100*keep.mean():.1f}%)")

    # ---- magnitudes, cross-match, CMD ------------------------------------
    dz = {b: float(v) for b, v in zip(BANDS, a.zp_shift.split(","))}

    def stmag(counts, band):
        p = metas[band]["photometry"]
        rate = np.maximum(counts, 1e-30) / p["exptime"]
        return -2.5 * np.log10(rate) + p["stmag_zp"] + dz[band]

    names = ("ours", "rival") + (("observed",) if a.with_observed else ())
    result = {}
    for name in names:
        b = cats["f435w"][name]
        v = cats["f555w"][name]
        b = b[b["dchi2"] >= a.min_dchi2]
        v = v[v["dchi2"] >= a.min_dchi2]
        # positive flux only: a negative box sum has no magnitude
        b = b[b["counts"] > 0]
        v = v[v["counts"] > 0]
        pairs = match(b, v, a.match_radius)
        mb = stmag(b["counts"][pairs[:, 0]], "f435w")
        mv = stmag(v["counts"][pairs[:, 1]], "f555w")
        sep = np.hypot(b["x"][pairs[:, 0]] - v["x"][pairs[:, 1]],
                       b["y"][pairs[:, 0]] - v["y"][pairs[:, 1]])
        rate = len(pairs) / max(len(b), 1)
        ch, chs = chance_match_rate(b, v, a.match_radius,
                                    metas["f435w"]["region"])
        result[name] = dict(m435=mb, m555=mv, colour=mb - mv, sep=sep,
                            x=b["x"][pairs[:, 0]], y=b["y"][pairs[:, 0]],
                            n_b=len(b), n_v=len(v),
                            chance=ch, match_rate=rate)
        print(f"\n[{name}] B {len(b)} x V {len(v)} -> {len(pairs)} matched "
              f"({100*rate:.1f}% of B)")
        print(f"   chance-match floor {100*ch:.1f}% +- {100*chs:.1f}%  "
              f"-> ~{int(round(ch*len(b)))} of these pairs are coincidences "
              f"({100*ch/max(rate,1e-9):.0f}% of the matched set)")
        if len(pairs):
            print(f"   separation median {np.median(sep):.2f} px, "
                  f"90th pct {np.percentile(sep,90):.2f} px")
            print(f"   F555W  median {np.median(mv):.2f}  "
                  f"range {mv.min():.2f}..{mv.max():.2f}")
            print(f"   colour median {np.median(mb-mv):+.3f}  "
                  f"16-84% {np.percentile(mb-mv,16):+.3f}..{np.percentile(mb-mv,84):+.3f}")
            cc, cm = cmd_mode(mb - mv, mv)
            result[name]["clump"] = (cc, cm)
            print(f"   densest CMD point (red clump, if the population is old):"
                  f" colour {cc:+.3f}, F555W {cm:.2f}")

    # ---- what the clump says about the zeropoint --------------------------
    # Reference figure's M32 red clump: F555W ~ 25.5, F435W-F555W ~ 1.05.
    # Read off a published figure, so treat as approximate -- but the SPLIT
    # between the magnitude offset and the colour offset is the informative
    # part, and that does not depend on getting either target exactly right.
    tgt_m, tgt_c = 25.5, 1.05
    for name in names:
        cc, cm = result[name].get("clump", (np.nan, np.nan))
        if np.isnan(cm):
            continue
        print(f"[zp {name}] clump at (colour {cc:+.3f}, F555W {cm:.2f}); to put "
              f"it at ({tgt_c:+.2f}, {tgt_m:.1f}) needs "
              f"d555 = {tgt_m-cm:+.2f}, d435 = {tgt_m-cm + tgt_c-cc:+.2f} mag")
    cc, cm = result["rival"].get("clump", (np.nan, np.nan))
    if not np.isnan(cm):
        print(f"[zp] the REFERENCE catalogue alone needs a colour shift of "
              f"{tgt_c-cc:+.2f} mag, i.e. the two bands' effective exposure "
              f"times differ by ~{10**((tgt_c-cc)/2.5):.2f}x. That is a "
              f"property of the input mosaics, not of any deconvolution -- it "
              f"applies identically to both panels.")

    np.savez(a.out_dir / "cmd_catalogues.npz",
             **{f"{n}_{k}": v for n, r in result.items()
                for k, v in r.items() if isinstance(v, np.ndarray)})
    (a.out_dir / "cmd_meta.json").write_text(json.dumps({
        "min_dchi2": a.min_dchi2, "nsigma": a.nsigma, "edge": a.edge,
        "match_radius": a.match_radius,
        "run_dir": str(a.run_dir),
        "counts": {n: {"n_b": r["n_b"], "n_v": r["n_v"],
                       "n_matched": int(len(r["m555"]))}
                   for n, r in result.items()},
        "zeropoints": {b: metas[b]["photometry"] for b in BANDS},
        "CAVEAT": "Magnitudes carry an unknown common zeropoint offset "
                  "(GroupNorm priors destroy absolute scale). Colours are the "
                  "trustworthy axis. The rival panel is somebody else's "
                  "deconvolution, not a truth.",
    }, indent=2))
    print(f"\nwrote {a.out_dir}/cmd_catalogues.npz")
    calib = calibration_check(cats, metas, a, stmag)
    # persist the two numbers arms get compared on, so cmd_compare_arms.py
    # does not have to re-derive them (and cannot re-derive them differently)
    meta_path = a.out_dir / "cmd_meta.json"
    saved = json.loads(meta_path.read_text())
    saved["calibration"] = {
        b: {k: c[k] for k in ("slope", "median", "n")} for b, c in calib.items()}
    if len(calib) == 2:
        saved["calibration"]["colour_slope"] = (
            calib["f435w"]["slope"] - calib["f555w"]["slope"])
        saved["calibration"]["colour_offset"] = (
            calib["f435w"]["median"] - calib["f555w"]["median"])
    saved["clump"] = {n: list(r["clump"]) for n, r in result.items()
                      if "clump" in r}
    meta_path.write_text(json.dumps(saved, indent=2))
    plot_cmd(result, a.out_dir, a.min_dchi2, a.marker_size)
    plot_calibration(calib, a.out_dir)
    return result, metas


def calibration_check(cats, metas, a, stmag):
    """Our magnitudes against the reference's, WITHIN each band.

    This is the measurement that turns the GroupNorm caveat into a number.
    Matching our catalogue to the reference's in the SAME band (same pixel
    grid, so again pure pixel matching) gives, per band:

      * a median offset -- a zeropoint difference, harmless for a CMD if it is
        the same in both bands, since colour is a difference;
      * a SLOPE of the offset against magnitude -- NOT harmless. A slope that
        differs between the bands tilts the colour as a function of
        brightness, which would masquerade as a real stellar sequence.

    The reference is not a truth, so this is agreement, not accuracy. But a
    magnitude-dependent DISAGREEMENT is still a warning about our own axis.
    """
    out = {}
    for band in BANDS:
        o = cats[band]["ours"]
        r = cats[band]["rival"]
        o = o[(o["dchi2"] >= a.min_dchi2) & (o["counts"] > 0)]
        r = r[(r["dchi2"] >= a.min_dchi2) & (r["counts"] > 0)]
        pairs = match(r, o, a.match_radius)          # reference-led
        if not len(pairs):
            continue
        mr = stmag(r["counts"][pairs[:, 0]], band)
        mo = stmag(o["counts"][pairs[:, 1]], band)
        d = mo - mr
        # robust line fit of the offset against reference magnitude
        slope, icept = np.polyfit(mr, d, 1)
        out[band] = dict(mr=mr, mo=mo, d=d, slope=float(slope),
                         median=float(np.median(d)), n=len(pairs))
        print(f"[calib {band}] {len(pairs)} matched to the reference: "
              f"median offset {np.median(d):+.3f} mag, "
              f"scatter {np.percentile(d,84)-np.percentile(d,16):.3f}, "
              f"slope {slope:+.4f} mag/mag")
    if len(out) == 2:
        db = out["f435w"]["median"] - out["f555w"]["median"]
        ds = out["f435w"]["slope"] - out["f555w"]["slope"]
        print(f"[calib] COLOUR zeropoint offset vs the reference: {db:+.3f} mag")
        print(f"[calib] COLOUR slope (differential, the one that matters): "
              f"{ds:+.4f} mag/mag "
              f"-- {'OK, below 0.05' if abs(ds) < 0.05 else 'LARGE: the colour axis is brightness-dependent'}")
    return out


def plot_calibration(calib, out_dir):
    if not calib:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(calib), figsize=(9.0, 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (band, c) in zip(axes, sorted(calib.items())):
        ax.scatter(c["mr"], c["d"], s=1.2, c="k", alpha=0.3, linewidths=0,
                   rasterized=True)
        xs = np.linspace(c["mr"].min(), c["mr"].max(), 50)
        ax.plot(xs, c["slope"] * xs + (c["median"] - c["slope"] * np.median(c["mr"])),
                "r-", lw=1.2,
                label=f"slope {c['slope']:+.3f}")
        ax.axhline(c["median"], color="tab:blue", lw=1.0, ls="--",
                   label=f"median {c['median']:+.3f}")
        ax.set_xlabel(f"{band.upper()}  (reference)")
        ax.set_title(f"{band.upper()}  n={c['n']}", fontsize=10)
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(direction="in", top=True, right=True)
    axes[0].set_ylabel("ours $-$ reference  (mag)")
    fig.suptitle("Photometric agreement with the reference deconvolution, per band",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "cmd_calibration.png", dpi=180)
    plt.close(fig)
    print(f"wrote {out_dir}/cmd_calibration.png")


def plot_cmd(result, out_dir, min_dchi2, marker_size=7.0):
    """Two-panel CMD, ours beside the rival, on SHARED axes.

    Shared axes are the whole point: the comparison is between the two
    panels, and independently-scaled axes would make a tighter sequence and a
    shorter one look alike. For the same reason `marker_size` is applied
    identically to every panel and each panel carries its MEASURED colour MAD:
    marker area is a rendering choice that cannot change the scatter, but it
    does interact with the point count -- a panel with more stars saturates
    sooner and reads as tighter even when it is not. The printed MAD is what
    the "tighter" claim should rest on.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The rival's algorithm is NOT established -- "l160"/"l640" only look like
    # Lucy-Richardson iteration counts. Label it by the files it came from.
    labels = {"ours": "DECONVOLUTION  (ADMM + conditional prior)",
              "rival": "REFERENCE DECONVOLUTION  (l160 / l640)",
              "observed": "NO DECONVOLUTION  (observed frames)"}
    panels = [(n, labels[n]) for n in ("ours", "rival", "observed")
              if n in result]
    allc = np.concatenate([result[n]["colour"] for n, _ in panels])
    allm = np.concatenate([result[n]["m555"] for n, _ in panels])
    if not len(allc):
        print("[plot] no matched sources, nothing to draw")
        return
    # 1-99% keeps the axes off a handful of outliers without clipping the
    # sequences; pad so nothing sits on the frame
    xlo, xhi = np.percentile(allc, [1, 99])
    ylo, yhi = np.percentile(allm, [1, 99])
    xpad, ypad = 0.12 * (xhi - xlo), 0.06 * (yhi - ylo)

    np_ = len(panels)
    fig, axes = plt.subplots(1, np_, figsize=(4.5 * np_, 7.2),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (name, label) in zip(axes, panels):
        r = result[name]
        ax.scatter(r["colour"], r["m555"], s=marker_size, c="k", alpha=0.45,
                   linewidths=0, rasterized=True)
        ax.set_xlabel("F435W $-$ F555W")
        ax.text(0.04, 0.975, label, transform=ax.transAxes, va="top",
                fontsize=11)
        col = r["colour"]
        sc = 1.4826 * np.median(np.abs(col - np.median(col))) if len(col) else np.nan
        ax.text(0.04, 0.938,
                f"{len(r['m555'])} stars    colour MAD {sc:.3f}",
                transform=ax.transAxes, va="top", fontsize=8.5, color="0.3")
        ax.tick_params(direction="in", top=True, right=True)
    axes[0].set_ylabel("F555W")
    axes[0].set_xlim(xlo - xpad, xhi + xpad)
    axes[0].set_ylim(yhi + ypad, ylo - ypad)          # magnitudes: bright up
    fig.suptitle("M32 / HST ACS-HRC  --  colour-magnitude diagram"
                 f"   (matched-filter cut $\\Delta\\chi^2 \\geq {min_dchi2:g}$)",
                 fontsize=10)
    fig.text(0.5, 0.008,
             "STMAG from PHOTFLAM/PHOTZPT, but the frames' EXPTIME is one "
             "exposure of a mosaic:\nthe magnitude axis is INSTRUMENTAL "
             "(~4.4 mag offset) and stretched. Colour is the reliable axis.",
             ha="center", va="bottom", fontsize=7, color="0.4",
             linespacing=1.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"cmd_two_band.{ext}", dpi=180)
    plt.close(fig)
    print(f"wrote {out_dir}/cmd_two_band.png / .pdf")

    # --- Hess (density) version -------------------------------------------
    # At these counts the scatter panels saturate to solid black through the
    # giant branch, which is where the structure is. Same axes, same data.
    fig, axes = plt.subplots(1, np_, figsize=(4.5 * np_, 7.2),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    rng = [[xlo - xpad, xhi + xpad], [ylo - ypad, yhi + ypad]]
    Hs = []
    for name, _ in panels:
        r = result[name]
        H, xe, ye = np.histogram2d(r["colour"], r["m555"], bins=(90, 90),
                                   range=rng)
        Hs.append(H)
    vmax = max(np.percentile(H[H > 0], 99.5) for H in Hs if (H > 0).any())
    for ax, (name, label), H in zip(axes, panels, Hs):
        ax.pcolormesh(xe, ye, H.T, cmap="magma_r", vmin=0, vmax=vmax,
                      shading="auto", rasterized=True)
        ax.set_xlabel("F435W $-$ F555W")
        ax.text(0.04, 0.975, label, transform=ax.transAxes, va="top",
                fontsize=11)
        cc, cm = result[name].get("clump", (np.nan, np.nan))
        if not np.isnan(cm):
            ax.plot(cc, cm, "o", mfc="none", mec="tab:cyan", ms=13, mew=1.6)
            ax.text(cc + 0.06, cm, "clump", color="tab:cyan", fontsize=8,
                    va="center")
        ax.tick_params(direction="in", top=True, right=True, color="0.5")
    axes[0].set_ylabel("F555W")
    axes[0].set_xlim(xlo - xpad, xhi + xpad)
    axes[0].set_ylim(yhi + ypad, ylo - ypad)
    fig.suptitle("M32 / HST ACS-HRC  --  colour-magnitude density (Hess)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"cmd_two_band_hess.{ext}", dpi=180)
    plt.close(fig)
    print(f"wrote {out_dir}/cmd_two_band_hess.png / .pdf")


if __name__ == "__main__":
    main()
