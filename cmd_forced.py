"""
cmd_forced.py

FORCED photometry at common positions -- the standard way stellar CMDs are
actually built, and a replacement for the detect-independently-then-crossmatch
path in cmd_two_band.py.

WHY THE CROSS-MATCH PATH INFLATES SCATTER
-----------------------------------------
cmd_two_band.py detects in B, detects separately in V, and pairs them within
1 px. That is not what DAOPHOT/ALLFRAME or DOLPHOT do, and it costs three ways:

  1. **Chance matches.** At this source density 14% of our pairs and 28% of the
     reference's are coincidences (measured by shifted re-matching). Their
     colours are drawn at random, so they land as a broad pedestal under the
     real sequences -- and no downstream cut removes them, because each half of
     the pair is individually a real detection.
  2. **Selection differences.** A star detected in V but missed in B is simply
     absent, and which stars those are differs between bands and between
     methods. Photometric scatter scored over matched detections only is then
     coupled to completeness, so two panels are not being compared on the same
     stars.
  3. **Centroid disagreement.** The two bands' peaks can land on adjacent
     pixels (measured: ~42% of our pairs sit at exactly 1.00 px), so the two
     3x3 apertures cover different neighbourhoods in a confused field.

WHAT THIS DOES INSTEAD
----------------------
Detect ONCE on a signal-to-noise stack of both bands:

    stack = sum_bands (image - sky_band) / sigma_observed_band

which is the natural matched combination when the two frames have different
noise levels -- it weights each band by how well IT constrains a source, and
because both bands sit on the identical pixel grid no resampling is involved.
Then measure the 3x3 aperture in EACH band at those same positions.

Consequences, all of them the point:
  * every detection yields exactly one colour, so there is NO cross-match and
    the chance-match floor is identically zero;
  * both bands are measured on the same stars at the same pixels, so the
    sample is shared by construction and the selection-coupling trap cannot
    operate;
  * a star too faint to detect in B still gets a B flux (possibly negative,
    which is CORRECT and must not be clipped -- clipping at zero biases faint
    photometry blue).

WHAT IT DOES NOT FIX
--------------------
The detection is still peak-finding plus aperture summing, not PSF fitting. On
the deconvolved images that is close to optimal (sources are near-delta), but
on the OBSERVED frames a 3x3 box captures a seeing-dependent fraction and the
two bands' PSFs differ (r50 2.246 B, 2.884 V), so the observed panel carries a
systematic colour offset. That is an offset, not scatter, and it does not
affect the ours-vs-reference comparison, which is between two deconvolutions.

Usage:
    python cmd_forced.py --run-dir cmd_bands_wide --data-prefix m32_wide \
        --out-dir cmd_out_wide_forced
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import maximum_filter

import sys
sys.path.insert(0, "/home/alex/noir_ml/mycode")
from benchmark_eval import sky_stats                       # noqa: E402
from red_pnp_deconvolve import TorchNorm, load_kernel      # noqa: E402
from cmd_two_band import (BANDS, PSF, ML, cmd_mode, plot_cmd,
                          resolve_prefix)  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, default=Path("cmd_bands_wide"))
    p.add_argument("--data-prefix", default="m32_wide")
    p.add_argument("--out-dir", type=Path, default=Path("cmd_out_forced"))
    p.add_argument("--nsigma", type=float, default=4.0,
                   help="detection threshold on the STACK, in units of the "
                        "stack's own background sigma. The stack combines two "
                        "bands so it is deeper than either; 4 rather than 3 "
                        "because there is no cross-match left to reject "
                        "spurious detections for us.")
    p.add_argument("--min-dchi2", type=float, default=4.0,
                   help="matched-filter SNR^2 against the OBSERVED noise, "
                        "required in the STACK sense (summed over bands).")
    p.add_argument("--edge", type=int, default=4)
    p.add_argument("--with-observed", action="store_true", default=False)
    p.add_argument("--marker-size", type=float, default=7.0)
    p.add_argument("--match-count", action="store_true", default=False,
                   help="trim every panel to the BRIGHTEST N stars, N = the "
                        "smallest panel. Photometric scatter is scored over "
                        "detections only, so a deeper catalogue carries more "
                        "faint noisy stars and reads as worse even when its "
                        "photometry is better: measured here 0.268 vs the "
                        "reference's 0.224 as-is, but 0.214 vs 0.224 at "
                        "matched count. It also equalises marker saturation, "
                        "so the panels are visually comparable too. This "
                        "answers 'at equal catalogue size, whose CMD is "
                        "tighter' -- NOT 'who measures a given star better', "
                        "which needs the common-star subset instead.")
    p.add_argument("--common-only", action="store_true", default=False,
                   help="restrict EVERY panel to the stars found by all of "
                        "them, cross-matched at 1 px. The fairest possible "
                        "figure: identical physical sample, so any difference "
                        "between panels is measurement and nothing else. "
                        "Prefer this to --match-count for a FIGURE -- "
                        "match-count trims only the deeper catalogue and "
                        "leaves a hard artificial edge at its cut magnitude, "
                        "which reads as a difference in depth that is not "
                        "real. Use match-count for the NUMBER, common-only "
                        "for the PICTURE.")
    p.add_argument("--zp-shift", default="0,0")
    return p.parse_args(argv)


def load_band(band, run_dir, prefix):
    d = ML / f"data/{resolve_prefix(prefix, band)}_{band}"
    meta = json.loads((d / "meta.json").read_text())
    norm = json.loads((d / "norm.json").read_text())
    rec = np.load(run_dir / band / "val_recon.npy")
    rec = rec[:, 0] if rec.ndim == 4 else rec
    rival = np.load(d / "val_ideal.npy")[:, 0].astype(np.float64)
    obs = TorchNorm(norm["observed"]).inverse(
        torch.from_numpy(np.load(d / "val_observed.npy")).to(torch.float64)
    ).numpy()[:, 0]
    psf = np.asarray(load_kernel(PSF[band]), np.float64)
    psf = psf / psf.sum()
    return dict(meta=meta, corners=[tuple(c) for c in meta["corners"]],
                scale_a=meta["normalization"]["scale_a"],
                cubes={"ours": rec, "rival": rival, "observed": obs},
                npsf2=float(np.sum(psf ** 2)))


def forced_measure(img, sky, ys, xs, box=3):
    """3x3 box sum minus sky at GIVEN positions. No detection, no clipping.

    Negative results are kept: a star too faint to see in this band genuinely
    has a noisy, possibly negative flux, and clipping those at zero is the
    classic way to bias a faint-end colour.
    """
    r = box // 2
    out = np.empty(len(ys))
    for i, (y, x) in enumerate(zip(ys, xs)):
        sub = img[y - r:y + r + 1, x - r:x + r + 1]
        out[i] = sub.sum() - sky * sub.size
    return out


def build(args):
    B = {b: load_band(b, args.run_dir, args.data_prefix) for b in BANDS}
    if B[BANDS[0]]["corners"] != B[BANDS[1]]["corners"]:
        raise SystemExit("REFUSING: bands cut from different corners.")
    corners = B[BANDS[0]]["corners"]
    names = ("ours", "rival") + (("observed",) if args.with_observed else ())

    cat = {}
    for name in names:
        rows = []
        for k, (y0, x0) in enumerate(corners):
            imgs, skies, sigb = {}, {}, {}
            for b in BANDS:
                im = B[b]["cubes"][name][k]
                s, _ = sky_stats(im)
                _, sb = sky_stats(B[b]["cubes"]["observed"][k])
                imgs[b], skies[b], sigb[b] = im, s, sb
            # S/N stack: weight each band by how well IT constrains a source
            stack = sum((imgs[b] - skies[b]) / sigb[b] for b in BANDS)
            ssky, ssig = sky_stats(stack)
            peaks = (stack > ssky + args.nsigma * ssig) & \
                    (stack >= maximum_filter(stack, size=3))
            H, W = stack.shape
            ys, xs = np.where(peaks)
            m = ((xs >= args.edge) & (xs < W - args.edge) &
                 (ys >= args.edge) & (ys < H - args.edge))
            ys, xs = ys[m], xs[m]
            if not len(ys):
                continue
            flux = {b: forced_measure(imgs[b], skies[b], ys, xs) for b in BANDS}
            # dchi2 PER BAND against the OBSERVED noise. Keep them separate:
            # a star significant in V and invisible in B passes any summed cut
            # while carrying a meaningless colour, which is what makes a summed
            # cut useless here (measured: pooled MAD 0.93 vs 0.35 per-band).
            dchi2 = {b: flux[b] ** 2 * B[b]["npsf2"] / sigb[b] ** 2
                     for b in BANDS}
            for i in range(len(ys)):
                rows.append((x0 + xs[i], y0 + ys[i],
                             flux[BANDS[0]][i] / B[BANDS[0]]["scale_a"],
                             flux[BANDS[1]][i] / B[BANDS[1]]["scale_a"],
                             dchi2[BANDS[0]][i], dchi2[BANDS[1]][i]))
        cat[name] = np.array(rows, dtype=[("x", "f8"), ("y", "f8"),
                                          ("cb", "f8"), ("cv", "f8"),
                                          ("db", "f8"), ("dv", "f8")])
    return B, cat, names


def main(argv=None):
    a = parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    B, cat, names = build(a)
    dz = {b: float(v) for b, v in zip(BANDS, a.zp_shift.split(","))}

    def stmag(counts, band):
        p = B[band]["meta"]["photometry"]
        with np.errstate(divide="ignore", invalid="ignore"):
            return (-2.5 * np.log10(counts / p["exptime"])
                    + p["stmag_zp"] + dz[band])

    result = {}
    for name in names:
        c = cat[name]
        # BOTH bands must be significant -- the standard SNR-in-every-filter
        # requirement. This is what makes the colour meaningful rather than
        # one good magnitude minus one noise realisation.
        keep = (c["db"] >= a.min_dchi2) & (c["dv"] >= a.min_dchi2)
        # a magnitude needs a positive flux in BOTH bands; report how many are
        # lost so the faint-end selection is visible rather than silent
        pos = keep & (c["cb"] > 0) & (c["cv"] > 0)
        mb = stmag(c["cb"][pos], BANDS[0])
        mv = stmag(c["cv"][pos], BANDS[1])
        result[name] = dict(m435=mb, m555=mv, colour=mb - mv,
                            x=c["x"][pos], y=c["y"][pos],
                            # persist the per-band matched-filter significances
                            # and the raw counts so --min-dchi2 can be swept in
                            # POST instead of by re-running the whole measure
                            db=c["db"][pos], dv=c["dv"][pos],
                            cb=c["cb"][pos], cv=c["cv"][pos],
                            n_b=int(pos.sum()), n_v=int(pos.sum()))
        print(f"\n[{name}] {len(c)} stack detections -> {keep.sum()} pass "
              f"dchi2>={a.min_dchi2:g} -> {pos.sum()} with positive flux in "
              f"both bands")
        print(f"   chance-match floor: 0 by construction (no cross-match)")
        if pos.sum() > 200:
            cc, cm = cmd_mode(mb - mv, mv)
            result[name]["clump"] = (cc, cm)
            print(f"   colour median {np.median(mb-mv):+.3f}  "
                  f"MAD {1.4826*np.median(np.abs((mb-mv)-np.median(mb-mv))):.3f}")
            print(f"   clump at colour {cc:+.3f}, F555W {cm:.2f}")

    if a.common_only and len(result) > 1:
        from scipy.spatial import cKDTree
        base = "ours"
        keep = np.ones(len(result[base]["m555"]), bool)
        idx = {}
        for name, r in result.items():
            if name == base:
                continue
            t = cKDTree(np.column_stack([r["x"], r["y"]]))
            d, i = t.query(np.column_stack([result[base]["x"],
                                            result[base]["y"]]),
                           k=1, distance_upper_bound=1.0 * (1 + 1e-9))
            ok = np.isfinite(d) & (d <= 1.0)
            keep &= ok
            idx[name] = i
        for name, r in result.items():
            sel = keep if name == base else idx[name][keep]
            for k, v in list(r.items()):
                if isinstance(v, np.ndarray):
                    r[k] = v[sel]
            r["n_b"] = r["n_v"] = int(keep.sum())
        print(f"\n[common-only] every panel restricted to the {keep.sum()} "
              "stars found by all of them")
        for name, r in result.items():
            c = r["colour"]
            print(f"   {name:9s} colour MAD "
                  f"{1.4826*np.median(np.abs(c-np.median(c))):.3f}")

    if a.match_count:
        n = min(len(r["m555"]) for r in result.values())
        for name, r in result.items():
            keep = np.argsort(r["m555"])[:n]
            for k, v in list(r.items()):
                if isinstance(v, np.ndarray) and len(v) == len(r["m555"]) or \
                   (isinstance(v, np.ndarray) and k in ("m435","m555","colour","x","y")):
                    r[k] = v[keep]
            r["n_b"] = r["n_v"] = int(n)
        print(f"\n[match-count] every panel trimmed to its brightest {n} stars")
        for name, r in result.items():
            c = r["colour"]
            print(f"   {name:9s} colour MAD "
                  f"{1.4826*np.median(np.abs(c-np.median(c))):.3f}")

    np.savez(a.out_dir / "cmd_catalogues.npz",
             **{f"{n}_{k}": v for n, r in result.items()
                for k, v in r.items() if isinstance(v, np.ndarray)})
    (a.out_dir / "cmd_meta.json").write_text(json.dumps({
        "method": "FORCED photometry at common positions (S/N stack detection)",
        "min_dchi2": a.min_dchi2, "nsigma": a.nsigma, "edge": a.edge,
        "run_dir": str(a.run_dir), "data_prefix": a.data_prefix,
        "counts": {n: r["n_b"] for n, r in result.items()},
        "clump": {n: list(r["clump"]) for n, r in result.items()
                  if "clump" in r},
    }, indent=2))
    plot_cmd(result, a.out_dir, a.min_dchi2, a.marker_size)
    print(f"\nwrote {a.out_dir}/")
    return result


if __name__ == "__main__":
    main()
