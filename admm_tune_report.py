"""admm_tune_report.py -- read an admm_tune_sweep.sh grid the way it has to be read.

score_recon.py already gives one honest metric path. What it cannot do is know
which knob each directory was, what each arm COST, or which arms are degenerate.
This adds the four things that decide the sweep:

  calls     iters * denoise-steps, the model-call budget. The denoise-steps
            question is meaningless without it: "more steps is better" is not a
            result if the arm also ran more forward passes.
  real/fal  raw matched / unmatched counts. A completeness delta is only an
            improvement if the false count did not move with it -- the
            +5.4 pp that cost 389 extra false sources is the standing example.
  t-clamp   arms where sqrt(lam/rho) exceeded sigma(t_max) got their timestep
            pinned and are duplicates of the arm below them, not data points.
  sigma_z   sqrt(lam/rho), printed so the Block B arms can be verified pinned.

Usage:  python admm_tune_report.py admm_tune_f555w
"""
import json
import re
import sys
from pathlib import Path

# The warning admm_diffusion_deconvolve.py emits when sqrt(lam/rho) asks for a
# noise level above what t_max allows; the timestep is then pinned at t_max.
CLAMP_RE = re.compile(r"wants more noise than t_max allows", re.I)


def load(out: Path):
    man = {}
    for i, line in enumerate((out / "manifest.tsv").read_text().splitlines()):
        if i == 0:
            continue
        tag, block, iters, steps, rho, lam, calls = line.split("\t")
        man[tag] = dict(block=block, iters=int(iters), steps=int(steps),
                        rho=float(rho), lam=float(lam), calls=int(calls))
    rows = json.loads((out / "metrics.json").read_text())
    for r in rows:
        tag = Path(r["tag"]).name
        r["name"] = tag
        r.update(man.get(tag, dict(block="?", iters=0, steps=0,
                                   rho=float("nan"), lam=float("nan"), calls=0)))
        log = out / f"{tag}.log"
        r["clamped"] = bool(log.exists() and CLAMP_RE.search(log.read_text()))
    return rows


HDR = (f"{'arm':<16}{'calls':>7}{'sigz':>7}{'compl%':>8}{'real':>7}{'false':>7}"
       f"{'spur%':>7}{'conc':>7}{'flux':>7}{'sct':>7}{'|dres|':>8}{'':>3}")


def show(title, rows, note=""):
    if not rows:
        return
    print(f"\n### {title}")
    if note:
        print(f"    {note}")
    print(HDR)
    print("-" * len(HDR))
    for r in rows:
        sigz = (r["lam"] / r["rho"]) ** 0.5 if r["rho"] else float("nan")
        print(f"{r['name']:<16}{r['calls']:>7}{sigz:>7.3f}"
              f"{r['completeness']:>8.1f}{r.get('n_real', -1):>7}"
              f"{r.get('n_false', -1):>7}{r['spurious']:>7.1f}"
              f"{r['concentration']:>7.3f}{r['flux_ratio']:>7.3f}"
              f"{r['phot_scatter']:>7.3f}{r['dresid']:>8.4f}"
              f"{'  T!' if r['clamped'] else '':>3}")


def get(rows, name):
    return next((r for r in rows if r["name"] == name), None)


def main():
    out = Path(sys.argv[1])
    rows = load(out)
    if rows and rows[0].get("n_truth"):
        print(f"\n  truth catalogue: {rows[0]['n_truth']} sources at the "
              f"truth's own cut -- every completeness below is against this.")

    A = [r for r in rows if r["block"] == "A"]
    show("Block A(i) -- cost-matched: same model-call budget, different split",
         sorted([r for r in A if r["calls"] == 1600], key=lambda r: -r["steps"]),
         "flat here => the chain buys nothing that outer iterations do not buy cheaper")
    show("Block A(ii) -- iteration-matched: same 200 outer iterations",
         sorted([r for r in A if r["iters"] == 200], key=lambda r: r["steps"]),
         "flat here => the chain is inert PER ITERATION; ds=1 is the config")
    show("Block B -- rho at pinned sigma_z (the ridge/split axis only)",
         sorted([r for r in rows if r["block"] == "B"], key=lambda r: r["rho"]),
         "sigz must be identical down this column; if it is not, the arms are confounded")
    show("Block C -- denoising depth at fixed rho",
         sorted([r for r in rows if r["block"] == "C"], key=lambda r: r["lam"]),
         "T! = timestep pinned at t_max, arm is a duplicate and not a data point")

    # The three identical configs are a free determinism check: same seed, same
    # settings, three directories. If they disagree the harness is not
    # reproducible and nothing else in this table can be trusted.
    dup = [r for r in (get(rows, "A_it200_ds4"), get(rows, "B_rho0.1"),
                       get(rows, "C_lam0.01")) if r]
    if len(dup) > 1:
        spread = max(d["completeness"] for d in dup) - min(d["completeness"] for d in dup)
        flag = "OK" if spread < 1e-6 else "*** NOT REPRODUCIBLE ***"
        print(f"\n  determinism check (3 identical configs): completeness "
              f"spread {spread:.2e} pp  {flag}")

    print("""
  HOW TO CALL IT
    Read A(i) and A(ii) together. The chain earns its cost only if it wins
    A(i); winning A(ii) alone just means it ran more forward passes.
    Read compl% ONLY against real/false. Rank on the Pareto pair
    (real up, false flat) -- never on completeness alone.
    |dres| is distance to the TRUTH's own data residual, and is to be
    MATCHED, not minimised: an arm at |dres| ~ 0 is fitting forward-model
    error. Minimising ||Ax-b|| is a degenerate objective here -- it just
    walks rho down until the prior is switched off.
    phot sct is over matched detections only, so it is selection-coupled to
    completeness. Compare it at MATCHED completeness or not at all.""")


if __name__ == "__main__":
    main()
