"""Score the t_min arm on CONVERGENCE, not just final accuracy.

The question t_min exists to answer is whether flooring sigma_z stops the
solver from annealing the prior out of the problem in the tail. The accuracy
table alone cannot answer it -- the retune arm was inert on every accuracy
column while its t trajectories differed wildly -- so this reads history.npz
and reports the tail behaviour directly.

    python tmin_analysis.py
"""
import json
from pathlib import Path

import numpy as np

SWEEP = Path("sweep_sdpnp")
RHO_0, RHO_END = 0.1, 1646.9
TRUTH_RESID, TRUTH_CONC = 0.7797, 0.830

REF = ["ds4_200", "sdpnp_400"]
TMIN = ["tmin5", "tmin10", "tmin20", "tmin40"]

# sigma_of_t on the cosine schedule at T=1000, for the floors in play.
SIGMA_T = {1: 0.00935, 5: 0.01791, 10: 0.02686, 20: 0.04347, 40: 0.07548}


def rho_traj(tag, n):
    """Reconstruct rho_k. --rho-end pins a geometric ramp over `iters`."""
    if "flatrho" in tag:
        return np.full(n, RHO_0)
    return RHO_0 * (RHO_END / RHO_0) ** (np.arange(n) / (n - 1))


def clamp_frac(t_min, lam=0.01):
    """Fraction of the ramp spent pinned at the t_min floor."""
    rho_hit = lam / SIGMA_T[t_min] ** 2
    return 1.0 - np.log(rho_hit / RHO_0) / np.log(RHO_END / RHO_0)


def main():
    rows = {x["tag"]: x for x in
            json.loads((SWEEP / "sweep_metrics.json").read_text())}
    tags = [t for t in REF + TMIN if (SWEEP / t / "history.npz").exists()]

    print(f"  truth resid {TRUTH_RESID}  (target for 'resid'; the sdpnp arm "
          f"sits BELOW it = over-fitting)")
    print(f"  truth conc  {TRUTH_CONC}\n")

    print(f"{'tag':<12}{'t_min':>6}{'%pinned':>9}{'resid':>8}{'|dres|':>8}"
          f"{'compl%':>8}{'spur%':>7}{'conc':>7}{'flux':>7}{'sct':>7}"
          f"{'int_rmse':>10}")
    print("-" * 89)
    for t in tags:
        r = rows.get(t)
        if r is None:
            print(f"{t:<12}  (no metrics -- rerun the full sweep)")
            continue
        tm = 40 if t == "tmin40" else int(t[4:]) if t.startswith("tmin") else 1
        print(f"{t:<12}{tm:>6}{clamp_frac(tm):>8.0%}{r['resid']:>8.4f}"
              f"{r['dresid']:>8.4f}{r['completeness']:>8.1f}"
              f"{r['spurious']:>7.1f}{r['concentration']:>7.3f}"
              f"{r['flux_ratio']:>7.3f}{r['phot_scatter']:>7.3f}"
              f"{r['interior_rmse']:>10.4f}")

    # ---- the convergence columns, which is what this arm is really for ----
    # 'end/best' > 1 means the run WALKED AWAY from its own best iterate after
    # the clamp engaged. That is the pathology t_min is meant to remove.
    print(f"\n{'tag':<12}{'prim plateau':>13}{'prim osc':>10}{'dz drop':>9}"
          f"{'best@':>8}{'end/best':>10}{'data tail':>11}{'data osc':>10}")
    print("-" * 83)
    for t in tags:
        d = np.load(SWEEP / t / "history.npz")
        p, q, dt = d["prim"], d["dual"], d["data"]
        n = len(p)
        dz = q / rho_traj(t, n)
        tail, early = slice(int(.9 * n), None), slice(int(.05 * n), int(.15 * n))
        b = int(np.argmin(p))
        osc = lambda a: float(np.std(a[tail]) / max(np.mean(a[tail]), 1e-30))
        print(f"{t:<12}{np.median(p[tail]):>13.4g}{osc(p):>10.3f}"
              f"{np.median(dz[early]) / np.median(dz[tail]):>9.1f}"
              f"{b / n:>8.1%}{np.median(p[tail]) / p[b]:>10.2f}"
              f"{np.median(dt[tail]):>11.4f}{osc(dt):>10.3f}")

    print("\n  best@   where the primal residual bottomed out. At t_min=1 this "
          "lands on\n          72.5%, exactly where the anneal hits the clamp.")
    print("  end/best  how far the run then walked away from that iterate.")
    print("  data tail median ||Az-b||/||b|| over the last 10%; the truth's "
          f"own is {TRUTH_RESID}.\n          BELOW it is over-fitting, and "
          "closing that gap is the point of this arm.")


if __name__ == "__main__":
    main()
