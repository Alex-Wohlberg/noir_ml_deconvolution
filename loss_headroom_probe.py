#!/usr/bin/env python
"""Is there ANY headroom in reweighting the training loss?  A direct test.

THE LOGIC.  Any loss of the form "weighted squared error in flux space" --
Tweedie deviance, beta-NLL, plain MSE, and the asinh-MSE we already train on --
differs from the others ONLY in its weight function w(mu).  The optimal weight
for a least-squares-type objective is the inverse error variance, w* = 1/Var.
So the question "is a different loss worth trying" reduces to a measurement:

    does the model's ACTUAL x0 error variance scale the way our loss assumes?

Our asinh-MSE implies (see tweedie_aux.py / tweedie_probe.py):

    w_asinh(mu) = 1/(A^2 (beta^2 + mu^2))   =>   assumed Var ~ beta^2 + mu^2
                                            =>   assumed local power p_eff = 2mu^2/(beta^2+mu^2)

If the measured error variance follows the same power, the incumbent loss is
already correctly weighted and NO reweighting -- Tweedie or otherwise -- can
help; the error is elsewhere (capacity, conditioning, the operator).  If the
measured power is HIGHER than assumed, bright pixels are under-weighted, which
is the direction that would produce the documented bright-end halo.

This needs no new training and no reference implementation.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

TRAINER = "/home/alex/noir_ml/mycode/train_conditional_diffusion.py"


def load_trainer():
    spec = importlib.util.spec_from_file_location("trainer", TRAINER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def inv_norm(z, p):
    """normalized -> physical flux, for one channel's norm dict."""
    if p.get("method") == "linear":
        return z * (p["hi"] - p["lo"]) + p["lo"]
    s = z * (p["hi_s"] - p["lo_s"]) + p["lo_s"]
    return p["beta"] * np.sinh(s) + p["median"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--t", type=int, nargs="+", default=[20, 75, 188])
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--nbins", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    T = load_trainer()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = T.model_from_checkpoint(ck)
    # Prefer the EMA weights: that is what inference uses.
    sd = ck.get("ema_state") or ck.get("model_state") or ck.get("state_dict")
    if sd is None:
        sys.exit(f"[ckpt] no state dict among {list(ck)}")
    model.load_state_dict(sd); model.eval().to(args.device)
    arch = ck.get("arch", {})
    print(f"[model] {arch.get('kind','flat')} norm={arch.get('norm')} "
          f"dilations={arch.get('dilations')}")

    norm = json.loads((Path(args.data) / "norm.json").read_text())
    pn_i, pn_o = norm["ideal"], norm["observed"]
    beta_i = pn_i.get("beta"); A_i = pn_i.get("hi_s")
    print(f"[norm] ideal: {pn_i.get('method')}  beta={beta_i}  A={A_i}")

    sharp = torch.from_numpy(
        np.load(Path(args.data) / "val_ideal.npy")[: args.n]).float()
    blur = torch.from_numpy(
        np.load(Path(args.data) / "val_observed.npy")[: args.n]).float()
    print(f"[data] {sharp.shape[0]} val patches")

    nT = (ck.get("diffusion") or {}).get("timesteps", 1000)
    ab_all = T.cosine_alpha_bar(nT)

    truth_flux = inv_norm(sharp.numpy()[:, 0].astype(np.float64), pn_i)

    print(f"\n{'t':>5} {'p_measured':>12} {'p_assumed':>11} {'ratio':>8}   verdict")
    results = []
    for t in args.t:
        ab = float(ab_all[t])
        g = torch.Generator().manual_seed(0)
        eps = torch.randn(sharp.shape, generator=g)
        x_t = ab ** 0.5 * sharp + (1 - ab) ** 0.5 * eps
        with torch.no_grad():
            tt = torch.full((sharp.shape[0],), t, dtype=torch.long)
            ep = model(x_t.to(args.device), blur.to(args.device), tt.to(args.device)).cpu()
        x0 = (x_t - (1 - ab) ** 0.5 * ep) / ab ** 0.5
        pred_flux = inv_norm(x0.numpy()[:, 0].astype(np.float64), pn_i)

        err = pred_flux - truth_flux
        mu = truth_flux.ravel(); e = err.ravel()

        # bin by TRUE flux; need a spread of mu, so use quantile bins over the
        # positive pixels (the zeros are a separate regime, reported apart).
        pos = mu > 0
        if pos.sum() < 2000:
            print(f"{t:5d}   too few positive pixels"); continue
        qs = np.quantile(mu[pos], np.linspace(0, 1, args.nbins + 1))
        qs = np.unique(qs)
        idx = np.digitize(mu[pos], qs) - 1
        mp, ep_ = mu[pos], e[pos]
        mb, vb = [], []
        for b in range(len(qs) - 1):
            m = idx == b
            if m.sum() < 200:
                continue
            mb.append(mp[m].mean()); vb.append(ep_[m].var())
        mb, vb = np.array(mb), np.array(vb)
        ok = (mb > 0) & (vb > 0)
        lm, lv = np.log(mb[ok]), np.log(vb[ok])
        p_meas, c = np.polyfit(lm, lv, 1)
        r2 = 1 - ((lv - (p_meas * lm + c)) ** 2).sum() / \
                 ((lv - lv.mean()) ** 2).sum()
        # ROBUSTNESS: the top flux bin is a lone high-leverage point in a
        # log-log fit over a 250x range. Refit without it; if the slope moves
        # a lot, the result is that one bin and must not be quoted.
        p_trim = np.polyfit(lm[:-1], lv[:-1], 1)[0] if ok.sum() > 4 else np.nan

        # what our loss assumes, over the same bins
        assumed_var = beta_i ** 2 + mb ** 2
        p_assum = np.polyfit(np.log(mb[ok]), np.log(assumed_var[ok]), 1)[0]

        # NOTE on what p_assumed is, and what it is NOT.  The asinh domain's
        # implied power p_eff(mu) = 2mu^2/(beta^2+mu^2) is a CURVE from 0 to 2;
        # p_assumed is just its average log-log slope over these bins.  Do not
        # read an "over/under-weighted" direction off the single number -- the
        # curve crosses the measured constant somewhere in the range, so the
        # sign differs at the faint and bright ends.  The actionable output is
        # p_measured itself: Var ~ mu^p_measured, so the correctly weighted
        # loss is w ~ mu^-p_measured, which is what --flux-weight-p installs.
        v = ("matches the asinh curve's average slope"
             if abs(p_meas - p_assum) < 0.25
             else f"-> try --flux-weight-p {p_meas:.1f}")
        if not np.isnan(p_trim) and abs(p_trim - p_meas) > 0.25:
            v = f"UNSTABLE (drop-top-bin slope {p_trim:.2f}) -- do not quote"
        print(f"{t:5d} {p_meas:12.3f} {p_assum:11.3f} "
              f"{p_meas/max(p_assum,1e-9):8.2f}   R2={r2:.2f} "
              f"trim={p_trim:.2f}  {v}")
        results.append((t, p_meas, p_assum, mb, vb))

    print("\nper-bin detail (last t shown):")
    if results:
        _, _, _, mb, vb = results[-1]
        print(f"{'true flux':>12} {'Var(err)':>14} {'assumed':>14} {'ratio':>9}")
        for m, v in zip(mb, vb):
            a = beta_i ** 2 + m ** 2
            print(f"{m:12.4g} {v:14.4g} {a:14.4g} {v/a:9.3f}")

    print("\nHOW TO READ THIS.  A reweighted loss (Tweedie, beta-NLL, anything)")
    print("can only help where p_measured differs from p_assumed. Where they")
    print("agree, the incumbent asinh-MSE is already the correctly weighted")
    print("objective and the remaining error is NOT a loss problem.")


if __name__ == "__main__":
    main()
