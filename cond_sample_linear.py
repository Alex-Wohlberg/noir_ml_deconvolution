"""
cond_sample_linear.py

Run the LINEAR-domain conditional diffusion model as a PURE GENERATIVE MODEL --
no data-fidelity term, no PnP, no forward operator:

    x_T ~ N(0, I)
    for t = T-1 ... 0:
        eps  = eps_theta(x_t, y, t)                    # y = observed patch
        x0   = (x_t - sqrt(1-abar_t) eps) / sqrt(abar_t)
        x_{t-1} = sqrt(abar_{t-1}) x0
                  + sqrt(1 - abar_{t-1} - sigma^2) eps + sigma * z

Nothing is touched on the way in or out
---------------------------------------
By request, and because the previous diagnostics were confounded by exactly
these three things, this script performs:

  * NO clamping. x0 is never bounded, at any step. The chain is allowed to run
    away if it wants to, and how far it runs away is reported instead of hidden
    (`out_lo%` / `out_hi%` / `|x0|max`). cond_sample_npy.py's --clamp does not
    exist here.
  * NO domain change. Everything stays in the model's stored linear domain from
    the noise draw to the saved .npy. norm.json is never applied in either
    direction, and no asinh appears anywhere in the computation.
  * NO normalization. The conditioning patches are fed exactly as they sit on
    disk -- they are already in the model's domain -- and the outputs are saved
    exactly as the chain produced them.

This costs nothing in interpretability here. For these checkpoints the ideal
normalization is linear with lo = 0.0, so stored value = flux / hi: a pure
scale. Every ratio metric below (concentration, sum ratios, draw-to-draw
spread) is therefore identical in stored units and in flux, with no conversion.
The script checks lo == 0 and says so if not.

The one exception is the PNG's display stretch (--display), which affects only
how patches.png is rendered. It never touches the arrays, the .npy, or any
number printed or written to CSV.

What to read from the output
----------------------------
  * sampler sharp                -> the model knows the source statistics; any
                                    smoothness in a PnP recon is the optimizer
  * sampler smooth               -> the model is the problem, and no PnP scheme
                                    built on it will be sharper than this
  * sampler sharp but flux wrong -> the model hallucinates plausible structure
                                    and NEEDS the data term to stay honest

--eta 0 is deterministic DDIM (repeatable, tends smoother); --eta 1 is full
ancestral sampling (stochastic, sharper). --n-draws shows the posterior spread:
where draws disagree, the conditioning does not constrain the answer.
--uncond replaces the conditioning with the checkpoint's null token (-1.0 here,
NOT zeros) to sample the unconditional prior.

Usage:
  python cond_sample_linear.py \
      --ckpt /home/alex/noir_ml/global/ml-decon/checkpoints_cond_diffusion_linear_p100/best.pt \
      --data-dir /home/alex/noir_ml/global/ml-decon/data/m31bK50_linear_p100 \
      --split val --indices 0:8 --steps 250 --eta 1.0 --n-draws 3
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm

from red_pnp_deconvolve import load_checkpoint, model_eps, parse_indices, sig_std
from admm_diffusion_linear import check_domain
from cond_sample_npy import find_peaks, concentration
from train_conditional_diffusion_linear import cosine_alpha_bar


@torch.no_grad()
def sample_linear(model, y_z, alpha_bar, steps, eta, guidance, has_null,
                  null_token, generator, trace=None):
    """DDIM / ancestral reverse chain, entirely in the model's stored domain.

    No clamp on x0 anywhere -- see the module docstring. `trace`, if given, gets
    one record per step describing where x0 actually went, which is the
    information a clamp would otherwise destroy.
    """
    device = y_z.device
    T = alpha_bar.shape[0]
    grid = np.unique(np.linspace(0, T - 1, steps).astype(int))[::-1]
    z = torch.randn(y_z.shape, device=device, generator=generator,
                    dtype=y_z.dtype)
    null = torch.full_like(y_z, float(null_token))

    for i, t_cur in enumerate(grid):
        ab_t = alpha_bar[int(t_cur)]
        tt = torch.full((y_z.shape[0],), int(t_cur), device=device,
                        dtype=torch.long)
        eps = model_eps(model, z, y_z, tt)
        if guidance != 1.0:
            if not has_null:
                raise ValueError("--guidance != 1 needs a checkpoint trained "
                                 "with p_uncond > 0")
            eps = (model_eps(model, z, null, tt) * (1 - guidance)
                   + eps * guidance)
        z0 = (z - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()

        if trace is not None:
            trace.append({
                "step": i,
                "t": int(t_cur),
                "x0_mean": float(z0.mean()),
                "x0_std": float(z0.std()),
                "x0_absmax": float(z0.abs().max()),
                # what a clamp to [0, 1] would have caught at this step
                "out_lo_frac": float((z0 < 0.0).double().mean()),
                "out_hi_frac": float((z0 > 1.0).double().mean()),
            })

        if i + 1 == len(grid):
            return z0
        ab_n = alpha_bar[int(grid[i + 1])]
        # DDIM sigma; eta=0 deterministic, eta=1 ancestral
        sigma = (eta * ((1 - ab_n) / (1 - ab_t)).sqrt()
                 * (1 - ab_t / ab_n).sqrt())
        dir_c = (1 - ab_n - sigma ** 2).clamp(min=0).sqrt()
        z = ab_n.sqrt() * z0 + dir_c * eps
        if eta > 0:
            z = z + sigma * torch.randn(z.shape, device=device,
                                        generator=generator, dtype=z.dtype)
    return z0


def show_patch(ax, img, title, display):
    """PNG rendering only. Never applied to saved arrays or printed numbers.

    A star field displayed on a truly linear ramp is a black frame with one
    white pixel, so 'asinh' is the default -- but it is a matplotlib colour
    normalization, not a transform of the data.
    """
    if display == "asinh":
        lw = max(sig_std(img), 1e-30)
        norm = AsinhNorm(linear_width=lw, vmin=float(img.min()),
                         vmax=float(img.max()))
        ax.imshow(img, origin="lower", cmap="gray", norm=norm)
    else:
        ax.imshow(img, origin="lower", cmap="gray",
                  vmin=float(np.percentile(img, 1.0)),
                  vmax=float(np.percentile(img, 99.5)))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="/home/alex/noir_ml/global/ml-decon/"
                                     "checkpoints_cond_diffusion_linear_p100/best.pt")
    p.add_argument("--data-dir", type=Path,
                   default=Path("/home/alex/noir_ml/global/ml-decon/data/"
                                "m31bK50_linear_p100"))
    p.add_argument("--split", choices=["val", "train"], default="val")
    p.add_argument("--indices", default="0:8")
    p.add_argument("--steps", type=int, default=250,
                   help="reverse-chain steps from T-1 down to 0")
    p.add_argument("--eta", type=float, default=1.0,
                   help="0 = deterministic DDIM, 1 = full ancestral")
    p.add_argument("--guidance", type=float, default=1.0,
                   help="classifier-free guidance. != 1 uses the null token "
                        "from the checkpoint, NOT zeros.")
    p.add_argument("--uncond", action="store_true",
                   help="replace the conditioning with the null token to "
                        "sample the UNCONDITIONAL prior")
    p.add_argument("--n-draws", type=int, default=3,
                   help="independent draws per patch; their disagreement is "
                        "the model's posterior spread")
    p.add_argument("--weights", choices=["ema", "raw"], default="ema")
    p.add_argument("--net-float64", action="store_true", default=False)
    p.add_argument("--display", choices=["asinh", "linear"], default="asinh",
                   help="patches.png rendering ONLY; never touches the data")
    p.add_argument("--trace", action="store_true",
                   help="write per-step x0 statistics to chain_trace.csv -- "
                        "the information an x0 clamp would have destroyed")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("cond_sample_linear_out"))
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps(
        {k: (str(v) if isinstance(v, Path) else v)
         for k, v in vars(args).items()}, indent=2, sort_keys=True))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    DTYPE = torch.float64
    net_dtype = torch.float64 if args.net_float64 else torch.float32
    model, T, ck = load_checkpoint(args.ckpt, device, weights=args.weights,
                                   dtype=net_dtype)
    check_domain(ck, args.data_dir)
    null_token = float(ck.get("null_token", -1.0))
    has_null = float(ck.get("p_uncond") or 0.0) > 0.0
    alpha_bar = cosine_alpha_bar(T, dtype=DTYPE).to(device)

    ideal_lo = float(ck["dataset_norm"]["ideal"]["lo"])
    ideal_hi = float(ck["dataset_norm"]["ideal"]["hi"])
    if ideal_lo == 0.0:
        print(f"[domain] ideal norm is linear with lo=0, hi={ideal_hi:.6g}: "
              f"stored value = flux / {ideal_hi:.6g}, so every ratio below is "
              f"the same number in stored units and in flux. No conversion is "
              f"applied anywhere.")
    else:
        print(f"[domain] WARNING: ideal norm lo={ideal_lo:.6g} != 0, so stored "
              f"units are affine in flux, not proportional. Sum ratios below "
              f"are in STORED units and are NOT flux ratios.")

    # Patches are fed exactly as stored -- they are already the model's domain.
    for kind in ("observed", "ideal"):
        f = args.data_dir / f"{args.split}_{kind}.npy"
        if not f.exists():
            raise SystemExit(
                f"[data] {f} not found. Generate the dataset with "
                f"./run_gen_linear_p100.sh, or point --data-dir at an existing "
                f"gen_data_linear.py output.")
    observed = np.load(args.data_dir / f"{args.split}_observed.npy")
    ideal = np.load(args.data_dir / f"{args.split}_ideal.npy")
    idx = parse_indices(args.indices, len(observed))
    y_z = torch.from_numpy(observed[idx]).to(DTYPE).to(device)
    ideal_z = torch.from_numpy(ideal[idx]).to(DTYPE).to(device)
    if args.uncond:
        print(f"[cond] UNCONDITIONAL: conditioning replaced by the null token "
              f"{null_token}")
        y_in = torch.full_like(y_z, null_token)
    else:
        y_in = y_z

    ideal_np = ideal_z.cpu().numpy()[:, 0]
    peaks = find_peaks(ideal_np)
    print(f"[data] {args.split}: {len(idx)} patches, {args.n_draws} draws, "
          f"steps={args.steps} eta={args.eta} guidance={args.guidance}")
    print(f"[ref ] stored ideal: mean={ideal_np.mean():.6g} "
          f"std={ideal_np.std():.6g} max={ideal_np.max():.6g} "
          f"conc={concentration(ideal_np, peaks):.3f}")

    draws, rows, traces = [], [], []
    for d in range(args.n_draws):
        tr = [] if args.trace else None
        z0 = sample_linear(model, y_in, alpha_bar, args.steps, args.eta,
                           args.guidance, has_null, null_token, gen, trace=tr)
        arr = z0.cpu().numpy()[:, 0]
        draws.append(arr)
        if tr is not None:
            for rec in tr:
                traces.append({"draw": d, **rec})
        row = {"draw": d,
               "mean": float(arr.mean()),
               "std": float(arr.std()),
               "min": float(arr.min()),
               "max": float(arr.max()),
               # a clamp to [0,1] would have silently absorbed these
               "out_lo_frac": float((arr < 0.0).mean()),
               "out_hi_frac": float((arr > 1.0).mean()),
               "sum_ratio": float(arr.sum() / max(ideal_np.sum(), 1e-300)),
               "conc": concentration(arr, peaks)}
        rows.append(row)
        print(f"  draw {d}: mean={row['mean']:.6g} std={row['std']:.6g} "
              f"min={row['min']:.6g} max={row['max']:.6g}  "
              f"outside[0,1]: lo={100*row['out_lo_frac']:.2f}% "
              f"hi={100*row['out_hi_frac']:.2f}%  "
              f"sum/ideal={row['sum_ratio']:.4g}  conc={row['conc']:.3f}",
              flush=True)

    stack = np.stack(draws)                      # (n_draws, B, H, W)
    np.save(args.out_dir / f"{args.split}_samples.npy",
            stack.astype(np.float64))
    with open(args.out_dir / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
        w.writerows(rows)
    if traces:
        with open(args.out_dir / "chain_trace.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(traces[0]))
            w.writeheader(); w.writerows(traces)
        print(f"[trace] per-step x0 stats -> {args.out_dir / 'chain_trace.csv'}")

    if args.n_draws > 1:
        spread = float(stack.std(axis=0).mean())
        print(f"[spread] mean across-draw std = {spread:.6g} "
              f"({spread / max(ideal_np.std(), 1e-300):.4g} x the stored "
              f"ideal's own std)")

    print(f"[result] mean conc over draws = "
          f"{np.mean([r['conc'] for r in rows]):.3f}  "
          f"(stored ideal {concentration(ideal_np, peaks):.3f})")
    print(f"[result] mean sum/ideal = "
          f"{np.mean([r['sum_ratio'] for r in rows]):.4g}  (want ~1)")

    # ---- figure: conditioning | draws | stored ideal ----
    B = len(idx)
    ncol = 2 + args.n_draws
    fig, ax = plt.subplots(B, ncol, figsize=(2.6 * ncol, 2.8 * B),
                           squeeze=False)
    for i in range(B):
        show_patch(ax[i, 0], observed[idx[i]][0],
                   f"observed (idx {idx[i]})", args.display)
        for d in range(args.n_draws):
            show_patch(ax[i, 1 + d], draws[d][i],
                       f"draw {d}  conc={concentration(draws[d][i:i+1], find_peaks(ideal_np[i:i+1])):.2f}",
                       args.display)
        show_patch(ax[i, -1], ideal_np[i], "stored ideal", args.display)
    fig.tight_layout(); fig.savefig(args.out_dir / "patches.png", dpi=130)
    plt.close(fig)
    print(f"Wrote {args.out_dir}/patches.png, metrics.csv, "
          f"{args.split}_samples.npy (stored domain, unclamped, unconverted)")


if __name__ == "__main__":
    main()
