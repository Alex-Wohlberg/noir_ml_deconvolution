"""Generate a LINEAR-domain patch dataset plus the asinh stretch used as a LOSS.

Run:
    python gen_data_linear.py <config>.yaml

This is a duplicate of ml-decon's `dataset/gen_data.py` with one change of intent:
the patches are stored in a LINEAR (affine) domain instead of an asinh-stretched
one, and the asinh map is emitted alongside them as `ideal_loss_stretch` so the
trainer can measure its loss in asinh space while the diffusion model itself
operates on linear flux.

Why split the two
-----------------
Storing patches in asinh makes the DDPM's state space compressed at the bright
end: an error dz in the normalized asinh value maps to dflux = beta*cosh(...)*dz,
which on this dataset reaches ~14.5 mag^-1 at the bright end. Every bright-source
artifact is therefore amplified on the way back to flux. Training on linear
patches removes that amplification -- the model adds and removes noise in units
of flux, the way a DDPM normally does.

The asinh map is still the right way to *weight* the loss (it is roughly uniform
in magnitude error, so faint sources are not drowned out by bright ones), so it
survives as the loss stretch rather than as the storage domain.

`ideal_loss_stretch` is the same asinh map that `gen_data.py` would have applied,
rebased onto the stored linear values, so
    stretch(linear_patch) == asinh_normalized_patch
to float32 precision. Loss numbers are therefore directly comparable between a
run of this pipeline and a run of the original asinh one.

Scale is the whole game
-----------------------
The forward process adds eps ~ N(0,1), so the TARGET's own std decides which
structure survives noising. Measured on m31bK50:

    raw ideal patches                        std 3.93   <- within ~4x of a DDPM
    divided by the p100 min-max (1779.92)    std 0.0022 <- 450x too small

The first p100 run trained a model that samples pure smooth noise, and this is
why: at that scale sqrt(1-abar) at t=0 is 1088x the sky noise, so the forward
process erased the entire field at every timestep and the network reached a low
eps loss by learning that x_t is noise. Raw, the same t=0 noise is 0.6x the sky
noise -- the diffusion resolves structure *below* the image's own noise floor.

Hence `ideal_normalize: none` is the default: do not rescale the target at all.
`anchor_percentile` survives only for the conditioning channel and for
reproducing the old p100 dataset; it is not the dial it looked like.

Nothing here ever clips. "none" is the identity, "linear" is affine, both are
exactly invertible, and pixels above the anchor land above 1.0 rather than
saturating.
"""

import csv
import json
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import yaml
from astropy.io import fits
from astropy.stats import sigma_clipped_stats

# This script lives in mycode/ but reuses ml-decon's normalization classes so the
# invertibility contract (inverse(forward(x)) == x) has a single tested source.
ML_DECON_ROOT = Path("/home/alex/noir_ml/global/ml-decon")
sys.path.insert(0, str(ML_DECON_ROOT))

from core.normalize import AsinhNorm, LinearNorm  # noqa: E402


@dataclass
class LinearDataConfig:
    """Same shape as ml-decon's DataConfig minus the normalization choices.

    `observed_normalize` / `ideal_normalize` are deliberately absent: this
    pipeline is linear by definition, and the asinh rebase below is only valid
    against an affine storage map. A config written for `dataset/gen_data.py`
    will fail to load here on those keys, which is the intended loud failure.
    """

    observed_fits: str  # input: the PSF-blurred, noisy observed image
    ideal_fits: str  # target: the underlying intensity field we are recovering
    out_dir: str
    patch_size: int = 64
    stride: int = 64
    # "none" = raw patches, no rescale at all. "linear" = affine, anchored at
    # anchor_percentile. See fit_norm for why the target and the conditioning
    # want different answers.
    ideal_normalize: str = "none"
    observed_normalize: str = "linear"
    anchor_percentile: float = 100.0  # train-pixel percentile mapped to 1.0; 100 = min-max
    loss_softening: float = 1.0  # asinh transition width, in sigma-clipped noise std
    split_block_size: int = 505
    val_fraction: float = 0.2


def load_config(path):
    raw = yaml.safe_load(Path(path).read_text())
    values = raw.get("data", {})
    unknown = set(values) - {f.name for f in fields(LinearDataConfig)}
    if unknown:
        raise ValueError(f"unknown keys for LinearDataConfig: {sorted(unknown)}")
    return raw["seed"], LinearDataConfig(**values)


def dump_resolved_config(seed, data, path):
    Path(path).write_text(yaml.safe_dump({"seed": seed, "data": asdict(data)},
                                         sort_keys=False))


def load_fits(path):
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                return np.ascontiguousarray(hdu.data, dtype=np.float32)
    raise ValueError(f"no 2-d image HDU found in {path}")


def grid_corners(height, width, patch_size, stride):
    ys = range(0, height - patch_size + 1, stride)
    xs = range(0, width - patch_size + 1, stride)
    return [(y, x) for y in ys for x in xs]


def assign_splits(corners, patch_size, block_size, val_fraction, rng):
    """Map each patch to its (block_y, block_x); send a seeded subset of blocks to val."""
    blocks = sorted({((y + patch_size // 2) // block_size, (x + patch_size // 2) // block_size)
                     for y, x in corners})
    num_val = round(val_fraction * len(blocks))
    permuted = [blocks[i] for i in rng.permutation(len(blocks))]
    val_blocks = set(permuted[:num_val])

    block_of = {}
    splits = []
    for y, x in corners:
        block = ((y + patch_size // 2) // block_size, (x + patch_size // 2) // block_size)
        block_of[(y, x)] = block
        splits.append("val" if block in val_blocks else "train")
    return splits, block_of


def cut_patches(image, corners, patch_size):
    patches = np.empty((len(corners), 1, patch_size, patch_size), dtype=np.float32)
    for index, (y, x) in enumerate(corners):
        patches[index, 0] = image[y:y + patch_size, x:x + patch_size]
    return patches


def fit_linear_anchor(pixels, anchor_percentile):
    """LinearNorm mapping [min, percentile] -> [0, 1].

    At anchor_percentile = 100 this reproduces LinearNorm.fit exactly. Below 100
    the map is unchanged in form (still affine, still exactly invertible); only
    the scale differs, and pixels above the anchor exceed 1.0 rather than clip.
    """
    flat = np.asarray(pixels).reshape(-1)
    return LinearNorm(lo=float(flat.min()),
                      hi=float(np.percentile(flat, anchor_percentile)))


def fit_norm(pixels, mode, anchor_percentile):
    """Build the storage map for one channel.

    "none" is the identity, expressed as LinearNorm(lo=0, hi=1) rather than a
    new class: every downstream consumer (TorchNorm, the ADMM and sampler
    scripts, the asinh rebase below) then needs no special case, and norm.json
    still describes the map truthfully instead of omitting it.

    Why the two channels differ by default:

    * ideal (the diffusion TARGET) wants "none". A DDPM's forward process adds
      eps ~ N(0,1), so the target's own scale is what decides which structure
      survives noising. Raw m31bK50 patches have std 3.93 -- within ~4x of the
      DDPM's assumption -- while dividing by the 1779.92 min-max crushes them to
      2.2e-3, at which point sqrt(1-abar) at t=0 is already 1088x the sky noise
      and the entire field is erased at every timestep. Raw, that same t=0 noise
      is 0.6x the sky noise, i.e. below the image's own noise floor.
    * observed (the CONDITIONING) wants "linear". It is never noised and never
      part of the state space, so rescaling it cannot affect any of the above.
      But it IS concatenated with x_t into the first conv, and raw it has median
      552 / std 577 against x_t's O(1); GroupNorm then divides by a variance
      that channel dominates, attenuating the latent the model is supposed to
      denoise. Scaling the conditioning is input conditioning, not a domain
      change -- it stays exactly invertible for the solvers' `b`.
    """
    if mode == "none":
        return LinearNorm(lo=0.0, hi=1.0)
    if mode == "linear":
        return fit_linear_anchor(pixels, anchor_percentile)
    raise ValueError(f"unknown normalize mode: {mode!r} (use 'none' or 'linear')")


def rebase_asinh_onto_linear(asinh_norm, linear_norm):
    """Express an asinh map fit on RAW flux in terms of linear-normalized values.

    With u = (x - lo) / (hi - lo), substituting x = u*(hi - lo) + lo into
        s(x) = arcsinh((x - median) / beta)
    gives s(u) = arcsinh((u - median_u) / beta_u) with median_u and beta_u scaled
    by the same (hi - lo). lo_s/hi_s are already in s units and carry over
    unchanged, so the composed map returns exactly the value the asinh dataset
    would have stored.
    """
    scale = linear_norm.hi - linear_norm.lo
    return {"method": "asinh",
            "median": (asinh_norm.median - linear_norm.lo) / scale,
            "beta": asinh_norm.beta / scale,
            "lo_s": asinh_norm.lo_s,
            "hi_s": asinh_norm.hi_s}


def main(config_path):
    seed, data = load_config(config_path)
    out_dir = Path(data.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    observed_image = load_fits(data.observed_fits)
    ideal_image = load_fits(data.ideal_fits)
    if observed_image.shape != ideal_image.shape:
        raise ValueError(f"observed {observed_image.shape} and ideal {ideal_image.shape} "
                         "FITS must share a pixel grid")
    height, width = observed_image.shape

    patch_size = data.patch_size
    corners = grid_corners(height, width, patch_size, data.stride)
    splits, block_of = assign_splits(corners, patch_size, data.split_block_size,
                                     data.val_fraction, rng)

    observed_raw = cut_patches(observed_image, corners, patch_size)
    ideal_raw = cut_patches(ideal_image, corners, patch_size)

    splits = np.array(splits)
    train_mask = splits == "train"
    observed_norm = fit_norm(observed_raw[train_mask], data.observed_normalize,
                             data.anchor_percentile)
    ideal_norm = fit_norm(ideal_raw[train_mask], data.ideal_normalize,
                          data.anchor_percentile)

    # The loss stretch is fit on the same TRAIN ideal pixels the original asinh
    # pipeline used, then rebased onto the linear storage domain.
    loss_asinh = AsinhNorm.fit(ideal_raw[train_mask].reshape(-1),
                               asinh_softening=data.loss_softening)
    loss_stretch = rebase_asinh_onto_linear(loss_asinh, ideal_norm)

    observed = observed_norm.forward(observed_raw).astype(np.float32)
    ideal = ideal_norm.forward(ideal_raw).astype(np.float32)

    for name in ("train", "val"):
        mask = splits == name
        np.save(out_dir / f"{name}_observed.npy", observed[mask])
        np.save(out_dir / f"{name}_ideal.npy", ideal[mask])
        print(f"{name}: {int(mask.sum())} patches  "
              f"observed{observed[mask].shape[1:]} ideal{ideal[mask].shape[1:]}")

    # The single check that decides whether the model can learn anything: the
    # target's std against the eps ~ N(0,1) the forward process adds. Everything
    # downstream (which sources survive noising, what eps accuracy the chain
    # demands) follows from this ratio.
    ideal_scale = ideal_norm.hi - ideal_norm.lo
    stored_std = float(ideal[train_mask].std())
    _, _, sky = sigma_clipped_stats(ideal_raw[train_mask].reshape(-1), sigma=3.0)
    t0_noise = 0.0064251                     # sqrt(1 - alpha_bar[0]), cosine T=1000
    print(f"ideal normalize={data.ideal_normalize} "
          f"(lo={ideal_norm.lo:.6g} hi={ideal_norm.hi:.6g}), "
          f"observed normalize={data.observed_normalize} "
          f"(lo={observed_norm.lo:.6g} hi={observed_norm.hi:.6g})")
    print("ideal (stored) pct 50/99/99.9/100 = "
          + " ".join(f"{v:.6g}"
                     for v in np.percentile(ideal[train_mask], [50, 99, 99.9, 100])))
    print(f"target std = {stored_std:.4g}  (a DDPM assumes ~1; the forward "
          f"process adds eps ~ N(0,1))")
    print(f"DDPM noise at t=0 = {t0_noise:.4g} stored = raw flux "
          f"{t0_noise * ideal_scale:.4g} = {t0_noise * ideal_scale / float(sky):.3g}x "
          f"the sky noise ({float(sky):.4g}). Below ~1x, the diffusion resolves "
          f"structure under the image's own noise floor; far above it, the "
          f"forward process erases the field at every timestep.")

    (out_dir / "norm.json").write_text(json.dumps(
        {"observed": observed_norm.to_dict(),
         "ideal": ideal_norm.to_dict(),
         "ideal_loss_stretch": loss_stretch}, indent=2))
    with open(out_dir / "manifest.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "corner_y", "corner_x", "block_y", "block_x", "split"])
        for index, ((y, x), split) in enumerate(zip(corners, splits)):
            block_y, block_x = block_of[(y, x)]
            writer.writerow([index, y, x, block_y, block_x, split])
    dump_resolved_config(seed, data, out_dir / "resolved_config.yaml")
    print(f"wrote dataset to {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1])
