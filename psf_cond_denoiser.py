"""
psf_cond_denoiser.py

Wrapper around a train_psf_conditional_diffusion.py checkpoint so it can be
used as the denoiser / prox inside the deconvolution loops.

Why this file exists (cond_denoiser.py cannot be reused)
--------------------------------------------------------
cond_denoiser.py targets the RETIRED checkpoint format: it reads
ck["transform"] = {flux_ratio, asinh_b, asinh_A} and calls a two-argument
network model(x_t, y_z, t).  The PSF-conditional checkpoints have neither --
they carry ck["dataset_norms"] in the generator's AsinhNorm schema
(median/beta/lo_s/hi_s) and the network takes three inputs,
model(x_t, y_z, psf, t).  model_denoise.load_checkpoint is also unusable as-is
because it hard-requires the singular key "dataset_norm".

THE TWO-CHANNEL DOMAIN TRAP, which this class exists to make unmissable
-----------------------------------------------------------------------
The observed and ideal arrays were normalized with SEPARATE asinh fits.  On
this f555w bank they are far apart:

    observed:  median 362.24   beta 100.29
    ideal:     median   0.00   beta 942.95

so a single pixel value means two completely different fluxes depending on
which channel it is in.  The conditioning channel y_z must therefore be the
observed patch under the OBSERVED norm -- which is exactly how it is stored on
disk, so the correct handling is to pass the stored array through untouched --
while x_t is in the IDEAL norm.  Encoding y with the ideal norm (or vice
versa) is silent: the model still runs, the images still look plausible, and
the flux ratio comes out wrong by a constant.  Hence `y_z` is accepted already
encoded and is never re-normalized here, and `ideal_norm` is a required
argument rather than something guessed from the checkpoint.

The PSF path
------------
`prepare_psf` applies EXACTLY the transform the trainer applied --
canonicalize_psf (centre-crop/zero-pad to psf_size, renormalize to unit sum)
then psf_to_channels (peak-normalized log by default) -- both imported from
the trainer rather than reimplemented, so they cannot drift.  psf_size and
psf_repr come from the checkpoint's own arch dict.

`eps_fn` returns a closure that binds (y_z, psf) and exposes the plain
(x_t, tt) -> eps signature that model_denoise.tweedie_chain accepts through
its eps_fn hook.  That is deliberate: it reuses the shared chain -- including
the 2026-08-29 np.linspace(0, t0, 1) fix that invalidated every earlier
one-step result -- instead of duplicating the DDIM arithmetic here.
"""

import numpy as np
import torch

from model_denoise import tweedie_chain
from train_psf_conditional_diffusion import (canonicalize_psf, cosine_alpha_bar,
                                             model_from_checkpoint,
                                             psf_to_channels)


class PsfConditionalDenoiser:
    """D(x; y, psf) for a PSF-conditional checkpoint.

    All arithmetic outside the network runs in float64 (see TorchNorm's
    docstring for why: the asinh inverse's derivative grows exponentially and
    float32 overflows to inf around normalized 2.0). The network itself stays
    in its trained dtype.
    """

    DTYPE = torch.float64

    def __init__(self, ckpt_path, device=None, weights="ema"):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt_path, map_location=self.device,
                        weights_only=False)
        if "dataset_norms" not in ck:
            raise KeyError(
                f"{ckpt_path} has no 'dataset_norms'. This loader is for "
                f"train_psf_conditional_diffusion.py checkpoints; for the "
                f"older two-channel conditional model use cond_denoiser.py "
                f"(ck['transform']) or model_denoise.load_checkpoint "
                f"(ck['dataset_norm']).")
        self.ckpt = ck
        self.model = model_from_checkpoint(ck, use_ema=(weights == "ema"))
        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        arch = ck["arch"]
        self.psf_size = int(arch["psf_size"])
        # psf_repr is not in arch (it only determines psf_ch), so recover it
        # from the training args and cross-check against the channel count --
        # a mismatch here would feed the network a differently-stretched beam
        # than it trained on, which is exactly the kind of silent domain error
        # this module is written to prevent.
        self.psf_repr = ck.get("args", {}).get("psf_repr", "log")
        expect = 2 if self.psf_repr == "both" else 1
        if expect != int(arch["psf_ch"]):
            raise ValueError(
                f"checkpoint inconsistency: args.psf_repr={self.psf_repr!r} "
                f"implies {expect} psf channel(s) but arch.psf_ch="
                f"{arch['psf_ch']}.")
        # The domain the network was trained to EMIT. Consumers must use this
        # rather than whatever norm the directory under analysis happens to
        # carry -- see admm_psf_cond.py for the case that motivated it.
        norms = list(ck["dataset_norms"].values())
        norms = [n for n in norms if n is not None]
        if not norms:
            raise ValueError(f"{ckpt_path}: dataset_norms has no usable entry")
        self.ideal_norm_params = norms[0]["ideal"]
        self.obs_norm_params = norms[0]["observed"]
        if any(n["ideal"] != self.ideal_norm_params for n in norms):
            raise ValueError(
                f"{ckpt_path} was trained across MIXED ideal domains; there is "
                f"no single map from its output to flux. Regenerate the bank "
                f"with one frozen normalization.")

        self.T = int(ck["diffusion"]["timesteps"])
        self.alpha_bar = cosine_alpha_bar(self.T, dtype=self.DTYPE).to(self.device)
        self.sigmas = ((1 - self.alpha_bar) / self.alpha_bar).sqrt()
        self.p_uncond = float(ck.get("p_uncond", 0.0))
        print(f"[psf-cond] {ckpt_path}  weights={weights}  T={self.T}  "
              f"arch={arch['kind']}  psf_size={self.psf_size} "
              f"psf_repr={self.psf_repr}  cross_attn={arch['psf_cross_attn']}  "
              f"psf_map={arch.get('psf_map', 'center')}  "
              f"p_uncond={self.p_uncond}")
        if self.p_uncond <= 0:
            print("[psf-cond] WARNING: trained without classifier-free "
                  "dropout, so the null-token path is NOT a valid "
                  "unconditional prior -- the model never saw that input.")

    # -- PSF ----------------------------------------------------------------
    def prepare_psf(self, psf_2d, batch=1):
        """Raw 2-D stamp -> (batch, C, P, P) tensor, via the trainer's own
        canonicalize_psf + psf_to_channels so the encoding cannot drift."""
        ch = psf_to_channels(
            canonicalize_psf(np.asarray(psf_2d, dtype=np.float64),
                             self.psf_size),
            self.psf_repr)
        t = torch.from_numpy(np.ascontiguousarray(ch))[None]
        return t.repeat(batch, 1, 1, 1).to(self.device)

    def t_for_sigma(self, sigma_z, t_max=None, t_min=1):
        """Timestep whose marginal SNR matches a normalized-domain noise level."""
        s = self.sigmas.clone()
        hi = self.T - 1 if t_max is None else int(t_max)
        s[:int(t_min)] = float("inf")
        s[hi + 1:] = float("inf")
        return int(torch.argmin((s - float(sigma_z)).abs()).item())

    # -- the eps hook that tweedie_chain consumes ---------------------------
    def eps_fn(self, y_z, psf_t):
        """Bind (y_z, psf) and expose (x_t, tt) -> eps.

        y_z MUST already be in the OBSERVED norm's domain -- pass the stored
        *_observed.npy values straight through. See the module docstring.
        """
        md = next(self.model.parameters()).dtype

        def _eps(x_t, tt):
            out_dtype = x_t.dtype
            return self.model(x_t.to(md), y_z.to(md), psf_t.to(md),
                              tt).to(out_dtype)
        return _eps

    # -- the denoiser -------------------------------------------------------
    @torch.no_grad()
    def denoise(self, v_flux, sigma_z, y_z, psf_t, ideal_norm, n_steps=1,
                t_max=75, t_min=1, eta=0.0, clamp=(0.0, 1.0), generator=None,
                renoise=False):
        """Treat v_flux as an image carrying normalized-domain noise sigma_z,
        map that to a timestep, and run the reverse chain down to ~0.

        v_flux : (B,1,H,W) float64 tensor in PHYSICAL IDEAL FLUX
        y_z    : (B,1,H,W) conditioning, already in the OBSERVED norm domain
        psf_t  : (B,C,P,P) from prepare_psf
        Returns (x0_flux, t0_used).
        """
        z = ideal_norm.forward(v_flux)
        t0 = self.t_for_sigma(sigma_z, t_max=t_max, t_min=t_min)
        z0 = tweedie_chain(self.model, z, y_z, t0, n_steps, self.alpha_bar,
                           guidance=1.0, has_null=False, eta=eta,
                           generator=generator, clamp=clamp, renoise=renoise,
                           eps_fn=self.eps_fn(y_z, psf_t))
        return ideal_norm.inverse(z0), t0


class PlainConditionalDenoiser:
    """Adapter exposing the SAME interface for a non-PSF conditional model
    (train_conditional_diffusion.py checkpoints, e.g. checkpoints_m32_normless).

    Its whole purpose is to let admm_psf_cond.py run both priors through the
    identical solver, operator, and scoring path, so a difference between them
    is attributable to the prior and nothing else. Running the two models
    through two different ADMM scripts would confound the prior with every
    other knob -- which is the mistake the conditioning ablation in this
    project was specifically designed to avoid.

    prepare_psf returns None and denoise ignores the psf argument: this model
    has no PSF input, which is precisely the capability under test.
    """

    DTYPE = torch.float64

    def __init__(self, ckpt_path, device=None, weights="ema"):
        from model_denoise import load_checkpoint
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.T, ck = load_checkpoint(
            ckpt_path, self.device, weights=weights)
        self.ckpt = ck
        self.ideal_norm_params = ck["dataset_norm"]["ideal"]
        self.obs_norm_params = ck["dataset_norm"]["observed"]
        self.alpha_bar = cosine_alpha_bar(self.T, dtype=self.DTYPE).to(self.device)
        self.sigmas = ((1 - self.alpha_bar) / self.alpha_bar).sqrt()
        self.p_uncond = float(ck.get("p_uncond", 0.0))
        print(f"[plain-cond] {ckpt_path}  weights={weights}  T={self.T}  "
              f"norm={ck.get('arch', {}).get('norm')}  "
              f"p_uncond={self.p_uncond}  (no PSF input)")

    def prepare_psf(self, psf_2d, batch=1):
        return None

    def t_for_sigma(self, sigma_z, t_max=None, t_min=1):
        s = self.sigmas.clone()
        hi = self.T - 1 if t_max is None else int(t_max)
        s[:int(t_min)] = float("inf")
        s[hi + 1:] = float("inf")
        return int(torch.argmin((s - float(sigma_z)).abs()).item())

    @torch.no_grad()
    def denoise(self, v_flux, sigma_z, y_z, psf_t, ideal_norm, n_steps=1,
                t_max=75, t_min=1, eta=0.0, clamp=(0.0, 1.0), generator=None,
                renoise=False):
        z = ideal_norm.forward(v_flux)
        t0 = self.t_for_sigma(sigma_z, t_max=t_max, t_min=t_min)
        z0 = tweedie_chain(self.model, z, y_z, t0, n_steps, self.alpha_bar,
                           guidance=1.0, has_null=False, eta=eta,
                           generator=generator, clamp=clamp, renoise=renoise)
        return ideal_norm.inverse(z0), t0
