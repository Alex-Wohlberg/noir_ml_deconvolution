# ADMM + diffusion-prior output directories

| dir | prior | data | reference panel |
|---|---|---|---|
| admm_psf_out/         | PSF-conditional | f555_jitter holdout PSFs (4 dirs) | truth (catalogue render) |
| admm_psf_f555w/       | PSF-conditional | m32_sim_f555w                     | truth (catalogue render) |
| admm_normless_f555w/  | plain conditional, --norm none | m32_sim_f555w | truth (catalogue render) |
| admm_psf_ef/          | PSF-conditional | m32_ef_v2_f555w (MEASURED)        | l160 — a RIVAL DECONVOLUTION, not a truth |
| admm_normless_ef/     | plain conditional, --norm none | m32_ef_v2_f555w (MEASURED) | l160 — same caveat |

All runs used the identical solver, operator, thresholds and scoring
(admm_psf_cond.py, 200 iters, 1 Tweedie step, rho 0.1); only the prior differs.

Metrics on the ef rows measure AGREEMENT WITH l160, not accuracy.

## The five dirs above are SUPERSEDED

They were produced before the conditioning-channel transcode fix
(admm_psf_cond.py, 2026-09-02): `*_observed.npy` is asinh-encoded under the
DIRECTORY's fit, which is only the network's trained domain when that fit
matches the checkpoint's. It did not -- the Vista bank fit median 86.44 while
both the local f555_jitter regeneration and m32_sim_f555w fit median 362-385 --
so the model was reading the background ~2.5x too bright and bright stars
~2x too faint. Use the `_fix` dirs.

| dir | prior | data |
|---|---|---|
| admm_psf_envelope/     | PSF-conditional | all 24 bank PSFs, 4 patches each |
| admm_psf_f555w_fix/    | PSF-conditional | m32_sim_f555w |
| admm_normless_f555w_fix/ | plain conditional, --norm none | m32_sim_f555w |
| admm_psf_ef_fix/       | PSF-conditional | m32_ef_v2_f555w (MEASURED) |
| admm_normless_ef_fix/  | plain conditional, --norm none | m32_ef_v2_f555w |

`admm_psf_envelope/` is the operating-envelope measurement: pairing each row of
its metrics.csv with that PSF's MTF@Nyquist/2 shows every metric is a function
of MTF alone (R^2 0.62-0.90 on log MTF), and that the four holdout PSFs carry
NO penalty relative to a fit through the 20 trained ones.

CAVEAT ON PROVENANCE: local data/f555_jitter is not the bank the checkpoint
trained on (its norm.json differs), so the "seen PSF" rows are only
approximately in-distribution.
