# Diffusion-prior deconvolution of crowded stellar fields

Goal: accurate star catalogues (completeness, purity, photometry), not JUST
good-looking images (although this still remains important). Don't judge results just by PSNR, SSIM or MSE.

Background, math, results and history: `docs/PROJECT.md`. Read the relevant
section before changing a solver, metric or training setup. Code comments citing
"CLAUDE.md N" mean section N of that file.

## Environment
- Python: `/opt/conda/miniconda3/envs/py313/bin/python`. Base conda has no torch.
- This machine has no GPU. Score and analyse here; train and run full solves on
  Vista (use the `vista` skill).
- Run `./preflight.sh` before pushing training or solver code to Vista
  (`./preflight.sh fast` skips the training runs and the solve).
- Shared repo: `~/noir_ml/global/ml-decon`. Read its CLAUDE.md before editing there.

## Vocabulary
Use `observed` / `ideal` / `predicted`. Never `lr`/`hr` or `gt`.

## Scoring rules (details: docs/PROJECT.md 6.2)
- Match the truth's data residual and floor fraction; don't minimise them.
- Detect every method at the truth's threshold, but subtract each image's own sky.
- Report real and false source counts with every completeness figure.
- Compare photometric scatter only at matched completeness.
- `--min-dchi2` is a magnitude cut. Register zero points, then truncate both
  catalogues at a shared magnitude.
- Rank solvers on the full catalogue, never on the bright subset.

## Settled: don't reopen without new evidence
- Use conditional priors. Unconditional ones did worse than no prior.
- Keep the data term; without it, fluxes are wrong out of distribution.
- M31f11 is retired as a baseline. Don't table it beside m32.
- `l160` is another deconvolution output, not a truth.
- Don't quote the `ef` luminosity-function table (6.3) until it is re-measured.

## Ask me first
- Deleting or overwriting checkpoints or data
- Submitting full `sbatch` runs
- Force-pushing

Explain technical points to me in plain language, tied to the astronomy.

## TLDR GOAL
- improve upon the completeness and CMD produced by the rival deconvolution on the REAL m32 dataset (not simulated)
- model should be trained on simulated dataset, which can be adjusted to better match real dataset, analysis of how much the model can be applied to the real dataset is important.
- current issue presented is a lack of depth in recovered star catalouge (fainter stars loose on completeness to rival deconv)
- Dual band model application issues (f435 and f555)
