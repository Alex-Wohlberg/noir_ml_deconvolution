# Diffusion-prior deconvolution of crowded stellar fields

Goal: a deeper, accurate star catalogue and CMD than the rival deconvolution on the
REAL m32 frames (F435W, F555W), from a model trained on simulated fields. Good-looking
images still matter, but don't judge results just by PSNR, SSIM or MSE.
Next direction: one method for any PSF and data set, told what characterises each.

## Read first
- `docs/FINDINGS_2026-12-27.md`: section 3 before proposing an idea, section 4 before
  believing a gain. It wins over `docs/PROJECT.md` where they differ.
- `docs/CODE_MAP.md` to find a script. Don't move scripts out of this folder.
- `docs/PROJECT.md` for the mathematics and M31 history; the relevant section before
  changing a solver, metric or training setup. "CLAUDE.md N" in code means its section N.

## Where it stands (30 December 2026; update when it changes)
- Solver alone (mean of 4 runs) leads the rival by 3-4 points of completeness on 5 sigma
  lists and is about level on the strict 7 sigma F555W list.
- Small network finds, solver measures: +3.4 +- 0.5 on the strict list. Not adopted yet: my decision.
- STANDARD CATALOGUE since 30 December: small networks find, evidence fit adds blended stars
  (`make_catalogue.py`). +3.5 +- 0.3 on the 5 sigma F555W list, +17 for close neighbours, not
  deeper. Added stars stay marked and out of the CMD: about 4 in 10 are not real.
- One network for many PSFs: not passed yet (`variable/`, FINDINGS section 6).
- Open: faint F435W light partly guessed from F555W; bright stars losing F555W light in `cross`.

## Environment
- Python: `/opt/conda/miniconda3/envs/py313/bin/python`. Base conda has no torch.
- No GPU here, 15 GB of memory. Score and analyse here, heavy commands through
  `overnight/capped.sh GB command`; train and run full solves on Vista (`vista` skill).
- Run `./preflight.sh` before pushing training or solver code to Vista
  (`./preflight.sh fast` skips the training runs and the solve).
- This repository is PUBLIC. Shared repo: `~/noir_ml/global/ml-decon`; read its CLAUDE.md first.

## Vocabulary
Use `observed` / `ideal` / `predicted`. Never `lr`/`hr` or `gt`.

## Scoring rules (details: docs/PROJECT.md 6.2)
- Stars planted in the real frame decide; simulated fields are home ground.
- Compare at equal list length, one-to-one matching, chance matches removed. Fix the
  pass rule before looking. Give the rival every improvement we give ourselves.
- Match the truth's data residual and floor fraction; don't minimise them.
- Where a truth image exists, detect every method at the truth's threshold, but subtract
  each image's own sky.
- Report real and false source counts with every completeness figure.
- Compare photometric scatter only at matched completeness.
- `--min-dchi2` is a magnitude cut. Register zero points, then truncate both
  catalogues at a shared magnitude.
- Rank solvers on the full catalogue, never on the bright subset.

## Settled: don't reopen without new evidence
- Use conditional priors. Unconditional ones did worse than no prior.
- Keep the data term; without it, fluxes are wrong out of distribution.
- Gain/sky retuning and more faint stars in training do not add depth.
- M31f11 is retired as a baseline. `l160`/`l640` are the rival's output, not a truth.

## Ask me first
- Deleting or overwriting checkpoints or data
- Submitting full `sbatch` runs
- Force-pushing

Explain technical points to me in plain language, tied to the astronomy.
