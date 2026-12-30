#!/usr/bin/env bash
# freeze.sh: hashes of settings, code, calibration files, scorer and everything they import -> FROZEN.sha256; check with: sha256sum -c FROZEN.sha256 (from the project root)
cd /home/alex/noir_ml/mycode; N=overnight/2026-12-29_night
sha256sum $N/evidence2/{settings.json,method.py,evidence.py,stamps.c,psf2d_trail.npz,registration.npz} overnight/retrain/{score_retrain.py,starfield.py} overnight/hybrid/hybrid.py overnight/sim/simlib.py overnight/arch_v2/lists.py ast_score.py cmd_two_band.py rl_rival.py benchmark_eval.py psf_m32_v2_centred.fits psf_m32v_v2_centred.fits $N/GOALS.md > $N/evidence2/FROZEN.sha256; sha256sum -c --quiet $N/evidence2/FROZEN.sha256 && echo "frozen: $(sha256sum < $N/evidence2/FROZEN.sha256)"
