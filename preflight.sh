#!/usr/bin/env bash
# Pre-push check for the two-band training path.
#
# WHY THIS EXISTS. The 2026-09-18 Vista run died with a NameError inside
# save_checkpoint -- AFTER a full epoch of GH200 time -- because the smoke test
# used --overfit-one-batch, a path that never reaches a checkpoint write. A
# syntax check would not have caught it either: the name resolved fine at import
# and only failed when the line ran. So this exercises the CODE PATHS, not just
# the parser, and it runs in seconds on CPU by slicing the real datasets down to
# 8 patches per split.
#
# Usage:  ./preflight.sh          # everything
#         ./preflight.sh fast     # skip the two training runs and the solve
set -uo pipefail
cd "$(dirname "$0")"
MY=$PWD
ML=${ML_DECON:-/home/alex/noir_ml/global/ml-decon}
PY=${PY:-/opt/conda/miniconda3/envs/py313/bin/python}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
FAIL=0
pass () { printf '  \033[32mPASS\033[0m  %s\n' "$1"; }
fail () { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; FAIL=1; }
hdr  () { printf '\n== %s\n' "$1"; }

hdr "1. python syntax"
for f in "$MY"/train_conditional_diffusion.py "$MY"/admm_diffusion_deconvolve.py \
         "$MY"/cmp_prior_patches.py "$MY"/cmd_full_depth.py "$MY"/common_norm_fit.py \
         "$MY"/band_traindata_probe.py "$MY"/band_norm_landing.py "$MY"/guidance_probe.py \
         "$MY"/train_crossband.py "$MY"/starfield.py "$MY"/solve_frame.py "$MY"/cond_sample_npy.py \
         "$ML"/core/train_conditional_diffusion.py "$ML"/core/admm_diffusion_deconvolve.py \
         "$ML"/core/normalize.py "$ML"/core/config.py "$ML"/dataset/gen_data.py; do
  [ -f "$f" ] || { fail "missing: $f"; continue; }
  "$PY" -m py_compile "$f" 2>/dev/null && pass "$(basename "$f")" || fail "$f"
done

hdr "2. shell syntax"
for f in "$ML"/core/train_twoband_common.sh "$MY"/push_to_vista.sh \
         "$MY"/cmd_fullframe.slurm "$MY"/run_cmd_fullframe.sh "$MY"/push_crossband.sh \
         "$MY"/crossband_eval.slurm "$MY"/fast/fast_eval.slurm "$MY"/fast/push_fast.sh; do
  [ -f "$f" ] || { fail "missing: $f"; continue; }
  bash -n "$f" 2>/dev/null && pass "$(basename "$f")" || fail "$f"
done

hdr "3. duplicated files agree across repos"
for f in train_conditional_diffusion.py admm_diffusion_deconvolve.py model_denoise.py; do
  if [ -f "$ML/core/$f" ]; then
    cmp -s "$MY/$f" "$ML/core/$f" && pass "$f in sync" \
      || fail "$f DIFFERS between mycode and ml-decon/core"
  fi
done

hdr "4. argparse builds (catches flag-level errors)"
for f in "$ML"/core/train_conditional_diffusion.py "$ML"/core/admm_diffusion_deconvolve.py; do
  PYTHONPATH="$ML" "$PY" "$f" --help >/dev/null 2>&1 \
    && pass "$(basename "$f") --help" || fail "$(basename "$f") --help"
done

hdr "5. normalization round-trip contract"
( cd "$ML" && PYTHONPATH="$ML" "$PY" -m test.test_normalize >/dev/null 2>&1 ) \
  && pass "test.test_normalize" || fail "test.test_normalize"

hdr "6. the shared two-band map is intact on disk"
PYTHONPATH="$ML" "$PY" - "$ML" <<'EOF' && pass "norm.json differs only in observed.median" || fail "shared map broken"
import json, sys
from pathlib import Path
ml = Path(sys.argv[1])
ns = [json.load(open(ml/f"data/m32_sim_{b}_p128_common/norm.json")) for b in ("f435w","f555w")]
bad = [f"{ch}.{k}" for ch in ("observed","ideal") for k in ns[0][ch]
       if ns[0][ch][k] != ns[1][ch][k] and not (ch=="observed" and k=="median")]
sys.exit(1 if bad else 0)
EOF

[ "${1:-}" = fast ] && { echo; [ $FAIL -eq 0 ] && echo "ALL PASSED (fast)" || echo "FAILURES ABOVE"; exit $FAIL; }

# the production path (two-filter network, one-process solve): independent of
# steps 7-10, so it runs beside them and is reported at the end
( "$PY" test_solve_frame.py >"$TMP"/sf.log 2>&1; echo $? >"$TMP"/sf.rc ) & SF=$!
( c=("$PY" train_crossband.py --arm cross --out "$TMP"/xb --steps 4 --batch 2 --patch 64 --channels 16 --dilations 1 --val-scenes 2 --val-every 4 --save-every 2)
  "${c[@]}" >"$TMP"/xb1.log 2>&1 && "${c[@]}" >"$TMP"/xb2.log 2>&1; echo $? >"$TMP"/xb.rc ) & XB=$!

hdr "7. tiny datasets (8 patches/split, real norms)"
PYTHONPATH="$ML" "$PY" - "$TMP" "$ML" <<'EOF' && pass "built" || fail "could not build"
import numpy as np, shutil, sys
from pathlib import Path
tmp, ml = Path(sys.argv[1]), Path(sys.argv[2])
for b in ("f435w","f555w"):
    s, d = ml/f"data/m32_sim_{b}_p128_common", tmp/f"tiny_{b}"; d.mkdir(parents=True)
    for sp in ("train","val"):
        for ch in ("observed","ideal"):
            np.save(d/f"{sp}_{ch}.npy", np.load(s/f"{sp}_{ch}.npy", mmap_mode="r")[:8])
    shutil.copy(s/"norm.json", d/"norm.json")
EOF

hdr "8. TWO-BAND train through a real checkpoint write (the 09-18 failure)"
PYTHONPATH="$ML" "$PY" "$ML"/core/train_conditional_diffusion.py \
  --data-dir "$TMP"/tiny_f435w --data-dir "$TMP"/tiny_f555w \
  --checkpoint-dir "$TMP"/ck2 --epochs 2 --batch-size 4 --arch flat --channels 16 \
  --dilations 1 --norm none --p-uncond 0.15 --sky-aug --sky-aug-lo 1.0 --sky-aug-hi 101.0 \
  --device cpu --num-workers 0 >"$TMP"/t2.log 2>&1 \
  && pass "2 epochs + best.pt/last.pt written" || { fail "two-band train"; tail -5 "$TMP"/t2.log; }

PYTHONPATH="$ML" "$PY" - "$TMP" <<'EOF' && pass "checkpoint carries both key sets" || fail "checkpoint keys"
import torch, sys
ck = torch.load(f"{sys.argv[1]}/ck2/best.pt", map_location="cpu", weights_only=False)
ns = ck.get("dataset_norms")
assert ns and len(ns) == 2, "dataset_norms missing or wrong length"
assert ck["dataset_norm"] == ns[0], "singular must equal first plural entry"
assert ns[0]["ideal"] == ns[1]["ideal"], "ideal norms must be identical"
assert len(ck["data_dirs"]) == 2, "data_dirs missing"
EOF

hdr "9. SINGLE-band train (backward compatibility)"
PYTHONPATH="$ML" "$PY" "$ML"/core/train_conditional_diffusion.py \
  --data-dir "$TMP"/tiny_f555w --checkpoint-dir "$TMP"/ck1 --epochs 1 --batch-size 4 \
  --arch flat --channels 16 --dilations 1 --norm none --p-uncond 0.15 \
  --device cpu --num-workers 0 >"$TMP"/t1.log 2>&1 \
  && pass "1 epoch, one --data-dir" || { fail "single-band train"; tail -5 "$TMP"/t1.log; }

hdr "10. solver picks the right band's norm out of a two-band checkpoint"
for band in f435w f555w; do
  got=$(PYTHONPATH="$ML" "$PY" "$MY"/admm_diffusion_deconvolve.py --prior cond \
        --ckpt "$TMP"/ck2/best.pt --data-dir "$TMP"/tiny_$band --split val --indices 0:1 \
        --psf-file "$MY"/psf_m32sim_${band}.fits --split-norms --iters 1 --denoise-steps 1 \
        --n-show 0 --no-fits --out-dir "$TMP"/solve_$band 2>&1 \
        | grep -o "matched this data dir's [0-9.]*")
  [ -n "$got" ] && pass "$band -> $got" || fail "$band: no band match line"
done

hdr "11. two-filter trainer: train, write, resume (production network)"
wait $XB
if [ "$(cat "$TMP"/xb.rc)" = 0 ] && [ -f "$TMP"/xb/best.pt ] && grep -q "\[resume\] from step 4" "$TMP"/xb2.log; then pass "4 steps, best.pt/last.pt, resumed at step 4"
else fail "train_crossband.py"; tail -5 "$TMP"/xb1.log "$TMP"/xb2.log; fi

hdr "12. one-process solve equals the old loop; resume refuses other settings"
wait $SF
[ "$(cat "$TMP"/sf.rc)" = 0 ] && pass "test_solve_frame.py" || { fail "test_solve_frame.py"; tail -8 "$TMP"/sf.log; }

echo
[ $FAIL -eq 0 ] && echo "ALL PASSED" || echo "FAILURES ABOVE -- do not push"
exit $FAIL
