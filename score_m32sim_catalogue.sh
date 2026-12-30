#!/bin/bash
# Score every m32-sim arm against the SIMULATION'S OWN INPUT CATALOGUE
# (data/m32_sim/stars.dat), with and without the --min-dchi2 4 significance cut.
#
# WHY THIS AND NOT photometry_benchmark. Every completeness number in this
# project up to the stars.dat work was measured against a catalogue built by
# running the detector on the TRUTH IMAGE -- so it inherited the detector's own
# incompleteness and could never exceed it. stars.dat is the list the sim was
# RENDERED FROM (verified: floor(X),floor(Y) reproduces the truth image to
# float32), so completeness here is against a KNOWN input list in real
# calibrated magnitudes. The truth image scores 76.7% against it on these
# patches -- that, not 100%, is the ceiling every row below is measured against.
#
# The scorer dedupes by catalogue INDEX, which is mandatory: stride 24 on a
# 128-px patch is 81% overlap, so a star appears in up to four patches and the
# per-patch list (3300) is 2.5x the 1318 unique stars.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-/opt/conda/miniconda3/envs/py313/bin/python}
DATA=/home/alex/noir_ml/global/ml-decon/data/m32_sim_f555w_p128
OUT=${OUT:-m32sim_cat_score}
mkdir -p "$OUT"

for run in admm_m32sim_base admm_m32sim_S admm_m32sim_N admm_m32sim_W \
           admm_m32sim_base_dchi4 admm_m32sim_S_dchi4 \
           admm_m32sim_N_dchi4 admm_m32sim_W_dchi4; do
    [ -f "$run/val_recon.npy" ] || { echo "skip $run (no val_recon.npy)"; continue; }
    echo "=== $run"
    $PY sim_catalogue_eval.py --run "$run" --band F555W \
        --data-dir "$DATA" --psf psf_m32sim_f555w.fits \
        --out "$OUT/$run" 2>&1 | tee "$OUT/$run.txt" | grep -E "^\[cat\]|completeness"
done

echo
echo "=== collected ==="
$PY - "$OUT" <<'EOF'
import re, sys
from pathlib import Path
out = Path(sys.argv[1])
pat = re.compile(r"^\s{2}(.+?)\s{2,}detected\s+(\d+)\s+matched\s+(\d+)\s+"
                 r"completeness\s+([\d.]+)%\s+spurious\s+([\d.]+)%\s+"
                 r"phot scatter\s+([\d.]+)")
print(f"{'run':26s}{'det':>7}{'matched':>9}{'compl':>8}{'spur':>8}{'sct(mag)':>10}")
ceiling = None
for f in sorted(out.glob("admm_*.txt")):
    for line in f.read_text().splitlines():
        m = pat.match(line)
        if not m:
            continue
        lab = m.group(1).strip()
        if lab.startswith("sim truth") and ceiling is None:
            ceiling = float(m.group(4))
            print(f"{'sim truth (CEILING)':26s}{int(m.group(2)):7d}"
                  f"{int(m.group(3)):9d}{float(m.group(4)):7.1f}%"
                  f"{float(m.group(5)):7.1f}%{float(m.group(6)):10.3f}")
        if lab.startswith("ADMM"):
            print(f"{f.stem.replace('admm_m32sim_',''):26s}{int(m.group(2)):7d}"
                  f"{int(m.group(3)):9d}{float(m.group(4)):7.1f}%"
                  f"{float(m.group(5)):7.1f}%{float(m.group(6)):10.3f}")
print("\ncompleteness is against the 1318-star INPUT catalogue; the truth image's"
      f" own {ceiling}% is the ceiling, not 100%.")
EOF
