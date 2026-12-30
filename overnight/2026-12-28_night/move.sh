#!/usr/bin/env bash
# move.sh LIST : rename each listed item into archive/ (same disk, nothing overwritten, nothing deleted), one line per move in archive/MOVES.tsv
set -euo pipefail; cd /home/alex/noir_ml/mycode; mkdir -p archive; touch archive/MOVES.tsv
while read -r f; do [ -e "$f" ] || { echo "missing $f"; continue; }; [ ! -e "archive/$f" ] || { echo "already there: $f" >&2; exit 1; }; mv -n -- "$f" "archive/$f"; [ -e "archive/$f" ] && [ ! -e "$f" ] || { echo "failed: $f" >&2; exit 1; }; printf '%s\tarchive/%s\t%s\n' "$f" "$f" "$(date +%F)" >> archive/MOVES.tsv; done < "$1"
