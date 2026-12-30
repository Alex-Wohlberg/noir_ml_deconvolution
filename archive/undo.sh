#!/usr/bin/env bash
# undo.sh          put everything in MOVES.tsv back where it was
# undo.sh NAME...  put only these back. Nothing is overwritten.
set -euo pipefail; cd "$(dirname "$0")/.."; T=archive/MOVES.tsv; cp "$T" "$T.tmp"
while IFS=$'\t' read -r a b d; do
  if [ $# -gt 0 ] && ! printf '%s\n' "$@" | grep -qxF -- "$a"; then continue; fi
  [ -e "$b" ] || { echo "not in the archive: $b"; continue; }; [ ! -e "$a" ] || { echo "$a exists already, left alone"; continue; }
  mv -n -- "$b" "$a"; grep -vF -- "$a	$b	" "$T" > "$T.new" || true; mv "$T.new" "$T"; echo "back: $a"
done < "$T.tmp"; rm "$T.tmp"
