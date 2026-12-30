#!/usr/bin/env bash
# capped.sh GB command... : run a command that is killed by itself, not together with the app, if it uses more than GB of memory
g=$1; shift; exec systemd-run --user --scope --quiet -p MemoryMax=${g}G -p MemorySwapMax=0 nice -n 10 "$@"
