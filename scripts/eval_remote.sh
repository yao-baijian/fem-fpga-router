#!/usr/bin/env bash
# usage: eval_remote.sh <local_run_dir> [assist(0|1)]
# Copies <run>/routed.dcp to acf3019, runs Vivado 2023.2 evaluation (no routing unless assist=1),
# copies reports back to <run>/vivado/ and writes <run>/vivado/qor.json.
set -euo pipefail
run=$(realpath "$1"); assist=${2:-0}
tag=$(basename "$run")
B='~/fem-hw-1221/femroute_1227'
ssh -n -o BatchMode=yes acf3019_byao "mkdir -p $B/jobs/eval_$tag && rm -f $B/jobs/eval_$tag/vivado.log"
scp -q "$run/routed.dcp" acf3019_byao:fem-hw-1221/femroute_1227/jobs/eval_$tag/routed.dcp
ssh -n -o BatchMode=yes acf3019_byao "cd $B && scripts/remote_vivado.sh \$HOME/fem-hw-1221/femroute_1227/jobs/eval_$tag \$HOME/fem-hw-1221/femroute_1227/vivado/eval.tcl \$HOME/fem-hw-1221/femroute_1227/jobs/eval_$tag/routed.dcp \$HOME/fem-hw-1221/femroute_1227/jobs/eval_$tag/out $assist" || true
mkdir -p "$run/vivado"
scp -q "acf3019_byao:fem-hw-1221/femroute_1227/jobs/eval_$tag/{vivado.log,wall.time}" "$run/vivado/" || true
scp -q -r "acf3019_byao:fem-hw-1221/femroute_1227/jobs/eval_$tag/out/*" "$run/vivado/" || true
python3 /home/byao/Desktop/fem_rev/fem/femroute/scripts/qor.py "$run" > "$run/vivado/qor.json" || true
cat "$run/vivado/qor.json"
