#!/usr/bin/env bash
# Run a Vivado batch job on acf3019 under the data-disk wrapper.  Executed ON acf3019.
# usage: remote_vivado.sh <jobdir> <tcl> [tcl args...]
set -euo pipefail
B=$HOME/fem-hw-1221/femroute_1227
job=$1; tcl=$2; shift 2
mkdir -p "$job"; cd "$job"
test "$(stat -Lc %d .)" != "$(stat -Lc %d /)"
export FEM_EXPERIMENT_ROOT=$B/disk
exec bash $HOME/fem-hw-1221/run_on_experiment_disk.sh bash -c 'source /tools/Xilinx/Vivado/2023.2/settings64.sh >/dev/null; ulimit -c 0; /usr/bin/time -p -o wall.time vivado -mode batch -nolog -nojournal -notrace -source "$0" -tclargs "$@" > vivado.log 2>&1' "$tcl" "$@"
