#!/usr/bin/env bash
# Direct DCP Writer (FEMBridge v0.20) + Vivado 2023.2 zero-assist STA audit for v0.21 routes.
set -euo pipefail

W=/home/byao/fexp/routing_solver_1221/femroute_1227
source "$W/env.sh"
EVAL=/home/byao/Desktop/fem_rev/fem-fpga-router/scripts/eval_remote.sh
LOG="$W/runs/v021_audit.log"

audit_one() {
  local run_tag="$1"
  local design_name="$2"
  local exp_name="$3"
  local remote_bin="$4"
  local mem="${5:-32g}"

  local rdir="$W/runs/${run_tag}"
  mkdir -p "$rdir"
  if [[ -f "$rdir/vivado/qor.json" ]]; then
    echo "[SKIP] ${run_tag} already audited" | tee -a "$LOG"
    return 0
  fi
  echo ">>> AUDIT ${run_tag} | $(date '+%H:%M:%S')" | tee -a "$LOG"
  scp -q "4090_server:${remote_bin}" "$rdir/routes.bin"
  java -Xmx"${mem}" -cp "$W/build/classes_v20:$RWJAR" com.xilinx.rapidwright.rwroute.FEMBridge import \
    "$W/designs/${design_name}/start.dcp" \
    "$W/gpu_export/${exp_name}/node_map.bin" \
    "$rdir/routes.bin" \
    "$rdir/routed.dcp" \
    --nonTimingDriven > "$rdir/import.log" 2>&1
  grep -E "GPU_DIRECT_IMPORT|Nodes popped|Route design:|IMPORT_ROUTE_WALL_S|WROTE" "$rdir/import.log" | tee -a "$LOG"
  bash "$EVAL" "$rdir" 0 >> "$LOG" 2>&1 || true
  if [[ -f "$rdir/vivado/qor.json" ]]; then
    python3 -c "import json; j=json.load(open('$rdir/vivado/qor.json')); print('  VIVADO_QOR', '$run_tag', 'bad=', j.get('bad_signal_nets'), 'wns=', j['sta'].get('wns'), 'tns=', j['sta'].get('tns'), 'whs=', j['sta'].get('whs'))" | tee -a "$LOG"
  else
    echo "  VIVADO_QOR ${run_tag} MISSING" | tee -a "$LOG"
  fi
}

echo "=== START v0.21 DIRECT DCP + VIVADO 2023.2 AUDIT at $(date) ===" | tee "$LOG"

# 1. All 27 ZCU106 main circuits
ZCU27=(
  sha mkSMAdapter4B raygentop or1200 mkDelayWorker32B spmv softmax conv_layer
  biriscv eltwise_layer attention_layer bgm lu8pe stereovision2
  rocket4_med lu32pe lstm mcml dla_small rocket8_small clstm_small
  rocket2 lu64pe tpu_large_ws clstm_med rocket4_full gemm_layer
)
for c in "${ZCU27[@]}"; do
  mem="32g"
  if [[ "$c" == "gemm_layer" || "$c" == "rocket4_full" ]]; then mem="64g"; fi
  audit_one "v021_zcu27_${c}" "$c" "$c" "/home/byao/femroute_gpu/out_v021/zcu27/${c}.bin" "$mem"
done

# 2. Multi-Arch (wait for each file if still finishing)
MULTI=(
  "u50_or1200:u50_or1200:u50_or1200:32g"
  "u50_bgm:u50_bgm:u50_bgm:32g"
  "u50_rocket4_med:u50_rocket4_med:u50_rocket4_med:32g"
  "u50_lstm:u50_lstm:u50_lstm:32g"
  "u50_lu32pe:u50_lu32pe:u50_lu32pe:32g"
  "vcu108_or1200:vcu108_or1200:vcu108_or1200:32g"
  "vcu108_bgm:vcu108_bgm:vcu108_bgm:32g"
  "vcu108_rocket4_med:vcu108_rocket4_med:vcu108_rocket4_med:32g"
  "vcu108_lu32pe:vcu108_lu32pe:vcu108_lu32pe:32g"
  "v80_or1200:v80_or1200:v80_or1200:48g"
  "v80_bgm:v80_bgm:v80_bgm:48g"
  "v80_rocket4_med:v80_rocket4_med:v80_rocket4_med:48g"
  "v80_lstm:v80_lstm:v80_lstm:48g"
  "v80_lu32pe:v80_lu32pe:v80_lu32pe:48g"
  "v80_or1200_td:v80_or1200:v80_or1200_td:48g"
  "v80_bgm_td:v80_bgm:v80_bgm_td:48g"
  "v80_rocket4_med_td:v80_rocket4_med:v80_rocket4_med_td:48g"
  "v80_lstm_td:v80_lstm:v80_lstm_td:48g"
  "v80_lu32pe_td:v80_lu32pe:v80_lu32pe_td:48g"
)
for spec in "${MULTI[@]}"; do
  IFS=':' read -r tag dname ename mem <<< "$spec"
  rbin="/home/byao/femroute_gpu/out_v021/multiarch/${tag}.bin"
  while ! ssh -n 4090_server "test -s ${rbin}"; do sleep 15; done
  audit_one "v021_ma_${tag}" "$dname" "$ename" "$rbin" "$mem"
done

# 3. Tight-Clock Fmax (5 x {def, req})
for c in conv_layer_tight dla_small_tight lstm_tight clstm_med_tight rocket4_med_tight; do
  for m in def req; do
    rbin="/home/byao/femroute_gpu/out_v021/tight5/${c}_${m}.bin"
    while ! ssh -n 4090_server "test -s ${rbin}"; do sleep 15; done
    audit_one "v021_t5_${c}_${m}" "$c" "$c" "$rbin" "32g"
  done
done

echo "=== DONE v0.21 DIRECT DCP + VIVADO 2023.2 AUDIT at $(date) ===" | tee -a "$LOG"
