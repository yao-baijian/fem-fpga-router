#!/usr/bin/env bash
# Fast Pipelined v0.21 Auditor:
#   - Local FEMBridge Direct .dcp import runs STRICTLY SERIALLY (uncontended Route design / wall timing).
#   - Remote Vivado 2023.2 zero-assist STA (eval_remote.sh) runs with up to 3 concurrent workers
#     (2 for heavy Versal V80) since STA is read-only verification and never timed for speedups.
set -euo pipefail

W=/home/byao/fexp/routing_solver_1221/femroute_1227
source "$W/env.sh"
EVAL=/home/byao/Desktop/fem_rev/fem-fpga-router/scripts/eval_remote.sh
LOG="$W/runs/v021_audit_fast.log"
MAX_VIVADO="${1:-3}"

declare -a VIV_PIDS=()

reap_vivado() {
  local limit="$1"
  while true; do
    local alive=()
    for p in "${VIV_PIDS[@]}"; do
      if kill -0 "$p" 2>/dev/null; then
        alive+=("$p")
      fi
    done
    VIV_PIDS=("${alive[@]}")
    if (( ${#VIV_PIDS[@]} < limit )); then
      break
    fi
    sleep 2
  done
}

wait_all_vivado() {
  for p in "${VIV_PIDS[@]}"; do
    wait "$p" || true
  done
  VIV_PIDS=()
}

run_vivado_bg() {
  local run_tag="$1"
  local rdir="$2"
  (
    bash "$EVAL" "$rdir" 0 > "$rdir/eval_runner.log" 2>&1 || true
    if [[ -f "$rdir/vivado/qor.json" ]]; then
      python3 -c "import json; j=json.load(open('$rdir/vivado/qor.json')); print('  VIVADO_QOR', '$run_tag', 'bad=', j.get('bad_signal_nets'), 'wns=', j['sta'].get('wns'), 'tns=', j['sta'].get('tns'), 'whs=', j['sta'].get('whs'))" >> "$LOG"
    else
      echo "  VIVADO_QOR ${run_tag} MISSING" >> "$LOG"
    fi
  ) &
  VIV_PIDS+=("$!")
}

audit_one() {
  local run_tag="$1"
  local design_name="$2"
  local exp_name="$3"
  local remote_bin="$4"
  local mem="${5:-32g}"
  local conc="${6:-$MAX_VIVADO}"

  local rdir="$W/runs/${run_tag}"
  mkdir -p "$rdir"
  if [[ -f "$rdir/vivado/qor.json" ]] && grep -q '"bad_signal_nets": 0' "$rdir/vivado/qor.json" 2>/dev/null; then
    echo "[SKIP] ${run_tag} already audited (bad=0)" | tee -a "$LOG"
    return 0
  fi

  # Wait for remote .bin if task-8839 hasn't written it yet
  while ! ssh -n 4090_server "test -s ${remote_bin}"; do
    sleep 15
  done

  echo ">>> IMPORT ${run_tag} | $(date '+%H:%M:%S')" | tee -a "$LOG"
  if [[ ! -s "$rdir/routed.dcp" || ! -f "$rdir/import.log" ]] || ! grep -q "WROTE " "$rdir/import.log" 2>/dev/null; then
    scp -q "4090_server:${remote_bin}" "$rdir/routes.bin"
    if ! java -Xmx"${mem}" -cp "$W/build/classes_v20:$RWJAR" com.xilinx.rapidwright.rwroute.FEMBridge import \
      "$W/designs/${design_name}/start.dcp" \
      "$W/gpu_export/${exp_name}/node_map.bin" \
      "$rdir/routes.bin" \
      "$rdir/routed.dcp" \
      --nonTimingDriven > "$rdir/import.log" 2>&1; then
      echo "  [WARN] Direct import failed for ${run_tag}, retrying --legacyImport" | tee -a "$LOG"
      java -Xmx"${mem}" -cp "$W/build/classes_v20:$RWJAR" com.xilinx.rapidwright.rwroute.FEMBridge import \
        "$W/designs/${design_name}/start.dcp" \
        "$W/gpu_export/${exp_name}/node_map.bin" \
        "$rdir/routes.bin" \
        "$rdir/routed.dcp" \
        --nonTimingDriven --legacyImport > "$rdir/import.log" 2>&1 || true
    fi
  fi
  grep -E "GPU_DIRECT_IMPORT|GPU_IMPORT|Nodes popped|Route design:|IMPORT_ROUTE_WALL_S|WROTE" "$rdir/import.log" | tee -a "$LOG" || true

  # Dispatch Vivado 2023.2 STA in parallel background slot
  reap_vivado "$conc"
  run_vivado_bg "$run_tag" "$rdir"
}

echo "=== START FAST PIPELINED v0.21 AUDIT (max_vivado=${MAX_VIVADO}) at $(date) ===" | tee "$LOG"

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
  audit_one "v021_zcu27_${c}" "$c" "$c" "/home/byao/femroute_gpu/out_v021/zcu27/${c}.bin" "$mem" "$MAX_VIVADO"
done

# 2. Multi-Arch (U50 5, VCU108 4, V80 NTD 5, V80 TD 5)
MULTI=(
  "u50_or1200:u50_or1200:u50_or1200:32g:3"
  "u50_bgm:u50_bgm:u50_bgm:32g:3"
  "u50_rocket4_med:u50_rocket4_med:u50_rocket4_med:32g:3"
  "u50_lstm:u50_lstm:u50_lstm:32g:3"
  "u50_lu32pe:u50_lu32pe:u50_lu32pe:32g:3"
  "vcu108_or1200:vcu108_or1200:vcu108_or1200:32g:3"
  "vcu108_bgm:vcu108_bgm:vcu108_bgm:32g:3"
  "vcu108_rocket4_med:vcu108_rocket4_med:vcu108_rocket4_med:32g:3"
  "vcu108_lu32pe:vcu108_lu32pe:vcu108_lu32pe:32g:3"
  "v80_or1200:v80_or1200:v80_or1200:48g:2"
  "v80_bgm:v80_bgm:v80_bgm:48g:2"
  "v80_rocket4_med:v80_rocket4_med:v80_rocket4_med:48g:2"
  "v80_lstm:v80_lstm:v80_lstm:48g:2"
  "v80_lu32pe:v80_lu32pe:v80_lu32pe:48g:2"
  "v80_or1200_td:v80_or1200:v80_or1200_td:48g:2"
  "v80_bgm_td:v80_bgm:v80_bgm_td:48g:2"
  "v80_rocket4_med_td:v80_rocket4_med:v80_rocket4_med_td:48g:2"
  "v80_lstm_td:v80_lstm:v80_lstm_td:48g:2"
  "v80_lu32pe_td:v80_lu32pe:v80_lu32pe_td:48g:2"
)
for spec in "${MULTI[@]}"; do
  IFS=':' read -r tag dname ename mem conc <<< "$spec"
  audit_one "v021_ma_${tag}" "$dname" "$ename" "/home/byao/femroute_gpu/out_v021/multiarch/${tag}.bin" "$mem" "$conc"
done

# 3. Tight-Clock Fmax (5 x {def, req})
for c in conv_layer_tight dla_small_tight lstm_tight clstm_med_tight rocket4_med_tight; do
  for m in def req; do
    audit_one "v021_t5_${c}_${m}" "$c" "$c" "/home/byao/femroute_gpu/out_v021/tight5/${c}_${m}.bin" "32g" "$MAX_VIVADO"
  done
done

# 4A. 4-Solver Pluggable Comparison (potts_sa, simcim, dsb; fem already audited in zcu27)
for c in biriscv lu32pe mcml rocket2; do
  for sv in potts_sa simcim dsb; do
    audit_one "v021_sv_${c}_${sv}" "$c" "$c" "/home/byao/femroute_gpu/out_v021/solvers/${c}_${sv}.bin" "32g" "$MAX_VIVADO"
  done
done

# 4B. S6 Paired Push-Aside (r1 pre & post), Annealing (exp, lin), Table 5 Ablations (convergent ones)
for c in biriscv lu32pe mcml rocket2; do
  audit_one "v021_abl_${c}_prepush_r1"  "$c" "$c" "/home/byao/femroute_gpu/out_v021/ablations/${c}_prepush_r1.bin"  "32g" "$MAX_VIVADO"
  audit_one "v021_abl_${c}_postpush_r1" "$c" "$c" "/home/byao/femroute_gpu/out_v021/ablations/${c}_postpush_r1.bin" "32g" "$MAX_VIVADO"
  for v in exp lin noAHS mix0 jac1 poolK1 eg1 eg3 eg4; do
    audit_one "v021_abl_${c}_${v}" "$c" "$c" "/home/byao/femroute_gpu/out_v021/ablations/${c}_${v}.bin" "32g" "$MAX_VIVADO"
  done
done

# 5. Placement Robustness (7) & ISPD (2)
ROBUST=(
  biriscv_p_Quick dla_small_p_Quick dla_small_p_ExtraNetDelay_high
  lu32pe_p_Quick lu32pe_p_ExtraNetDelay_high
  rocket4_med_p_Quick rocket4_med_p_ExtraNetDelay_high
  ispd_ex1_dp ispd_ex1_viv
)
for c in "${ROBUST[@]}"; do
  audit_one "v021_rob_${c}" "$c" "$c" "/home/byao/femroute_gpu/out_v021/robust/${c}.bin" "32g" "$MAX_VIVADO"
done

wait_all_vivado
echo "=== DONE FAST PIPELINED v0.21 AUDIT at $(date) ===" | tee -a "$LOG"
