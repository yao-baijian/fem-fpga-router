#!/usr/bin/env bash
# Master uncontended v0.21 benchmark suite on 4090_server (sequential on 1 idle GPU, full 48 Xeon threads).
set -euo pipefail

BIN="/home/byao/femroute_gpu/gpu_femroute_v021"
GDIR="/home/byao/femroute_gpu"
ODIR="/home/byao/femroute_gpu/out_v021"
LOG="${ODIR}/master_v021.log"
GPU_ID="${1:-0}"

mkdir -p "${ODIR}/zcu27" "${ODIR}/multiarch" "${ODIR}/tight5" "${ODIR}/ablations" "${ODIR}/solvers" "${ODIR}/robust" "${ODIR}/threads8"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

log_run() {
  local tag="$1"
  local gbin="$2"
  local obin="$3"
  shift 3
  echo ">>> RUN ${tag} | $(date '+%H:%M:%S') | args: $*" | tee -a "${LOG}"
  "${BIN}" "${gbin}" "${obin}" "$@" 2>&1 | grep -E "GPU_FEM_DONE|GPU_POLISH|GPU_CRIT_POLISH|GPU_TREE_VERIFY|WROTE|ERROR|FATAL" | tee -a "${LOG}"
}

echo "=== START v0.21 MASTER SWEEP on GPU ${GPU_ID} at $(date) ===" | tee "${LOG}"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tee -a "${LOG}"

# ---- PHASE 1: 27 UltraScale+ ZCU106 Main Suite ----
ZCU27=(
  sha mkSMAdapter4B raygentop or1200 mkDelayWorker32B spmv softmax conv_layer
  biriscv eltwise_layer attention_layer bgm lu8pe stereovision2
  rocket4_med lu32pe lstm mcml dla_small rocket8_small clstm_small
  rocket2 lu64pe tpu_large_ws clstm_med rocket4_full gemm_layer
)
for c in "${ZCU27[@]}"; do
  log_run "zcu27:${c}" "${GDIR}/${c}_graph.bin" "${ODIR}/zcu27/${c}.bin"
done

# ---- PHASE 2: Multi-Architecture (U50 5, VCU108 4, V80 NTD 5, V80 TD 5) ----
MULTI=(
  u50_or1200 u50_bgm u50_rocket4_med u50_lstm u50_lu32pe
  vcu108_or1200 vcu108_bgm vcu108_rocket4_med vcu108_lu32pe
  v80_or1200 v80_bgm v80_rocket4_med v80_lstm v80_lu32pe
  v80_or1200_td v80_bgm_td v80_rocket4_med_td v80_lstm_td v80_lu32pe_td
)
for c in "${MULTI[@]}"; do
  log_run "multiarch:${c}" "${GDIR}/${c}_graph.bin" "${ODIR}/multiarch/${c}.bin"
done

# ---- PHASE 3: Tight-Clock Fmax (5 circuits x {default, --reqPs}) ----
TIGHT_LIST=("conv_layer_tight:2500" "dla_small_tight:3000" "lstm_tight:4000" "clstm_med_tight:4500" "rocket4_med_tight:6800")
for item in "${TIGHT_LIST[@]}"; do
  c="${item%%:*}"
  req="${item##*:}"
  log_run "tight5_def:${c}" "${GDIR}/${c}_graph.bin" "${ODIR}/tight5/${c}_def.bin"
  log_run "tight5_req:${c}" "${GDIR}/${c}_graph.bin" "${ODIR}/tight5/${c}_req.bin" --reqPs="${req}"
done

# ---- PHASE 4A: 4-Solver Pluggable Comparison (fem / potts_sa / simcim / dsb) ----
for c in biriscv lu32pe mcml rocket2; do
  for sv in fem potts_sa simcim dsb; do
    log_run "solver:${c}:${sv}" "${GDIR}/${c}_graph.bin" "${ODIR}/solvers/${c}_${sv}.bin" --solver="${sv}"
  done
done

# ---- PHASE 4B: S6 Paired Push-Aside (3 repeats) + Decomposed ExactGrad + Annealing + Table 5 Ablations ----
for c in biriscv lu32pe mcml rocket2; do
  for rep in 1 2 3; do
    log_run "s6_push:${c}:r${rep}" "${GDIR}/${c}_graph.bin" "${ODIR}/ablations/${c}_postpush_r${rep}.bin" \
      --dumpPreCrit="${ODIR}/ablations/${c}_prepush_r${rep}.bin"
  done
  log_run "abl:${c}:anneal_exp" "${GDIR}/${c}_graph.bin" "${ODIR}/ablations/${c}_exp.bin" --anneal=exp
  log_run "abl:${c}:anneal_lin" "${GDIR}/${c}_graph.bin" "${ODIR}/ablations/${c}_lin.bin" --anneal=lin
  log_run "abl:${c}:noAHS"      "${GDIR}/${c}_graph.bin" "${ODIR}/ablations/${c}_noAHS.bin" --noHUS=1
  log_run "abl:${c}:mix0"       "${GDIR}/${c}_graph.bin" "${ODIR}/ablations/${c}_mix0.bin" --mixture=0
  log_run "abl:${c}:jac1"       "${GDIR}/${c}_graph.bin" "${ODIR}/ablations/${c}_jac1.bin" --jacobi=1
  log_run "abl:${c}:poolK1"     "${GDIR}/${c}_graph.bin" "${ODIR}/ablations/${c}_poolK1.bin" --poolK=1
  log_run "abl:${c}:eg1_exAdd"  "${GDIR}/${c}_graph.bin" "${ODIR}/ablations/${c}_eg1.bin" --exactGrad=1
  log_run "abl:${c}:eg3_exMul"  "${GDIR}/${c}_graph.bin" "${ODIR}/ablations/${c}_eg3.bin" --exactGrad=3
  log_run "abl:${c}:eg4_suAdd"  "${GDIR}/${c}_graph.bin" "${ODIR}/ablations/${c}_eg4.bin" --exactGrad=4
  log_run "abl:${c}:frozen"     "${GDIR}/${c}_graph.bin" "${ODIR}/ablations/${c}_frozen.bin" --frozenPool=1 --noPolish=1
  log_run "abl:${c}:noShare"    "${GDIR}/${c}_graph.bin" "${ODIR}/ablations/${c}_noShare.bin" --noShare=1 --noPolish=1
  log_run "abl:${c}:quadLoss"   "${GDIR}/${c}_graph.bin" "${ODIR}/ablations/${c}_quadLoss.bin" --quadLoss=1 --noPolish=1
done

# ---- PHASE 4C: 8-Thread OpenMP Cap Check ----
for c in biriscv lu32pe rocket4_med gemm_layer; do
  OMP_NUM_THREADS=8 log_run "omp8:${c}" "${GDIR}/${c}_graph.bin" "${ODIR}/threads8/${c}_omp8.bin"
done

# ---- PHASE 5: Placement Robustness & ISPD 2016 ----
ROBUST=(
  biriscv_p_Quick dla_small_p_Quick dla_small_p_ExtraNetDelay_high
  lu32pe_p_Quick lu32pe_p_ExtraNetDelay_high
  rocket4_med_p_Quick rocket4_med_p_ExtraNetDelay_high
  ispd_ex1_dp ispd_ex1_viv ispd_ex3_viv
)
for c in "${ROBUST[@]}"; do
  log_run "robust:${c}" "${GDIR}/${c}_graph.bin" "${ODIR}/robust/${c}.bin"
done

echo "=== DONE v0.21 MASTER SWEEP at $(date) ===" | tee -a "${LOG}"
