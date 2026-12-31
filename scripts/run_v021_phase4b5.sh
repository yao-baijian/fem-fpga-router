#!/usr/bin/env bash
# Continuation of v0.21 benchmark sweep (Phase 4B/4C/5 + clean rocket2 dsb/fem/potts_sa) on 0%-compute idle GPU.
set -euo pipefail

BIN="/home/byao/femroute_gpu/gpu_femroute_v021"
GDIR="/home/byao/femroute_gpu"
ODIR="/home/byao/femroute_gpu/out_v021"
LOG="${ODIR}/master_v021_p4b5.log"
GPU_ID="${1:-2}"

mkdir -p "${ODIR}/ablations" "${ODIR}/solvers" "${ODIR}/robust" "${ODIR}/threads8"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

log_run() {
  local tag="$1"
  local gbin="$2"
  local obin="$3"
  shift 3
  echo ">>> RUN ${tag} | $(date '+%H:%M:%S') | args: $*" | tee -a "${LOG}"
  "${BIN}" "${gbin}" "${obin}" "$@" 2>&1 | grep -E "GPU_FEM_DONE|GPU_POLISH|GPU_CRIT_POLISH|GPU_TREE_VERIFY|WROTE|ERROR|FATAL" | tee -a "${LOG}"
}

echo "=== START v0.21 PHASE 4B/4C/5 on GPU ${GPU_ID} at $(date) ===" | tee "${LOG}"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tee -a "${LOG}"

# Finish clean uncontended rocket2 solvers (fem, potts_sa, dsb)
log_run "solver:rocket2:fem"      "${GDIR}/rocket2_graph.bin" "${ODIR}/solvers/rocket2_fem.bin"      --solver=fem
log_run "solver:rocket2:potts_sa" "${GDIR}/rocket2_graph.bin" "${ODIR}/solvers/rocket2_potts_sa.bin" --solver=potts_sa
log_run "solver:rocket2:dsb"      "${GDIR}/rocket2_graph.bin" "${ODIR}/solvers/rocket2_dsb.bin"      --solver=dsb

# ---- PHASE 4B: S6 Paired Push-Aside (3 repeats) + Annealing + Table 5 Ablations + Decomposed ExactGrad ----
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

echo "=== DONE v0.21 PHASE 4B/4C/5 at $(date) ===" | tee -a "${LOG}"
