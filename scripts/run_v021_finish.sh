#!/usr/bin/env bash
# Finish remaining v0.21 runs (mcml + rocket2 ablations, Phase 4C omp8, Phase 5 robust/ISPD,
# plus clean uncontended re-timing of biriscv/lu32pe Table 5 ablations) on 100% IDLE GPU 8.
set -uo pipefail

BIN="/home/byao/femroute_gpu/gpu_femroute_v021"
GDIR="/home/byao/femroute_gpu"
ODIR="/home/byao/femroute_gpu/out_v021"
LOG="${ODIR}/master_v021_finish.log"
GPU_ID="${1:-8}"

mkdir -p "${ODIR}/ablations" "${ODIR}/robust" "${ODIR}/threads8"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

log_run() {
  local tag="$1"
  local gbin="$2"
  local obin="$3"
  shift 3
  echo ">>> RUN ${tag} | $(date '+%H:%M:%S') | args: $*" | tee -a "${LOG}"
  "${BIN}" "${gbin}" "${obin}" "$@" 2>&1 | grep -E "GPU_FEM_DONE|GPU_POLISH|GPU_CRIT_POLISH|GPU_TREE_VERIFY|WROTE|GPU_FEM round=|CUDA error|ERROR|FATAL" | tail -n 12 | tee -a "${LOG}" || true
}

echo "=== START v0.21 FINISH SWEEP on IDLE GPU ${GPU_ID} at $(date) ===" | tee "${LOG}"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tee -a "${LOG}"

# 1. mcml & rocket2 Phase 4B ablations (convergent first, then divergent)
for c in mcml rocket2; do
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
  timeout 180 bash -c "CUDA_VISIBLE_DEVICES=${GPU_ID} ${BIN} ${GDIR}/${c}_graph.bin ${ODIR}/ablations/${c}_noShare.bin --noShare=1 --noPolish=1" 2>&1 | grep -E "GPU_FEM_DONE|GPU_FEM round=|WROTE|CUDA error" | tail -n 8 | tee -a "${LOG}" || echo ">>> DIVERGED_TIMEOUT abl:${c}:noShare" | tee -a "${LOG}"
  timeout 180 bash -c "CUDA_VISIBLE_DEVICES=${GPU_ID} ${BIN} ${GDIR}/${c}_graph.bin ${ODIR}/ablations/${c}_quadLoss.bin --quadLoss=1 --noPolish=1" 2>&1 | grep -E "GPU_FEM_DONE|GPU_FEM round=|WROTE|CUDA error" | tail -n 8 | tee -a "${LOG}" || echo ">>> DIVERGED_TIMEOUT abl:${c}:quadLoss" | tee -a "${LOG}"
done

# 2. Phase 4C: 8-Thread OpenMP Cap Check (100% uncontended!)
for c in biriscv lu32pe rocket4_med gemm_layer; do
  OMP_NUM_THREADS=8 log_run "omp8:${c}" "${GDIR}/${c}_graph.bin" "${ODIR}/threads8/${c}_omp8.bin"
done

# 3. Phase 5: Placement Robustness & ISPD 2016 (100% uncontended!)
ROBUST=(
  biriscv_p_Quick dla_small_p_Quick dla_small_p_ExtraNetDelay_high
  lu32pe_p_Quick lu32pe_p_ExtraNetDelay_high
  rocket4_med_p_Quick rocket4_med_p_ExtraNetDelay_high
  ispd_ex1_dp ispd_ex1_viv ispd_ex3_viv
)
for c in "${ROBUST[@]}"; do
  log_run "robust:${c}" "${GDIR}/${c}_graph.bin" "${ODIR}/robust/${c}.bin"
done

# 4. Clean 100%-uncontended re-timing of biriscv & lu32pe Table 5 convergent rows
for c in biriscv lu32pe; do
  log_run "clean_abl:${c}:noPush"     "${GDIR}/${c}_graph.bin" "/tmp/${c}_nopush.bin" --critPol=0
  log_run "clean_abl:${c}:noAHS"      "${GDIR}/${c}_graph.bin" "/tmp/${c}_noAHS.bin"  --noHUS=1
  log_run "clean_abl:${c}:mix0"       "${GDIR}/${c}_graph.bin" "/tmp/${c}_mix0.bin"   --mixture=0
  log_run "clean_abl:${c}:jac1"       "${GDIR}/${c}_graph.bin" "/tmp/${c}_jac1.bin"   --jacobi=1
  log_run "clean_abl:${c}:poolK1"     "${GDIR}/${c}_graph.bin" "/tmp/${c}_poolK1.bin" --poolK=1
  log_run "clean_abl:${c}:eg1_exAdd"  "${GDIR}/${c}_graph.bin" "/tmp/${c}_eg1.bin"    --exactGrad=1
  log_run "clean_abl:${c}:eg3_exMul"  "${GDIR}/${c}_graph.bin" "/tmp/${c}_eg3.bin"    --exactGrad=3
  log_run "clean_abl:${c}:eg4_suAdd"  "${GDIR}/${c}_graph.bin" "/tmp/${c}_eg4.bin"    --exactGrad=4
  log_run "clean_abl:${c}:anneal_exp" "${GDIR}/${c}_graph.bin" "/tmp/${c}_exp.bin"    --anneal=exp
  log_run "clean_abl:${c}:anneal_lin" "${GDIR}/${c}_graph.bin" "/tmp/${c}_lin.bin"    --anneal=lin
done

# Also clean noPush timing for mcml & rocket2
for c in mcml rocket2; do
  log_run "clean_abl:${c}:noPush" "${GDIR}/${c}_graph.bin" "/tmp/${c}_nopush.bin" --critPol=0
done

echo "=== DONE v0.21 FINISH SWEEP at $(date) ===" | tee -a "${LOG}"
