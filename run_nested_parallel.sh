#!/usr/bin/env bash
set -euo pipefail
cd /root/WPS
mkdir -p results/stack_progressive_v1/nested_audit/logs
tasks=(oof_4 oof_5 oof_6 oof_7 oof_8 oof_9 oof_10 audit)
pids=()
for task in "${tasks[@]}"; do
  NESTED_TASK="$task" OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 \
    /root/miniconda3/envs/ESMENV/bin/python nested_stack_audit.py \
      --base-results results/reliability_weighted_dualfdr_expanded_v2 \
      --output-dir results/stack_progressive_v1 \
      > "results/stack_progressive_v1/nested_audit/logs/${task}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid"
done
OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 \
  /root/miniconda3/envs/ESMENV/bin/python nested_stack_audit.py \
    --base-results results/reliability_weighted_dualfdr_expanded_v2 \
    --output-dir results/stack_progressive_v1 \
    > results/stack_progressive_v1/nested_audit/coordinator.log 2>&1
