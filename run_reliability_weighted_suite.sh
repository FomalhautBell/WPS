#!/usr/bin/env bash
set -euo pipefail

cd /root/WPS
PY=/root/miniconda3/envs/ESMENV/bin/python
SCRIPT=evaluate_reliability_weighted_soft_lfdr.py

run_one() {
  name="$1"
  shift
  out="results/${name}"
  mkdir -p "$out"
  "$PY" "$SCRIPT" --run --output-dir "$out" "$@" >"${out}/run.log" 2>&1
}

run_one reliability_weighted_dualfdr_v1
run_one reliability_weighted_dualfdr_gamma0p5 --gamma 0.5
run_one reliability_weighted_dualfdr_self_on --self_rule on
run_one reliability_weighted_dualfdr_zero_floor --zero_floor
run_one reliability_weighted_dualfdr_bce1 --lambda_bce 1.0
