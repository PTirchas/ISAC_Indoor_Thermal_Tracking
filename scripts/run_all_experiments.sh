#!/usr/bin/env bash
# End-to-end training, prediction, matched controls, audits, replay, and figure generation.
set -euo pipefail

DS="${DS:-data/open-thermopile-dataset}"
POD="${POD:-data/thermal-occupancy-monitor}"
REPRO="${1:-runs-repro}"
PY="${PY:-.venv/bin/python}"

export PYTHONPATH=revision:experiment/src
export ISAC_CONFIG_ROOT="$PWD/experiment/configs"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg

echo "=== 1. Prerequisite baseline CNN ==="
"$PY" -m research.thermal_measured_cnn "$DS" revision/runs/thermal-faulkner-cnn-v1

echo "=== 2. Faulkner benchmark & hybrid transport shards ==="
"$PY" -m research.faulkner_benchmark "$DS" "$REPRO/faulkner-benchmark-v1"
"$PY" -m research.faulkner_hybrid "$DS" "$REPRO/faulkner-benchmark-v1" "$REPRO/faulkner-hybrid-v2"

echo "=== 3. Train Day-1 and 4-fold LOSO HOC-Net models ==="
"$PY" -m research.voi_fit "$DS" "$REPRO/voi-osr-v1/hoc-day1" --vacant-pod "$POD"
"$PY" -m research.voi_fit "$DS" "$REPRO/voi-osr-v1/loso" --vacant-pod "$POD" --loso

echo "=== 4. Primary evaluation & trajectories (voi_study appends /results) ==="
"$PY" -m research.voi_study "$DS" \
  "$REPRO/faulkner-benchmark-v1" \
  "$REPRO/faulkner-hybrid-v2" \
  "$REPRO/voi-osr-v1/hoc-day1" \
  "$REPRO/voi-osr-v1/loso" \
  "$REPRO/voi-osr-v5" \
  --vacant-pod "$POD"

echo "=== 5. Audits, factorial, budget-matched LOSO, 5-seed, controls, Prop. 3 ==="
"$PY" -m research.voi_audit "$DS" "$REPRO/voi-osr-v1/hoc-day1" "$REPRO/voi-osr-v5/results" "$REPRO/voi-osr-v6-audit"
"$PY" -m research.voi_ogkf_factorial "$DS" "$REPRO/voi-osr-v1/hoc-day1" "$REPRO/voi-osr-v1/loso" "$REPRO/voi-osr-v5/results" "$REPRO/voi-osr-v7-ogkf"
"$PY" -m research.voi_gates_and_loso "$DS" "$REPRO/voi-osr-v1/hoc-day1" "$REPRO/voi-osr-v1/loso" "$REPRO/voi-osr-v5/results" "$REPRO/voi-osr-v8-gates-loso"
"$PY" -m research.voi_multiseed "$DS" "$POD" "$REPRO/voi-osr-v1/hoc-day1" "$REPRO/voi-osr-v5/results" "$REPRO/voi-osr-v8-multiseed"
"$PY" -m research.voi_nokf_and_sctracker "$DS" "$REPRO/voi-osr-v1/hoc-day1" "$REPRO/voi-osr-v1/loso" "$REPRO/voi-osr-v5/results" "$REPRO/voi-osr-v9-controls"
"$PY" -m research.voi_matched_remote_gates "$DS" "$REPRO/voi-osr-v1/hoc-day1" "$REPRO/voi-osr-v5/results" "$REPRO/voi-osr-v10-matched-gates"
"$PY" -m research.voi_prop3_primary "$DS" "$REPRO/voi-osr-v1/hoc-day1" "$REPRO/voi-osr-v5/results" "$REPRO/voi-osr-v11-prop3-primary"

echo "=== 6. Generate all 7 figures ==="
"$PY" scripts/generate_figures.py \
  --dataset "$DS" \
  --runs "$REPRO" \
  --audit-dir "$REPRO/voi-osr-v6-audit" \
  --ogkf-dir "$REPRO/voi-osr-v7-ogkf" \
  --out "$REPRO/figures"

echo "ALL_EXPERIMENTS_COMPLETE: $REPRO"
