#!/usr/bin/env bash
# Run from the repository root with the prepared eval split.
set -euo pipefail

mode=${1:-full}
dataset=${2:-dataset/eval}
out=${3:-results/v2.5-$mode}
workers=${WORKERS:-6}
case "$mode" in
    sample) selection=(--algorithms HSPE HSPE-Fast SwiftF0 RMVPE) ;;
    full) selection=() ;;
    *) echo "Usage: bash examples/v2.5/rerun.sh [full|sample] [eval-dir] [new-output-dir]" >&2; exit 2 ;;
esac
[[ -f run.py && -f "$dataset/dataset.json" ]] || {
    echo "Run from the repository root and supply a prepared eval directory." >&2
    exit 2
}
if [[ -e "$out" ]]; then
    echo "Output exists. Choose a new directory or resume the individual commands in README.md." >&2
    exit 2
fi
mkdir -p "$(dirname "$out")"
mkdir "$out"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 CUDA_VISIBLE_DEVICES=""
py=(uv run --frozen --all-extras python)
"${py[@]}" run.py --dataset "$dataset" --out "$out/cells" --workers "$workers" \
    --cell-timeout 7200 "${selection[@]}"
"${py[@]}" context_suite.py --dataset "$dataset" --out "$out/long" --workers "$workers" "${selection[@]}"
if [[ $mode == full ]]; then
    "${py[@]}" speed.py --out "$out/cells"
fi
"${py[@]}" suite_report.py --dataset "$dataset" --cells "$out/cells" \
    --context "$out/long/summary.json" --out "$out/reports" "${selection[@]}"
