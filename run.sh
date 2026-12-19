#!/usr/bin/env bash
# Single-command canonical reproduction entrypoint for Motion-o (arXiv:2603.18856) Table 2 on Modal.
#
# Usage:
#   ./run.sh --smoke          # 12-sample 3-model smoke test on Modal H100
#   ./run.sh --pilot          # 120-sample stratified pilot (N=16 vs N=64 frames)
#   ./run.sh --full           # Full 4,018-sample MotionBench DEV reproduction (3 arms) + analysis
#   ./run.sh --mcot           # 300-sample Mode B MCoT trajectory traces + 60-sample motion-masking audit
#   ./run.sh --verify-clean   # Clean-room deterministic 60-sample audit verifying reproducibility
#   ./run.sh                  # Default: --full

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p logs outputs

MODE="${1:---full}"
FRAMES="${VIDEO_MAX_FRAMES:-16}"
SHARDS="${NUM_SHARDS:-2}"

case "$MODE" in
  --prepare)
    modal run modal_app/prepare_data.py 2>&1 | tee logs/prepare_volume.log
    ;;
  --smoke)
    modal run modal_app/eval_motionbench_modal.py \
      --run-id smoke_v1 --mode smoke --video-max-frames "$FRAMES" \
      2>&1 | tee logs/smoke_test.log
    ;;
  --pilot)
    modal run modal_app/eval_motionbench_modal.py \
      --run-id pilot120_f16 --mode pilot --video-max-frames 16 --num-shards 1 \
      2>&1 | tee logs/pilot120_f16.log
    modal run modal_app/eval_motionbench_modal.py \
      --run-id pilot120_f64 --mode pilot --video-max-frames 64 --num-shards 1 \
      2>&1 | tee logs/pilot120_f64.log
    ;;
  --full)
    modal run modal_app/prepare_data.py 2>&1 | tee logs/prepare_volume.log
    RUN_ID="full_mode_a_f${FRAMES}"
    modal run modal_app/eval_motionbench_modal.py \
      --run-id "$RUN_ID" --mode full --video-max-frames "$FRAMES" --num-shards "$SHARDS" \
      2>&1 | tee "logs/${RUN_ID}.log"
    python3 src/analyze_results.py \
      --run-dir "outputs/${RUN_ID}" \
      --out-json results.json \
      --hardware "Modal H100 80GB (${SHARDS}x shards/arm)"
    ;;
  --mcot)
    modal run modal_app/eval_motionbench_modal.py \
      --run-id mode_b_mcot_300 --mode mcot --max-samples 300 --video-max-frames "$FRAMES" --num-shards 1 \
      2>&1 | tee logs/mode_b_mcot_300.log
    modal run modal_app/eval_motionbench_modal.py \
      --run-id mode_b_masked_60 --mode mcot --max-samples 60 --video-max-frames "$FRAMES" --num-shards 1 --motion-mask \
      2>&1 | tee logs/mode_b_masked_60.log
    ;;
  --verify-clean)
    modal run modal_app/eval_motionbench_modal.py \
      --run-id verify_clean_60 --mode pilot --max-samples 60 --video-max-frames "$FRAMES" --num-shards 1 \
      2>&1 | tee logs/verify_clean_60.log
    ;;
  *)
    echo "Unknown flag: $MODE (expected --prepare | --smoke | --pilot | --full | --mcot | --verify-clean)" >&2
    exit 1
    ;;
esac
