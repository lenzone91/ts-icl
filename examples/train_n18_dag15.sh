#!/usr/bin/env bash
# Local 3k screen for N18Ridge on DAG 1.5. The Incite and fev_datasets checkouts sit next to ts-icl.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
incite=$(realpath "${INCITE_DIR:-$root/../Incite}")
seed=${SEED:-42}
run=$(realpath -m "${RUN_DIR:-$root/outputs/ab3070/N18Ridge_DAG15-$seed}")
FEV_DATASETS_PATH=$(realpath "${FEV_DATASETS_PATH:-$root/../fev_datasets}")
export FEV_DATASETS_PATH
export PYTHONPATH="$root/src:$incite/src"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True HYDRA_FULL_ERROR=1
if [[ -f "$run/train_metrics.jsonl" && ${1:-} != --cfg ]]; then
    echo "Run already exists. Choose a new RUN_DIR to keep the metrics separate." >&2
    exit 1
fi
if [[ $(ulimit -Sn) != unlimited ]] && (( $(ulimit -Sn) < 8192 )); then
    ulimit -Sn 8192
fi
cd "$incite"
exec .venv/bin/python -u scripts/train.py --config-name dag15 \
    hardware=perceiver_3070 hardware.batch.token_budget=24000 hardware.batch.max_micro_batch=24 \
    model.variant=perceiver_abt prior=dag_v1_5 prior.seed="$seed" train.seed="$seed" \
    train.distribution=independent train.micro_batch_weighting=sqrt train.validate_in_workers=true \
    train.effective_batch_size=128 train.group_size=32 train.non_crossing_weight=0.0 \
    train.max_steps=3000 train.warmup_steps=60 train.decay_steps=450 train.log_every_steps=10 \
    train.eval_every_steps=500 train.milestone_every_steps=500 train.save_every_steps=250 \
    eval.enabled=true eval.run_missing_probe=false eval.batch_size=12 logger.use_tensorboard=false \
    hydra.run.dir="$run" "$@"
