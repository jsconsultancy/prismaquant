#!/usr/bin/env bash
set -euo pipefail
RUN=mxfp6smoke08b
SNAP=/hf/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17
RUN_ROOT=/home/jason/dq-runs/$RUN
TARGET_BITS=6.5
PARETO_TARGETS=6.3,6.4,6.5,6.6,6.7,6.9
LAYERS_PER_SHARD=auto

CNAME=pq-$RUN
IMAGE=ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest
docker rm -f "$CNAME" >/dev/null 2>&1 || true
mkdir -p "$RUN_ROOT"/{artifacts,act,work,logs,home,hf_datasets,hf_modules,tf_cache,exported}

docker run -d --gpus all --ipc=host --shm-size=8g --user "$(id -u):$(id -g)" --name "$CNAME" \
  -v /home/jason/prismaquant-fork:/prismaquant \
  -v /home/jason/.cache/huggingface:/hf:ro \
  -v "$RUN_ROOT":/work \
  -v /home/jason/dq-runs/calibration:/calib:ro \
  -e HOME=/work/home -e PYTHONPATH=/prismaquant \
  -e HF_DATASETS_CACHE=/work/hf_datasets -e HF_MODULES_CACHE=/work/hf_modules \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e MODEL_PATH="$SNAP" -e WORK_DIR=/work \
  -e FORMATS=MXFP6_E3M2,BF16 \
  -e TARGET_BITS="$TARGET_BITS" \
  -e PARETO_TARGETS="$PARETO_TARGETS" \
  -e LAYERS_PER_SHARD="$LAYERS_PER_SHARD" \
  -e SELECTION_MODE=surrogate \
  -e COST_MODE=production-render-stream \
  -e DATASET=/calib/diverse-v1.jsonl \
  -e VISUAL_FORMAT=BF16 -e CALIBRATION_MODALITY=text-only -e MTP_FORMAT=BF16 \
  -w /prismaquant --entrypoint bash "$IMAGE" -lc "
    set -uo pipefail
    if /prismaquant/prismaquant/run-pipeline.sh 2>&1 | tee -a /work/logs/pipeline.log; then
      echo \"[wrapper] DONE\"; touch /work/PIPELINE_DONE
    else
      echo \"[wrapper] FAILED\"; touch /work/PIPELINE_FAILED
    fi"
echo "[launch] $CNAME started"
