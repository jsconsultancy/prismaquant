#!/usr/bin/env bash
set -euo pipefail
RUN=qwopus36-mxfp6-p506
SNAP=/hf/hub/models--Jackrong--Qwopus3.6-35B-A3B-v1/snapshots/6950bd2020d3ce7fcb7927c58c1db56c07ac750e
RUN_ROOT=/home/jason/dq-runs/$RUN
CNAME=pq-$RUN
IMAGE=ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest
docker rm -f "$CNAME" >/dev/null 2>&1 || true

docker run -d --gpus all --ipc=host --shm-size=8g --user "$(id -u):$(id -g)" --name "$CNAME" \
  -v /home/jason/prismaquant-fork:/prismaquant \
  -v /home/jason/.cache/huggingface:/hf:ro \
  -v "$RUN_ROOT":/work \
  -v /home/jason/dq-runs/calibration:/calib:ro \
  -e HOME=/work/home -e PYTHONPATH=/prismaquant \
  -e HF_DATASETS_CACHE=/work/hf_datasets -e HF_MODULES_CACHE=/work/hf_modules \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e MODEL_PATH="$SNAP" -e WORK_DIR=/work \
  -e FORMATS=NVFP4,MXFP6_E2M3,MXFP8_E4M3,BF16 \
  -e TARGET_BITS=5.06 \
  -e PARETO_TARGETS=4.9,4.95,5.0,5.06,5.1,5.2,5.25 \
  -e LAYERS_PER_SHARD=auto \
  -e SELECTION_MODE=surrogate \
  -e COST_MODE=production-render-stream \
  -e TARGET_PROFILE=vllm_packed_moe_mxfp6 \
  -e DATASET=/calib/diverse-v1.jsonl \
  -e VISUAL_FORMAT=NVFP4 -e CALIBRATION_MODALITY=text-only -e MTP_FORMAT=BF16 \
  -w /prismaquant --entrypoint bash "$IMAGE" -lc "
    set -uo pipefail
    if /prismaquant/prismaquant/run-pipeline.sh 2>&1 | tee -a /work/logs/pipeline.log; then
      echo \"[wrapper] DONE\"; touch /work/PIPELINE_DONE
    else
      echo \"[wrapper] FAILED\"; touch /work/PIPELINE_FAILED
    fi"
echo "[launch] $CNAME started"
