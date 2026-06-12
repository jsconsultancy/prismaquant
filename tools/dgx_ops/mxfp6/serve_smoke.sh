#!/usr/bin/env bash
# MXFP6 Tier-1 serve smoke: load exported artifact in the derived image on
# :8083 (coexists with prod; small model, low gpu-mem-util), then greedy
# decode + short throughput probe.
set -euo pipefail
EXPORT_DIR=/home/jason/dq-runs/mxfp6smoke08b/exported
CNAME=pq-mxfp6serve
docker rm -f $CNAME >/dev/null 2>&1 || true
docker run -d --gpus all --ipc=host --shm-size=4g --name $CNAME \
  -p 8083:8000 \
  -v "$EXPORT_DIR":/model:ro \
  --entrypoint bash dgx-vllm-eugr-nightly-mxfp6:latest -lc "
    vllm serve /model --served-model-name mxfp6-smoke \
      --quantization compressed-tensors \
      --gpu-memory-utilization 0.08 \
      --max-model-len 4096 --max-num-seqs 8 \
      --host 0.0.0.0 --port 8000 2>&1"
echo "[serve] $CNAME starting on :8083"
