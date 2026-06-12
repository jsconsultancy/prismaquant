#!/bin/bash
# launch-prod-p506mix.sh — PRODUCTION cutover (2026-06-13, per Jason):
# vllm-server now serves the p506mix artifact (NVFP4 x168 + MXFP6_E2M3 x22 +
# BF16 x2, 4.981 bpp) from the tier3 image with the full MXFP6 kernel stack
# (PRISMAQUANT_MXFP6_TIER3=1: native W6A8 grouped GEMM on prefill chunks
# > 2048 tokens, bit-exact Tier-2 Triton W6A16 for decode/CUDA-graphs).
#
# Flags mirror the previous production container (port 8082, max-num-seqs
# 128, max-model-len 262144, kv fp8, flashinfer, MTP k=3) with three
# deliberate changes: the new model/image/env, --restart unless-stopped
# (old prod was "no"; scripts used `docker start vllm-server`), and the old
# served-model-name kept as an ALIAS so litellm/open-webui routing keeps
# working alongside the new canonical name.
set -u
DIR="models--Jackrong--Qwopus3.6-35B-A3B-v1-PrismaQuant-5.06bit-MXFP6mix-vllm"
SNAP=$(ls -d /home/jason/.cache/huggingface/hub/${DIR}/snapshots/*/ | head -1)
CSNAP="/root/.cache/huggingface/${DIR}/snapshots/$(basename $SNAP)"
IMG="dgx-vllm-eugr-nightly-mxfp6:tier3"

docker rm -f vllm-server >/dev/null 2>&1
docker run -d --gpus all --network host --ipc=host --name vllm-server --restart unless-stopped \
  -e PRISMAQUANT_MXFP6_TIER3=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 \
  -e TORCH_CUDA_ARCH_LIST=12.1a \
  -e FLASHINFER_CUDA_ARCH_LIST=12.1a \
  -e FLASHINFER_DISABLE_VERSION_CHECK=1 \
  -e TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
  -e TIKTOKEN_ENCODINGS_BASE=/workspace/vllm/tiktoken_encodings \
  -v /home/jason/.cache/huggingface/hub:/root/.cache/huggingface \
  "$IMG" \
  vllm serve "$CSNAP" \
    --host 0.0.0.0 --port 8082 \
    --served-model-name \
      JasonW2025/Qwopus3.6-35B-A3B-v1-PrismaQuant-5.06bit-MXFP6mix-vllm \
      cyburn/Qwen3.6-35B-A3B-PrismaQuant-4.9bit-vllm \
    --dtype bfloat16 --gpu-memory-utilization 0.7 --max-model-len 262144 \
    --max-num-seqs 128 --max-num-batched-tokens 16384 \
    --trust-remote-code \
    --attention-backend flashinfer \
    --enable-prefix-caching --enable-chunked-prefill \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --quantization compressed-tensors --kv-cache-dtype fp8 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
echo "vllm-server launching: p506mix + tier3 stack on :8082"
for i in $(seq 1 90); do
  c=$(curl -s --max-time 4 -o /dev/null -w '%{http_code}' http://127.0.0.1:8082/v1/models 2>/dev/null)
  [ "$c" = "200" ] && { echo "PROD READY ~$((i*10))s"; exit 0; }
  docker ps -q --filter name=vllm-server | grep -q . || { echo "PROD DIED:"; docker logs vllm-server 2>&1 | grep -iE 'error|Traceback' | head -8; exit 1; }
  sleep 10
done
echo "WARN: prod not ready after 15min"
exit 1
