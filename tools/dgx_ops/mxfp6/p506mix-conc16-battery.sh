#!/bin/bash
# p506mix-conc16-battery.sh — extended battery for the report: serves the
# p506mix artifact twice in the tier3 image (PRISMAQUANT_MXFP6_TIER3=1, then
# Tier-2 only) and runs the 6-case tool battery + TPS at concurrency
# 1,2,4,8,16 each (vllm_bench16.py). Bench flags match all prior four-way
# rows (gpu-util 0.7, max-num-seqs 32, kv fp8, MTP k=3). Production stays
# down throughout; vllm-cand is cleaned on exit.
set -u
DIR="models--Jackrong--Qwopus3.6-35B-A3B-v1-PrismaQuant-5.06bit-MXFP6mix-vllm"
SERVED="qwopus-p506mix"
IMG="dgx-vllm-eugr-nightly-mxfp6:tier3"
SNAP=$(ls -d /home/jason/.cache/huggingface/hub/${DIR}/snapshots/*/ | head -1)
CSNAP="/root/.cache/huggingface/${DIR}/snapshots/$(basename $SNAP)"
LOG=/home/jason/cand-conc16-p506mix.log
exec > >(tee -a "$LOG") 2>&1

cleanup() { echo "[c16] cleaning candidate (prod stays down until the prod-update step)"; docker rm -f vllm-cand >/dev/null 2>&1; }
trap cleanup EXIT

run_phase() {
  MODE="$1"; ENVFLAG="$2"
  echo "[c16] === phase $MODE start $(date)"
  docker stop vllm-server >/dev/null 2>&1; docker rm -f vllm-cand >/dev/null 2>&1
  sleep 3
  docker run -d --gpus all --network host --ipc=host --name vllm-cand --restart no \
    -e "$ENVFLAG" \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 \
    -e TORCH_CUDA_ARCH_LIST=12.1a \
    -e FLASHINFER_CUDA_ARCH_LIST=12.1a \
    -e FLASHINFER_DISABLE_VERSION_CHECK=1 \
    -e TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
    -e TIKTOKEN_ENCODINGS_BASE=/workspace/vllm/tiktoken_encodings \
    -v /home/jason/.cache/huggingface/hub:/root/.cache/huggingface \
    "$IMG" \
    vllm serve "$CSNAP" \
      --host 0.0.0.0 --port 8083 \
      --served-model-name "$SERVED" \
      --gpu-memory-utilization 0.7 \
      --max-num-seqs 32 --max-num-batched-tokens 16384 \
      --trust-remote-code \
      --enable-prefix-caching --enable-chunked-prefill \
      --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
      --default-chat-template-kwargs '{"enable_thinking": false}' \
      --speculative-config '{"method":"mtp","num_speculative_tokens":3}' >/dev/null

  ready=0
  for i in $(seq 1 90); do
    c=$(curl -s --max-time 4 -o /dev/null -w '%{http_code}' http://127.0.0.1:8083/v1/models 2>/dev/null)
    [ "$c" = "200" ] && { echo "[c16] $MODE ready ~$((i*10))s"; ready=1; break; }
    docker ps -q --filter name=vllm-cand | grep -q . || { echo "[c16] $MODE container DIED:"; docker logs vllm-cand 2>&1 | grep -iE 'error|Traceback' | head -8; return 1; }
    sleep 10
  done
  [ "$ready" = "1" ] || { echo "[c16] $MODE not ready"; return 1; }

  cd /home/jason/bench
  echo "[c16] $MODE tool battery:"
  python3 tool_test.py --base http://127.0.0.1:8083/v1 --model "$SERVED" --out "results/tools_c16-${MODE}.json" | tail -8
  echo "[c16] $MODE TPS ladder 1,2,4,8,16:"
  python3 vllm_bench16.py --base http://127.0.0.1:8083/v1 --model "$SERVED" --label "c16-${MODE}" --out "results/bench_c16-${MODE}.json" 2>&1 | tail -3
  echo "[c16] $MODE dispatch evidence:"
  docker logs vllm-cand 2>&1 | grep -m2 "TIER3 grouped" || echo "  (no tier3 dispatch — expected for tier2 phase)"
  echo "[c16] === phase $MODE done $(date)"
}

run_phase tier3 PRISMAQUANT_MXFP6_TIER3=1
run_phase tier2 PRISMAQUANT_MXFP6_TIER2=1
echo "[c16] ALL DONE $(date)"
