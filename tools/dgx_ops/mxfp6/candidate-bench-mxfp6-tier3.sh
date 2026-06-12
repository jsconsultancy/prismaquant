#!/bin/bash
# candidate-bench-mxfp6-tier3.sh <hf-dir-name> <served-name> <label> [extra vllm args...]
# Tier-2 variant of candidate-bench-mxfp6.sh: serves with
# PRISMAQUANT_MXFP6_TIER3=1 (packed fp6 experts + Triton inline-dequant
# kernels) and captures residency evidence (host free before/after ready,
# docker stats, vLLM weight-load log lines) before the standard battery
# (tool_test.py 6-case + vllm_bench.py TPS/MTP). OOM-safe: production is
# expected to be stopped already and stays DOWN on exit (per Jason
# 2026-06-12); only the candidate container is cleaned up.
set -u
DIR="$1"; SERVED="$2"; LABEL="$3"; shift 3
EXTRA="$*"
IMG="dgx-vllm-eugr-nightly-mxfp6:tier3"
SNAP=$(ls -d /home/jason/.cache/huggingface/hub/${DIR}/snapshots/*/ 2>/dev/null | head -1)
[ -z "$SNAP" ] && { echo "[cand] no snapshot under $DIR"; exit 1; }
CSNAP="/root/.cache/huggingface/${DIR}/snapshots/$(basename $SNAP)"
LOG=/home/jason/cand-${LABEL}.log
exec > >(tee -a "$LOG") 2>&1

restore_prod() {
  echo "[cand] cleaning candidate (prod intentionally left stopped)..."
  docker rm -f vllm-cand >/dev/null 2>&1
}
trap restore_prod EXIT

echo "[cand] $LABEL start $(date) — model: $CSNAP (TIER3)"
docker stop vllm-server >/dev/null 2>&1; docker rm -f vllm-cand >/dev/null 2>&1
sleep 3; free -g | awk 'NR==2{print "[cand] avail before:",$7"G  used:",$3"G"}'

docker run -d --gpus all --network host --ipc=host --name vllm-cand --restart no \
  -e PRISMAQUANT_MXFP6_TIER3=1 \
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
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    $EXTRA >/dev/null

ready=0
for i in $(seq 1 90); do
  c=$(curl -s --max-time 4 -o /dev/null -w '%{http_code}' http://127.0.0.1:8083/v1/models 2>/dev/null)
  [ "$c" = "200" ] && { echo "[cand] ready ~$((i*10))s"; ready=1; break; }
  docker ps -q --filter name=vllm-cand | grep -q . || { echo "[cand] container DIED:"; docker logs vllm-cand 2>&1 | grep -iE 'error|Traceback|ValueError' | head -12; break; }
  sleep 10
done

if [ "$ready" = "1" ]; then
  echo "[cand] residency evidence:"
  free -g | awk 'NR==2{print "  host after ready: avail",$7"G  used",$3"G"}'
  docker stats --no-stream --format '  docker mem: {{.MemUsage}}' vllm-cand
  docker logs vllm-cand 2>&1 | grep -iE 'model weights take|loading took|available KV cache|GiB' | head -8 | sed 's/^/  /'
  cd /home/jason/bench
  echo "[cand] sanity probe:"
  curl -s --max-time 120 http://127.0.0.1:8083/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2? One word.\"}],\"max_tokens\":20}" \
    | python3 -c 'import sys,json; print("  reply:", json.load(sys.stdin)["choices"][0]["message"]["content"][:60])'
  echo "[cand] tool battery:"
  python3 tool_test.py --base http://127.0.0.1:8083/v1 --model "$SERVED" --out "results/tools_${LABEL}.json" | tail -8
  echo "[cand] throughput bench:"
  python3 vllm_bench.py --base http://127.0.0.1:8083/v1 --model "$SERVED" --label "$LABEL" --out "results/bench_${LABEL}.json" 2>&1 | tail -3
  echo "[cand] tier3 dispatch evidence:"
  docker logs vllm-cand 2>&1 | grep -m2 "TIER3 grouped" || echo "  NO TIER3 DISPATCH OBSERVED"
fi
echo "[cand] $LABEL done $(date)"
