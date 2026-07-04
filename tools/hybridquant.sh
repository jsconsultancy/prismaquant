#!/usr/bin/env bash
# hybridquant.sh <MODEL> <RUN_NAME> [CALIB] [RECIPE]
#
# Generic HybridQuant driver — the parameterized successor of the June
# 1-quantize-modelopt.sh that produced production Qwen3.6-35B-A3B-HybridQuant-
# NVFP4 (teb 91/92/91, 92 tok/s, ~21 GiB). Full formula + validation gates:
#   D:\Dev-Python Scripts\PrismaQuant\docs\hybridquant-winning-formula.md
#   (skill: quantizing-with-modelopt-hybridquant)
#
#   MODEL     hub dir name (models--Org--Name) OR absolute snapshot path
#   RUN_NAME  output tag, e.g. agentworld-mse-opencode
#   CALIB     container path, default /work/calibration/opencode-v1.jsonl
#   RECIPE    default huggingface/qwen3_5_moe/ptq/w4a16_nvfp4_mse-fp8_attn-kv_fp8_cast
#             (model_type MUST match the recipe family — check config.json first)
# Env: CALIB_SIZE (256) CALIB_SEQ (512)
#
# Stops prod; arms an INDEPENDENT deadman AFTER the quant container exists;
# markers ~/quant-<RUN_NAME>.DONE/.FAIL; log ~/quant-<RUN_NAME>.log;
# output ~/dq-runs/quant-<RUN_NAME> + hub hardlink models--local--<RUN_NAME>.
set -uo pipefail

MODEL="${1:?MODEL (hub dir name or snapshot path)}"
RUN_NAME="${2:?RUN_NAME}"
CALIB="${3:-/work/calibration/opencode-v1.jsonl}"
RECIPE="${4:-huggingface/qwen3_5_moe/ptq/w4a16_nvfp4_mse-fp8_attn-kv_fp8_cast}"
CALIB_SIZE="${CALIB_SIZE:-256}"
CALIB_SEQ="${CALIB_SEQ:-512}"
IMG=ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest
OUT_HOST=/home/jason/dq-runs/quant-$RUN_NAME
OUT_C=/work/quant-$RUN_NAME
HUBDIR=/home/jason/.cache/huggingface/hub/models--local--$RUN_NAME/snapshots/main
LOG=/home/jason/quant-$RUN_NAME.log
DONE=/home/jason/quant-$RUN_NAME.DONE; FAIL=/home/jason/quant-$RUN_NAME.FAIL
CTR=pq-$RUN_NAME
rm -f "$DONE" "$FAIL"
exec > >(tee -a "$LOG") 2>&1
echo "================ HYBRIDQUANT [$RUN_NAME] model=$MODEL recipe=$RECIPE calib=$CALIB ${CALIB_SIZE}x${CALIB_SEQ} $(date) ================"

# Resolve MODEL -> container snapshot path (hub mounted at /root/.cache/huggingface)
if [ -d "$MODEL" ]; then
  SNAP_HOST="$MODEL"
else
  SNAP_HOST=$(ls -d /home/jason/.cache/huggingface/hub/$MODEL/snapshots/*/ 2>/dev/null | head -1)
fi
[ -n "${SNAP_HOST:-}" ] && [ -f "$SNAP_HOST/config.json" ] || { echo "[hq] cannot resolve $MODEL to a snapshot with config.json"; echo FAIL > "$FAIL"; exit 1; }
SNAP="/root/.cache/huggingface/${SNAP_HOST#/home/jason/.cache/huggingface/hub/}"
echo "[hq] snapshot: $SNAP_HOST"

# Guards: no other GPU job; enough disk for the export (~1/3 of source)
for c in vllm-cand vllm-bench; do
  [ "$(docker inspect $c --format '{{.State.Status}}' 2>/dev/null)" = "running" ] && { echo "[hq] $c is running — refusing to start"; echo FAIL > "$FAIL"; exit 1; }
done
docker ps --format '{{.Names}}' | grep -q '^pq-' && { echo "[hq] another pq-* quant container is running — refusing"; echo FAIL > "$FAIL"; exit 1; }
SRC_G=$(du -s --block-size=1G -L "$SNAP_HOST" | cut -f1)
FREE_G=$(df --output=avail --block-size=1G /home/jason | tail -1 | tr -d ' ')
NEED_G=$(( SRC_G / 2 + 10 ))
[ "$FREE_G" -lt "$NEED_G" ] && { echo "[hq] disk gate: need ~${NEED_G}G free (src ${SRC_G}G), have ${FREE_G}G"; echo FAIL > "$FAIL"; exit 1; }
echo "[hq] disk ok: ${FREE_G}G free (need ~${NEED_G}G)"

restore_prod(){ echo "[restore] vllm-server"; docker update --restart unless-stopped vllm-server >/dev/null 2>&1; docker start vllm-server >/dev/null 2>&1; }
trap restore_prod EXIT

docker update --restart no vllm-server >/dev/null 2>&1; docker stop vllm-server >/dev/null 2>&1
sleep 5; free -g | awk 'NR==2{print "[mem] avail:",$7"G"}'
mkdir -p "$OUT_HOST"; docker rm -f "$CTR" >/dev/null 2>&1

docker run -d --gpus all --network host --ipc=host --name "$CTR" \
  -e HF_HUB_OFFLINE=1 -e TORCH_CUDA_ARCH_LIST=12.1a -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e PYTHONPATH=/opt/Model-Optimizer -e MODELOPT_FORCE_GPU0_GIB=110 \
  -e SNAP="$SNAP" -e RECIPE="$RECIPE" -e CALIB="$CALIB" -e OUT_C="$OUT_C" \
  -e CALIB_SIZE="$CALIB_SIZE" -e CALIB_SEQ="$CALIB_SEQ" \
  -v /home/jason/.cache/huggingface/hub:/root/.cache/huggingface \
  -v /home/jason/dq-runs:/work \
  -v /home/jason/Model-Optimizer:/opt/Model-Optimizer \
  --entrypoint bash "$IMG" -c '
    set -e
    echo "[ctr] pip install -e modelopt git-main + accelerate"
    pip install -q -e /opt/Model-Optimizer accelerate 2>&1 | tail -3
    python3 -c "import modelopt,transformers;print(\"[ctr] modelopt\",modelopt.__version__,\"transformers\",transformers.__version__)"
    python3 -c "from modelopt.recipe import load_recipe; load_recipe(\"$RECIPE\"); print(\"[ctr] recipe OK\")"
    cd /opt/Model-Optimizer/examples/llm_ptq
    python3 hf_ptq.py \
      --pyt_ckpt_path "$SNAP" \
      --recipe "$RECIPE" \
      --dataset "$CALIB" \
      --calib_size "$CALIB_SIZE" --calib_seq "$CALIB_SEQ" --batch_size 1 \
      --trust_remote_code --skip_generate \
      --export_path "$OUT_C"
    echo "[ctr] export done"
  '

# Deadman AFTER the container exists (July lesson: arming before -> instant fire -> prod restart under quant -> OOM)
setsid bash -c "docker wait $CTR >/dev/null 2>&1; docker update --restart unless-stopped vllm-server >/dev/null 2>&1; docker start vllm-server >/dev/null 2>&1" >/home/jason/deadman-$RUN_NAME.log 2>&1 </dev/null &
echo "[deadman] armed (pid $!)"

docker wait "$CTR"
rc=$(docker inspect -f '{{.State.ExitCode}}' "$CTR" 2>/dev/null || echo 99)
echo "[quant] container exit rc=$rc"
docker logs --tail 40 "$CTR" 2>&1 | sed 's/^/[ctrlog] /'

if [ "$rc" = "0" ] && [ -f "$OUT_HOST/config.json" ]; then
  du -shL "$OUT_HOST" 2>/dev/null
  # Container writes as root; fs.protected_hardlinks blocks cp -al on
  # root-owned files (burned 2026-07-04 on the AgentWorld run).
  sudo chown -R jason:jason "$OUT_HOST" 2>/dev/null || true
  # Post-export gate (gaps A4+A6): format histogram + active-bytes ceiling.
  # Catches silent export drift and under-quantized always-active placement
  # BEFORE any serve/bench time is spent.
  if ! python3 /home/jason/bench/verify_export.py "$OUT_HOST" ${VERIFY_REF:+--ref "$VERIFY_REF"}; then
    echo "FAIL verify_export" > "$FAIL"
    echo "[quant] export FAILED the verify gate — not placing hub link"
    exit 1
  fi
  rm -rf "$HUBDIR"; mkdir -p "$HUBDIR"; cp -al "$OUT_HOST"/. "$HUBDIR"/ && echo "[place] -> $HUBDIR"
  python3 /home/jason/bench/active_bytes.py "$OUT_HOST" "$OUT_HOST" 2>/dev/null | head -12 || true
  echo DONE > "$DONE"; echo "[quant] OK -> $OUT_HOST"
else
  echo "FAIL rc=$rc" > "$FAIL"
  echo "[quant] FAILED — inspect: docker logs $CTR / $LOG"
fi
echo "================ HYBRIDQUANT [$RUN_NAME] END $(date) ================"
