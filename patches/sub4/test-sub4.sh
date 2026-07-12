#!/usr/bin/env bash
# test-sub4.sh — sub-4 (MXFP2 + BIN1) validation. STAGED: fire after the
# shootout frees the GPU. The CPU part ALWAYS runs (boundary-safe). The GPU
# part is GUARDED and refuses if any pq-*/shootout/candidate/bench container is
# live OR ~/shootout/run.log lacks SHOOTOUT_DONE.
#
# CPU (always):
#   - pack/unpack roundtrip + byte-layout + dequant twin, for MXFP2 and BIN1
#   - exporter-codec-bytes == registry-RTN (served == render-measured), incl.
#     scales, effective-bpp accounting (2.25 / 1.5), INT2 control present
#
# GPU (guarded, needs the sub-4 overlay image built by build-sub4.sh):
#   - kernel correctness vs the fp16/bf16 dequant reference (rel-L2 < 5e-2) via
#     the existing gpu_test_mxfp2.py / gpu_test_bin1.py (dense Linear + MoE,
#     M=1 and M=128)
#   - µbench at the M1 expert shapes [gate_up K4096->N2048, down K1024->N4096,
#     m in {1,2,4,8,16}] for MXFP2 vs BIN1 vs MXFP3 vs INT4: reports GB/s, us,
#     and effective bpp incl. metadata. NO pass/fail spin — reports the curve
#     (the reframed customer gate lives in PLAN.md, judged from this output).
set -euo pipefail

SUB4="${SUB4:-/home/jason/sub4}"
FORK="${FORK:-/home/jason/prismaquant-fork}"
MXFP2_IMG="${MXFP2_IMG:-dgx-vllm-eugr-nightly-mxfp6mxfp3mxfp2:latest}"
BIN1_IMG="${BIN1_IMG:-dgx-vllm-eugr-nightly-mxfp6mxfp3mxfp2bin1:latest}"

log() { echo "[test-sub4] $*"; }
die() { echo "[test-sub4] FATAL: $*" >&2; exit 1; }

# --- CPU part (always) ------------------------------------------------------
log "CPU roundtrip + served==measured check (boundary-safe, no GPU)"
cd "$FORK" && PYTHONPATH="$FORK" python3 "$FORK/tools/dgx_ops/sub4/cpu_roundtrip_check.py"

# --- GPU guard --------------------------------------------------------------
if docker ps --format '{{.Names}}' | grep -Eiq 'pq-|shootout|candidate|vllm-bench'; then
    log "GPU part SKIPPED: a pq-/shootout/candidate/bench container is LIVE."
    log "CPU checks passed. Re-run after SHOOTOUT_DONE for the GPU part."
    exit 0
fi
if [ -f "$HOME/shootout/run.log" ] && ! grep -q 'SHOOTOUT_DONE' "$HOME/shootout/run.log" 2>/dev/null; then
    log "GPU part SKIPPED: ~/shootout/run.log lacks SHOOTOUT_DONE."
    log "CPU checks passed. Re-run after the shootout finishes."
    exit 0
fi

# From here the GPU is ours to use.
docker image inspect "$MXFP2_IMG" >/dev/null 2>&1 || die "image $MXFP2_IMG missing — run build-sub4.sh"
docker image inspect "$BIN1_IMG"  >/dev/null 2>&1 || die "image $BIN1_IMG missing — run build-sub4.sh"

# --- GPU correctness: MXFP2 -------------------------------------------------
log "GPU kernel correctness — MXFP2 (dense Linear + MoE, M=1/128)"
docker run --rm --gpus all --ipc=host \
  -e TORCH_CUDA_ARCH_LIST=12.1a -e TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
  -v "$FORK/vllm_patches/mxfp2":/m2 -v "$FORK/tools/dgx_ops/mxfp2":/t2 \
  "$MXFP2_IMG" bash -lc 'cp /m2/mxfp2_dequant.py /m2/mxfp2_linear_triton.py /m2/mxfp2_fused_moe_triton.py /t2/ 2>/dev/null; python3 /t2/gpu_test_mxfp2.py'

# --- GPU correctness: BIN1 --------------------------------------------------
log "GPU kernel correctness — BIN1 (dense Linear + MoE, M=1/128)"
docker run --rm --gpus all --ipc=host \
  -e TORCH_CUDA_ARCH_LIST=12.1a -e TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
  -v "$FORK/vllm_patches/bin1":/mb -v "$FORK/tools/dgx_ops/bin1":/tb \
  "$BIN1_IMG" bash -lc 'cp /mb/bin1_dequant.py /mb/bin1_linear_triton.py /mb/bin1_fused_moe_triton.py /tb/ 2>/dev/null; python3 /tb/gpu_test_bin1.py'

# --- µbench at the M1 expert shapes vs mxfp3 + int4 -------------------------
log "µbench: MXFP2 vs BIN1 vs MXFP3 vs INT4 at M1 expert shapes, m in {1,2,4,8,16}"
docker run --rm --gpus all --ipc=host \
  -e TORCH_CUDA_ARCH_LIST=12.1a -e TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
  -v "$FORK":/fork -v "$SUB4":/sub4 \
  "$BIN1_IMG" bash -lc 'python3 /sub4/ubench_sub4.py'

log "DONE. Read the µbench curve against the PLAN.md customer gate (quality>REAP, "
log "speed-curve, GB-saved-per-demoted-expert-fraction). No pass/fail here."
