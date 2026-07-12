#!/usr/bin/env bash
# build-sub4.sh — apply the sub-4 (MXFP2 + BIN1) patch series and build the
# layered vLLM serving-overlay images. STAGED: DO NOT RUN until the shootout
# owning the GPU is DONE (this script does NOT touch the GPU itself, but it
# builds images and should not contend with a live run for disk/CPU/daemon).
#
# What it does, in order:
#   1. Guard: refuse if the shootout is live (same guard as test-sub4.sh).
#   2. Copy the new sub-4 patch files into the prismaquant-fork checkout
#      (vllm_patches/mxfp2 gets the scheme+MoE+install+Dockerfile+README that
#       were missing; vllm_patches/bin1 likewise; tools/dgx_ops/sub4 gets the
#       CPU check). The EXISTING dequant + Triton kernels (authored 2026-06-27)
#       are left as-is.
#   3. Apply the exporter+registry patch (apply_exporter_sub4.py) IN PLACE on
#      the fork's prismaquant/ — idempotent, anchor-verified.
#   4. Snapshot the vLLM source repo (~/KVarN) onto a NEW branch `sub4-p2` so
#      the source-branch discipline holds (the overlays themselves are pure
#      Python copied into the image at build; nothing in KVarN's C++/CUDA
#      changes, so no wheel rebuild — see PLAN.md "build reality").
#   5. Build the two overlay images on top of the existing mxfp6mxfp3 image:
#        dgx-vllm-eugr-nightly-mxfp6mxfp3        (must already exist)
#          -> dgx-vllm-eugr-nightly-mxfp6mxfp3mxfp2   (mxfp2 overlay)
#          -> dgx-vllm-eugr-nightly-mxfp6mxfp3mxfp2bin1 (bin1 overlay)
#      Each Dockerfile runs install.py --verify-import, which fails the build
#      loudly if any anchor drifted.
#
# Arch pin note: the overlays are Triton-only (no -gencode / no AOT wheel). The
# sm_121a arch is pinned at SERVE time via TORCH_CUDA_ARCH_LIST=12.1a /
# FLASHINFER_CUDA_ARCH_LIST=12.1a (the `a` suffix is load-bearing on GB10),
# already set in the base image + serve scripts. If a future sub-4 CUDA kernel
# is added, THAT is where `-gencode arch=compute_121a,code=sm_121a` goes.
set -euo pipefail

FORK="${FORK:-/home/jason/prismaquant-fork}"
KVARN="${KVARN:-/home/jason/KVarN}"
SUB4="${SUB4:-/home/jason/sub4}"
BASE_IMG="dgx-vllm-eugr-nightly-mxfp6mxfp3:latest"
MXFP2_IMG="dgx-vllm-eugr-nightly-mxfp6mxfp3mxfp2:latest"
BIN1_IMG="dgx-vllm-eugr-nightly-mxfp6mxfp3mxfp2bin1:latest"

log() { echo "[build-sub4] $*"; }
die() { echo "[build-sub4] FATAL: $*" >&2; exit 1; }

# --- 0. shootout / GPU-contention guard -------------------------------------
if docker ps --format '{{.Names}}' | grep -Eiq 'pq-|shootout|candidate|vllm-bench'; then
    die "a shootout/candidate/bench container is LIVE — refusing to build. Wait for SHOOTOUT_DONE."
fi
if [ -f "$HOME/shootout/run.log" ] && ! grep -q 'SHOOTOUT_DONE' "$HOME/shootout/run.log" 2>/dev/null; then
    die "~/shootout/run.log lacks SHOOTOUT_DONE — shootout still running. Refusing to build."
fi

# --- 0b. disk floor ---------------------------------------------------------
avail_g=$(df --output=avail -BG "$HOME" | tail -1 | tr -dc '0-9')
[ "${avail_g:-0}" -ge 40 ] || die "disk below 40G floor (${avail_g}G). Free space first."

# --- 0c. base image present -------------------------------------------------
docker image inspect "$BASE_IMG" >/dev/null 2>&1 \
    || die "base image $BASE_IMG missing — build the mxfp6mxfp3 overlay first (serve-mxfp3-3bit.sh chain)."

[ -d "$SUB4" ] || die "$SUB4 not found (expected the sub4 payload dir)"
[ -d "$FORK" ] || die "$FORK not found"

# --- 1/2. copy new patch files into the fork checkout -----------------------
log "copying MXFP2 wiring into $FORK/vllm_patches/mxfp2/"
cp -v "$SUB4"/patches/vllm_patches/mxfp2/compressed_tensors_w2a16_mxfp2.py \
      "$SUB4"/patches/vllm_patches/mxfp2/compressed_tensors_moe_w2a16_mxfp2.py \
      "$SUB4"/patches/vllm_patches/mxfp2/install.py \
      "$SUB4"/patches/vllm_patches/mxfp2/Dockerfile \
      "$SUB4"/patches/vllm_patches/mxfp2/README.md \
      "$FORK/vllm_patches/mxfp2/"

log "copying BIN1 wiring into $FORK/vllm_patches/bin1/"
cp -v "$SUB4"/patches/vllm_patches/bin1/compressed_tensors_w1a16_bin1.py \
      "$SUB4"/patches/vllm_patches/bin1/compressed_tensors_moe_w1a16_bin1.py \
      "$SUB4"/patches/vllm_patches/bin1/install.py \
      "$SUB4"/patches/vllm_patches/bin1/Dockerfile \
      "$SUB4"/patches/vllm_patches/bin1/README.md \
      "$FORK/vllm_patches/bin1/"

log "installing Hadamard rotation hook + CPU check into the fork"
cp -v "$SUB4"/patches/hadamard_rotation.py "$FORK/prismaquant/hadamard_rotation.py"
mkdir -p "$FORK/tools/dgx_ops/sub4"
cp -v "$SUB4"/tools/dgx_ops/sub4/cpu_roundtrip_check.py "$FORK/tools/dgx_ops/sub4/"

# --- 3. apply exporter + registry patch (idempotent) ------------------------
log "applying exporter + registry patch"
python3 "$SUB4"/patches/apply_exporter_sub4.py "$FORK"

# --- 4. source-branch discipline on the vLLM repo ---------------------------
if [ -d "$KVARN/.git" ]; then
    log "creating/refreshing vLLM source branch sub4-p2 in $KVARN"
    git -C "$KVARN" rev-parse --verify sub4-p2 >/dev/null 2>&1 \
        && git -C "$KVARN" checkout sub4-p2 \
        || git -C "$KVARN" checkout -b sub4-p2
    # The overlays do not modify KVarN source; record the branch as the
    # provenance marker for this serving-image family. Commit only if the
    # user later chooses to vendor the overlay into KVarN source proper.
else
    log "WARN: $KVARN is not a git repo — skipping source-branch step "
    log "      (overlays are Python-copied into the image; no source change needed)"
fi

# --- 5. build the two overlay images ----------------------------------------
log "building MXFP2 overlay image $MXFP2_IMG"
docker build -t "$MXFP2_IMG" -f "$FORK/vllm_patches/mxfp2/Dockerfile" "$FORK/vllm_patches/mxfp2/"

log "building BIN1 overlay image $BIN1_IMG"
docker build -t "$BIN1_IMG" -f "$FORK/vllm_patches/bin1/Dockerfile" "$FORK/vllm_patches/bin1/"

log "DONE. Images: $MXFP2_IMG , $BIN1_IMG"
log "next: bash $SUB4/test-sub4.sh   (CPU checks run always; GPU part is guarded)"
