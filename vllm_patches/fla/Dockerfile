# Derived image: eugr-nightly + Flash-Linear-Attention (FLA) so the
# PrismaQuant pipeline's qwen3_5 GatedDeltaNet (GDN) forward takes the fast
# Triton path instead of the torch fallback (~1.7x quant-pipeline speedup,
# quality-neutral). The base image logs:
#   "The fast path is not available ... Falling back to torch implementation"
# because `fla` (and causal_conv1d) are absent. transformers gates
#   is_fast_path_available = all((causal_conv1d_fn, causal_conv1d_update,
#                                 chunk_gated_delta_rule, fused_recurrent_gated_delta_rule))
# so we install BOTH FLA (the GDN op kernels — the real win) and
# causal-conv1d (the depthwise conv1d kernel) to fully silence the warning.
#
# Recipe proven on THIS box (GB10, sm_121a, torch 2.11.0+cu130) from the
# ofqwen build:
#   * The PyPI flash-linear-attention 0.5.1 wheel is BROKEN (missing fla/ops).
#     Build from git source (HEAD == 0.5.2) with --no-deps.
#   * FLA needs einops (base image already has it; install --no-deps anyway
#     to be self-contained).
#   * causal-conv1d: nvcc source build (no build isolation), ~10 min.
# Kernels bind at import, so FLA must be present at build time.
FROM ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest AS fla-builder

ENV CUDA_HOME=/usr/local/cuda
ENV PATH=/usr/local/cuda/bin:${PATH}
# GB10 is sm_121a; restrict the causal-conv1d nvcc build to this arch.
ENV CAUSAL_CONV1D_FORCE_BUILD=TRUE
ENV TORCH_CUDA_ARCH_LIST=12.1a

# FLA from source (the PyPI 0.5.1 wheel is missing fla/ops). --no-deps so we
# do not let pip drag in an incompatible torch; einops added explicitly.
RUN git clone --depth 1 https://github.com/fla-org/flash-linear-attention /opt/fla-src \
    && pip wheel --no-deps --no-build-isolation -w /opt/fla-wheels /opt/fla-src \
    && pip wheel --no-deps -w /opt/fla-wheels einops \
    && ls -la /opt/fla-wheels

# causal-conv1d: nvcc build (~10 min). Isolated in the builder stage so a
# flaky/slow build cannot poison the final image layers; the wheel is COPYed
# forward only if it is produced.
RUN pip wheel --no-deps --no-build-isolation -w /opt/cc1d-wheels causal-conv1d 2>&1 | tee /opt/cc1d-build.log \
    && ls -la /opt/cc1d-wheels || (echo "causal-conv1d build FAILED — see log; FLA alone still accelerates GDN" && mkdir -p /opt/cc1d-wheels)

FROM ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest

# FLA + einops wheels (always present).
COPY --from=fla-builder /opt/fla-wheels/ /opt/fla-patch/fla-wheels/
# causal-conv1d wheel(s) — directory may be empty if the build failed.
COPY --from=fla-builder /opt/cc1d-wheels/ /opt/fla-patch/cc1d-wheels/
COPY install.py /opt/fla-patch/

RUN pip install --no-deps /opt/fla-patch/fla-wheels/*.whl \
    && (ls /opt/fla-patch/cc1d-wheels/*.whl >/dev/null 2>&1 \
          && pip install --no-deps /opt/fla-patch/cc1d-wheels/*.whl \
          || echo "NOTE: no causal-conv1d wheel — installing FLA only (GDN op still accelerated)")

# Verify FLA imports and the GDN ops resolve. (is_fast_path_available also
# needs a visible GPU at runtime, so this build-time check only asserts the
# imports — the GDN fast-path run is verified at container runtime.)
RUN python3 /opt/fla-patch/install.py --verify-import
