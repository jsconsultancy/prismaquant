# Derived image: eugr-nightly + PrismaQuant MXFP6 serving bridge.
# Tier-1 (load-time dequant) + Tier-2 (Triton inline-dequant, JIT at GPU
# runtime) + Tier-3 (CUTLASS sm_121a grouped W6A8 GEMM, AOT-built below —
# the build stage is the project's only compiled artifact; authorized by
# Jason 2026-06-13).
FROM ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest AS tier3-builder

# Pin CUTLASS to the commit the Tier-3 kernels were validated against.
ARG CUTLASS_SHA=93774d3
RUN git clone --filter=blob:none https://github.com/NVIDIA/cutlass.git /opt/cutlass \
    && cd /opt/cutlass && git checkout ${CUTLASS_SHA}

COPY tier3/tier3_ext.cu tier3/setup_tier3.py /opt/tier3/
RUN cd /opt/tier3 && CUTLASS_DIR=/opt/cutlass python3 setup_tier3.py bdist_wheel \
    && ls dist/

FROM ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest

COPY --from=tier3-builder /opt/tier3/dist/*.whl /opt/mxfp6-patch/
RUN pip install --no-deps /opt/mxfp6-patch/*.whl

COPY mxfp6_dequant.py compressed_tensors_w6a16_mxfp6.py \
     mxfp6_fused_moe_triton.py mxfp6_linear_triton.py mxfp6_tier3_moe.py \
     compressed_tensors_moe_w6a16_mxfp6.py install.py /opt/mxfp6-patch/

RUN python3 /opt/mxfp6-patch/install.py --verify-import
