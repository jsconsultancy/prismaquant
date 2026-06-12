# Derived image: eugr-nightly + PrismaQuant MXFP6 serving bridge
# (Tier-1 load-time dequant + Tier-2 Triton inline-dequant kernels).
# Python-only overlay (COPY + anchor-verified install script); no compilation
# at build time — Triton kernels JIT at GPU runtime.
FROM ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest

COPY mxfp6_dequant.py compressed_tensors_w6a16_mxfp6.py \
     mxfp6_fused_moe_triton.py \
     compressed_tensors_moe_w6a16_mxfp6.py install.py /opt/mxfp6-patch/

RUN python3 /opt/mxfp6-patch/install.py --verify-import
