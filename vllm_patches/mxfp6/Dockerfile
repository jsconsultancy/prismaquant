# Derived image: eugr-nightly + PrismaQuant MXFP6 Tier-1 serving bridge.
# Python-only overlay (COPY + anchor-verified install script); no compilation.
FROM ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest

COPY mxfp6_dequant.py compressed_tensors_w6a16_mxfp6.py \
     compressed_tensors_moe_w6a16_mxfp6.py install.py /opt/mxfp6-patch/

RUN python3 /opt/mxfp6-patch/install.py --verify-import
