# MXFP2 serving overlay — adds the 2-bit (fp2_e1m1 / p2_uint4) compressed-tensors
# scheme + Tier-2-style Triton MoE kernel ON TOP of the MXFP6+MXFP3 image (so a
# model can mix MXFP6 + MXFP3 + MXFP2 + NVFP4). Triton-only — no AOT wheel needed.
FROM dgx-vllm-eugr-nightly-mxfp6mxfp3:latest
COPY mxfp2_dequant.py compressed_tensors_w2a16_mxfp2.py \
     mxfp2_fused_moe_triton.py mxfp2_linear_triton.py \
     compressed_tensors_moe_w2a16_mxfp2.py install.py /opt/mxfp2-patch/
RUN python3 /opt/mxfp2-patch/install.py --verify-import
