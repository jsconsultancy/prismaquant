# MXFP3 serving overlay — adds the 3-bit (fp3_e2m0 / p3_uint4) compressed-tensors
# scheme + Tier-2-style Triton MoE kernel ON TOP of the MXFP6 image (so a model
# can mix MXFP6 + MXFP3 + NVFP4). Triton-only — no AOT wheel needed.
FROM dgx-vllm-eugr-nightly-mxfp6:latest
COPY mxfp3_dequant.py compressed_tensors_w3a16_mxfp3.py \
     mxfp3_fused_moe_triton.py mxfp3_linear_triton.py \
     compressed_tensors_moe_w3a16_mxfp3.py install.py /opt/mxfp3-patch/
RUN python3 /opt/mxfp3-patch/install.py --verify-import
