# BIN1 serving overlay — adds the 1-bit (BitNet-b1 sign / bin1) compressed-tensors
# scheme + Tier-2-style Triton MoE kernel ON TOP of the MXFP6+MXFP3+MXFP2 image
# (so a model can mix every sub-4 tier + NVFP4). Triton-only — no AOT wheel.
FROM dgx-vllm-eugr-nightly-mxfp6mxfp3mxfp2:latest
COPY bin1_dequant.py compressed_tensors_w1a16_bin1.py \
     bin1_fused_moe_triton.py bin1_linear_triton.py \
     compressed_tensors_moe_w1a16_bin1.py install.py /opt/bin1-patch/
RUN python3 /opt/bin1-patch/install.py --verify-import
