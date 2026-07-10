"""GPU parity checks for the MXFP6 Tier-2 Triton fused-MoE kernels.

Two layers of evidence, both against the Tier-1 reference dequant
(`mxfp6_dequant.dequant_mxfp6`, itself pinned to quark golden vectors):

1. BIT-EXACT kernel dequant: an fp32 identity activation through the GEMM1
   kernel makes C exactly the dequantized B operand (1.0 * b summed with
   zeros is exact), so the in-kernel byte gather + fused-exponent decode is
   compared bit-for-bit, across both fp6 variants, both block configs, an
   uneven K tail, and multi-expert routing.
2. End-to-end `fused_experts_mxfp6` vs a torch emulation of the Tier-1
   serve math (bf16 weights, fp32 accumulation, silu_and_mul, routed-weight
   placement), within GEMM accumulation-order tolerance.

Run inside the DERIVED image with GPUs and the fork at /repo:
  docker run --rm --gpus all -v <fork>:/repo -e PYTHONPATH=/repo \
    -e TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
    dgx-vllm-eugr-nightly-mxfp6:latest \
    python3 /repo/tools/dgx_ops/mxfp6/tier2_gpu_check.py
"""
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, "/repo")

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_dequant import (
    dequant_mxfp6,
)
try:
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_fused_moe_triton import (  # noqa: E501
        fused_experts_mxfp6,
        invoke_fused_moe_mxfp6_kernel,
    )
except ImportError:  # g5 in-tree layout: MoE modules live under compressed_tensors_moe/
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.mxfp6_fused_moe_triton import (  # noqa: E501
        fused_experts_mxfp6,
        invoke_fused_moe_mxfp6_kernel,
    )
from vllm.triton_utils import tl

from prismaquant.export_native_compressed import quantize_dequantize_mxfp6_packed

assert torch.cuda.is_available(), "tier2_gpu_check needs a GPU"
DEV = torch.device("cuda")
VARIANTS = (("MXFP6_E3M2", "fp6_e3m2"), ("MXFP6_E2M3", "fp6_e2m3"))
CONFIGS = (
    {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1},
    {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 1},
)


def part1_bitexact_kernel_dequant():
    E = 2
    for fmt, variant in VARIANTS:
        for K in (256, 160):  # 160: uneven K tail for BLOCK_SIZE_K=64
            N = 96
            torch.manual_seed(101)
            W = torch.randn(E, N, K) * 1.7
            wp, ws = quantize_dequantize_mxfp6_packed(W, fmt)
            wp, ws = wp.to(DEV), ws.to(DEV)
            dq = dequant_mxfp6(wp, ws, variant, torch.float32)  # [E, N, K]
            M = K
            A = torch.eye(K, dtype=torch.float32, device=DEV)
            topk_ids = (torch.arange(M, device=DEV) % E).unsqueeze(1).to(torch.int32)
            topk_w = torch.ones(M, 1, dtype=torch.float32, device=DEV)
            ref = torch.stack([dq[m % E, :, m] for m in range(M)])  # [M, N]
            for config in CONFIGS:
                sorted_ids, expert_ids, n_post_pad = moe_align_block_size(
                    topk_ids, config["BLOCK_SIZE_M"], E, None,
                    ignore_invalid_experts=True,
                )
                C = torch.empty(M, 1, N, dtype=torch.float32, device=DEV)
                invoke_fused_moe_mxfp6_kernel(
                    A, wp, C, ws, topk_w, sorted_ids, expert_ids, n_post_pad,
                    mul_routed_weight=False, top_k=1, config=config,
                    compute_type=tl.float32, variant=variant,
                )
                out = C.squeeze(1)
                if not torch.equal(out, ref):
                    bad = (out != ref).nonzero()
                    raise AssertionError(
                        f"kernel dequant mismatch {fmt} K={K} cfg={config}: "
                        f"{bad.size(0)} cells, first {bad[0].tolist()}"
                    )
                print(f"[part1] {fmt} K={K} BK={config['BLOCK_SIZE_K']}: "
                      f"kernel dequant BIT-EXACT vs reference")


def _ref_moe(x, dq13, dq2, topk_w, topk_ids, on_input):
    """Torch emulation of the Tier-1 serve math (see kernel semantics)."""
    M, K = x.shape
    I2 = dq13.size(1)
    out = torch.zeros(M, K, dtype=torch.float32, device=x.device)
    for m in range(M):
        acc = torch.zeros(K, dtype=torch.float32, device=x.device)
        for j in range(topk_ids.size(1)):
            e = int(topk_ids[m, j])
            w = float(topk_w[m, j])
            h1 = dq13[e].float() @ x[m].float()  # fp32 acc over bf16 values
            if on_input:
                h1 = h1 * w
            h1 = h1.to(torch.bfloat16)
            gate, up = h1[: I2 // 2].float(), h1[I2 // 2:].float()
            act = (F.silu(gate) * up).to(torch.bfloat16)
            h2 = dq2[e].float() @ act.float()
            if not on_input:
                h2 = h2 * w
            acc += h2.to(torch.bfloat16).float()
        out[m] = acc
    return out


def part2_fused_experts_vs_tier1_reference():
    E, H, I = 8, 256, 96
    torch.manual_seed(202)
    W13 = torch.randn(E, 2 * I, H) * 0.6
    W2 = torch.randn(E, H, I) * 0.6
    for fmt, variant in VARIANTS:
        wp13, ws13 = quantize_dequantize_mxfp6_packed(W13, fmt)
        wp2, ws2 = quantize_dequantize_mxfp6_packed(W2, fmt)
        wp13, ws13, wp2, ws2 = (t.to(DEV) for t in (wp13, ws13, wp2, ws2))
        dq13 = dequant_mxfp6(wp13, ws13, variant, torch.bfloat16)
        dq2 = dequant_mxfp6(wp2, ws2, variant, torch.bfloat16)
        for M in (1, 33, 200):
            for top_k in (1, 4):
                for on_input in (False, True):
                    torch.manual_seed(M * 10 + top_k)
                    x = (torch.randn(M, H) * 0.5).to(torch.bfloat16).to(DEV)
                    logits = torch.randn(M, E, device=DEV)
                    topk_w, topk_ids = torch.topk(logits, top_k, dim=1)
                    topk_w = torch.softmax(topk_w, dim=1).float()
                    topk_ids = topk_ids.to(torch.int32)
                    got = fused_experts_mxfp6(
                        x, wp13, wp2, ws13, ws2, topk_w, topk_ids,
                        variant=variant, activation="silu",
                        apply_router_weight_on_input=on_input,
                    ).float()
                    ref = _ref_moe(x, dq13, dq2, topk_w, topk_ids, on_input)
                    rel = (got - ref).norm() / ref.norm().clamp_min(1e-6)
                    if not rel <= 2e-2:
                        raise AssertionError(
                            f"E2E mismatch {fmt} M={M} top_k={top_k} "
                            f"on_input={on_input}: relL2={rel:.3e}"
                        )
                    print(f"[part2] {fmt} M={M} top_k={top_k} "
                          f"on_input={int(on_input)}: relL2={rel:.2e} OK")


def part3_codes8_matches_packed():
    # codes8 (one byte/code) must produce BIT-IDENTICAL output to the packed
    # gather path: same codes, same decode, same accumulation order — only
    # the B-operand memory layout differs.
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_dequant import (  # noqa: E501
        repack_fp6_to_codes,
    )
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_fused_moe_triton import (  # noqa: E501
            fused_experts_mxfp6,
        )
    except ImportError:  # g5 in-tree layout: MoE modules live under compressed_tensors_moe/
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.mxfp6_fused_moe_triton import (  # noqa: E501
            fused_experts_mxfp6,
        )
    E, H, I = 8, 256, 96
    torch.manual_seed(303)
    W13 = torch.randn(E, 2 * I, H) * 0.6
    W2 = torch.randn(E, H, I) * 0.6
    for fmt, variant in VARIANTS:
        wp13, ws13 = quantize_dequantize_mxfp6_packed(W13, fmt)
        wp2, ws2 = quantize_dequantize_mxfp6_packed(W2, fmt)
        wp13, ws13, wp2, ws2 = (t.to(DEV) for t in (wp13, ws13, wp2, ws2))
        c13 = repack_fp6_to_codes(wp13)
        c2 = repack_fp6_to_codes(wp2)
        for M in (1, 8, 64, 512):
            for top_k in (1, 4):
                torch.manual_seed(M * 7 + top_k)
                x = (torch.randn(M, H) * 0.5).to(torch.bfloat16).to(DEV)
                logits = torch.randn(M, E, device=DEV)
                tw, ti = torch.topk(logits, top_k, dim=1)
                tw = torch.softmax(tw, dim=1).float()
                ti = ti.to(torch.int32)
                packed_out = fused_experts_mxfp6(
                    x, wp13, wp2, ws13, ws2, tw, ti, variant=variant)
                codes_out = fused_experts_mxfp6(
                    x, c13, c2, ws13, ws2, tw, ti, variant=variant)
                if not torch.equal(packed_out, codes_out):
                    rel = (packed_out.float() - codes_out.float()).norm() / \
                        packed_out.float().norm().clamp_min(1e-6)
                    raise AssertionError(
                        f"codes8 != packed {fmt} M={M} top_k={top_k}: "
                        f"relL2={rel:.2e}")
        print(f"[part3] {fmt}: codes8 BIT-IDENTICAL to packed across M/top_k")

        # Kernel-level speedup (real 35B w13/w2 shapes via the H/I above is
        # small; use a representative larger expert to show the load win).
        Eb, Hb, Ib = 8, 2048, 512
        torch.manual_seed(99)
        wp13b, ws13b = quantize_dequantize_mxfp6_packed(
            torch.randn(Eb, 2 * Ib, Hb) * 0.5, fmt)
        wp2b, ws2b = quantize_dequantize_mxfp6_packed(
            torch.randn(Eb, Hb, Ib) * 0.5, fmt)
        wp13b, ws13b, wp2b, ws2b = (t.to(DEV) for t in (wp13b, ws13b, wp2b, ws2b))
        c13b, c2b = repack_fp6_to_codes(wp13b), repack_fp6_to_codes(wp2b)
        for M in (1, 8, 64):
            x = (torch.randn(M, Hb) * 0.5).to(torch.bfloat16).to(DEV)
            tw, ti = torch.topk(torch.randn(M, Eb, device=DEV), 8, dim=1)
            tw, ti = torch.softmax(tw, 1).float(), ti.to(torch.int32)

            def timed(w13, w2):
                for _ in range(5):
                    fused_experts_mxfp6(x, w13, w2, ws13b, ws2b, tw, ti, variant=variant)
                torch.cuda.synchronize()
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(30):
                    fused_experts_mxfp6(x, w13, w2, ws13b, ws2b, tw, ti, variant=variant)
                e.record(); torch.cuda.synchronize()
                return s.elapsed_time(e) / 30
            tp = timed(wp13b, wp2b)
            tc = timed(c13b, c2b)
            print(f"[part3]   {fmt} M={M:>3}: packed {tp*1e3:7.1f}us  "
                  f"codes8 {tc*1e3:7.1f}us  speedup {tp/tc:.2f}x")


part1_bitexact_kernel_dequant()
part2_fused_experts_vs_tier1_reference()
part3_codes8_matches_packed()
print("TIER2_GPU_CHECK_OK")
