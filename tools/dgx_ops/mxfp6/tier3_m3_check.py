"""M3 check: fused_experts_mxfp6_tier3 end-to-end vs torch references.

Runs the full Tier-3 MoE forward (routing -> permute -> mxfp8 quant ->
grouped GEMM -> silu_and_mul -> quant -> grouped GEMM -> weighted
unpermute) and pins it against a vectorized torch emulation of the same
W6A8 math (tight tolerance), and reports drift vs the Tier-2 W6A16 path
(informational — the serve battery is the quality gate).

Run inside the DERIVED image with GPUs, fork at /repo, CUTLASS +
tier3-build cache at /work:
  docker run --rm --gpus all -v /home/jason/dq-runs/mxfp6:/work \
    -v /home/jason/dq-runs/mxfp6/repo-tier2:/repo -e PYTHONPATH=/repo \
    dgx-vllm-eugr-nightly-mxfp6:latest \
    bash -c "python3 /repo/vllm_patches/mxfp6/install.py >/dev/null && \
             python3 /repo/tools/dgx_ops/mxfp6/tier3_m3_check.py"
"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/repo")

from torch.utils.cpp_extension import load

print("[m3] loading tier3_ext (cached build) ...")
ext = load(
    name="prismaquant_mxfp6_tier3",
    sources=["/repo/vllm_patches/mxfp6/tier3/tier3_ext.cu"],
    extra_cuda_cflags=[
        "-gencode=arch=compute_121a,code=sm_121a",
        "--expt-relaxed-constexpr", "-O2", "-std=c++17",
    ],
    extra_include_paths=[
        "/work/cutlass/include", "/work/cutlass/tools/util/include",
    ],
    build_directory="/work/tier3-build",
    verbose=False,
)
sys.modules["prismaquant_mxfp6_tier3"] = ext

from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_dequant import (  # noqa: E501
    dequant_mxfp6,
)
try:
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_tier3_moe import (  # noqa: E501
        fused_experts_mxfp6_tier3,
    )
except ImportError:  # g5 in-tree layout: MoE modules live under compressed_tensors_moe/
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.mxfp6_tier3_moe import (  # noqa: E501
        fused_experts_mxfp6_tier3,
    )
try:
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_fused_moe_triton import (  # noqa: E501
        fused_experts_mxfp6,
    )
except ImportError:  # g5 in-tree layout: MoE modules live under compressed_tensors_moe/
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.mxfp6_fused_moe_triton import (  # noqa: E501
        fused_experts_mxfp6,
    )
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from prismaquant.export_native_compressed import quantize_dequantize_mxfp6_packed

assert torch.cuda.is_available()
DEV = torch.device("cuda")


def mxdq(x_bf16):
    q, sf = mxfp8_e4m3_quantize(x_bf16, is_sf_swizzled_layout=False)
    return q.to(torch.float32) * torch.exp2(
        sf.to(torch.float32) - 127.0
    ).repeat_interleave(32, dim=-1)


def ref_w6a8_moe(x, dq13, dq2, topk_w, topk_ids, on_input):
    M, K = x.shape
    E = dq13.size(0)
    inter = dq2.size(2)
    flat_e = topk_ids.reshape(-1).to(torch.int64)
    flat_w = topk_w.reshape(-1).to(torch.float32)
    src = torch.arange(M, device=DEV).repeat_interleave(topk_ids.size(1))
    a1 = mxdq(x[src])
    out = torch.zeros(M, K, dtype=torch.float32, device=DEV)
    for e in range(E):
        mask = flat_e == e
        if not mask.any():
            continue
        h1 = (a1[mask] @ dq13[e].float().T).to(torch.bfloat16)
        if on_input:
            # routed weight on the GEMM1 OUTPUT (Tier-2/vLLM semantics)
            h1 = (h1.float() * flat_w[mask].unsqueeze(-1)).to(torch.bfloat16)
        gate, up = h1[:, :inter].float(), h1[:, inter:].float()
        act = (F.silu(gate) * up).to(torch.bfloat16)
        h2 = (mxdq(act) @ dq2[e].float().T).to(torch.bfloat16).float()
        if not on_input:
            h2 = h2 * flat_w[mask].unsqueeze(-1)
        out.index_add_(0, src[mask], h2)
    return out.to(torch.bfloat16)


def check(E, H, I, M, top_k, on_input, seed):
    torch.manual_seed(seed)
    W13 = torch.randn(E, 2 * I, H) * 0.5
    W2 = torch.randn(E, H, I) * 0.5
    wp13, ws13 = quantize_dequantize_mxfp6_packed(W13, "MXFP6_E2M3")
    wp2, ws2 = quantize_dequantize_mxfp6_packed(W2, "MXFP6_E2M3")
    wp13, ws13, wp2, ws2 = (t.to(DEV) for t in (wp13, ws13, wp2, ws2))
    dq13 = dequant_mxfp6(wp13, ws13, "fp6_e2m3", torch.bfloat16)
    dq2 = dequant_mxfp6(wp2, ws2, "fp6_e2m3", torch.bfloat16)

    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_tier3_moe import (  # noqa: E501
            swizzle_sf_128x4,
        )
    except ImportError:  # g5 in-tree layout: MoE modules live under compressed_tensors_moe/
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.mxfp6_tier3_moe import (  # noqa: E501
            swizzle_sf_128x4,
        )
    sfb13 = torch.stack([swizzle_sf_128x4(ws13[e]) for e in range(E)]).contiguous()
    sfb2 = torch.stack([swizzle_sf_128x4(ws2[e]) for e in range(E)]).contiguous()

    x = (torch.randn(M, H, device=DEV) * 0.5).to(torch.bfloat16)
    logits = torch.randn(M, E, device=DEV)
    topk_w, topk_ids = torch.topk(logits, top_k, dim=1)
    topk_w = torch.softmax(topk_w, dim=1).float()
    topk_ids = topk_ids.to(torch.int32)

    got = fused_experts_mxfp6_tier3(
        x, wp13, wp2, sfb13, sfb2, topk_w, topk_ids,
        apply_router_weight_on_input=on_input,
    )
    ref = ref_w6a8_moe(x, dq13, dq2, topk_w, topk_ids, on_input)
    rel = (got.float() - ref.float()).norm() / ref.float().norm()
    assert rel <= 2e-2, f"W6A8 ref mismatch: relL2={rel:.3e}"

    t2 = fused_experts_mxfp6(
        x, wp13, wp2, ws13, ws2, topk_w, topk_ids,
        variant="fp6_e2m3", activation="silu",
        apply_router_weight_on_input=on_input,
    )
    drift = (got.float() - t2.float()).norm() / t2.float().norm()
    print(f"[m3] E={E} H={H} I={I} M={M} topk={top_k} on_input={int(on_input)}: "
          f"vs-W6A8-ref relL2={rel:.2e} OK | vs-Tier2(W6A16) drift={drift:.2e}")


check(E=64, H=2048, I=512, M=512, top_k=8, on_input=False, seed=51)
check(E=64, H=2048, I=512, M=512, top_k=8, on_input=True, seed=52)
check(E=64, H=2048, I=512, M=4096, top_k=8, on_input=False, seed=53)
check(E=256, H=256, I=128, M=1024, top_k=8, on_input=False, seed=54)
print("TIER3_M3_CHECK_OK")
