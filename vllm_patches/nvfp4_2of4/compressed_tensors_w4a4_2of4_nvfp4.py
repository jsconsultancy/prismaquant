# SPDX-License-Identifier: Apache-2.0
# [nvfp4-2of4] compressed-tensors W4A4-2of4 (NVFP4 2:4-sparse) dense Linear scheme.
"""W4A4-2of4 NVFP4 sparse Linear for GB10 (sm_121a).

Loads a PrismaQuant ``nvfp4-2of4-sparse`` checkpoint produced by
``export_nvfp4_2of4.py``: the 2:4-pruned weight, compressed by the CUTLASS
StructuredSparseCompressor into

  * ``weight_a_comp`` : uint8 [A_comp_bytes]  -- packed fp4 survivors (fill_layoutA)
  * ``weight_e``      : uint8 [E_bytes]       -- 2:4 metadata     (fill_layoutE)
  * ``weight_sfa``    : uint8 [SFA_numel]     -- ue4m3 per-16 scales, Sm1xx swizzle

At apply time the activation X:[M_tok, K] is quantized to *dense* NVFP4
(B + SFB) and the GB10 2:4 sparse block-scaled GEMM computes
D[N_out, M_tok] = (sparse Wt) applied to X; the result is transposed to
[M_tok, N_out].

The SERVED metadata (``weight_e``) and compressed weight come from the CUTLASS
compressor -- the linear ``pack_2of4_metadata`` nibble layout is only the
byte-budget twin and is NOT used here (docs/gb10-lowbit-sparse-optimization.md).

This mirrors ``compressed_tensors_w6a16_mxfp6.py`` (load packed weights, keep
resident, custom apply). It requires the ``prismaquant_nvfp4_2of4`` CUDA
extension (the GB10 sparse GEMM); on a non-sm121 device construction fails the
capability check.
"""
from collections.abc import Callable

import torch

from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_scheme import (  # noqa: E501
    CompressedTensorsScheme,
)
from vllm.model_executor.parameter import (
    ModelWeightParameter,
    BasevLLMParameter,
)

try:
    import prismaquant_nvfp4_2of4 as _ext
except Exception:  # pragma: no cover - only importable on the built env
    _ext = None

__all__ = ["CompressedTensorsW4A4Sparse2of4Nvfp4"]

SF_VEC = 16     # NVFP4 group-16
TOK_ALIGN = 8   # sparse GEMM dense-B (token) free-dim alignment


class CompressedTensorsW4A4Sparse2of4Nvfp4(CompressedTensorsScheme):
    """W4A4 2:4-sparse NVFP4: CUTLASS-compressed weight + dense-NVFP4 activation,
    served by the GB10 Sm120 sparse block-scaled GEMM."""

    def __init__(self):
        if _ext is None:
            raise RuntimeError(
                "prismaquant_nvfp4_2of4 extension not available; build it with "
                "setup_nvfp4_2of4.py on the GB10 (sm_121a)."
            )

    @classmethod
    def get_min_capability(cls) -> int:
        # The 2:4 block-scaled sparse MMA (mma.sp...mxf4nvf4) needs sm_121a.
        return 121

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        N = sum(output_partition_sizes)   # out features
        K = input_size_per_partition      # in features
        if K % SF_VEC != 0:
            raise ValueError(f"NVFP4 needs K % {SF_VEC} == 0, got {K}")
        layer.logical_widths = output_partition_sizes
        layer.nvfp4_2of4_N = N
        layer.nvfp4_2of4_K = K
        layer.params_dtype = params_dtype

        # Physical buffer extents from the CUTLASS sparse config. M_example only
        # affects SFB (activation side, allocated per-forward), not these.
        dims = _ext.layout_dims_2of4(N, 128, K).tolist()
        a_comp_bytes, e_bytes, sfa_numel = dims[2], dims[5], dims[6]

        # weight_a_comp / weight_e / weight_sfa are flat uint8 byte blobs. They
        # are produced offline already in the CUTLASS layout, so vLLM just loads
        # the bytes verbatim (BasevLLMParameter, no sharding-aware reshaping --
        # column/row TP sharding of a compressed sparse layout is not supported
        # here; export per-shard or serve TP=1 for this scheme).
        layer.register_parameter("weight_a_comp", BasevLLMParameter(
            data=torch.empty(a_comp_bytes, dtype=torch.uint8),
            weight_loader=weight_loader))
        layer.register_parameter("weight_e", BasevLLMParameter(
            data=torch.empty(e_bytes, dtype=torch.uint8),
            weight_loader=weight_loader))
        layer.register_parameter("weight_sfa", BasevLLMParameter(
            data=torch.empty(sfa_numel, dtype=torch.uint8),
            weight_loader=weight_loader))

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Keep the compressed weight resident, pinned contiguous.
        for n in ("weight_a_comp", "weight_e", "weight_sfa"):
            p = getattr(layer, n)
            if not p.data.is_contiguous():
                setattr(layer, n, torch.nn.Parameter(p.data.contiguous(),
                                                     requires_grad=False))

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N = layer.nvfp4_2of4_N
        K = layer.nvfp4_2of4_K
        orig_shape = x.shape
        x2d = x.reshape(-1, K).to(torch.bfloat16).contiguous()
        M = x2d.shape[0]

        # The sparse GEMM's dense-B free dim (token count) must be a multiple of
        # TOK_ALIGN (8); decode (1 token) is padded up and sliced back.
        Mp = ((M + TOK_ALIGN - 1) // TOK_ALIGN) * TOK_ALIGN
        if Mp != M:
            x2d = torch.nn.functional.pad(x2d, (0, 0, 0, Mp - M))

        # Activation -> dense NVFP4 (B side, no prune).
        b_codes, sfb = _ext.quantize_nvfp4(x2d, N, False, False)
        # Sparse GEMM: M_gemm=N_out, N_gemm=Mp_tok, K_gemm=K -> D[N_out, Mp_tok].
        d = _ext.sparse_gemm_2of4(
            layer.weight_a_comp.data, layer.weight_e.data, layer.weight_sfa.data,
            b_codes.contiguous(), sfb, N, Mp, K)
        out = d[:, :M].t().contiguous()              # [M_tok, N_out]
        if bias is not None:
            out = out + bias
        return out.reshape(*orig_shape[:-1], N).to(x.dtype)
