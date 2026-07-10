# SPDX-License-Identifier: Apache-2.0
# [nvfp4-2of4] compressed-tensors W4A4-2of4 (NVFP4 2:4-sparse) dense Linear scheme.
"""W4A4-2of4 NVFP4 sparse Linear for GB10 (sm_121a).

Loads a PrismaQuant ``nvfp4-2of4-sparse`` checkpoint produced by
``export_nvfp4_2of4.py``: the 2:4-pruned weight, compressed by the CUTLASS
StructuredSparseCompressor into

  * ``weight_a_comp`` : uint8 [A_comp_bytes]  -- packed fp4 survivors (fill_layoutA)
  * ``weight_e``      : uint8 [E_bytes]       -- 2:4 metadata     (fill_layoutE)
  * ``weight_sfa``    : uint8 [SFA_numel]     -- ue4m3 per-32-logical scales, Sm1xx swizzle

At apply time the activation X:[M_tok, K] is quantized to *dense* NVFP4
(B + SFB) and the GB10 2:4 sparse block-scaled GEMM computes
(sparse Wt) applied to X. [no-transpose] The GEMM epilogue emits D ColumnMajor
over (N_out, Mp_tok), i.e. the returned tensor is already [Mp_tok, N_out]
row-major; the apply just slices the real tokens (``d[:M]``), no transpose.

Physical K constraint: the SPARSE block-scaled MMA uses a scale vector of 32
logical K elements (``SPARSE_SFVEC = 32`` in ``nvfp4_2of4_ext.cu``; its
``quantize_nvfp4`` TORCH_CHECKs ``K % 32 == 0``), so this scheme requires
``K % 32 == 0`` — stricter than the dense-NVFP4 group-16 declared in the
checkpoint's ct QuantizationArgs (kept byte-identical to dense NVFP4 so
compressed-tensors parses it; the ``format`` string is the discriminator).

The SERVED metadata (``weight_e``) and compressed weight come from the CUTLASS
compressor -- the linear ``pack_2of4_metadata`` nibble layout is only the
byte-budget twin and is NOT used here (docs/gb10-lowbit-sparse-optimization.md).

This mirrors ``compressed_tensors_w6a16_mxfp6.py`` (load packed weights, keep
resident, custom apply). It requires the ``prismaquant_nvfp4_2of4`` CUDA
extension (the GB10 sparse GEMM); on a non-sm121 device construction fails the
capability check.

[nvfp4-2of4 STEP6] The sparse apply calls raw pybind C++ ext fns
(quantize_nvfp4 / sparse_gemm_2of4) that torch.compile / Dynamo fullgraph
capture cannot trace (gb0007 "function marked as skipped"; @torch.compiler.disable
inside a fullgraph region is itself rejected, gb0099). We therefore register the
whole sparse apply as a vLLM torch.library custom op (``vllm::nvfp4_2of4_apply``)
with a fake/meta impl: the compiled fullgraph then sees ONE opaque op node it can
capture around, while the pybind kernels run eagerly inside the op at replay. The
.cu capture-safe fix (no host cudaStreamSynchronize) makes those eager launches
cudagraph-legal.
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
from vllm.utils.torch_utils import direct_register_custom_op

try:
    import prismaquant_nvfp4_2of4 as _ext
except Exception:  # pragma: no cover - only importable on the built env
    _ext = None

__all__ = ["CompressedTensorsW4A4Sparse2of4Nvfp4"]

# GB10 sparse-kernel K alignment: the SPARSE block-scaled MMA scale vector spans
# 32 logical K elems (SPARSE_SFVEC in nvfp4_2of4_ext.cu; quantize_nvfp4 enforces
# K % 32 == 0) -- NOT the dense-NVFP4 per-16 SF-group semantic the ct config's
# group_size declares. Guarded here so a bad shape fails at create_weights, not
# launch.
SPARSE_K_ALIGN = 32
TOK_ALIGN = 8   # sparse GEMM dense-B (token) free-dim alignment


# ---------------------------------------------------------------------------
# [nvfp4-2of4 STEP6] Custom op wrapping the eager pybind sparse apply. Registered
# once at import. Inputs are plain tensors + ints so torch.library can infer the
# schema; the op is opaque to Dynamo (fullgraph captures around it).
# ---------------------------------------------------------------------------
def _nvfp4_2of4_apply_impl(
    x2d: torch.Tensor,
    weight_a_comp: torch.Tensor,
    weight_e: torch.Tensor,
    weight_sfa: torch.Tensor,
    N: int,
    K: int,
) -> torch.Tensor:
    """Eager sparse apply. x2d:[M,K] bf16 contiguous -> out:[M,N] bf16."""
    M = x2d.shape[0]
    Mp = ((M + TOK_ALIGN - 1) // TOK_ALIGN) * TOK_ALIGN
    if Mp != M:
        x2d = torch.nn.functional.pad(x2d, (0, 0, 0, Mp - M))
    # Activation -> dense NVFP4 (B side, no prune).
    b_codes, sfb = _ext.quantize_nvfp4(x2d, N, False, False)
    # Sparse GEMM: M_gemm=N_out, N_gemm=Mp_tok, K_gemm=K. [no-transpose] the
    # kernel now emits D ColumnMajor -> a [Mp_tok, N_out] row-major tensor, so we
    # just slice the real tokens (contiguous prefix) -- no .t()/.contiguous() copy.
    d = _ext.sparse_gemm_2of4(
        weight_a_comp, weight_e, weight_sfa,
        b_codes.contiguous(), sfb, N, Mp, K)         # [Mp_tok, N_out]
    return d[:M]                                      # [M_tok, N_out]


def _nvfp4_2of4_apply_fake(
    x2d: torch.Tensor,
    weight_a_comp: torch.Tensor,
    weight_e: torch.Tensor,
    weight_sfa: torch.Tensor,
    N: int,
    K: int,
) -> torch.Tensor:
    # Meta/fake: only shape+dtype+device matter for tracing.
    M = x2d.shape[0]
    return torch.empty((M, N), dtype=torch.bfloat16, device=x2d.device)


direct_register_custom_op(
    op_name="nvfp4_2of4_apply",
    op_func=_nvfp4_2of4_apply_impl,
    mutates_args=[],
    fake_impl=_nvfp4_2of4_apply_fake,
)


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
        if K % SPARSE_K_ALIGN != 0:
            raise ValueError(
                f"nvfp4-2of4-sparse needs K % {SPARSE_K_ALIGN} == 0 (the GB10 "
                f"sparse kernel's scale vector spans 32 logical K elems, "
                f"SPARSE_SFVEC in nvfp4_2of4_ext.cu), got K={K}"
            )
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

        out = torch.ops.vllm.nvfp4_2of4_apply(
            x2d,
            layer.weight_a_comp.data, layer.weight_e.data, layer.weight_sfa.data,
            N, K,
        )                                            # [M_tok, N_out] bf16
        if bias is not None:
            out = out + bias
        return out.reshape(*orig_shape[:-1], N).to(x.dtype)
