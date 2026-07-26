"""format_registry.py — extensible quantization format catalog.

A FormatSpec describes everything the pipeline needs to treat a format
uniformly:

  - name                    canonical identifier
  - weight_bits             weight element width
  - group_size              per-group scale granularity; 0 = per-channel
  - weight_element_dtype    torch dtype used on disk
  - scale_bits              bits consumed by per-group scales
  - scale_dtype_name        human-readable scale dtype
  - effective_bits          total bits/param (weight + scale amortized)
  - autoround_config()      dict AutoRound consumes via --layer_config
  - quantize_dequantize(w)  apply RTN in-place (for closed-loop MSE)
  - min_capability_sm       minimum SM arch (useful for hardware filter)

Users register new formats with @register_format. New hardware formats
(e.g. a future MXFP6 variant or Ada W4A8) can be added without touching
core code.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable

import torch
from compressed_tensors.quantization.utils.mxfp_utils import generate_mx_scales

from prismaquant.fp8_dynamic import (
    fp8_dynamic_activation_qdq_vllm,
    fp8_dynamic_weight_qdq,
)
from prismaquant.gguf_formats import make_gguf_qdq
from prismaquant.mx_formats import (
    e8m0_to_scale,
    fp6_decode_table,
    mxfp8_e4m3_activation_qdq_vllm,
    mxfp8_e4m3_weight_qdq,
)
from prismaquant.sparse_nvfp4 import nvfp4_2of4_qdq


@dataclass
class FormatSpec:
    name: str
    weight_bits: int
    group_size: int          # 0 means per-channel; >=1 = block size
    scale_bits: int          # bits per scale element
    scale_dtype_name: str    # "fp8_e4m3", "uint8_e8m0", "fp32", ...
    weight_element_dtype: str   # "fp4_e2m1", "fp8_e4m3", "fp6_e3m2", "int4", ...
    scale_block_shape: tuple[int, int] | None = None
    act_bits: int | None = None   # None = no activation quant (W8A16)
    act_dtype_name: str | None = None
    act_group_size: int | None = None
    # N:M structured sparsity: fraction of weight elements stored (1.0 = dense)
    # and sparsity index-metadata bits per ORIGINAL param (2:4 = 4b/4 = 1.0).
    # Defaults leave every existing dense format's accounting unchanged.
    sparsity_keep: float = 1.0
    meta_bits_per_param: float = 0.0
    family: str = "generic"       # "nv", "mx", "int", "fp"
    min_capability_sm: int = 80   # minimum CUDA compute capability
    # Registry-level serving truth (audit_questions.md Q1/Q2): True only
    # when the native exporter has a served-metadata reconciliation path
    # AND vLLM loads + generates the format with a production kernel.
    # Research-only entries (MXFP6 pending a vLLM compressed-tensors
    # scheme, INT4/INT8 pending export reconciliation, E5M2 pending a
    # load smoke) must not enter allocator menus under vllm_* profiles.
    exportable_to_vllm: bool = True
    # The autoround layer_config dict. Leave as callable for lazy config.
    autoround_config: Callable[[], dict] = field(default=lambda: {})
    # RTN quantize+dequantize, returns the rounded tensor (same shape+dtype).
    quantize_dequantize: Callable[[torch.Tensor], torch.Tensor] = field(default=lambda x: x)
    # Optional activation RTN path. Formats with A16 / BF16 activations should
    # leave this as identity; W4A4/W8A8 style formats should provide the
    # matching activation-side quantizer so functional-cost measurement reflects
    # the actual serving bucket rather than weight-only error.
    activation_quantize_dequantize: Callable[[torch.Tensor], torch.Tensor] = field(
        default=lambda x: x
    )

    @property
    def effective_bits(self) -> float:
        """Average bits per parameter accounting for scales."""
        # Backward-compatible fallback when no layer shape is available.
        if self.group_size == 0:
            if self.scale_bits == 0:
                return float(self.weight_bits)
            # True overhead depends on the layer shape. Keep a small, explicit
            # fallback here so older code doesn't crash, but new allocation code
            # should call effective_bits_for_shape().
            return float(self.weight_bits) + 0.02
        if self.scale_block_shape is not None:
            rows, cols = self.scale_block_shape
            return float(self.weight_bits) + float(self.scale_bits) / (rows * cols)
        return (
            float(self.weight_bits) * self.sparsity_keep
            + self.meta_bits_per_param
            + float(self.scale_bits) / self.group_size
        )

    def scale_count_for_shape(self, shape: tuple[int, ...]) -> int:
        """Return the number of scale values needed for a tensor shape.

        Assumptions:
          - For block/group quantization (group_size > 0), groups are taken
            along the innermost dimension and repeated for every outer row.
          - For per-channel formats (group_size == 0), one scale is used per
            output channel / row, which for Linear weights is shape[0].
        """
        if len(shape) == 0:
            return 0
        if self.scale_bits == 0:
            return 0
        if self.scale_block_shape is not None:
            if len(shape) < 2:
                n_params = int(shape[0])
                rows, cols = self.scale_block_shape
                return math.ceil(n_params / (rows * cols))
            rows, cols = self.scale_block_shape
            outer = int(math.prod(shape[:-2])) if len(shape) > 2 else 1
            return (
                outer
                * math.ceil(int(shape[-2]) / rows)
                * math.ceil(int(shape[-1]) / cols)
            )
        if self.group_size == 0:
            return int(shape[0]) if len(shape) >= 1 else 1
        if len(shape) == 1:
            n_params = int(shape[0])
            return math.ceil(n_params / self.group_size)
        outer = int(math.prod(shape[:-1]))
        inner = int(shape[-1])
        return outer * math.ceil(inner / self.group_size)

    def memory_bytes_for_shape(self, shape: tuple[int, ...]) -> int:
        """Exact-ish serialized size for a tensor in this format."""
        n_params = int(math.prod(shape)) if len(shape) else 1
        weight_bytes = math.ceil(n_params * self.sparsity_keep * self.weight_bits / 8.0)
        meta_bytes = math.ceil(n_params * self.meta_bits_per_param / 8.0)
        scale_bytes = math.ceil(self.scale_count_for_shape(shape) * self.scale_bits / 8.0)
        return weight_bytes + meta_bytes + scale_bytes

    def effective_bits_for_shape(self, shape: tuple[int, ...]) -> float:
        n_params = int(math.prod(shape)) if len(shape) else 1
        return 8.0 * self.memory_bytes_for_shape(shape) / max(n_params, 1)


REGISTRY: dict[str, FormatSpec] = {}
FORMAT_ALIASES: dict[str, str] = {
    # Historical artifacts and launchers used the short OCP-MX default name.
    # Keep it accepted at every input boundary, but normalize persisted solver
    # and measurement output to the explicit FP8 variant.
    "MXFP8": "MXFP8_E4M3",
    # User-facing production alias for vLLM FP8 dynamic quantization:
    # per-output-row FP32 weight scales and per-token dynamic activation
    # scales, serialized as compressed-tensors float-quantized FP8_E4M3.
    "FP8": "FP8_E4M3",
    "FP8_DYNAMIC": "FP8_E4M3",
    # Uppercase-canonical of NVFP4_2of4. Assignment loaders .upper() format
    # strings, but the registry key keeps lowercase "of". Alias so
    # get_format / canonical_format_name / _format_in resolve the 2:4 sparse
    # format at every input boundary (export coercion, applicability gate,
    # layer_config render).
    "NVFP4_2OF4": "NVFP4_2of4",
}


def register_format(spec: FormatSpec) -> FormatSpec:
    REGISTRY[spec.name] = spec
    return spec


def canonical_format_name(name: str) -> str:
    raw = str(name).strip()
    if raw in FORMAT_ALIASES:
        return FORMAT_ALIASES[raw]
    if raw in REGISTRY:
        return raw
    upper = raw.upper()
    if upper in FORMAT_ALIASES:
        return FORMAT_ALIASES[upper]
    if upper in REGISTRY:
        return upper
    return raw


def aliases_for(name: str) -> tuple[str, ...]:
    canonical = canonical_format_name(name)
    aliases = [alias for alias, target in FORMAT_ALIASES.items()
               if target == canonical]
    return (canonical, *aliases)


# -----------------------------------------------------------------------
# Reference format implementations
# -----------------------------------------------------------------------
# Helpers for RTN quantization reference impls.

def _rtn_uniform_int(w: torch.Tensor, bits: int, group_size: int,
                     symmetric: bool = True) -> torch.Tensor:
    """Round-to-nearest uniform-integer quantizer with optional group scaling."""
    orig_shape = w.shape
    out_f, in_f = w.shape[-2], w.shape[-1]
    w2 = w.reshape(-1, in_f).float()
    if group_size > 0 and group_size < in_f:
        w2 = w2.reshape(-1, in_f // group_size, group_size)
    else:
        w2 = w2.unsqueeze(1)
    # Per-group max for scale
    max_abs = w2.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    if symmetric:
        levels = (1 << (bits - 1)) - 1
        scale = max_abs / levels
        q = torch.round(w2 / scale).clamp(-levels - 1, levels)
        w_rec = q * scale
    else:
        levels = (1 << bits) - 1
        w_min = w2.amin(dim=-1, keepdim=True)
        w_max = w2.amax(dim=-1, keepdim=True)
        scale = (w_max - w_min) / levels
        zp = torch.round(-w_min / scale.clamp_min(1e-8))
        q = torch.round(w2 / scale.clamp_min(1e-8) + zp).clamp(0, levels)
        w_rec = (q - zp) * scale
    return w_rec.reshape(orig_shape).to(w.dtype)


def _rtn_binary(w: torch.Tensor, group_size: int) -> torch.Tensor:
    """BitNet-b1 1-bit RTN reference: ``sign(w) * per-group mean(|w|)``.

    Each weight is encoded by its sign only; the reconstructed magnitude is the
    per-group mean absolute value, which is the L2-optimal single scalar for a
    fixed sign pattern (d/ds of ``sum (s*sign(w) - w)^2`` gives
    ``s* = mean|w|``). So the stored per-group scale IS the magnitude — the
    decode convention is ``(2*bit - 1) * scale`` (bit 0 -> -1, bit 1 -> +1, see
    ``mx_formats.pack_bin1``). ``sign(0)`` is 0 in torch; the rare exact-zero
    weight therefore reconstructs to 0 rather than ±scale, which is the lowest-
    error choice and matches what a sign-bit packer would store for code 0/1.
    """
    orig_shape = w.shape
    in_f = w.shape[-1]
    w2 = w.reshape(-1, in_f).float()
    if group_size > 0 and group_size < in_f:
        w2 = w2.reshape(-1, in_f // group_size, group_size)
    else:
        w2 = w2.unsqueeze(1)
    scale = w2.abs().mean(dim=-1, keepdim=True)
    w_rec = torch.sign(w2) * scale
    return w_rec.reshape(orig_shape).to(w.dtype)


def _mx_rounded_amax_power2(amax: torch.Tensor) -> torch.Tensor:
    """Round a block amax to the MX scale power-of-two grid."""
    x = amax.to(torch.float32).clamp_min(torch.finfo(torch.float32).tiny)
    raw = x.view(torch.int32).to(torch.int64)
    val_to_add = 1 << (23 - 1 - 1)
    sign_exponent_mask = ((1 << (8 + 1)) - 1) << 23
    rounded = torch.bitwise_and(raw + val_to_add, sign_exponent_mask)
    return rounded.to(torch.int32).view(torch.float32)


def _snap_scale_e8m0(
    scale: torch.Tensor,
    *,
    element_max: torch.Tensor,
    num_bits: int | None = None,
) -> torch.Tensor:
    """Snap a real-valued per-group scale to the served MX E8M0 grid.

    The OCP MX spec encodes the per-block scale as an 8-bit E8M0 value:
    unsigned, exponent-only, range 2^(-127) to 2^127. Representable
    values are exactly powers of two. compressed-tensors derives MXFP4/MXFP8
    weight scales by rounding the block amax to a power of two, then
    subtracting the element-format exponent offset.

    For NV (non-MX) formats, scales are FP8 and effectively continuous;
    no snapping is applied.
    """
    element_max_f = element_max.to(device=scale.device, dtype=torch.float32)
    amax = scale.to(torch.float32) * element_max_f
    if num_bits in {4, 8}:
        e8m0 = generate_mx_scales(amax, num_bits=num_bits).to(torch.uint8)
        return e8m0_to_scale(e8m0, device=scale.device)

    # compressed-tensors only defines MX scale generation for FP4 E2M1 and
    # FP8 E4M3. Keep the local fallback for research-only FP6/E5M2 variants.
    rounded = _mx_rounded_amax_power2(amax)
    element_offset = torch.floor(torch.log2(element_max_f))
    snapped_exp = (
        torch.floor(torch.log2(rounded)) - element_offset
    ).clamp(-127.0, 127.0)
    return torch.pow(2.0, snapped_exp)


def _rtn_fp_codebook(w: torch.Tensor, codebook: torch.Tensor,
                     group_size: int, mx_scale: bool = False,
                     mx_num_bits: int | None = None) -> torch.Tensor:
    """Round to nearest value in a small FP codebook, with per-group scaling.

    Vectorized via torch.bucketize on the sorted codebook. For each scaled
    weight value x, we binary-search the codebook to find the two bracketing
    entries and pick the closer one. O(N log K) instead of the O(N * K)
    pairwise-distance approach, with 0 extra-dim allocations.

    When `mx_scale=True`, the per-group scale is snapped to the nearest
    power of two (E8M0). This matches the OCP MX serving path; without
    it, RTN error for MX formats is slightly under-estimated.
    """
    orig_shape = w.shape
    in_f = w.shape[-1]
    w2 = w.reshape(-1, in_f).float()
    if group_size > 0 and group_size < in_f:
        w2 = w2.reshape(-1, in_f // group_size, group_size)
    else:
        w2 = w2.unsqueeze(1)

    cb = _codebook_on_device(
        codebook,
        device=w2.device,
        dtype=torch.float32,
    )
    cmax = cb.abs().max()
    max_abs = w2.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = max_abs / cmax
    if mx_scale:
        scale = _snap_scale_e8m0(
            scale,
            element_max=cmax,
            num_bits=mx_num_bits,
        )
    x = w2 / scale                                    # shape (..., group)

    # Bucketize returns the insertion index: cb[idx-1] <= x < cb[idx].
    idx = torch.bucketize(x.contiguous(), cb)
    idx_lo = (idx - 1).clamp_min(0)
    idx_hi = idx.clamp_max(cb.numel() - 1)
    lo = cb[idx_lo]
    hi = cb[idx_hi]
    choose_hi = (hi - x).abs() < (x - lo).abs()
    q = torch.where(choose_hi, hi, lo)

    w_rec = q * scale
    return w_rec.reshape(orig_shape).to(w.dtype)


# FP codebooks
def _e2m1_codebook() -> torch.Tensor:
    # 4-bit: 1 sign + 2 exp + 1 mantissa.  Values: 0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6
    vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    signed = [0.0] + [+v for v in vals[1:]] + [-v for v in vals[1:]]
    return torch.tensor(sorted(set(signed)), dtype=torch.float32)


def _e3m2_codebook() -> torch.Tensor:
    # 6-bit FP e3m2: 1s + 3 exp + 2 mantissa. 64 codes, ±28 max, SUBNORMALS
    # at exp == 0 — sourced from the shared consumer-pinned decode table
    # (amd-quark `Pack_fp6` semantics, used by vLLM `mxfp6_utils`).
    return torch.unique(fp6_decode_table("fp6_e3m2"))


def _e2m3_codebook() -> torch.Tensor:
    # 6-bit FP e2m3: 1s + 2 exp + 3 mantissa. 64 codes, ±7.5 max, SUBNORMALS
    # at exp == 0 — sourced from the shared consumer-pinned decode table.
    return torch.unique(fp6_decode_table("fp6_e2m3"))


def _e2m0_codebook() -> torch.Tensor:
    # 3-bit FP e2m0: 1 sign + 2 exp + 0 mantissa. Bias 2**(e_bits-1)-1 = 1,
    # no inf/nan, e == 0 -> 0. Magnitude grid {0, 1, 2, 4}; element_max 4.0.
    #
    # Why a minifloat (not INT3) at 3-bit with an MX E8M0 group scale: the
    # E8M0 scale snaps to a power of two, so the group max-abs lands anywhere
    # in [2^k, 2^(k+1)) and the normalized values span a FULL octave. A
    # uniform INT3 grid {0,±1,±2,±3} wastes most of its levels across that
    # octave; the exponential e2m0 grid composes multiplicatively with the
    # E8M0 scale (the same reason MXFP4 e2m1 beats INT4). On group-32 RTN with
    # the pow2-snapped scale, e2m0 measured ~2-2.4x lower MSE than INT3/e1m1
    # across Gaussian / Student-t / Laplace weight blocks (CPU sweep).
    vals = [0.0, 1.0, 2.0, 4.0]
    signed = [0.0] + [+v for v in vals[1:]] + [-v for v in vals[1:]]
    return torch.tensor(sorted(set(signed)), dtype=torch.float32)


def _e1m1_codebook() -> torch.Tensor:
    # 2-bit FP e1m1: 1 sign + 1 exp + 1 mantissa, bias 2**(e_bits-1)-1 = 0,
    # no inf/nan, SUBNORMAL at e == 0 (no zero code). With bias 0 the magnitude
    # grid is {subnormal m=1 -> 0.5*2**(1-0)=1.0 ... } — degenerate, so we use
    # the no-zero 2-level magnitude grid {1, 1.5} that the design note calls
    # out ("{±1,±1.5} no-zero"), giving 4 signed codes {-1.5,-1,+1,+1.5}.
    #
    # Why a NO-ZERO minifloat (not INT2 {-2,-1,0,1}) under an E8M0 octave scale,
    # mirroring the _e2m0_codebook rationale: the pow2-snapped group scale puts
    # the group max-abs anywhere in [2^k, 2^(k+1)), so normalized magnitudes
    # span a full octave clustered near the top. A symmetric no-zero pair
    # {1, 1.5} spends both of its 2 magnitude levels INSIDE that occupied
    # octave; a uniform INT2 grid burns a level on exact 0 (rare for dense
    # weights) and on -2 (out of the [1,2) octave after scaling), wasting half
    # its codes — the same multiplicative-composition argument that made e2m0
    # beat INT3 at 3-bit. At 2 bits there are only 4 codes total so this is a
    # coarse element either way; the INT2 control (INT2_W2A16_g32) is registered
    # alongside so the choice is settled by a measured group-32 RTN MSE sweep on
    # the DGX (the open question flagged in §3), exactly as INT3 vs fp3_e2m0 was.
    vals = [1.0, 1.5]
    signed = [+v for v in vals] + [-v for v in vals]
    return torch.tensor(sorted(set(signed)), dtype=torch.float32)


def _e4m3_codebook() -> torch.Tensor:
    # 8-bit FP e4m3 (no inf). 256 codes, covering ±448.
    # We compute it analytically from the OCP FP8 spec (nan reserved).
    codes = set([0.0])
    for exp in range(16):
        for m in range(8):
            if exp == 0:
                val = (m / 8) * (2 ** -6)  # subnormals
            else:
                val = (1 + m / 8) * (2 ** (exp - 7))
            codes.add(+val); codes.add(-val)
    # Clip to ±448 per spec (remove overflowing exponents)
    return torch.tensor(sorted(c for c in codes if abs(c) <= 448.0),
                        dtype=torch.float32)


def _e5m2_codebook() -> torch.Tensor:
    # 8-bit FP e5m2. Wider range, less mantissa precision.
    codes = set([0.0])
    for exp in range(31):
        for m in range(4):
            if exp == 0:
                val = (m / 4) * (2 ** -14)
            else:
                val = (1 + m / 4) * (2 ** (exp - 15))
            codes.add(+val); codes.add(-val)
    return torch.tensor(sorted(codes), dtype=torch.float32)


_CODEBOOKS = {
    "e1m1_2bit": _e1m1_codebook(),
    "fp3_e2m0": _e2m0_codebook(),
    "fp4_e2m1": _e2m1_codebook(),
    "fp6_e3m2": _e3m2_codebook(),
    "fp6_e2m3": _e2m3_codebook(),
    "fp8_e4m3": _e4m3_codebook(),
    "fp8_e5m2": _e5m2_codebook(),
}

_CODEBOOK_DEVICE_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _codebook_on_device(
    codebook: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if codebook.device == device and codebook.dtype == dtype:
        return codebook.contiguous()
    key = (id(codebook), str(device), dtype)
    cached = _CODEBOOK_DEVICE_CACHE.get(key)
    if cached is not None and cached.device == device and cached.dtype == dtype:
        return cached
    source = codebook
    if (
        torch.device(device).type == "cuda"
        and codebook.device.type == "cpu"
        and torch.cuda.is_available()
        and not codebook.is_pinned()
    ):
        try:
            source = codebook.pin_memory()
        except RuntimeError:
            source = codebook
    cached = source.to(
        device=device,
        dtype=dtype,
        non_blocking=bool(source.device.type == "cpu" and source.is_pinned()),
    ).contiguous()
    _CODEBOOK_DEVICE_CACHE[key] = cached
    return cached


def _make_rtn(codebook_name: str, group_size: int, mx_scale: bool = False):
    """Return a closure that runs RTN through ``codebook`` at ``group_size``.

    The hot path is wrapped in ``torch.compile`` (mode='reduce-overhead',
    dynamic=False) by default — micro-benchmark on Blackwell + cu130 +
    torch 2.11 shows ~10x speedup on per-Linear activation RTN
    (12 ms eager → 1.2 ms compiled).  Compiled-vs-eager is MSE-identical
    but NOT bit-identical: at exact codebook midpoints Inductor fusion
    can flip the tie (~0.036% of bf16 elements pick the other equidistant
    code), so screens that require bit-reproducibility across the
    compiled/eager boundary must pin one path.  This matters most on the
    polish hot path where the closure is called once per Linear per
    forward, ~497 calls per measurement on 27B, several hundred
    measurements per polish pass.

    Set ``PRISMAQUANT_DISABLE_RTN_COMPILE=1`` to fall back to eager —
    only useful if torch.compile fails on a particular tensor shape
    or kernel mismatch, which has not been observed but might surface
    on older torch / non-Blackwell hardware.

    The codebook device-resolution is kept *outside* the compiled
    function: dynamo cannot trace ``codebook.pin_memory()`` (NYI in
    the Inductor backend), and compiling around it would force a
    graph break on every call.  Instead the closure resolves the
    device-resident codebook eagerly, then passes it as a positional
    argument to the compiled inner.
    """
    cb_cpu = _CODEBOOKS[codebook_name]
    mx_num_bits = {"fp4_e2m1": 4, "fp8_e4m3": 8}.get(codebook_name)

    # Inner function takes a pre-resolved on-device codebook so the
    # compile can trace cleanly.  Functionally equivalent to
    # _rtn_fp_codebook except we skip the device-resolution call
    # (caller already did it).
    def _inner_eager(
        w: torch.Tensor, cb: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = w.shape
        in_f = w.shape[-1]
        w2 = w.reshape(-1, in_f).float()
        if group_size > 0 and group_size < in_f:
            w2 = w2.reshape(-1, in_f // group_size, group_size)
        else:
            w2 = w2.unsqueeze(1)
        cmax = cb.abs().max()
        max_abs = w2.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = max_abs / cmax
        if mx_scale:
            scale = _snap_scale_e8m0(
                scale,
                element_max=cmax,
                num_bits=mx_num_bits,
            )
        x = w2 / scale
        idx = torch.bucketize(x.contiguous(), cb)
        idx_lo = (idx - 1).clamp_min(0)
        idx_hi = idx.clamp_max(cb.numel() - 1)
        lo = cb[idx_lo]
        hi = cb[idx_hi]
        choose_hi = (hi - x).abs() < (x - lo).abs()
        q = torch.where(choose_hi, hi, lo)
        w_rec = q * scale
        return w_rec.reshape(orig_shape).to(w.dtype)

    import os as _os
    if group_size == 0:
        # The compiled closure captures group_size.  On torch 2.9/NVIDIA
        # 25.10, compiling grouped RTN first (for NV/MX) and then compiling
        # this per-token/plain-FP8 variant can make Dynamo reuse the wrong
        # specialization and raise division-by-zero inside Inductor.  Keep
        # plain FP8 eager so activation-aware render scores cannot silently
        # degrade to raw weight/output MSE.
        _inner = _inner_eager
    elif _os.environ.get(
        "PRISMAQUANT_DISABLE_RTN_COMPILE", "",
    ).strip().lower() in {"1", "true", "yes", "on"}:
        _inner = _inner_eager
    else:
        # ``dynamic=True`` produces one compiled kernel that handles
        # every (batch, hidden) shape via symbolic shape specialization.
        # ``dynamic=False`` would per-shape-recompile and quickly hit
        # dynamo's default recompile_limit=8, after which every new
        # shape silently falls back to eager.  At polish time we see
        # 30+ unique Linear input shapes on a single 27B model, so the
        # symbolic-shape kernel is the right trade-off (slightly less
        # aggressive optimization in exchange for no recompile thrash).
        # Raise the recompile limit defensively in case dynamic
        # specialization still triggers a recompile path.
        try:
            torch._dynamo.config.recompile_limit = max(
                int(getattr(torch._dynamo.config, "recompile_limit", 8)),
                256,
            )
        except Exception:
            pass
        _inner = torch.compile(_inner_eager, dynamic=True)

    def f(w: torch.Tensor) -> torch.Tensor:
        cb = _codebook_on_device(
            cb_cpu, device=w.device, dtype=torch.float32,
        )
        return _inner(w, cb)

    return f


def _mxfp8_e4m3_activation_vllm_rtn(x: torch.Tensor) -> torch.Tensor:
    """Match vLLM/compressed-tensors dynamic MXFP8 activation quantization."""
    return mxfp8_e4m3_activation_qdq_vllm(x).dequant.to(x.dtype)


def _mxfp8_e4m3_weight_rtn(w: torch.Tensor) -> torch.Tensor:
    """Renderer-side MXFP8_E4M3 weight RTN matching exported metadata."""
    return mxfp8_e4m3_weight_qdq(w).dequant.to(w.dtype)


def _make_plain_fp8_weight_rtn(
    element_dtype: torch.dtype,
    element_max: float,
):
    """Plain FP8 per-output-channel weight QDQ."""
    def f(w: torch.Tensor) -> torch.Tensor:
        return fp8_dynamic_weight_qdq(
            w,
            element_dtype=element_dtype,
            element_max=element_max,
        ).dequant.to(w.dtype)

    return f


def _make_plain_fp8_activation_vllm_rtn(
    element_dtype: torch.dtype,
    element_max: float,
):
    """vLLM dynamic per-token FP8 activation QDQ."""

    def f(x: torch.Tensor) -> torch.Tensor:
        return fp8_dynamic_activation_qdq_vllm(
            x,
            element_dtype=element_dtype,
            element_max=element_max,
        ).dequant.to(x.dtype)

    return f


# -----------------------------------------------------------------------
# Built-in format registrations
# -----------------------------------------------------------------------
# AutoRound layer_config entries match what AutoRound expects for its
# internal QuantizationScheme.  See auto_round.compressors.utils for the
# canonical fields.  Feel free to extend as new formats are added.

def _nv_autoround(bits=4, gsize=16, act_bits=4):
    return dict(
        bits=bits, group_size=gsize, sym=True, data_type="nv_fp",
        act_bits=act_bits, act_group_size=gsize, act_sym=True,
        act_data_type="nv_fp4_with_static_gs" if bits == 4 else "nv_fp",
        act_dynamic=True,
    )


def _mx_autoround(bits=8, gsize=32, act_bits=8, elt="fp8_e4m3"):
    return dict(
        bits=bits, group_size=gsize, sym=True, data_type="mx_fp",
        weight_element_dtype=elt,
        act_bits=act_bits, act_group_size=gsize, act_sym=True,
        act_data_type="mx_fp", act_element_dtype=elt, act_dynamic=True,
    )


def _int_autoround(bits, gsize, act_bits=16):
    return dict(
        bits=bits, group_size=gsize, sym=True, data_type="int",
        act_bits=act_bits, act_group_size=gsize if act_bits <= 8 else 0,
        act_sym=True, act_data_type="int" if act_bits <= 8 else "float",
        act_dynamic=True,
    )


def _plain_fp8_autoround(elt="fp8_e4m3", act_bits=8):
    # Plain per-channel FP8 (no microscaling).  AutoRound's "fp8_e4m3" /
    # "fp8_e5m2" dtypes are represented in PrismaQuant layer_config as
    # group_size=0 (non-grouped) with per-token dynamic activation scaling.
    # The exporter maps this to compressed-tensors' native FP8 scheme.
    return dict(
        bits=8, group_size=0, sym=True, data_type=elt,
        act_bits=act_bits, act_group_size=0, act_sym=True,
        act_data_type=elt if act_bits == 8 else "float",
        act_dynamic=True,
    )


def _nvfp4_export_aligned_rtn(x: torch.Tensor) -> torch.Tensor:
    """NVFP4 WEIGHT RTN matching the export/compressed-tensors convention.

    Routes through the export codec so registry weight emulation and the
    shipped bytes share one rendering (the resident-vs-served mismatch
    class). Last dims that are not a multiple of the group size are
    zero-padded then sliced back — zeros cannot perturb a max-abs group
    scale, so padding is exact for the real columns.

    WEIGHTS ONLY: the export codec derives a per-tensor global scale from
    the tensor it is given; for activations that would make the emulation
    batch-dependent, while serve-time activation quantization uses a
    STATIC input_global_scale fit at calibration. Activation emulation
    stays on the per-group dynamic RTN (see the registration below) until
    a static-scale-aware emulation exists.
    """
    from . import export_native_compressed as enc

    orig_shape = x.shape
    in_features = int(orig_shape[-1])
    flat = x.reshape(-1, in_features).to(torch.float32)
    pad = (-in_features) % 16
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    out = enc._rtn_dequant_nvfp4(flat, group_size=16)
    if pad:
        out = out[:, :in_features]
    return out.reshape(orig_shape).to(x.dtype)


# NVFP4 / NVFP4A16  (NVIDIA, group_size=16, FP8 scales)
register_format(FormatSpec(
    name="NVFP4",
    weight_bits=4, group_size=16, scale_bits=8, scale_dtype_name="fp8_e4m3",
    weight_element_dtype="fp4_e2m1", act_bits=4, act_dtype_name="fp4_e2m1",
    act_group_size=16, family="nv", min_capability_sm=100,
    autoround_config=lambda: _nv_autoround(4, 16, 4),
    quantize_dequantize=_nvfp4_export_aligned_rtn,
    # activations: per-group dynamic RTN, NOT the export codec — see
    # _nvfp4_export_aligned_rtn docstring (batch-dependence).
    activation_quantize_dequantize=_make_rtn("fp4_e2m1", 16),
))
register_format(FormatSpec(
    name="NVFP4A16",
    weight_bits=4, group_size=16, scale_bits=8, scale_dtype_name="fp8_e4m3",
    weight_element_dtype="fp4_e2m1", act_bits=None,
    family="nv", min_capability_sm=100,
    autoround_config=lambda: _nv_autoround(4, 16, 16),
    quantize_dequantize=_nvfp4_export_aligned_rtn,
    activation_quantize_dequantize=lambda x: x,
))
# NVFP4 2:4-structured-sparse (GB10 sm_121a). 2 of every 4 weights along K are
# kept (top-magnitude) + NVFP4-quantized; ~3.5 bpp (2 weight + 1 meta + 0.5
# scale). The mxf4nvf4 sparse MMA runs ~1 PFLOP (2x dense) -> 2x prefill; the
# ~3.0/4.0 weight+meta byte ratio -> ~1.25-1.3x decode. 50% structured pruning
# is lossy, so this format is assigned ONLY to the least-sensitive standalone
# Linears, and by PINNING (prismaquant.pin_2of4), not by the allocator DP: the
# weight-MSE surrogate over-predicts 2:4 damage and pre-filters it, so the
# consensus pin-set (h_trace x mean_sq_weight ranking, conservative byte
# budget) bypasses the surrogate by construction. exportable_to_vllm=True: the
# sparse mma.sp W4A4-2of4 serving scheme is a first-class scheme in the KVarN
# g5 fork image (vllm-kvarn:sm121-...-g5; see docs/gb10-lowbit-sparse-
# optimization.md §1.6 + prismaquant/sparse_nvfp4.py + prismaquant/pin_2of4.py).
register_format(FormatSpec(
    name="NVFP4_2of4",
    # GPU-validated on GB10 sm_121a (M2 roundtrip relL2 1.6e-3 vs dense-NVFP4
    # of the same 2:4-pruned weight). Export emits the CUTLASS-compressed
    # (weight_a_comp, weight_e, weight_sfa) on-disk artifacts via
    # export_native_compressed.py; served by the W4A4-2of4 sparse block-scaled
    # GEMM consolidated into the KVarN g5 fork image (the separate derived
    # images dgx-vllm-eugr-nvfp4-2of4 / -nightly-mxfp6 were deleted at G5).
    # Research serving bridge, not a production default; placement is the
    # sensitivity-ranked consensus pin-set (prismaquant.pin_2of4), not a
    # (mythical) allocator KL-guard.
    exportable_to_vllm=True,
    weight_bits=4, group_size=16, scale_bits=8, scale_dtype_name="fp8_e4m3",
    weight_element_dtype="fp4_e2m1",
    sparsity_keep=0.5, meta_bits_per_param=1.0,
    act_bits=4, act_dtype_name="fp4_e2m1", act_group_size=16,
    family="nv", min_capability_sm=121,
    autoround_config=lambda: _nv_autoround(4, 16, 4),
    quantize_dequantize=nvfp4_2of4_qdq,
    activation_quantize_dequantize=_make_rtn("fp4_e2m1", 16),
))

# NVFP4_CB_K* — the graded codebook (Gridbook "prismaquant" quant_method) rungs.
# A rung spends k index bits per 8-weight subvector into a POOLED, grid-valued
# E2M1 codebook, plus the two-tier v2 scale plane, so one 256-weight superblock
# costs `nvfp4_cb_formats.nvfp4_cb_type_size(k, "fp4", "two_tier")` = 4k+9 bytes
# and effective_bits = k/8 + 0.28125 exactly (k=12 -> 1.78125, k=13 -> 1.90625,
# k=16 -> 2.28125, k=24 -> 3.28125). The single-tier (weight_bits, group_size,
# scale_bits) fields below follow the GGUF precedent above: weight_bits carries
# the whole bytes-per-8-weights the index plane costs and scale_bits carries
# EVERYTHING else in the superblock, so memory_bytes_for_shape reproduces
# 4k+9 B / 256 weights with no special case.
#
# This is the near-continuous bpp axis the DP knapsack was built for: 8..24
# spans 1.28-3.28 bpp in 0.125-bpp steps, against NVFP4's single 4.5 rung. It
# is registered here so the allocator can PRICE a CB assignment; it is not by
# itself a build. Two things gate a production run on it:
#   * exportable_to_vllm=False — this exporter has no CB writer and this fork
#     has no compressed-tensors CB scheme; CB artifacts come out of the
#     external hy3 encode/pack chain. Registry-level serving truth means these
#     rungs are masked from every vllm_* profile menu and admitted only under
#     `research`. Flipping this flag requires an export path, not an edit.
#   * COST ROWS. §5.7 of the audit: the solve is sub-second, its inputs are
#     days — rendering each candidate stack at each rung at the QUALITY tier
#     runs 80-716 s/layer, driven by sub-table size (C24 2^12/sub = 716 s,
#     C16 2^8 = 96 s, C13 ~= 80 s). `quantize_dequantize` below is the FAST
#     (RTN-nearest, no Hessian, no OBS) tier precisely so a cost sweep is
#     affordable; the fast-tier error is an upper bound on the quality-tier
#     error at the same rung, and `allocator --cb-rung-cost-model` extrapolates
#     unmeasured rungs from measured anchors rather than rendering them.
# EVERY integer k in 8..24, not a hand-picked subset. The external tier-spec
# chain is a strict superset in the BREAKING direction: `make_tier_spec.py`
# emits `f"NVFP4_CB_K{CB_RUNG_K[rung]}"` for any rung in
# `{f"C{k}": k for k in range(24, 7, -1)}`, and `verify_spec.CB_RUNG_BPP`
# prices every k in 8..24 — so a recipe citing C9/C14/C15/C17-C19/C21-C23
# produces a name this registry would KeyError on and `canonicalize_format`
# would hard-reject, at the far end of an encode. type_size is 4k+9 and
# effective_bits is k/8 + 0.28125 for every integer k (verified against
# `nvfp4_cb_formats.nvfp4_cb_type_size` for all 17), so there is no rung in
# the range the byte model cannot price exactly.
NVFP4_CB_RUNGS = tuple(range(8, 25))


def _nvfp4_cb_qdq(k: int):
    """Fast-tier (RTN-nearest) CB round-trip: the cheap cost-row renderer.

    Doubly conservative by construction — no OBS error propagation AND the
    DEFAULT LATTICE codebook rather than a pooled learned one (a FormatSpec
    qdq is `w -> w`, so there is nowhere to hand it the learn corpus). Both
    effects raise the error, so a rung's fast-tier cost row is an upper bound
    on what the production encode achieves at that rung, never an optimistic
    one. Use it to get the SHAPE of the rung axis cheaply; anchor the LEVEL
    with a measured quality-tier row (see the allocator's rung cost model).
    """
    def _qdq(w: torch.Tensor) -> torch.Tensor:
        from prismaquant import nvfp4_cb_formats as cb

        fields = cb.nvfp4_cb_fields(
            w.float(), k, grid="fp4", mode="product",
            scale_coding=cb.SCALE_CODING_TWO_TIER, encode_tier="fast")
        out = cb.nvfp4_cb_reconstruct(fields, k, grid="fp4", mode="product")
        return out.reshape(w.shape).to(w.dtype)

    return _qdq


def _make_nvfp4_cb_spec(k: int) -> FormatSpec:
    # 4k+9 B per 256 weights == 32*(k//8) B of index plane + the remainder;
    # scale_bits is per 256-weight group and must stay byte-aligned (it is:
    # 32k + 72 - 256*(k//8) is a multiple of 8 for every integer k).
    weight_bits = k // 8
    scale_bits = 32 * k + 72 - 256 * weight_bits
    return FormatSpec(
        name=f"NVFP4_CB_K{k}",
        exportable_to_vllm=False,
        weight_bits=weight_bits, group_size=256,
        scale_bits=scale_bits, scale_dtype_name="cb_two_tier_v2",
        weight_element_dtype=f"nvfp4_cb_k{k}",
        act_bits=None,
        family="cb", min_capability_sm=100,
        autoround_config=(lambda k=k: dict(
            bits=4, group_size=256, sym=True, data_type="nvfp4_cb", cb_k=k,
            act_bits=16, act_data_type="float")),
        quantize_dequantize=_nvfp4_cb_qdq(k),
        activation_quantize_dequantize=lambda x: x,
    )


for _cb_k in NVFP4_CB_RUNGS:
    register_format(_make_nvfp4_cb_spec(_cb_k))
    # Accept the program's short rung names (C13, C16, ...) at every input
    # boundary — recipe_bytes.RUNGS / make_tier_spec.CB_RUNG_K speak that
    # dialect and hand-written layer_configs will too.
    FORMAT_ALIASES[f"C{_cb_k}"] = f"NVFP4_CB_K{_cb_k}"
del _cb_k


def nvfp4_cb_rung_k(name: str) -> int | None:
    """Return the rung's k for a CB format name, else None."""
    spec = REGISTRY.get(canonical_format_name(name))
    if spec is None or spec.family != "cb":
        return None
    return int(spec.name.rsplit("K", 1)[-1])


# MXFP3 / MXFP4 / MXFP8_E4M3 / MXFP8_E5M2 / MXFP6 variants
# (OCP MX, group_size=32, E8M0 scales)
# All MX formats use mx_scale=True so RTN models the actual E8M0 power-of-two
# per-block scale used by the serving path. Without this the measured RTN
# error would be slightly optimistic vs what the kernel actually produces.

# MXFP3_E2M0 — 3-bit MX-style serving format for GB10 (Blackwell sm_121a).
# Element = fp3_e2m0 (1 sign + 2 exp + 0 mantissa, magnitude grid {0,1,2,4}),
# group_size 32 with a uint8 E8M0 power-of-two scale. On GB10 decode is
# DRAM-bandwidth-bound, so a 3-bit weight reads fewer bytes and decodes faster
# than NVFP4 IF streamed coalesced. The validated micro-bench
# (spike_packed3_bandwidth.py) proved the p3_uint4 packing (10 codes / uint32
# word, codes never straddle a 32-bit boundary) streams at ~86% of peak DRAM
# bandwidth (~1.35x NVFP4 weights/sec) — beating the sub-byte coalescing wall
# that forced MXFP6 onto its 8-bpp codes8 fallback. The element is a minifloat
# (not INT3) because the pow2-snapped E8M0 scale leaves a full octave of
# intra-group dynamic range that only an exponent-bearing element captures
# efficiently (measured ~2-2.4x lower group-32 RTN MSE vs INT3).
#
# exportable_to_vllm=True: the export packer + vLLM Tier-2 kernels
# (vllm_patches/mxfp3) are authored, CPU-round-trip validated, AND served by
# the fork-derived image dgx-vllm-eugr-nightly-mxfp6mxfp3 (p3_uint4 Triton
# MoE scheme via compressed-tensors). Like MXFP6 this is a research serving
# bridge — derived image only, not a production default.
register_format(FormatSpec(
    name="MXFP3_E2M0",
    exportable_to_vllm=True,
    weight_bits=3, group_size=32, scale_bits=8, scale_dtype_name="uint8_e8m0",
    weight_element_dtype="fp3_e2m0", act_bits=None,
    family="mx", min_capability_sm=100,
    autoround_config=lambda: _mx_autoround(3, 32, 16, "fp3_e2m0"),
    quantize_dequantize=_make_rtn("fp3_e2m0", 32, mx_scale=True),
    activation_quantize_dequantize=lambda x: x,
))
register_format(FormatSpec(
    name="MXFP4",
    weight_bits=4, group_size=32, scale_bits=8, scale_dtype_name="uint8_e8m0",
    weight_element_dtype="fp4_e2m1", act_bits=4, act_dtype_name="fp4_e2m1",
    act_group_size=32, family="mx", min_capability_sm=100,
    autoround_config=lambda: _mx_autoround(4, 32, 4, "fp4_e2m1"),
    quantize_dequantize=_make_rtn("fp4_e2m1", 32, mx_scale=True),
    activation_quantize_dequantize=_make_rtn("fp4_e2m1", 32, mx_scale=True),
))
register_format(FormatSpec(
    name="MXFP6_E3M2",
    # Tier-1 dequant serving bridge: loads/generates via the fork-derived
    # vLLM image (vllm_patches/mxfp6, dgx-vllm-eugr-nightly-mxfp6). BF16
    # residency + throughput — research serving, NOT a production default.
    exportable_to_vllm=True,
    weight_bits=6, group_size=32, scale_bits=8, scale_dtype_name="uint8_e8m0",
    weight_element_dtype="fp6_e3m2", act_bits=6, act_dtype_name="fp6_e3m2",
    act_group_size=32, family="mx", min_capability_sm=100,
    autoround_config=lambda: _mx_autoround(6, 32, 6, "fp6_e3m2"),
    quantize_dequantize=_make_rtn("fp6_e3m2", 32, mx_scale=True),
    activation_quantize_dequantize=_make_rtn("fp6_e3m2", 32, mx_scale=True),
))
register_format(FormatSpec(
    name="MXFP6_E2M3",
    # Tier-1 dequant serving bridge (see MXFP6_E3M2 note).
    exportable_to_vllm=True,
    weight_bits=6, group_size=32, scale_bits=8, scale_dtype_name="uint8_e8m0",
    weight_element_dtype="fp6_e2m3", act_bits=6, act_dtype_name="fp6_e2m3",
    act_group_size=32, family="mx", min_capability_sm=100,
    autoround_config=lambda: _mx_autoround(6, 32, 6, "fp6_e2m3"),
    quantize_dequantize=_make_rtn("fp6_e2m3", 32, mx_scale=True),
    activation_quantize_dequantize=_make_rtn("fp6_e2m3", 32, mx_scale=True),
))
# MXFP6 p6_uint4 — the COALESCED Tier-2 packed layout (docs/gb10-lowbit-sparse-
# optimization.md §2). Identical fp6 element + E8M0 RTN math as the quark
# MXFP6_E3M2/E2M3 above (same quantize_dequantize, so render/MSE scoring is
# bit-identical) — ONLY the on-disk packing differs: 5 fp6 codes per uint32
# word (non-straddling) instead of quark Pack_fp6 (4 codes / 3 bytes,
# straddling). The export packer emits the distinct
# `mxfp6-{e3m2,e2m3}-p6uint4-pack-quantized` format string and the fork's
# coalesced Triton kernels (vllm_patches/mxfp6) consume it: the kernel reads
# flat uint32 words and unpacks `(word >> 6j) & 0x3F` at ~86%-of-peak
# coalescing, the actual fix for the sub-byte stall that forced the quark path
# onto its 8-bpp codes8 fallback. This is the PREFERRED packed/Tier-2 layout;
# the quark variants stay the Tier-1 quality-validation + Tier-3 (CUTLASS)
# layout.
#
# exportable_to_vllm=False, min_capability_sm=121: the export packer + the
# coalesced dequant twin are CPU-round-trip + parity validated, but the GPU
# Triton GEMM correctness, the AGENTS.md rule-4 TPS gate on target shapes, and
# the eugr-mxfp6 image rebuild are still pending the DGX. Flip to True only
# after those pass (mirrors the GPU-unproven low-bit codecs in §3).
register_format(FormatSpec(
    name="MXFP6_E3M2_P6UINT4",
    exportable_to_vllm=False,
    weight_bits=6, group_size=32, scale_bits=8, scale_dtype_name="uint8_e8m0",
    weight_element_dtype="fp6_e3m2", act_bits=6, act_dtype_name="fp6_e3m2",
    act_group_size=32, family="mx", min_capability_sm=121,
    autoround_config=lambda: _mx_autoround(6, 32, 6, "fp6_e3m2"),
    quantize_dequantize=_make_rtn("fp6_e3m2", 32, mx_scale=True),
    activation_quantize_dequantize=_make_rtn("fp6_e3m2", 32, mx_scale=True),
))
register_format(FormatSpec(
    name="MXFP6_E2M3_P6UINT4",
    exportable_to_vllm=False,
    weight_bits=6, group_size=32, scale_bits=8, scale_dtype_name="uint8_e8m0",
    weight_element_dtype="fp6_e2m3", act_bits=6, act_dtype_name="fp6_e2m3",
    act_group_size=32, family="mx", min_capability_sm=121,
    autoround_config=lambda: _mx_autoround(6, 32, 6, "fp6_e2m3"),
    quantize_dequantize=_make_rtn("fp6_e2m3", 32, mx_scale=True),
    activation_quantize_dequantize=_make_rtn("fp6_e2m3", 32, mx_scale=True),
))
register_format(FormatSpec(
    name="MXFP8_E4M3",  # explicit name for the canonical variant
    weight_bits=8, group_size=32, scale_bits=8, scale_dtype_name="uint8_e8m0",
    weight_element_dtype="fp8_e4m3", act_bits=8, act_dtype_name="fp8_e4m3",
    act_group_size=32, family="mx", min_capability_sm=100,
    autoround_config=lambda: _mx_autoround(8, 32, 8, "fp8_e4m3"),
    quantize_dequantize=_mxfp8_e4m3_weight_rtn,
    activation_quantize_dequantize=_mxfp8_e4m3_activation_vllm_rtn,
))
register_format(FormatSpec(
    name="MXFP8_E5M2",  # wider dynamic range, less mantissa precision
    exportable_to_vllm=False,
    weight_bits=8, group_size=32, scale_bits=8, scale_dtype_name="uint8_e8m0",
    weight_element_dtype="fp8_e5m2", act_bits=8, act_dtype_name="fp8_e5m2",
    act_group_size=32, family="mx", min_capability_sm=100,
    autoround_config=lambda: _mx_autoround(8, 32, 8, "fp8_e5m2"),
    quantize_dequantize=_make_rtn("fp8_e5m2", 32, mx_scale=True),
    activation_quantize_dequantize=_make_rtn("fp8_e5m2", 32, mx_scale=True),
))
register_format(FormatSpec(
    name="MXFP8A16",
    weight_bits=8, group_size=32, scale_bits=8, scale_dtype_name="uint8_e8m0",
    weight_element_dtype="fp8_e4m3", act_bits=None,
    family="mx", min_capability_sm=80,  # W8A16 works on Marlin
    autoround_config=lambda: _mx_autoround(8, 32, 16, "fp8_e4m3"),
    quantize_dequantize=_mxfp8_e4m3_weight_rtn,
    activation_quantize_dequantize=lambda x: x,
))

# Plain FP8 (per-output-channel FP32 scale on weights, no microscaling).
# vLLM-native serving path; works on Hopper (sm_90) and Blackwell (sm_100+).
register_format(FormatSpec(
    name="FP8_E4M3",
    weight_bits=8, group_size=0, scale_bits=32, scale_dtype_name="fp32",
    weight_element_dtype="fp8_e4m3", act_bits=8, act_dtype_name="fp8_e4m3",
    act_group_size=0, family="fp", min_capability_sm=90,
    autoround_config=lambda: _plain_fp8_autoround("fp8_e4m3", 8),
    quantize_dequantize=_make_plain_fp8_weight_rtn(
        torch.float8_e4m3fn, 448.0,
    ),
    activation_quantize_dequantize=_make_plain_fp8_activation_vllm_rtn(
        torch.float8_e4m3fn, 448.0,
    ),
))
register_format(FormatSpec(
    name="FP8_E5M2",
    weight_bits=8, group_size=0, scale_bits=32, scale_dtype_name="fp32",
    weight_element_dtype="fp8_e5m2", act_bits=8, act_dtype_name="fp8_e5m2",
    act_group_size=0, family="fp", min_capability_sm=90,
    autoround_config=lambda: _plain_fp8_autoround("fp8_e5m2", 8),
    quantize_dequantize=_make_plain_fp8_weight_rtn(
        torch.float8_e5m2, 57344.0,
    ),
    activation_quantize_dequantize=_make_plain_fp8_activation_vllm_rtn(
        torch.float8_e5m2, 57344.0,
    ),
))

# INT8 per-channel / INT4 per-group
register_format(FormatSpec(
    name="INT8_W8A16",
    exportable_to_vllm=False,
    weight_bits=8, group_size=0, scale_bits=16, scale_dtype_name="fp16",
    weight_element_dtype="int8",
    family="int", min_capability_sm=70,
    autoround_config=lambda: _int_autoround(8, -1, 16),
    quantize_dequantize=lambda w: _rtn_uniform_int(w, 8, 0),
    activation_quantize_dequantize=lambda x: x,
))
register_format(FormatSpec(
    name="INT4_W4A16_g128",
    exportable_to_vllm=False,
    weight_bits=4, group_size=128, scale_bits=16, scale_dtype_name="fp16",
    weight_element_dtype="int4",
    family="int", min_capability_sm=70,
    autoround_config=lambda: _int_autoround(4, 128, 16),
    quantize_dequantize=lambda w: _rtn_uniform_int(w, 4, 128),
    activation_quantize_dequantize=lambda x: x,
))
# Research-only INT3 baseline for the 3-bit element study (group_size 32 to
# match MXFP3_E2M0's scale granularity). Symmetric uniform-integer levels
# {0,±1,±2,±3} with a continuous fp16 max-abs scale — NOT the MX E8M0 grid,
# so it is not the p3_uint4 serving format. Kept exportable_to_vllm=False:
# this is the quality-comparison control that justifies choosing the e2m0
# minifloat element over a uniform integer at 3-bit (see MXFP3_E2M0).
register_format(FormatSpec(
    name="INT3_W3A16_g32",
    exportable_to_vllm=False,
    weight_bits=3, group_size=32, scale_bits=16, scale_dtype_name="fp16",
    weight_element_dtype="int3",
    family="int", min_capability_sm=70,
    autoround_config=lambda: _int_autoround(3, 32, 16),
    quantize_dequantize=lambda w: _rtn_uniform_int(w, 3, 32),
    activation_quantize_dequantize=lambda x: x,
))

# 2-bit and 1-bit formats (docs/gb10-lowbit-sparse-optimization.md §3) — for
# extreme avg-bit reduction on huge models, the allocator assigns 1-2 bit to
# the MOST ROBUST Linears only (KL-guarded), higher precision elsewhere.
#
# All three below are exportable_to_vllm=False (the coalesced p2_uint4 / bin1
# serving kernels are NOT built yet — see §3/§4: clone the vllm_patches/mxfp3
# stack) and min_capability_sm=121 (GB10 Blackwell sm_121a, the only target).
# The packed codecs live in mx_formats.py (pack_p2_uint4 / pack_bin1); these
# registrations carry the RTN reference + bit accounting for the allocator.

# MXFP2_E1M1 — 2-bit MX-style minifloat (element = e1m1 no-zero grid
# {+/-1, +/-1.5}), group_size 32 with a uint8 E8M0 power-of-two scale. Paired
# with INT2_W2A16_g32 below EXACTLY as MXFP3_E2M0 is paired with INT3_W3A16_g32:
# the minifloat is the hypothesised winner (octave-spanning element composes
# with the E8M0 scale), the INT2 control is the uniform-integer baseline, and
# the choice is settled by a measured group-32 RTN MSE sweep on the DGX (the
# open 2-bit question in §3). effective_bits = 2 + 8/32 = 2.25 bpp.
register_format(FormatSpec(
    name="MXFP2_E1M1",
    exportable_to_vllm=False,
    weight_bits=2, group_size=32, scale_bits=8, scale_dtype_name="uint8_e8m0",
    weight_element_dtype="e1m1_2bit", act_bits=None,
    family="mx", min_capability_sm=121,
    autoround_config=lambda: _mx_autoround(2, 32, 16, "e1m1_2bit"),
    quantize_dequantize=_make_rtn("e1m1_2bit", 32, mx_scale=True),
    activation_quantize_dequantize=lambda x: x,
))
# Research-only INT2 baseline for the 2-bit element study (group_size 32 to
# match MXFP2_E1M1's scale granularity). Symmetric uniform-integer levels
# {-2,-1,0,1} with a continuous fp16 max-abs scale — NOT the MX E8M0 grid.
# Kept exportable_to_vllm=False: the quality-comparison control that will
# justify (or overturn) the e1m1 minifloat element at 2-bit, settled by the
# CPU/DGX MSE sweep. effective_bits = 2 + 16/32 = 2.5 bpp.
register_format(FormatSpec(
    name="INT2_W2A16_g32",
    exportable_to_vllm=False,
    weight_bits=2, group_size=32, scale_bits=16, scale_dtype_name="fp16",
    weight_element_dtype="int2",
    family="int", min_capability_sm=121,
    autoround_config=lambda: _int_autoround(2, 32, 16),
    quantize_dequantize=lambda w: _rtn_uniform_int(w, 2, 32),
    activation_quantize_dequantize=lambda x: x,
))
# BIN1_W1A16_g32 — 1-bit binary (BitNet-b1 style), group_size 32. The two codes
# are {-1, +1} (sign bit); the per-group scale IS the magnitude (optimal scale =
# group mean|w|, see _rtn_binary). Packed 8 codes/byte via mx_formats.pack_bin1
# with the bit 0 -> -1 / bit 1 -> +1 decode convention. The fp16 per-group scale
# carries the magnitude, so effective_bits = 1 + 16/32 = 1.5 bpp.
register_format(FormatSpec(
    name="BIN1_W1A16_g32",
    exportable_to_vllm=False,
    weight_bits=1, group_size=32, scale_bits=16, scale_dtype_name="fp16",
    weight_element_dtype="bin1",
    family="int", min_capability_sm=121,
    autoround_config=lambda: _int_autoround(1, 32, 16),
    quantize_dequantize=lambda w: _rtn_binary(w, 32),
    activation_quantize_dequantize=lambda x: x,
))

# Passthrough for highest-precision layer when budget is loose
register_format(FormatSpec(
    name="BF16",
    weight_bits=16, group_size=0, scale_bits=0, scale_dtype_name="none",
    weight_element_dtype="bfloat16",
    family="fp", min_capability_sm=75,
    autoround_config=lambda: dict(bits=16, group_size=0,
                                   data_type="float", act_bits=16,
                                   act_data_type="float"),
    quantize_dequantize=lambda w: w.clone(),
    activation_quantize_dequantize=lambda x: x.clone(),
))

# Source-FP8 passthrough — for models that ship FP8-quantized (MiniMax
# M2/M2.7, DeepSeek V3, several NVIDIA releases). When the allocator
# picks this format for a Linear, the exporter copies the SOURCE FP8
# tensor (+ its weight_scale_inv block-scale tensor) verbatim into the
# output checkpoint — no dequant/requant round-trip. That preserves
# bit-exact the value the probe's BF16 view was dequanted from.
#
# quantize_dequantize is identity: given the probe's BF16 weight (which
# IS the lossless dequant of the source FP8 — every E4M3 code is
# exactly representable in bfloat16), re-quantizing to FP8_SOURCE gives
# back the SAME BF16 view. Cost is zero Δloss, as it should be.
#
# effective_bits = 8 + 32 / (128*128) ≈ 8.002 bpp (scale_inv is fp32
# at the 128×128 block granularity MiniMax ships; smaller than
# MXFP8_E4M3's 8.25 because the block is 128×128 not group-of-32).
register_format(FormatSpec(
    name="FP8_SOURCE",
    weight_bits=8, group_size=128, scale_bits=32, scale_dtype_name="fp32",
    weight_element_dtype="fp8_e4m3",
    scale_block_shape=(128, 128),
    act_bits=None,
    family="fp", min_capability_sm=89,
    autoround_config=lambda: dict(bits=8, group_size=128,
                                   data_type="fp8_e4m3", sym=True,
                                   act_bits=16, act_data_type="float"),
    quantize_dequantize=lambda w: w.clone(),
    activation_quantize_dequantize=lambda x: x.clone(),
))


# GGUF k-quants (llama.cpp / vLLM-GGUF serving lane) — two-tier superblock
# formats along the input dim: fp16 super-scale(s) per 256 + quantized
# per-sub-block scales (and mins for the asymmetric types). The single-tier
# (weight_bits, group_size, scale_bits) fields below are chosen so
# effective_bits_for_shape reproduces the exact fixed GGUF bpw:
# type_size*8/block_size (Q2_K 2.625, Q3_K 3.4375, Q4_K 4.5, Q5_K 5.5,
# Q6_K 6.5625, Q8_0 8.5) — scale_bits carries ALL non-element bytes of the
# superblock (sub-scales + mins + fp16 d/dmin), so the accounting is exact
# for shapes the legality gate admits (in_features % block == 0).
#
# quantize_dequantize routes through prismaquant.gguf_formats, whose field
# quantizers also feed the export byte packers — emulation and shipped
# bytes share one math path by construction. Activation emulation models
# the ggml MMQ/MMVQ compute path (activations quantized to Q8_1: per-32
# symmetric int8); the dequant fallback path is fp16 and strictly better,
# so the emulation is the conservative bound.
def _gguf_autoround(name: str, bits: int, gsize: int):
    return dict(
        bits=bits, group_size=gsize, sym=True, data_type="gguf",
        gguf_type=name, act_bits=8, act_group_size=32, act_sym=True,
        act_data_type="int", act_dynamic=True,
    )


def _make_gguf_spec(name: str, weight_bits: int, group_size: int,
                    scale_bits: int) -> FormatSpec:
    return FormatSpec(
        name=name,
        weight_bits=weight_bits, group_size=group_size,
        scale_bits=scale_bits, scale_dtype_name="kquant_two_tier",
        weight_element_dtype=f"gguf_{name.lower()}",
        act_bits=8, act_dtype_name="int8_q8_1", act_group_size=32,
        family="gguf", min_capability_sm=60,
        autoround_config=(
            lambda name=name, weight_bits=weight_bits, group_size=group_size:
            _gguf_autoround(name, weight_bits, group_size)
        ),
        quantize_dequantize=make_gguf_qdq(name),
        activation_quantize_dequantize=(
            lambda x: _rtn_uniform_int(x, 8, 32, symmetric=True)
        ),
    )


register_format(_make_gguf_spec("Q2_K", 2, 256, 160))   # 84 B / 256 = 2.625
register_format(_make_gguf_spec("Q3_K", 3, 256, 112))   # 110 B / 256 = 3.4375
register_format(_make_gguf_spec("Q4_K", 4, 256, 128))   # 144 B / 256 = 4.5
register_format(_make_gguf_spec("Q5_K", 5, 256, 128))   # 176 B / 256 = 5.5
register_format(_make_gguf_spec("Q6_K", 6, 256, 144))   # 210 B / 256 = 6.5625
register_format(_make_gguf_spec("Q8_0", 8, 32, 16))     # 34 B / 32 = 8.5

# GGUF IQ family (sub-Q2_K grid codebooks + non-linear 4-bit). scale_bits
# again carries all non-element superblock bytes so effective_bits reproduces
# the exact ggml bpw (type_size*8/block); see prismaquant/gguf_iq_formats.py
# for the field quantizers / byte layouts. IQ4_NL is the only block-32 rung —
# the one usable when in_features % 256 != 0.
register_format(_make_gguf_spec("IQ2_XXS", 2, 256, 16))   # 66 B / 256 = 2.0625
register_format(_make_gguf_spec("IQ2_XS", 2, 256, 80))    # 74 B / 256 = 2.3125
register_format(_make_gguf_spec("IQ2_S", 2, 256, 144))    # 82 B / 256 = 2.5625
register_format(_make_gguf_spec("IQ3_XXS", 3, 256, 16))   # 98 B / 256 = 3.0625
register_format(_make_gguf_spec("IQ3_S", 3, 256, 112))    # 110 B / 256 = 3.4375
register_format(_make_gguf_spec("IQ4_XS", 4, 256, 64))    # 136 B / 256 = 4.25
register_format(_make_gguf_spec("IQ4_NL", 4, 32, 16))     # 18 B / 32 = 4.5


def list_formats(family: str | None = None) -> list[FormatSpec]:
    if family is None:
        return sorted(REGISTRY.values(), key=lambda s: s.effective_bits)
    return sorted((s for s in REGISTRY.values() if s.family == family),
                  key=lambda s: s.effective_bits)


def get_format(name: str) -> FormatSpec:
    canonical = canonical_format_name(name)
    if canonical not in REGISTRY:
        raise KeyError(f"Unknown format '{name}'. Available: "
                       f"{sorted((*REGISTRY.keys(), *FORMAT_ALIASES.keys()))}")
    return REGISTRY[canonical]


def nvfp4_activation_qdq_served(
    x: torch.Tensor,
    input_global_scale: float,
) -> torch.Tensor:
    """Serve-faithful NVFP4 activation quantize-dequantize.

    Emulates vLLM's runtime activation path for W4A4 NVFP4 with a static
    per-tensor ``input_global_scale`` G (the on-disk value): per 16-group
    along the last dim, the FP8-STORED block scale is
    ``sf = fp8_e4m3(amax/6 * G)`` and elements quantize on the E2M1 grid
    at effective scale ``sf / G``. This models the two effects the plain
    dynamic emulation misses (2026-07-02 audit, M18 residual + C1):
    subnormal/zeroed FP8 block scales when a block's amax is far below
    the calibration amax baked into G, and CLIPPING when a block's amax
    exceeds it. Requires ``x.shape[-1] % 16 == 0``; callers fall back to
    the dynamic path otherwise.
    """
    if x.shape[-1] % 16 != 0:
        raise ValueError(
            f"nvfp4_activation_qdq_served needs last dim % 16 == 0, "
            f"got {tuple(x.shape)}")
    g = float(input_global_scale)
    orig_shape = x.shape
    orig_dtype = x.dtype
    x2 = x.reshape(-1, x.shape[-1] // 16, 16).float()
    amax = x2.abs().amax(dim=-1, keepdim=True)
    s_real = amax / 6.0
    # FP8 snap of the stored scale in LOADED units (clamp before the
    # cast: torch's float8_e4m3fn cast is NOT saturating and mints NaN
    # above ~464).
    sf = (s_real * g).clamp(max=448.0)
    sf = sf.to(torch.float8_e4m3fn).float()
    s_used = sf / g
    # sf == 0 (block scale underflowed FP8): vLLM dequantizes the whole
    # block to exactly 0.
    safe = s_used.clamp_min(torch.finfo(torch.float32).tiny)
    q = (x2 / safe).clamp(-6.0, 6.0)
    cb = _codebook_on_device(
        _CODEBOOKS["fp4_e2m1"], device=q.device, dtype=torch.float32)
    idx = torch.bucketize(q.contiguous().abs(), cb[cb >= 0])
    pos = cb[cb >= 0]
    idx_lo = (idx - 1).clamp_min(0)
    idx_hi = idx.clamp_max(pos.numel() - 1)
    lo, hi = pos[idx_lo], pos[idx_hi]
    qa = q.abs()
    # ties toward zero, matching the export codec's _round_to_codebook
    choose_hi = (hi - qa).abs() < (qa - lo).abs()
    rounded = torch.where(choose_hi, hi, lo) * torch.sign(q)
    out = rounded * s_used
    out = torch.where(sf > 0, out, torch.zeros_like(out))
    return out.reshape(orig_shape).to(orig_dtype)
