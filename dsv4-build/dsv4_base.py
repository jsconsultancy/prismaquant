"""DSv4Base — the MXFP4->BF16 fused-stack loader `cb_encode_295b.phase_encode` needs.

`phase_encode` calls ``base.stack(layer, which)`` and expects a fused 3-D stack:
    gate_up_proj -> (E, 2*I, H)   from per-expert w1 (gate) and w3 (up)
    down_proj    -> (E, H,   I)   from per-expert w2

DeepSeek-V4-Flash-0731 ships its routed experts as MXFP4, per expert, 2-D:
    layers.{L}.ffn.experts.{e}.w{1,2,3}.weight   I8      [out, in//2]
    layers.{L}.ffn.experts.{e}.w{1,2,3}.scale    F8_E8M0 [out, in//32]

So this class does three things the HY3/Laguna `Base` did not have to: gather 256
per-expert 2-D tensors into one stack, dequantize MXFP4 on the way, and fuse
w1|w3 into gate_up. Dequantizing on the fly is not an optimisation — a
materialised BF16 copy of this checkpoint is ~554 GB.

NIBBLE ORDER IS NOT A GUESS. torch 2.11 has `float4_e2m1fn_x2` but neither its
CPU nor CUDA convert kernel is implemented in this build (both were tried; the
CUDA one raises a device-side assert), so the unpack is manual. The order is
taken from the serving engine's own source rather than from convention:

    vllm/models/deepseek_v4/common/ops/fused_compress_quant_cache.py:524
    "E2M1 4-bit values packed two per byte (low nibble first, then high)."

Statistics cannot verify this: swapping the nibbles of a byte permutes elements
2i and 2i+1, which live in the same 32-wide scale group, so every group-level
statistic is identical under both orders. It has to come from the spec.
"""
from __future__ import annotations

import json
import os

import torch
from safetensors import safe_open

# E2M1: bit3 = sign, bits2-1 = exponent, bit0 = mantissa.
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1_TABLE = torch.tensor(_E2M1 + [-v for v in _E2M1], dtype=torch.float32)

MX_GROUP = 32  # elements per E8M0 scale, along the input dim

GU, DN = "gate_up_proj", "down_proj"


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor,
                  out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """(rows, K//2) I8 + (rows, K//32) E8M0 -> (rows, K) dense.

    Returned in `out_dtype` (bf16 by default): a 256-expert fused gate_up stack
    is 8.6 GB in bf16 and 17.2 GB in fp32, and the fp32 copy does not fit the
    memory budget these boxes run under.
    """
    b = packed.view(torch.uint8)
    lut = E2M1_TABLE.to(b.device)
    lo = lut[(b & 0x0F).long()]
    hi = lut[((b >> 4) & 0x0F).long()]
    # low nibble first, then high -- see module docstring.
    vals = torch.stack((lo, hi), dim=-1).reshape(b.shape[0], -1)

    s = scale.view(torch.float8_e8m0fnu).to(torch.float32)
    if s.shape[1] * MX_GROUP != vals.shape[1]:
        raise ValueError(
            f"scale groups {s.shape} do not tile weight {tuple(vals.shape)} "
            f"at group {MX_GROUP}")
    return (vals * s.repeat_interleave(MX_GROUP, dim=1)).to(out_dtype)


class DSv4Base:
    """Drop-in replacement for `cb_encode_295b.Base`, MXFP4-aware."""

    def __init__(self, path: str, n_experts: int = 256,
                 dtype: torch.dtype = torch.bfloat16, device: str = "cpu"):
        self.path = path
        self.n_experts = n_experts
        self.dtype = dtype
        self.device = device
        with open(os.path.join(path, "model.safetensors.index.json")) as fh:
            self.wmap = json.load(fh)["weight_map"]
        self._handles: dict[str, object] = {}

    def _shard(self, key: str):
        fn = self.wmap[key]
        h = self._handles.get(fn)
        if h is None:
            # Handles are cached and closed explicitly in close(): re-opening per
            # tensor leaks ~4.7 GiB per layer in this safetensors build.
            h = safe_open(os.path.join(self.path, fn), framework="pt",
                          device="cpu")
            self._handles[fn] = h
        return h

    def _expert(self, layer: int, expert: int, w: str) -> torch.Tensor:
        base = f"layers.{layer}.ffn.experts.{expert}.{w}"
        h = self._shard(base + ".weight")
        packed = h.get_tensor(base + ".weight")
        scale = self._shard(base + ".scale").get_tensor(base + ".scale")
        return dequant_mxfp4(packed.to(self.device), scale.to(self.device),
                             self.dtype)

    def stack(self, layer: int, which: str) -> torch.Tensor:
        """(E, 2I, H) for gate_up, (E, H, I) for down — BF16, dense."""
        if which == GU:
            rows = [torch.cat((self._expert(layer, e, "w1"),
                               self._expert(layer, e, "w3")), dim=0)
                    for e in range(self.n_experts)]
        elif which == DN:
            rows = [self._expert(layer, e, "w2")
                    for e in range(self.n_experts)]
        else:
            raise ValueError(f"unknown stack {which!r}")
        return torch.stack(rows, dim=0)

    def close(self) -> None:
        self._handles.clear()
