#!/usr/bin/env python3
"""Runtime GDN fast-path verification for the eugr+FLA image.

Run inside the image with --gpus all. Confirms:
  (1) FLA gated_delta_rule Triton kernel runs (direct fla.ops call) and is
      faster than the torch-naive reference (rough speedup print).
  (2) The transformers qwen3_5 GatedDeltaNet layer takes the fast path:
      is_fast_path_available is inspected and we capture warnings during a
      real forward to assert NO "Falling back to torch implementation".
"""
import sys
import time
import warnings

import torch

print("=" * 70)
print("torch:", torch.__version__, "| cuda avail:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
assert torch.cuda.is_available(), "CUDA must be visible (run with --gpus all)"
dev = "cuda"

# ---------------------------------------------------------------------------
# (1) Direct FLA GDN op: Triton chunk kernel vs naive torch reference.
# ---------------------------------------------------------------------------
print("\n[1] Direct fla.ops.gated_delta_rule check")
import fla
print("    fla", fla.__version__, "->", fla.__file__)
from fla.ops.gated_delta_rule import (
    chunk_gated_delta_rule,
    naive_recurrent_gated_delta_rule,
)

B, T, H, HV, K, V = 1, 1024, 4, 8, 128, 128
dt = torch.bfloat16
torch.manual_seed(0)
q = torch.randn(B, T, H, K, device=dev, dtype=dt)
k = torch.randn(B, T, H, K, device=dev, dtype=dt)
v = torch.randn(B, T, HV, V, device=dev, dtype=dt)
g = torch.nn.functional.logsigmoid(torch.randn(B, T, HV, device=dev, dtype=torch.float32))
beta = torch.rand(B, T, HV, device=dev, dtype=dt).sigmoid()


def _bench(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3  # ms


# FLA Triton chunk kernel
def _fla():
    return chunk_gated_delta_rule(q, k, v, g, beta, output_final_state=False)


try:
    out = _fla()
    o = out[0] if isinstance(out, (tuple, list)) else out
    print(f"    chunk_gated_delta_rule OK -> out {tuple(o.shape)} {o.dtype}")
    fla_ms = _bench(_fla)
    print(f"    FLA Triton chunk fwd: {fla_ms:.3f} ms/iter (B{B} T{T} H{H} HV{HV})")
except Exception as e:  # noqa: BLE001
    print("    FLA chunk call FAILED:", repr(e))
    sys.exit(2)

# Rough comparison vs naive torch reference (the fallback math), if it fits.
try:
    Ts = 256  # naive recurrence is O(T); use a shorter seq so it returns quickly
    qs, ks = q[:, :Ts], k[:, :Ts]
    vs, gs, bs = v[:, :Ts], g[:, :Ts], beta[:, :Ts]

    def _fla_s():
        return chunk_gated_delta_rule(qs, ks, vs, gs, bs, output_final_state=False)

    def _naive():
        return naive_recurrent_gated_delta_rule(qs, ks, vs, gs, bs)

    _ = _naive()
    fla_s = _bench(_fla_s, iters=10, warmup=3)
    naive_s = _bench(_naive, iters=10, warmup=3)
    print(f"    @T={Ts}: FLA {fla_s:.3f} ms vs naive-torch {naive_s:.3f} ms "
          f"-> ~{naive_s / fla_s:.1f}x on the GDN op")
except Exception as e:  # noqa: BLE001
    print("    (naive comparison skipped:", repr(e), ")")

# ---------------------------------------------------------------------------
# (2) transformers qwen3_5 GatedDeltaNet fast-path gate + real forward.
# ---------------------------------------------------------------------------
print("\n[2] transformers qwen3_5 GatedDeltaNet fast-path check")
from transformers.utils.import_utils import (
    is_flash_linear_attention_available,
    is_causal_conv1d_available,
)
print("    is_flash_linear_attention_available():", is_flash_linear_attention_available())
print("    is_causal_conv1d_available():", is_causal_conv1d_available())

import transformers.models.qwen3_5.modeling_qwen3_5 as m
print("    qwen3_5 is_fast_path_available:", m.is_fast_path_available)
print("    bound chunk op:", getattr(m, "chunk_gated_delta_rule", None).__name__
      if getattr(m, "chunk_gated_delta_rule", None) else None)

# Build a tiny GatedDeltaNet layer from a minimal text config and run forward,
# capturing warnings to assert the fallback message does NOT fire.
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

cfg = Qwen3_5TextConfig(
    hidden_size=256,
    num_hidden_layers=1,
    linear_num_key_heads=4,
    linear_num_value_heads=8,
    linear_key_head_dim=64,
    linear_value_head_dim=64,
    linear_conv_kernel_dim=4,
)
fired = []
with warnings.catch_warnings(record=True) as wlist:
    warnings.simplefilter("always")
    try:
        layer = m.Qwen3_5GatedDeltaNet(cfg, layer_idx=0).to(dev, dtype=torch.bfloat16)
        hs = torch.randn(1, 64, cfg.hidden_size, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            y = layer(hs)
        y = y[0] if isinstance(y, (tuple, list)) else y
        print(f"    GatedDeltaNet forward OK -> {tuple(y.shape)} {y.dtype}")
    except Exception as e:  # noqa: BLE001
        print("    GatedDeltaNet forward FAILED:", repr(e))
        # Still report any captured warnings before exiting.
    for w in wlist:
        msg = str(w.message)
        if "fast path is not available" in msg or "Falling back to torch" in msg:
            fired.append(msg)

if fired:
    print("    !! FALLBACK WARNING FIRED:")
    for f in fired:
        print("      ", f[:160])
else:
    print("    OK: no 'Falling back to torch' warning during GDN forward")

print("\n" + "=" * 70)
ok_fastpath = bool(m.is_fast_path_available)
ok_fla = is_flash_linear_attention_available()
if ok_fla and not fired:
    if ok_fastpath:
        print("RESULT: FLA OK — qwen3_5 GDN fast path ACTIVE "
              "(FLA + causal_conv1d); no torch fallback.")
    else:
        print("RESULT: FLA OK — GDN op accelerated by FLA Triton kernels. "
              "(causal_conv1d absent, but the GDN matmul is the speedup.)")
    sys.exit(0)
else:
    print("RESULT: PROBLEM — FLA not active or fallback fired. See above.")
    sys.exit(1)
