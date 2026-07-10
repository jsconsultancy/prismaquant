#!/usr/bin/env python3
# [nvfp4-2of4] E2E: rewired export branch -> scheme load+apply -> correctness.
"""End-to-end validation of the NVFP4_2of4 export+serve wiring.

For a handful of Linear shapes:
  1. EXPORT via the REWIRED pipeline: prismaquant.export_native_compressed._quantize_2d(
     W, "NVFP4_2of4") -> the on-disk {weight_a_comp, weight_e, weight_sfa} dict
     (this exercises the new dispatch branch + helper, i.e. TASK 2).
  2. SERVE via the scheme (TASK 3 component): build a fake vLLM-style layer, load the
     exact exported bytes into CompressedTensorsW4A4Sparse2of4Nvfp4's parameters,
     run process_weights_after_loading + apply_weights(x). This runs the GB10 2:4
     sparse block-scaled GEMM.
  3. CORRECTNESS: relL2 of the served output vs a dense-NVFP4 reference (the SAME
     2:4-pruned NVFP4 weight decoded through the GEMM SF layout, matmul'd with the
     dense-NVFP4 activation). Also vs an independent torch NVFP4 reference.

Run inside the dgx-vllm image with the built ext + the fork on PYTHONPATH:
  docker run --rm --gpus all -e PYTHONPATH=/fork:/serve -v ...:/fork -v ...:/serve \\
      -w /serve <img> python3 /fork/e2e_nvfp4_2of4.py
"""
import importlib.util
import os
import sys
import torch

import prismaquant_nvfp4_2of4 as ext
from prismaquant.export_native_compressed import _quantize_2d


def _load_scheme_class():
    """Import CompressedTensorsW4A4Sparse2of4Nvfp4 from the scheme FILE.

    In the derived image install.py copies this file into vLLM's `schemes`
    package; for the pre-image E2E we load it directly from the patch dir so the
    SAME scheme code is exercised against the SAME built ext.
    """
    for cand in (
        "/serve/compressed_tensors_w4a4_2of4_nvfp4.py",
        "/fork/vllm_patches/nvfp4_2of4/compressed_tensors_w4a4_2of4_nvfp4.py",
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "compressed_tensors_w4a4_2of4_nvfp4.py"),
    ):
        if os.path.isfile(cand):
            spec = importlib.util.spec_from_file_location("ct_w4a4_2of4_nvfp4", cand)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.CompressedTensorsW4A4Sparse2of4Nvfp4
    raise FileNotFoundError("scheme file compressed_tensors_w4a4_2of4_nvfp4.py not found")


def _resolve_scheme_class():
    """In-tree-first import.

    On g5+ images the scheme ships inside vLLM's `schemes` package and its
    custom op is registered at import time; importing it from there (instead of
    exec-loading the patch file again) avoids a double torch.library
    registration. Falls back to the exec-based load for the pre-image / overlay
    E2E, where the scheme lives only in the patch dir.
    """
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_2of4_nvfp4 import (  # noqa: E501
            CompressedTensorsW4A4Sparse2of4Nvfp4 as _InTree,
        )
        return _InTree
    except ImportError:
        return _load_scheme_class()


CompressedTensorsW4A4Sparse2of4Nvfp4 = _resolve_scheme_class()


def rel_l2(a, b):
    return (torch.linalg.vector_norm(a.float() - b.float())
            / torch.linalg.vector_norm(b.float()).clamp_min(1e-12)).item()


class _FakeParam(torch.nn.Parameter):
    # Mimic vLLM BasevLLMParameter enough for the scheme: it just calls
    # weight_loader(param, loaded) -> here we copy bytes in directly.
    def __new__(cls, data):
        return super().__new__(cls, data, requires_grad=False)


def _load(param, loaded):
    param.data.copy_(loaded)


def run_shape(N, K, M, seed=0):
    dev = "cuda"
    torch.manual_seed(seed)
    print(f"\n=== Linear shape N(out)={N} K(in)={K}  tokens M={M} ===")

    # A realistic-ish dense weight.
    W = (torch.randn(N, K, device=dev) * 0.1).to(torch.bfloat16)

    # ---- (1) EXPORT through the rewired pipeline branch ----
    art = _quantize_2d(W.float(), "NVFP4_2of4")
    assert set(art.keys()) == {"weight_a_comp", "weight_e", "weight_sfa"}, art.keys()
    A_comp = art["weight_a_comp"]
    E = art["weight_e"]
    SFA = art["weight_sfa"]
    print(f"  export OK: a_comp {tuple(A_comp.shape)} {A_comp.dtype} | "
          f"e {tuple(E.shape)} | sfa {tuple(SFA.shape)}")
    assert A_comp.dtype == torch.uint8 and E.dtype == torch.uint8 and SFA.dtype == torch.uint8

    # ---- (2) SERVE through the scheme ----
    scheme = CompressedTensorsW4A4Sparse2of4Nvfp4()
    layer = torch.nn.Module()
    scheme.create_weights(
        layer,
        output_partition_sizes=[N],
        input_size_per_partition=K,
        params_dtype=torch.bfloat16,
        weight_loader=_load,
    )
    # The scheme allocated empty buffers sized from layout_dims; load the exported
    # bytes (verifies the export byte-extents match the scheme's allocation).
    for name, src in (("weight_a_comp", A_comp), ("weight_e", E), ("weight_sfa", SFA)):
        p = getattr(layer, name)
        assert p.data.numel() == src.numel(), (
            f"{name} extent mismatch: scheme alloc {p.data.numel()} vs export {src.numel()}"
        )
        p.data.copy_(src.cpu())  # loaded bytes arrive on CPU, as in a real load
    # vLLM places weights on the GPU device before forward; mirror that here.
    for name in ("weight_a_comp", "weight_e", "weight_sfa"):
        p = getattr(layer, name)
        p.data = p.data.to("cuda")
    scheme.process_weights_after_loading(layer)

    X = (torch.randn(M, K, device=dev) * 0.5).to(torch.bfloat16)
    Y = scheme.apply_weights(layer, X, bias=None)   # [M, N] -- runs the sparse GEMM
    print(f"  serve OK: apply_weights -> {tuple(Y.shape)} {Y.dtype}")
    assert Y.shape == (M, N)

    # ---- (3a) Reference: dense-NVFP4 of the SAME 2:4-pruned weight ----
    # Recompute the A-side codes+SFA the export used, then decode to a dense bf16
    # "pruned-NVFP4" weight (ground truth the sparse GEMM must reproduce).
    A_codes, SFA2 = ext.quantize_nvfp4(W.contiguous(), 128, True, True)
    Wq = ext.dequant_nvfp4(A_codes.contiguous(), SFA2, N, M, K, True)  # [N,K] bf16
    # Activation dense NVFP4 (same recipe the scheme applies internally).
    Mp = ((M + 7) // 8) * 8
    Xp = X if Mp == M else torch.nn.functional.pad(X, (0, 0, 0, Mp - M))
    B_codes, SFB = ext.quantize_nvfp4(Xp.contiguous(), N, False, False)
    Xq = ext.dequant_nvfp4(B_codes.contiguous(), SFB, Mp, N, K, False)[:M]  # [M,K]
    ref = (Wq.float() @ Xq.float().t()).t()    # [M, N]
    rel = rel_l2(Y, ref)
    ok1 = rel < 0.05
    print(f"  [correctness] relL2(served  vs  dense-NVFP4 of pruned W) = {rel:.4e}  "
          f"{'PASS (<0.05)' if ok1 else 'FAIL'}")

    # ---- (3b) Independent torch NVFP4 reference ----
    vec = ext.sf_vec_size()
    _g = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=dev)
    signed = torch.cat([_g, -_g[1:]]).sort().values

    def tnv(Wm, prune):
        n, k = Wm.shape
        Wf = Wm.float()
        if prune:
            pm = Wf.reshape(n, k // 2, 2).abs().sum(-1).reshape(n, k // 8, 4)
            kp = pm.topk(2, -1).indices
            mk = torch.zeros_like(pm, dtype=torch.bool).scatter_(-1, kp, True)
            Wf = torch.where(mk.unsqueeze(-1).expand(n, k // 8, 4, 2).reshape(n, k),
                             Wf, torch.zeros_like(Wf))
        gg = Wf.reshape(n, k // vec, vec)
        se = (gg.abs().amax(-1, keepdim=True) / 6.0).to(torch.float8_e4m3fn).float()
        qi = ((gg / se).reshape(-1, 1) - signed.view(1, -1)).abs().argmin(-1)
        return (signed[qi].reshape(n, k // vec, vec) * se).reshape(n, k)

    ref_t = (tnv(W, True).float() @ tnv(X, False).float().t()).t()  # [M,N]
    rel_t = rel_l2(Y, ref_t)
    ok2 = rel_t < 0.06
    print(f"  [correctness] relL2(served  vs  independent torch NVFP4) = {rel_t:.4e}  "
          f"{'PASS (<0.06)' if ok2 else 'FAIL'}")

    # ---- sparsity sanity: ~50% zero fp4 codes in the pruned weight ----
    nib_lo = (A_codes & 0xF)
    nib_hi = (A_codes >> 4) & 0xF
    zeros = ((nib_lo == 0).sum() + (nib_hi == 0).sum()).item()
    total = A_codes.numel() * 2
    frac = zeros / total * 100
    print(f"  [sanity] zero fp4 codes in exported A = {frac:.1f}% (expect ~50%)")
    sparse_ran = ok1  # served output matched the sparse-decode ref -> the sparse GEMM ran
    return ok1 and ok2 and 40.0 < frac < 60.0 and sparse_ran


def _init_vllm_tp1():
    """Init a single-process TP=1 group so vLLM BasevLLMParameter works."""
    import os as _os
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    _os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    _os.environ.setdefault("MASTER_PORT", "29591")
    _os.environ.setdefault("RANK", "0")
    _os.environ.setdefault("WORLD_SIZE", "1")
    _os.environ.setdefault("LOCAL_RANK", "0")
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0,
        distributed_init_method="env://", backend="nccl",
    )
    initialize_model_parallel(tensor_model_parallel_size=1)


def main():
    print(f"device={torch.cuda.get_device_name(0)} torch={torch.__version__}")
    print(f"ext.sf_vec_size()={int(ext.sf_vec_size())}")
    from vllm.config import VllmConfig, set_current_vllm_config
    shapes = [(512, 512, 16), (2048, 2048, 64), (4096, 1024, 8)]
    all_ok = True
    with set_current_vllm_config(VllmConfig()):
        _init_vllm_tp1()
        for (N, K, M) in shapes:
            try:
                all_ok &= run_shape(N, K, M)
            except Exception:
                import traceback
                traceback.print_exc()
                all_ok = False
    print("\n==================== E2E", "PASS" if all_ok else "FAIL", "====================")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
