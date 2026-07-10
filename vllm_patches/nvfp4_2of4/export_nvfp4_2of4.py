#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# [nvfp4-2of4] M2a export tool + roundtrip validation.
"""Export a dense weight to the on-disk W4A4-2of4 (NVFP4 2:4-sparse) artifacts in
the CUTLASS Sm120 sparse layout, then roundtrip-validate against a dense-NVFP4
GEMM of the SAME 2:4-pruned weight.

The SERVED metadata (E) + compressed weight (A_comp) come from the CUTLASS
StructuredSparseCompressor (NOT the linear pack_2of4_metadata nibble twin). Every
SF buffer is produced in the CUTLASS swizzled layout by the same extension TU as
the GEMM, so the artifacts are consumable by the serving GEMM by construction.

Operand roles: the sparse MMA compresses the LEFT (A) operand. A served Linear
computes Y = X @ Wt with W:[N_out, K_in]. We put the WEIGHT on the sparse A side
(A=[N_out, K_in], GEMM "M"=N_out) and the ACTIVATION on the dense B side
(B=[M_tok, K_in], read column-major). GEMM dims: M=N_out, N=M_tok, K=K_in.
[no-transpose] The epilogue emits D ColumnMajor over (N_out, M_tok), i.e. the
returned tensor is already [M_tok, N_out] row-major -- no transpose needed.

Usage (inside the dgx-vllm container, ext built):
  python3 export_nvfp4_2of4.py --out /d/artifacts --n 4096 --k 4096
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prismaquant_nvfp4_2of4 as ext  # noqa: E402


def rel_l2(a, b):
    return (torch.linalg.vector_norm(a.float() - b.float())
            / torch.linalg.vector_norm(b.float()).clamp_min(1e-12)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4096, help="weight out features (GEMM M)")
    ap.add_argument("--k", type=int, default=4096, help="in features (GEMM K)")
    ap.add_argument("--m", type=int, default=256, help="tokens for validation GEMM (GEMM N)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(args.seed)
    N, K, M = args.n, args.k, args.m
    print(f"device={torch.cuda.get_device_name(0)} N(out)={N} K(in)={K} M(tok)={M}")

    # Dense weight W:[N, K]. Sparse A = W.
    W = (torch.randn(N, K, device=dev) * 0.1).to(torch.bfloat16)

    # ---- M2a: prune+quant W -> NVFP4 codes + SFA, then compress -> (A_comp,E)
    A_codes, SFA = ext.quantize_nvfp4(W, M, True, True)   # codes [N,K/2], SFA swizzled
    A_comp, E = ext.compress_2of4(A_codes.contiguous(), N, K)
    dims = ext.layout_dims_2of4(N, M, K).tolist()
    print(f"  A_codes {tuple(A_codes.shape)} {A_codes.dtype}  SFA {tuple(SFA.shape)}")
    print(f"  A_comp {tuple(A_comp.shape)} bytes  E {tuple(E.shape)} bytes")
    print("  layout_dims [A_m,A_k,A_bytes,E_m,E_k,E_bytes,SFA_numel,SFB_numel] =")
    print(f"    {dims}")

    # Pruned-NVFP4 dense view of W (decode A_codes with SFA through the GEMM SF
    # layout) -> GROUND TRUTH the sparse GEMM must reproduce.
    Wq = ext.dequant_nvfp4(A_codes.contiguous(), SFA, N, M, K, True)  # [N,K] bf16

    # ---- save artifacts (the on-disk W4A4-2of4 contract) ----
    art_path = os.path.join(args.out, "w4a4_2of4_weight.pt")
    torch.save({
        "A_comp": A_comp.cpu(), "E": E.cpu(), "SFA": SFA.cpu(),
        "N": N, "K": K, "M_example": M, "layout_dims": dims,
        "Wpruned_nvfp4_bf16": Wq.cpu(),
    }, art_path)
    meta = {
        "format": "nvfp4-2of4-sparse",
        "served_metadata_source": "cutlass_StructuredSparseCompressor",
        "N_out": N, "K_in": K, "sf_vec_size": ext.sf_vec_size(),
        "A_comp_bytes": int(A_comp.numel()), "E_bytes": int(E.numel()),
        "SFA_numel": int(SFA.numel()), "layout_dims": dims,
    }
    with open(os.path.join(args.out, "w4a4_2of4_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  wrote {art_path} + w4a4_2of4_meta.json")

    # ======= roundtrip: serialize -> load -> sparse GEMM vs dense-NVFP4 ref =====
    blob = torch.load(art_path)
    A_comp_l = blob["A_comp"].to(dev)
    E_l = blob["E"].to(dev)
    SFA_l = blob["SFA"].to(dev)
    Wq_l = blob["Wpruned_nvfp4_bf16"].to(dev)

    # Activation X:[M, K] -> dense NVFP4 (B side).
    X = (torch.randn(M, K, device=dev) * 0.5).to(torch.bfloat16)
    B_codes, SFB = ext.quantize_nvfp4(X, N, False, False)   # codes [M,K/2], SFB swizzled

    # Sparse GEMM: M=N_out, N=M_tok, K=K_in. [no-transpose] the epilogue emits D
    # ColumnMajor -> the returned tensor is [M_tok, N_out] row-major.
    D = ext.sparse_gemm_2of4(A_comp_l, E_l, SFA_l, B_codes.contiguous(), SFB, N, M, K)

    # Dense reference: decode the SAME served bits and matmul.
    Xq = ext.dequant_nvfp4(B_codes.contiguous(), SFB, M, N, K, False)  # [M,K] bf16
    ref = (Xq.float() @ Wq_l.float().t()).to(torch.bfloat16)           # [M_tok, N_out]

    rel = rel_l2(D, ref)
    ok = rel < 0.05
    print(f"\n[roundtrip] relL2(sparse_gemm  vs  dense-NVFP4 of pruned W) = {rel:.4e}"
          f"  {'PASS (<0.05)' if ok else 'FAIL'}")

    # Independent torch NVFP4 reference (different scale-rounding recipe; a small
    # ~0.05 relL2 is quantizer-recipe variance, not kernel error).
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

    ref_t = (tnv(X, False).float() @ tnv(W, True).float().t())  # [M_tok, N_out]
    rel_t = rel_l2(D, ref_t)
    print(f"[roundtrip] relL2(sparse_gemm  vs  INDEPENDENT torch NVFP4)  = {rel_t:.4e}"
          f"  {'PASS (<0.06)' if rel_t < 0.06 else 'FAIL'}")
    ok = ok and rel_t < 0.06

    # Also report sparsity sanity: fraction of exact-zero fp4 codes in A_codes.
    nib_lo = (A_codes & 0xF)
    nib_hi = (A_codes >> 4) & 0xF
    zeros = ((nib_lo == 0).sum() + (nib_hi == 0).sum()).item()
    total = A_codes.numel() * 2
    print(f"[sanity] zero fp4 codes in pruned A = {zeros/total*100:.1f}% (expect ~50%)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
