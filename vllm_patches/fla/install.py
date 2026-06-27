#!/usr/bin/env python3
"""install.py — FLA serving-bridge verifier for the eugr-nightly+FLA image.

Mirrors the mxfp6 patch's install.py --verify-import contract: a build-time
check that the bridge actually imported. Here we assert that Flash-Linear-
Attention is importable and that the qwen3_5 GatedDeltaNet (GDN) ops resolve,
so the model's fast path will bind instead of the torch fallback.

Build-time note: transformers' is_fast_path_available also requires a visible
CUDA device (is_torch_cuda_available()); during `docker build` there may be no
GPU, so we only assert the *imports* here. The actual fast-path run is checked
at container runtime (with --gpus all).
"""
import argparse
import sys


def verify_import() -> int:
    ok = True

    # 1) FLA core + version (transformers needs fla >= 0.2.2).
    try:
        import fla
        print(f"[fla] version: {fla.__version__}  ({fla.__file__})")
    except Exception as e:  # noqa: BLE001
        print(f"[fla] FAIL import fla: {e!r}")
        return 1

    # 2) The exact symbols transformers/models/qwen3_5 imports for the GDN op.
    try:
        from fla.ops.gated_delta_rule import (
            chunk_gated_delta_rule,
            fused_recurrent_gated_delta_rule,
        )
        print("[fla] gated_delta_rule ops OK: "
              f"chunk={chunk_gated_delta_rule.__name__}, "
              f"recurrent={fused_recurrent_gated_delta_rule.__name__}")
    except Exception as e:  # noqa: BLE001
        print(f"[fla] FAIL import gated_delta_rule ops: {e!r}")
        ok = False

    # 3) FusedRMSNormGated (also imported by qwen3_5 when FLA is present).
    try:
        from fla.modules import FusedRMSNormGated  # noqa: F401
        print("[fla] FusedRMSNormGated OK")
    except Exception as e:  # noqa: BLE001
        print(f"[fla] FAIL import FusedRMSNormGated: {e!r}")
        ok = False

    # 4) einops (FLA hard dependency).
    try:
        import einops
        print(f"[fla] einops: {einops.__version__}")
    except Exception as e:  # noqa: BLE001
        print(f"[fla] FAIL import einops: {e!r}")
        ok = False

    # 5) causal_conv1d — optional. transformers' is_fast_path_available is the
    #    AND of FLA + causal_conv1d, so without it the warning still prints, but
    #    the GDN matmul still runs on FLA Triton kernels (the ~1.7x win).
    try:
        import causal_conv1d
        from causal_conv1d import causal_conv1d_fn, causal_conv1d_update  # noqa: F401
        print(f"[cc1d] causal_conv1d OK: "
              f"{getattr(causal_conv1d, '__version__', '?')}")
    except Exception as e:  # noqa: BLE001
        print(f"[cc1d] causal_conv1d MISSING (optional): {e!r}")
        print("[cc1d] -> GDN op still accelerated by FLA; conv1d uses torch "
              "fallback and the transformers warning will still print.")

    # 6) transformers availability gates (the actual predicates the model uses).
    try:
        from transformers.utils.import_utils import (
            is_flash_linear_attention_available,
            is_causal_conv1d_available,
        )
        fla_av = is_flash_linear_attention_available()
        cc_av = is_causal_conv1d_available()
        print(f"[tf] is_flash_linear_attention_available(): {fla_av}  "
              f"(note: needs a visible GPU)")
        print(f"[tf] is_causal_conv1d_available(): {cc_av}")
    except Exception as e:  # noqa: BLE001
        print(f"[tf] could not query availability gates: {e!r}")

    if not ok:
        print("VERIFY-IMPORT: FAIL")
        return 1
    print("VERIFY-IMPORT: OK (FLA GDN ops importable)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-import", action="store_true",
                    help="Assert FLA + GDN ops import; exit nonzero on failure.")
    args = ap.parse_args()
    if args.verify_import:
        return verify_import()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
