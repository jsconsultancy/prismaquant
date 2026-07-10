"""Block-config sweep for the MXFP6 Tier-2 fused-MoE kernels.

Times `fused_experts_mxfp6` end-to-end (both GEMMs + activation + moe_sum)
at the REAL Qwopus3.6-35B-A3B expert shapes (E=256, H=2048, I=512, top_k=8)
across candidate Triton block configs, for the M regimes that actually occur
in serving: MTP-speculative decode batches (num_seqs x (k+1) tokens, CUDA
graph sizes 4..256) and chunked-prefill batches (2048/8192/16384).

Prints a per-M ranking and a JSON blob with the winners; the winners get
folded into `_mxfp6_moe_config` (with the suite + parity + bench loop run
after, as always).

Run inside the DERIVED image with GPUs and the fork at /repo:
  docker run --rm --gpus all -v <fork>:/repo -e PYTHONPATH=/repo \
    -e TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
    dgx-vllm-eugr-nightly-mxfp6:latest \
    python3 /repo/tools/dgx_ops/mxfp6/tier2_config_sweep.py
"""
import json
import sys

import torch

sys.path.insert(0, "/repo")

try:
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_fused_moe_triton import (  # noqa: E501
        fused_experts_mxfp6,
        _mxfp6_moe_config,
    )
except ImportError:  # g5 in-tree layout: MoE modules live under compressed_tensors_moe/
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.mxfp6_fused_moe_triton import (  # noqa: E501
        fused_experts_mxfp6,
        _mxfp6_moe_config,
    )

assert torch.cuda.is_available()
DEV = torch.device("cuda")

E, H, I, TOPK = 256, 2048, 512, 8
VARIANT = "fp6_e2m3"

M_VALUES = (4, 16, 32, 64, 128, 256, 2048, 8192, 16384)

# Curated candidates. BLOCK_SIZE_K must be % 4 == 0 (kernel static assert).
CANDIDATES = []
for bm, bn, bk, gm, w, st in (
    # decode-ish tiles
    (16, 32, 64, 1, 4, 3),
    (16, 64, 32, 1, 4, 3),   # current default for 1 < M <= 20
    (16, 64, 64, 1, 4, 3),
    (16, 64, 128, 1, 4, 4),
    (16, 128, 64, 1, 4, 3),
    (32, 64, 32, 1, 4, 3),   # current default for 20 < M <= 40
    (32, 64, 64, 1, 4, 3),
    (32, 128, 64, 1, 8, 3),
    # batch/prefill tiles
    (64, 64, 32, 1, 4, 3),   # current default for M > 40
    (64, 64, 64, 1, 4, 3),
    (64, 64, 64, 8, 8, 3),
    (64, 128, 64, 8, 8, 3),
    (64, 128, 64, 16, 8, 4),
    (128, 64, 64, 8, 8, 3),
    (128, 128, 64, 8, 8, 3),
    (128, 128, 32, 16, 8, 2),
):
    CANDIDATES.append({
        "BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk,
        "GROUP_SIZE_M": gm, "num_warps": w, "num_stages": st,
    })


def make_weights(seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randint(0, 256, (E, 2 * I, H * 3 // 4), generator=g,
                        dtype=torch.uint8).to(DEV)
    w2 = torch.randint(0, 256, (E, H, I * 3 // 4), generator=g,
                       dtype=torch.uint8).to(DEV)
    s13 = torch.randint(118, 130, (E, 2 * I, H // 32), generator=g,
                        dtype=torch.uint8).to(DEV)
    s2 = torch.randint(118, 130, (E, H, I // 32), generator=g,
                       dtype=torch.uint8).to(DEV)
    return w13, w2, s13, s2


def time_config(x, w13, w2, s13, s2, tw, ti, cfg, iters=10, warmup=3):
    def run():
        return fused_experts_mxfp6(
            x, w13, w2, s13, s2, tw, ti, variant=VARIANT,
            activation="silu", config_override=cfg,
        )
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        run()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main():
    w13, w2, s13, s2 = make_weights(11)
    results = {}
    for M in M_VALUES:
        torch.manual_seed(M)
        x = (torch.randn(M, H, device=DEV) * 0.5).to(torch.bfloat16)
        logits = torch.randn(M, E, device=DEV)
        tw, ti = torch.topk(logits, TOPK, dim=1)
        tw = torch.softmax(tw, dim=1).float()
        ti = ti.to(torch.int32)

        rows = []
        for cfg in CANDIDATES:
            try:
                ms = time_config(x, w13, w2, s13, s2, tw, ti, cfg)
            except Exception as exc:  # OOM/launch-config failures: skip
                print(f"M={M} cfg={cfg} FAILED: {exc}")
                continue
            rows.append((ms, cfg))
        rows.sort(key=lambda r: r[0])
        cur = _mxfp6_moe_config(M)
        cur_ms = next(
            (ms for ms, cfg in rows
             if all(cfg.get(k) == v for k, v in cur.items())),
            None,
        )
        best_ms, best_cfg = rows[0]
        print(f"\n=== M={M} (current heuristic: {cur}, "
              f"{'%.3f ms' % cur_ms if cur_ms else 'n/a'})")
        for ms, cfg in rows[:5]:
            tag = " <= BEST" if cfg is best_cfg else ""
            print(f"  {ms:8.3f} ms  {cfg}{tag}")
        results[M] = {"best_ms": best_ms, "best": best_cfg,
                      "current_ms": cur_ms,
                      "speedup_vs_current":
                          (cur_ms / best_ms) if cur_ms else None}
    print("\nSWEEP_JSON " + json.dumps(results))
    print("TIER2_SWEEP_OK")


main()
