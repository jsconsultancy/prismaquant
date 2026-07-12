# [mxfp2-export-patch] QuIP#-lite pre-quant random-Hadamard rotation hook.
"""Incoherence-processing rotation for 2-bit (and other sub-4-bit) RTN.

RTN at 2 bits collapses: a handful of outlier channels dominate each group's
amax, so the E8M0 scale is set by the outlier and the other 31 weights round to
near-zero. QuIP# fixes this by making the weight matrix *incoherent* first — a
random orthogonal rotation Q spreads the outlier energy across all channels so
the per-group amax tracks the typical magnitude, and a 2-bit grid is enough.

This module implements the LITE variant: a RANDOM SIGNED HADAMARD
``H_s = D @ H / sqrt(n)`` (H the Sylvester Hadamard, D a random ±1 diagonal
seeded per rotation), which is orthogonal, O(n log n) to apply (fast
Walsh-Hadamard transform), and — critically for serving — can be FOLDED into
adjacent weights so the served kernel runs unchanged (no online transform).

======================================================================
FOLDING DECISION (honest constraint statement — read before shipping)
======================================================================
A rotation on the INPUT (reduction, K) axis of a weight W -> W @ Q must be
undone somewhere or the layer computes the wrong function. There are three
regimes, only the first two of which fold cleanly into the checkpoint with NO
serving-side change and NO stored rotation seed:

  (1) COMPUTATIONALLY-INVARIANT PAIRS (fold, zero serving cost).
      When the layer feeding W's input is itself linear with NO nonlinearity or
      normalization on the wire between them, Q folds into that upstream weight:
      pre-multiply the producer's output by Q^T and post-multiply W's input by Q;
      the two cancel mathematically and each stored weight is just its rotated
      self. This is the classic QuIP#/SpinQuant "computational invariance" and
      covers e.g. the down_proj input (rotate with the up/gate output),
      o_proj input (rotate with V), and residual-stream rotations that commute
      through RMSNorm (absorb the diagonal norm-scale into Q first).
      -> ``fold_pairwise_rotation`` below does exactly this and returns two
         rotated weights; the exporter then quantizes BOTH as normal. Nothing
         is stored beyond the (already-rotated) weights.

  (2) HADAMARD-THROUGH-RMSNORM (fold the norm scale, then case 1).
      RMSNorm's learned diagonal ``g`` is folded into the following weight
      first (standard), making the wire a pure linear hand-off -> case (1).

  (3) STANDALONE / UNPAIRED input rotations (NOT folded — flagged).
      For a Linear whose input arrives through a nonlinearity that does not
      commute with Q (a general activation), the inverse cannot be folded into
      a neighbor. QuIP# handles this by applying Q ONLINE in the kernel and
      storing only the seed. **The current PrismaQuant export path carries only
      ``weight_packed`` / ``weight_scale`` / a per-group ``format`` string — it
      has NO field for a rotation seed and the mxfp2 served kernels have NO
      online-Hadamard prologue.** So case (3) is OUT OF SCOPE for the folded
      path. ``rotate_weight_only`` below rotates a weight in isolation for
      RTN-MSE *measurement* (proving the 2-bit quality recovery), but a weight
      rotated this way must NOT be exported for serving unless the online
      transform is added to the kernel + a seed field to the checkpoint (a
      follow-up: an ``online_hadamard`` prologue in mxfp2_fused_moe_triton +
      a ``weight_rotation_seed`` tensor). Guarded by ``for_serving=False``.

RECOMMENDED SHIP PATH: apply case (1)+(2) pairwise folding across the model's
computationally-invariant seams (a whole-model rotation graph, same seams
SpinQuant uses), then export MXFP2 as usual. That yields the QuIP#-lite quality
lift with ZERO serving-side change and no stored seed. The MoE expert
down_proj / gate_up seam is the highest-value target and folds cleanly.
"""
from __future__ import annotations

import torch


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def hadamard_matrix(n: int, *, device=None, dtype=torch.float32) -> torch.Tensor:
    """Orthonormal Sylvester-Hadamard ``H / sqrt(n)`` for power-of-two ``n``.

    For non-power-of-two dims, pad to the next power of two OUTSIDE this call
    (or use a known Hadamard order); serving dims here (4096/2048/1024) are all
    powers of two so the plain Sylvester construction applies.
    """
    if not _is_pow2(n):
        raise ValueError(f"hadamard_matrix requires power-of-two n, got {n}")
    h = torch.ones((1, 1), device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat(
            (torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0
        )
    return h / (n ** 0.5)


def random_signed_hadamard(n: int, *, seed: int, device=None,
                           dtype=torch.float32) -> torch.Tensor:
    """``H_s = D @ H`` with ``D = diag(±1)`` seeded by ``seed`` (orthogonal)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    signs = (torch.randint(0, 2, (n,), generator=g).to(torch.float32) * 2 - 1)
    signs = signs.to(device=device, dtype=dtype)
    return signs.unsqueeze(1) * hadamard_matrix(n, device=device, dtype=dtype)


def fold_pairwise_rotation(
    producer_weight: torch.Tensor,
    consumer_weight: torch.Tensor,
    *,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Case (1) computationally-invariant fold across a linear seam.

    ``producer_weight`` is ``[d_mid, d_in]`` (output rows = d_mid), its output
    feeding ``consumer_weight`` ``[d_out, d_mid]`` (input cols = d_mid) with NO
    nonlinearity on the wire. Rotates by an orthogonal ``Q`` on the shared
    ``d_mid`` axis so ``consumer @ producer`` is unchanged (``Q Q^T = I``) but
    both stored weights are incoherent -> 2-bit RTN friendly. Returns the two
    rotated weights; export BOTH as MXFP2 as usual. Nothing else is stored.
    """
    d_mid = producer_weight.shape[0]
    if consumer_weight.shape[1] != d_mid:
        raise ValueError(
            f"seam mismatch: producer out {d_mid} vs consumer in "
            f"{consumer_weight.shape[1]}"
        )
    q = random_signed_hadamard(
        d_mid, seed=seed, device=producer_weight.device,
        dtype=torch.float32,
    )
    prod_r = (q.t() @ producer_weight.float()).to(producer_weight.dtype)
    cons_r = (consumer_weight.float() @ q).to(consumer_weight.dtype)
    return prod_r, cons_r


def rotate_weight_only(
    weight: torch.Tensor,
    *,
    seed: int,
    for_serving: bool = False,
) -> torch.Tensor:
    """Case (3): rotate a weight's INPUT axis in isolation (K, last dim).

    For RTN-MSE MEASUREMENT ONLY by default: proves the 2-bit quality recovery
    without a paired neighbor. ``for_serving=True`` is REFUSED — the served
    mxfp2 kernel has no online-Hadamard prologue and the checkpoint has no seed
    field, so an isolated rotation cannot be undone at inference (see the
    module docstring, case 3). Add both before setting ``for_serving=True``.
    """
    if for_serving:
        raise NotImplementedError(
            "isolated (unpaired) Hadamard rotation cannot be served: the mxfp2 "
            "kernel has no online-Hadamard prologue and the checkpoint carries "
            "no rotation seed. Use fold_pairwise_rotation for a served path, or "
            "add the online transform + seed field first."
        )
    k = weight.shape[-1]
    q = random_signed_hadamard(
        k, seed=seed, device=weight.device, dtype=torch.float32,
    )
    return (weight.float() @ q).to(weight.dtype)


def incoherence_ratio(weight: torch.Tensor, group_size: int = 32) -> float:
    """Diagnostic: mean per-group (amax / rms). Lower after rotation == flatter
    outliers == friendlier to a 2-bit grid. A quick knob to confirm a rotation
    actually helped a given tensor before spending an export.
    """
    w = weight.float().reshape(-1, group_size)
    amax = w.abs().amax(dim=-1)
    rms = w.pow(2).mean(dim=-1).clamp_min(1e-12).sqrt()
    return float((amax / rms).mean())
