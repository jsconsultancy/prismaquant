"""NVFP4 / FP8 codebook (CB) formats — the PrismaQuant CB encoder.

This module is the encoder half of the Gridbook "prismaquant" quant_method: it
FITS codebook indices + scales to a weight tensor and PACKS them into the exact
byte layout the published Gridbook decoders (Triton `cb_decode_linear`, the
transient expanders, and the CUDA `cb_gemv_*`) consume.  The decode contract is
frozen by that published runtime (docs/GRIDBOOK-ENCODER-NOTES.md §1-2); only the
*fitting* is ours (§1.6), and that is where production quality lives.

API surface (the Gridbook conformance suite imports these names):

  constants   TWO_TIER_SUB_TABLE, TWO_TIER_SUPER_BIAS, SCALE_CODING_TWO_TIER
  layout      _bit_split(k, n_sub)                      -> tuple of sub-widths
              _two_tier_tables(device)                  -> (T, compose, legal)
              nvfp4_cb_type_size(k, grid, scale_coding) -> int
              _resolve_codebook(k, grid, mode, ref, dev)-> list[sub-table]
  encode      nvfp4_cb_fields(w, k, grid, mode, ...)    -> fields dict
              nvfp4_cb_assemble_bytes(fields, k, ...)   -> uint8 packed
              nvfp4_cb_pack(w, k, grid, mode, ...)      -> (packed, fields)
  decode      nvfp4_cb_unpack(packed, k, grid, mode, shape, ...) -> fields
              nvfp4_cb_reconstruct(fields, k, grid, mode, ...)   -> W (rows,K)

Grids: ``fp4`` (E2M1 element grid) and ``fp8`` (E4M3 element grid).
Modes:
  ``product``  codeword split into n_sub sub-indices (n_sub=2 fp4 / 4 fp8),
               sub_dim = 8//n_sub; ceil-first widths, sub0 in the low bits.
  ``full``     codeword is a direct index into a (2^k, 8) table (n_sub=1).
  ``signed``   low 8 bits = per-lane signs, high (k-8) bits = magnitude index
               into a single (2^(k-8), 8) half-grid table (n_sub=1).
Scale coding (fp4 only): default v1 = 16-byte E4M3 group plane (type_size 4k+16);
``two_tier`` v2 = 1 E8M0 super byte + 8 sub-nibble bytes (type_size 4k+9).  fp8
carries a per-output-channel fp32 ``weight_scale`` and no in-band scale plane.

Fitting tiers (``encode_tier``):
  ``fast``     RTN-nearest subvector assignment (used by kernel-parity tests).
  ``quality``  CB-GPTQ (columnwise OBS error propagation with codeword-batched
               assignment; the dominant quality lever) + optional diagonal-H
               weighted assignment.  Requires an activation Hessian ``H`` (or
               calibration activations ``X``).  This is the production path.

``H``/``X`` may be shared across an expert stack or PER-EXPERT; a shared H is
only admissible when every expert reads the same input space (true for a
gate/up stack, false for a down stack — see ``_hessian_blocks``).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Union

import torch

# --------------------------------------------------------------------------- #
# Constants (kept bit-identical to gridbook.codec — the decoder gathers from
# tables it rebuilds from these same constants).                              #
# --------------------------------------------------------------------------- #
VEC_DIM = 8
SUPERBLOCK = 256
FP4_GROUP = 16
NVFP4_MAX = 6.0
FP8_MAX = 448.0
_E4M3 = torch.float8_e4m3fn

SCALE_CODING_TWO_TIER = "two_tier"
TWO_TIER_SUPER_BIAS = 127
# 16-entry multiplier table T[c] for the two-tier v2 scale plane.  Group scale =
# T[c] * 2^(E - 127).  Must equal gridbook.codec.TWO_TIER_SUB_TABLE exactly.
TWO_TIER_SUB_TABLE = (1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875,
                      2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75)

# Signed E2M1 element grid (fp4) and the positive magnitude grid.
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_SIGNED = tuple(sorted({v for a in _E2M1_POS for v in (a, -a)}))  # 15 vals


# --------------------------------------------------------------------------- #
# Grid snapping                                                                #
# --------------------------------------------------------------------------- #
_GRID_CACHE: dict = {}


def _grid_tensor(grid: str, device: torch.device) -> torch.Tensor:
    """Signed element grid for a value domain, cached per (grid, device)."""
    key = (grid, str(device))
    g = _GRID_CACHE.get(key)
    if g is None:
        if grid == "fp4":
            g = torch.tensor(_E2M1_SIGNED, dtype=torch.float32, device=device)
        elif grid == "fp8":
            # Every representable finite E4M3 value (positive+negative), sorted.
            codes = torch.arange(256, dtype=torch.uint8, device=device)
            vals = codes.view(_E4M3).float()
            vals = vals[torch.isfinite(vals)]
            g = torch.unique(vals).sort().values.contiguous()
        else:
            raise ValueError(f"unknown grid {grid!r}")
        _GRID_CACHE[key] = g
    return g


def _snap_to_grid(x: torch.Tensor, grid: str) -> torch.Tensor:
    """Nearest-neighbour snap onto the (signed) element grid of ``grid``."""
    g = _grid_tensor(grid, x.device)
    idx = torch.bucketize(x.contiguous(), g)
    lo = g[(idx - 1).clamp_min(0)]
    hi = g[idx.clamp_max(g.numel() - 1)]
    return torch.where((hi - x).abs() < (x - lo).abs(), hi, lo)


# --------------------------------------------------------------------------- #
# Layout helpers                                                               #
# --------------------------------------------------------------------------- #
def _bit_split(k: int, n_sub: int) -> tuple:
    """Ceil-first split of ``k`` bits into ``n_sub`` sub-widths (larger parts
    first).  e.g. _bit_split(13,2)=(7,6), _bit_split(16,2)=(8,8),
    _bit_split(44,4)=(11,11,11,11).  sub i occupies bits [sum(widths[:i]),
    +widths[i]); sub0 lives in the low bits."""
    k = int(k)
    n_sub = int(n_sub)
    base, extra = divmod(k, n_sub)
    return tuple(base + (1 if i < extra else 0) for i in range(n_sub))


def _check_sub_table_sizes(sub_tables: Sequence["torch.Tensor"], k: int,
                           mode: str, where: str) -> tuple:
    """Assert each product-mode sub-table is EXACTLY ``1 << widths[i]`` entries.

    The codeword packs sub ``i``'s index into a ``widths[i]``-bit field
    (``_bit_split(k, n_sub)``; k=13 -> 7,6).  An OVERSIZED table (e.g. one
    256-entry table shared by both subs of a k=13 rung) lets ``_assign`` return
    an index that does not fit its field: ``cw |= a << off`` then silently
    corrupts the neighbouring sub's bits and ``_pack_index_bytes`` masks the
    overflow away.  An UNDERSIZED table wastes code space and mismatches the
    decoder's gather.  Either way the packed bytes decode to the wrong weights
    with no error anywhere — the defect this check exists to make impossible
    (audit pass A, finding 3).

    Returns the widths tuple so callers can reuse it."""
    if mode != "product":
        return ()
    n_sub = len(sub_tables)
    widths = _bit_split(int(k), n_sub)
    for i, t in enumerate(sub_tables):
        want = 1 << widths[i]
        got = int(t.shape[0])
        if got != want:
            raise ValueError(
                f"{where}: sub-table {i} has {got} entries but its codeword "
                f"field is {widths[i]} bits (k={k}, n_sub={n_sub}) -> expected "
                f"exactly {want}. Sub-table sizes for this rung are "
                f"{[1 << w for w in widths]}; a shared/oversized table "
                f"overflows the bit field and silently corrupts the "
                f"neighbouring sub's index."
            )
    return widths


def _default_n_sub(grid: str, mode: str) -> int:
    if mode in ("full", "signed"):
        return 1
    if mode == "product":
        return 2 if grid == "fp4" else 4
    raise ValueError(f"unknown mode {mode!r}")


def nvfp4_cb_type_size(k: int, grid: str,
                       scale_coding: Optional[str] = None) -> int:
    """Bytes per superblock for a rung: 4k index bytes + scale plane.
    fp8 -> 4k (per-channel weight_scale, no plane);
    fp4 two-tier v2 -> 4k+9; fp4 default v1 -> 4k+16."""
    k = int(k)
    if grid == "fp8":
        return 4 * k
    if grid == "fp4":
        if scale_coding == SCALE_CODING_TWO_TIER:
            return 4 * k + 9
        return 4 * k + 16
    raise ValueError(f"unknown grid {grid!r}")


# --------------------------------------------------------------------------- #
# Two-tier v2 scale tables                                                     #
# --------------------------------------------------------------------------- #
def _two_tier_tables(device: Union[str, torch.device] = "cpu"):
    """Return (T, compose, legal) for the two-tier v2 scale plane.

    * ``T``       -> (16,) fp32 multiplier table (== TWO_TIER_SUB_TABLE).
    * ``compose`` -> (256,16) fp32, compose[E,c] = T[c] * 2^(E-127), computed in
      float64 then cast to fp32 (bit-identical to gridbook.codec.build_compose_
      table reshaped to (256,16)).
    * ``legal``   -> (256,16) bool: composed value is an exact E4M3 in (0,448].
    """
    dev = torch.device(device)
    T64 = torch.tensor(TWO_TIER_SUB_TABLE, dtype=torch.float64, device=dev)
    exps = torch.arange(256, dtype=torch.float64, device=dev)
    compose = (T64[None, :] * torch.pow(2.0, exps[:, None] - TWO_TIER_SUPER_BIAS)
               ).to(torch.float32)                                  # (256,16)
    e = compose.to(_E4M3).float()
    legal = (e == compose) & (compose > 0) & (compose <= FP8_MAX)
    T = T64.to(torch.float32)
    return T, compose, legal


# --------------------------------------------------------------------------- #
# Deterministic "lattice" codebooks (our tables; §1.6 lets us ship any          #
# grid-valued table and reference it — decoders gather from whatever we ship).  #
# --------------------------------------------------------------------------- #
def _lattice_subtable(n_entries: int, sub_dim: int, grid: str,
                      device: torch.device, seed: int) -> torch.Tensor:
    """A deterministic grid-valued (n_entries, sub_dim) fp16 codebook.  Built by
    a fixed-seed grid draw with an enforced-unique prefix so the table has full
    rank of distinct entries (quality of the *lattice* default is irrelevant —
    production ships learned pooled tables; this only needs determinism + grid
    membership, which every decoder relies on)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    grid_vals = _grid_tensor(grid, torch.device("cpu"))
    # Draw a generous pool of grid vectors, dedup, take the first n_entries; if
    # short (tiny sub_dim / large table), pad by cycling the grid deterministically.
    pool = max(n_entries * 4, 4096)
    idx = torch.randint(grid_vals.numel(), (pool, sub_dim), generator=g)
    vecs = grid_vals[idx]                                            # (pool, d)
    uniq = torch.unique(vecs, dim=0)
    if uniq.shape[0] < n_entries:
        # Deterministic Cartesian-ish fill from the grid to guarantee coverage.
        reps = (n_entries + uniq.shape[0] - 1) // uniq.shape[0]
        extra_idx = torch.arange(n_entries * sub_dim) % grid_vals.numel()
        extra = grid_vals[extra_idx].reshape(n_entries, sub_dim)
        cb = torch.cat([uniq, extra], dim=0)[:n_entries]
    else:
        cb = uniq[:n_entries]
    return cb.to(torch.float16).to(device).contiguous()


def _resolve_codebook(k: int, grid: str, mode: str,
                      ref: Optional[object],
                      device: Union[str, torch.device]) -> list:
    """Resolve the codebook (list of sub-tables) for a rung.

    ``ref is None`` -> deterministic lattice tables.  A tensor / list of tensors
    is returned as-is (already-learned pooled tables loaded from a .pqcb).
    """
    device = torch.device(device)
    if ref is not None:
        if isinstance(ref, torch.Tensor):
            return [ref.to(device)]
        if isinstance(ref, (list, tuple)) and len(ref) and \
                isinstance(ref[0], torch.Tensor):
            return [t.to(device) for t in ref]
        # Otherwise treat as a name / list of names -> caller must supply tables;
        # fall through to lattice so the module stays usable standalone.
    if mode == "product":
        n_sub = _default_n_sub(grid, mode)
        widths = _bit_split(k, n_sub)
        sub_dim = VEC_DIM // n_sub
        return [_lattice_subtable(1 << w, sub_dim, grid, device, seed=1000 + i)
                for i, w in enumerate(widths)]
    if mode == "full":
        return [_lattice_subtable(1 << k, VEC_DIM, grid, device, seed=2000)]
    if mode == "signed":
        # Magnitude table: positive grid values only, dim 8, (k-8)-bit index.
        return [_signed_mag_subtable(1 << (k - 8), grid, device, seed=3000)]
    raise ValueError(f"unknown mode {mode!r}")


def _signed_mag_subtable(n_entries: int, grid: str, device: torch.device,
                         seed: int) -> torch.Tensor:
    """(n_entries, 8) fp16 table of NON-negative grid magnitudes (signed mode)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    grid_vals = _grid_tensor(grid, torch.device("cpu"))
    pos = grid_vals[grid_vals >= 0]
    pool = max(n_entries * 4, 4096)
    idx = torch.randint(pos.numel(), (pool, VEC_DIM), generator=g)
    vecs = pos[idx]
    uniq = torch.unique(vecs, dim=0)
    if uniq.shape[0] < n_entries:
        extra_idx = torch.arange(n_entries * VEC_DIM) % pos.numel()
        extra = pos[extra_idx].reshape(n_entries, VEC_DIM)
        cb = torch.cat([uniq, extra], dim=0)[:n_entries]
    else:
        cb = uniq[:n_entries]
    return cb.to(torch.float16).to(device).contiguous()


# --------------------------------------------------------------------------- #
# Scales                                                                       #
# --------------------------------------------------------------------------- #
def _group_amax(w: torch.Tensor) -> torch.Tensor:
    """(rows, Kin) -> (rows, Kin//16) per-group amax."""
    rows, Kin = w.shape
    return w.reshape(rows, Kin // FP4_GROUP, FP4_GROUP).abs().amax(dim=-1)


def _fit_v1_scales(amax_g: torch.Tensor):
    """v1: group scale = round_to_E4M3(amax/6).  Returns (realized (rows,ng),
    plane_bytes (rows,ng) uint8)."""
    s = (amax_g / NVFP4_MAX).clamp_min(1e-12)
    e4 = s.to(_E4M3)
    realized = e4.float()
    plane = e4.view(torch.uint8)
    return realized, plane


def _fit_v2_scales(amax_g: torch.Tensor, compose: torch.Tensor,
                   legal: torch.Tensor):
    """Two-tier v2: for each superblock pick a shared super-E and 16 per-group
    4-bit codes minimising sum of relative group-scale error over LEGAL codes.

    amax_g: (rows, n_sb, 16).  Returns super_e (rows,n_sb) int64,
    codes (rows,n_sb,16) int64, realized (rows,n_sb,16) fp32.  Fully vectorised
    over rows/superblocks; loops only over candidate super-E (small)."""
    dev = amax_g.device
    rows, n_sb, _ = amax_g.shape
    s = (amax_g / NVFP4_MAX).clamp_min(1e-12)                 # ideal group scale
    R = rows * n_sb
    s = s.reshape(R, 16)                                      # (R,16)

    comp = compose.to(dev)                                    # (256,16 codes)
    leg = legal.to(dev)
    E_has = leg.any(dim=1)
    legalE = torch.nonzero(E_has).flatten().tolist()

    best_err = torch.full((R,), float("inf"), device=dev)
    best_E = torch.zeros(R, dtype=torch.int64, device=dev)
    best_codes = torch.zeros(R, 16, dtype=torch.int64, device=dev)
    best_real = torch.zeros(R, 16, device=dev)

    BIG = 1e30
    for E in legalE:
        row = comp[E]                                        # (16 codes,)
        rowleg = torch.where(leg[E], row, torch.full_like(row, BIG))
        # per target group: nearest legal code distance + which code
        d = (rowleg[None, None, :] - s[:, :, None]).abs()    # (R,16grp,16code)
        dmin, cmin = d.min(dim=2)                            # (R,16grp)
        err = (dmin / s).sum(dim=1)                          # (R,)
        upd = err < best_err
        if upd.any():
            best_err = torch.where(upd, err, best_err)
            best_E = torch.where(upd, torch.full_like(best_E, E), best_E)
            best_codes = torch.where(upd[:, None], cmin, best_codes)
            best_real = torch.where(upd[:, None], row[cmin], best_real)
    return (best_E.reshape(rows, n_sb),
            best_codes.reshape(rows, n_sb, 16),
            best_real.reshape(rows, n_sb, 16))


# --------------------------------------------------------------------------- #
# Subvector assignment + Lloyd + CB-GPTQ  (the fitting lever, from cb_ladder)  #
# --------------------------------------------------------------------------- #
def _assign(sv: torch.Tensor, C: torch.Tensor,
            wv: Optional[torch.Tensor] = None, chunk: int = 200_000
            ) -> torch.Tensor:
    """Nearest (optionally per-element-weighted) codebook entry.  sv:(M,d),
    C:(nc,d), wv:(M,d) or None -> idx (M,)."""
    M = sv.shape[0]
    out = torch.empty(M, dtype=torch.long, device=sv.device)
    C2 = C * C
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        svc = sv[s:e]
        if wv is None:
            d = torch.cdist(svc, C)
        else:
            wc = wv[s:e]
            t1 = (wc * svc * svc).sum(1, keepdim=True)
            t2 = (wc * svc) @ C.t()
            t3 = wc @ C2.t()
            d = t1 - 2 * t2 + t3
        out[s:e] = d.argmin(1)
    return out


def learn_codebook(sv: torch.Tensor, n_entries: int, grid: str,
                   iters: int = 12, wv: Optional[torch.Tensor] = None,
                   seed: int = 0, init: Optional[torch.Tensor] = None
                   ) -> torch.Tensor:
    """Diagonal-H weighted grid-Lloyd -> (n_entries, sub_dim) grid-valued fp16
    codebook.  ``wv`` is the per-element importance (h[c]*scale^2); None = plain.
    Pooled-across-role fitting (§6.3) is just calling this on stacked subvectors
    from every layer/expert sharing a role."""
    dev = sv.device
    g = torch.Generator(device=dev).manual_seed(seed)
    M, sub_dim = sv.shape
    if init is not None:
        C = init.clone().float()
    else:
        samp = sv[torch.randperm(M, generator=g, device=dev)[:16384]]
        centers = [samp[torch.randint(samp.shape[0], (1,), generator=g,
                                      device=dev)]]
        d2 = ((samp - centers[0]) ** 2).sum(1)
        for _ in range(n_entries - 1):
            probs = d2 / d2.sum().clamp_min(1e-30)
            nxt = torch.multinomial(probs, 1, generator=g)
            centers.append(samp[nxt])
            d2 = torch.minimum(d2, ((samp - samp[nxt]) ** 2).sum(1))
        C = _snap_to_grid(torch.cat(centers, 0), grid)
    for _ in range(iters):
        a = _assign(sv, C, wv)
        newC = C.clone()
        num = torch.zeros(n_entries, sub_dim, device=dev)
        den = torch.zeros(n_entries, sub_dim, device=dev)
        w = torch.ones_like(sv) if wv is None else wv
        num.index_add_(0, a, w * sv)
        den.index_add_(0, a, w)
        mean = num / den.clamp_min(1e-30)
        occ = den.sum(1) > 0
        newC[occ] = _snap_to_grid(mean[occ], grid)
        if torch.equal(newC, C):
            C = newC
            break
        C = newC
    return C.to(torch.float16)


def _cb_gptq(w: torch.Tensor, H: torch.Tensor, sub_tables: list,
             scale_exp: torch.Tensor, mode: str, k: int, grid: str,
             damp: float = 0.1, wv: Optional[torch.Tensor] = None,
             block: int = 128):
    """CB-GPTQ: columnwise OBS error propagation with codeword-batched (8-col)
    assignment (the dominant quality lever, §6.3).

    Error is propagated in the **weight domain** (Q, W weight-valued), because the
    OBS objective ``‖ΔW‖²_H`` is defined on the actual weights and the per-group
    scale varies across columns — value-domain propagation would corrupt the H
    geometry.  At each codeword boundary the compensated weight block is divided
    by its fixed group scale, assigned to codewords, and multiplied back.

    BLOCKED propagation (§13.1): rank-1 error updates are applied eagerly only
    inside the current ``block`` columns; the trailing matrix receives ONE
    batched update ``W[:,be:] -= Err @ U[bs:be, be:]`` per block.  Algebraically
    identical to the per-column loop (same U rows, same order), ~O(Kin/block)×
    fewer full-width updates — the 397B encode-speed lever.

    ``wv`` (rows,Kin) optional per-element importance (h·scale²·row_weight):
    applied to the codeword ASSIGNMENT distance (the docstring's "optional
    diagonal-H weighted assignment" — previously computed but never wired here).

    Returns (value_tile (rows,Kin) value-domain, codewords (rows,nvec),
    indices (rows,nvec,n_sub)).  H: (Kin,Kin) activation Hessian X^T X.
    scale_exp: (rows,Kin) fixed per-column group scales."""
    dev = w.device
    rows, Kin = w.shape
    n_sub = len(sub_tables)
    sub_dim = VEC_DIM // n_sub
    subs = [t.float().to(dev) for t in sub_tables]
    # Sub-table sizes must match the codeword bit fields BEFORE any assignment
    # happens (audit pass A, finding 3).
    widths = _check_sub_table_sizes(subs, k, mode, "_cb_gptq") or None
    block = max(VEC_DIM, (int(block) // VEC_DIM) * VEC_DIM)

    Hc = H.float().to(dev).clone()
    diag = torch.diagonal(Hc)
    dm = diag[diag > 0].mean().clamp_min(1e-12)
    Hc.diagonal().add_(damp * dm)
    Hinv = torch.cholesky_inverse(torch.linalg.cholesky(Hc))
    U = torch.linalg.cholesky(Hinv, upper=True)              # Hinv = U^T U

    W = w.clone()                                            # WEIGHT domain
    Q = torch.empty_like(W)                                  # weight-domain quant
    nvec = Kin // VEC_DIM
    codewords = torch.zeros(rows, nvec, dtype=torch.int64, device=dev)
    idx_store = torch.zeros(rows, nvec, max(n_sub, 1), dtype=torch.int64,
                            device=dev)
    for bs in range(0, Kin, block):
        be = min(bs + block, Kin)
        Err = torch.zeros(rows, be - bs, device=dev)
        for i in range(bs, be):
            if i % VEC_DIM == 0:
                v = i // VEC_DIM
                blk = W[:, i:i + VEC_DIM]                    # (rows,8) weight dom
                s = scale_exp[:, i:i + VEC_DIM]              # (rows,8) group scale
                u = blk / s.clamp_min(1e-30)                 # value domain
                wvb = wv[:, i:i + VEC_DIM] if wv is not None else None
                if mode == "product":
                    cw = torch.zeros(rows, dtype=torch.int64, device=dev)
                    parts = []
                    off = 0
                    for si in range(n_sub):
                        seg = u[:, si * sub_dim:(si + 1) * sub_dim].contiguous()
                        wseg = (wvb[:, si * sub_dim:(si + 1) * sub_dim]
                                .contiguous() if wvb is not None else None)
                        a = _assign(seg, subs[si], wseg)
                        cw |= a << off
                        off += widths[si]
                        parts.append(subs[si][a])
                        idx_store[:, v, si] = a
                    uq = torch.cat(parts, dim=1)
                    codewords[:, v] = cw
                elif mode == "full":
                    a = _assign(u, subs[0], wvb)
                    uq = subs[0][a]
                    codewords[:, v] = a
                    idx_store[:, v, 0] = a
                else:  # signed
                    signs = u < 0
                    a = _assign(u.abs(), subs[0], wvb)
                    uq = subs[0][a].clone()
                    uq[signs] = -uq[signs]
                    sb = torch.zeros(rows, dtype=torch.int64, device=dev)
                    for j in range(VEC_DIM):
                        sb |= signs[:, j].to(torch.int64) << j
                    cw = sb | (a << 8)
                    codewords[:, v] = cw
                    idx_store[:, v, 0] = cw
                Q[:, i:i + VEC_DIM] = uq * s                 # back to weight dom
            err = (W[:, i] - Q[:, i]) / U[i, i].clamp_min(1e-12)
            Err[:, i - bs] = err
            if i + 1 < be:
                W[:, i + 1:be] -= torch.outer(err, U[i, i + 1:be])
        if be < Kin:
            W[:, be:] -= Err @ U[bs:be, be:]
    value = (Q / scale_exp.clamp_min(1e-30))                 # value-domain tile
    return value, codewords, idx_store


# --------------------------------------------------------------------------- #
# Codeword <-> index helpers                                                   #
# --------------------------------------------------------------------------- #
def _assign_value_tile(u: torch.Tensor, sub_tables: list, mode: str, k: int,
                       grid: str, wv: Optional[torch.Tensor] = None):
    """Assign a value-domain tile ``u`` (rows, Kin) to codewords.

    Returns (codewords (rows,nvec) int64, value_tile (rows,Kin) fp32,
    indices (rows,nvec,n_sub) int64)."""
    rows, Kin = u.shape
    nvec = Kin // VEC_DIM
    uu = u.reshape(rows * nvec, VEC_DIM)
    dev = u.device
    if mode == "product":
        n_sub = len(sub_tables)
        sub_dim = VEC_DIM // n_sub
        subs = [t.float().to(dev) for t in sub_tables]
        # Same bit-field contract as _cb_gptq (audit pass A, finding 3).
        widths = _check_sub_table_sizes(subs, k, mode, "_assign_value_tile")
        wvv = wv.reshape(rows * nvec, VEC_DIM) if wv is not None else None
        codeword = torch.zeros(rows * nvec, dtype=torch.int64, device=dev)
        val_parts = []
        idx_parts = []
        off = 0
        for s in range(n_sub):
            seg = uu[:, s * sub_dim:(s + 1) * sub_dim].contiguous()
            wseg = (wvv[:, s * sub_dim:(s + 1) * sub_dim].contiguous()
                    if wvv is not None else None)
            idx = _assign(seg, subs[s], wseg)
            codeword |= idx << off
            off += widths[s]
            val_parts.append(subs[s][idx])
            idx_parts.append(idx)
        value = torch.cat(val_parts, dim=1).reshape(rows, Kin)
        codewords = codeword.reshape(rows, nvec)
        indices = torch.stack(idx_parts, dim=1).reshape(rows, nvec, n_sub)
        return codewords, value, indices
    if mode == "full":
        table = sub_tables[0].float().to(dev)
        idx = _assign(uu, table, wv.reshape(rows * nvec, VEC_DIM)
                      if wv is not None else None)
        value = table[idx].reshape(rows, Kin)
        codewords = idx.reshape(rows, nvec)
        indices = idx.reshape(rows, nvec, 1)
        return codewords, value, indices
    if mode == "signed":
        table = sub_tables[0].float().to(dev)                # magnitudes (>=0)
        signs = (uu < 0)                                     # (M,8) bool
        mag = uu.abs()
        idx = _assign(mag, table, wv.reshape(rows * nvec, VEC_DIM)
                      if wv is not None else None)
        val = table[idx].clone()                            # (M,8) magnitudes
        val[signs] = -val[signs]
        sign_bits = torch.zeros(rows * nvec, dtype=torch.int64, device=dev)
        for j in range(VEC_DIM):
            sign_bits |= signs[:, j].to(torch.int64) << j
        codeword = sign_bits | (idx << 8)
        value = val.reshape(rows, Kin)
        codewords = codeword.reshape(rows, nvec)
        indices = codeword.reshape(rows, nvec, 1)
        return codewords, value, indices
    raise ValueError(f"unknown mode {mode!r}")


def _decode_value_tile(codewords: torch.Tensor, sub_tables: list, mode: str,
                       k: int) -> torch.Tensor:
    """Codewords (rows,nvec) -> value tile (rows,Kin) via codebook gather."""
    rows, nvec = codewords.shape
    dev = codewords.device
    cw = codewords.reshape(-1)
    if mode == "product":
        n_sub = len(sub_tables)
        sub_dim = VEC_DIM // n_sub
        widths = _bit_split(k, n_sub)
        subs = [t.float().to(dev) for t in sub_tables]
        parts = []
        off = 0
        for s in range(n_sub):
            idx = (cw >> off) & ((1 << widths[s]) - 1)
            off += widths[s]
            parts.append(subs[s][idx])
        value = torch.cat(parts, dim=1).reshape(rows, nvec * VEC_DIM)
        return value
    if mode == "full":
        table = sub_tables[0].float().to(dev)
        return table[cw].reshape(rows, nvec * VEC_DIM)
    if mode == "signed":
        table = sub_tables[0].float().to(dev)               # magnitudes
        signs = cw & 0xFF
        mag = cw >> 8
        val = table[mag].clone()                            # (M,8)
        sbit = torch.stack([(signs >> j) & 1 for j in range(VEC_DIM)], dim=1)
        val = torch.where(sbit.bool(), -val, val)
        return val.reshape(rows, nvec * VEC_DIM)
    raise ValueError(f"unknown mode {mode!r}")


def _indices_from_codewords(codewords: torch.Tensor, k: int, mode: str,
                            n_sub: int) -> torch.Tensor:
    """(rows,nvec) -> (rows,nvec,n_sub) sub-index decomposition (product) or the
    raw codeword (full/signed, n_sub=1)."""
    rows, nvec = codewords.shape
    if mode == "product":
        widths = _bit_split(k, n_sub)
        parts = []
        off = 0
        for w in widths:
            parts.append((codewords >> off) & ((1 << w) - 1))
            off += w
        return torch.stack(parts, dim=-1)
    return codewords.reshape(rows, nvec, 1)


# --------------------------------------------------------------------------- #
# Byte packing / unpacking                                                     #
# --------------------------------------------------------------------------- #
def _pack_index_bytes(codewords: torch.Tensor, k: int,
                      _chunk: int = 4096) -> torch.Tensor:
    """(rows, n_sb, 32) codewords -> (rows, n_sb, 4k) uint8, LSB-first across the
    whole superblock (codewords are NOT byte-aligned).  Vectorised, ROW-CHUNKED
    internally (§13.2): the bit-expansion transient is (chunk, n_sb, 32, k) int64
    — unchunked this was ~35 GB on a full 35B expert stack (rows=E·out=131072,
    n_sb=8, k=16) and was the encode's ~40 GB peak; chunked it is ~134 MB."""
    rows, n_sb, ncw = codewords.shape
    assert ncw == 32
    dev = codewords.device
    weights = (1 << torch.arange(8, device=dev)).to(torch.int64)
    ar_k = torch.arange(k, device=dev)
    out = torch.empty(rows, n_sb, 4 * k, dtype=torch.uint8, device=dev)
    for s in range(0, rows, _chunk):
        e = min(s + _chunk, rows)
        bits = (codewords[s:e].unsqueeze(-1) >> ar_k) & 1       # (c,n_sb,32,k)
        bits = bits.reshape(e - s, n_sb, 32 * k)                # LSB-first stream
        bits = bits.reshape(e - s, n_sb, 4 * k, 8)
        out[s:e] = (bits.to(torch.int64) * weights).sum(dim=-1).to(torch.uint8)
    return out


def _unpack_index_bytes(packed: torch.Tensor, k: int, ts: int) -> torch.Tensor:
    """(rows, n_sb*ts) uint8 -> codewords (rows, n_sb*32) int64 via the kernel's
    8-byte little-endian window (LSB-first, masked to k).  Vectorised (§13.3):
    one gather per window byte (8 total) instead of the former n_sb·32·8 Python
    loop — validation/round-trip speed only, byte semantics identical."""
    rows, row_bytes = packed.shape
    n_sb = row_bytes // ts
    dev = packed.device
    p = packed.to(torch.int64)
    pp = torch.cat([p, torch.zeros(rows, 8, dtype=torch.int64, device=dev)], 1)
    v = torch.arange(32, device=dev)
    sb = torch.arange(n_sb, device=dev)
    bitpos = v * k                                            # (32,)
    base = (sb[:, None] * ts + (bitpos[None, :] >> 3)).reshape(-1)   # (n_sb*32,)
    shift = (bitpos & 7)[None, :].expand(n_sb, 32).reshape(-1)       # (n_sb*32,)
    val = torch.zeros(rows, base.numel(), dtype=torch.int64, device=dev)
    for i in range(8):
        val |= pp[:, base + i] << (8 * i)
    return (val >> shift[None, :]) & ((1 << k) - 1)


# --------------------------------------------------------------------------- #
# Public encode path                                                           #
# --------------------------------------------------------------------------- #
def _flatten_rows(w: torch.Tensor):
    """Accept (rows,Kin) or (E,out,Kin); return 2D view + leading shape."""
    if w.dim() == 2:
        return w, (w.shape[0],)
    if w.dim() == 3:
        E, out, Kin = w.shape
        return w.reshape(E * out, Kin), (E, out)
    raise ValueError(f"weight must be 2D or 3D, got {tuple(w.shape)}")


def _hessian_blocks(H, X, lead: tuple, rows: int, Kin: int):
    """Resolve (H, X) into ``[(row_start, row_stop, H_source), ...]`` blocks.

    ONE (Kin,Kin) Hessian for a whole expert stack is admissible only when
    every row of the flattened stack sees the SAME input space.  That holds
    for a gate/up stack — all E experts read the layer's hidden state, so the
    experts differ only in which TOKENS route to them, and a pooled X'X is a
    reweighting of one common space.  It is FALSE for a down stack: column c
    of expert e is ``silu(gate_e(x))_c * up_e(x)_c``, so each expert has its
    own basis and a mean-over-experts H is a WRONG-SPACE Hessian, not a
    coarser one.  silu is nonlinear, so the mean does not commute through it
    and the mean of E near-independent specialists is not any expert's
    projection (audit B10).  The OBS objective ‖ΔW‖²_H is what selects
    codewords and propagates error, so a wrong-space H mis-orders both.

    Consequence worth carrying: the program's measured "down stacks carry 4.3x
    the gate_up fit residual" (3.3e-2 vs 7.7e-3) was measured with the down H
    synthesized from the mean-expert intermediate, so an unknown share of that
    4.3x is the approximation and not the weights.  Any byte-neutral repack
    that spends gate_up bytes to buy down bytes is priced off that ratio and
    must be RE-MEASURED against a per-expert-H encode before it is trusted.

    Accepted forms:
      ``H`` (Kin,Kin)            one shared Hessian  -> 1 block
      ``H`` (E,Kin,Kin)          per-expert          -> E blocks
      ``H`` sequence of E (Kin,Kin) tensors, or a callable ``e -> (Kin,Kin)``
                                 per-expert, resolved one expert at a time so
                                 the caller can keep them on CPU (E=192 at
                                 Kin=4096 is 12.9 GiB in fp32 — see the
                                 shrinkage form in ``nvfp4_cb_fields``)
      ``X`` (n,Kin)              shared activations  -> 1 block
      ``X`` (E,n,Kin)            per-expert activations -> E blocks

    Per-expert forms require a 3D weight (``lead == (E, out)``); each block
    covers that expert's ``out`` contiguous rows.
    """
    if H is None and X is None:
        return []
    src = H if H is not None else X
    per_expert_len = None
    if isinstance(src, torch.Tensor):
        if src.dim() == 2:
            if H is not None and tuple(src.shape) != (Kin, Kin):
                raise ValueError(
                    f"shared H must be ({Kin},{Kin}), got {tuple(src.shape)}")
            return [(0, rows, src)]
        if src.dim() == 3:
            per_expert_len = int(src.shape[0])
    elif callable(src):
        # A callable cannot report its own length; it is trusted to cover the
        # weight's E experts and is validated against `lead` below.
        per_expert_len = int(lead[0]) if len(lead) == 2 else None
    else:
        per_expert_len = len(src)
    if len(lead) != 2:
        raise ValueError(
            f"per-expert Hessian source (len {per_expert_len}) needs a 3D "
            f"(E,out,Kin) weight, got lead shape {lead}")
    E, out = int(lead[0]), int(lead[1])
    if per_expert_len != E:
        raise ValueError(
            f"per-expert Hessian source has {per_expert_len} entries but the "
            f"weight stack has {E} experts")
    return [(e * out, (e + 1) * out, (src, e)) for e in range(E)]


def _hessian_block_tensor(source, is_activation: bool, dev) -> torch.Tensor:
    """Materialize one block's (Kin,Kin) Hessian on ``dev``."""
    if isinstance(source, tuple):
        src, e = source
        source = src(e) if callable(src) else src[e]
    t = source.float().to(dev)
    return t.t() @ t if is_activation else t


def nvfp4_cb_fields(w: torch.Tensor, k: int, grid: str = "fp4",
                    mode: str = "product",
                    codebook: Optional[Sequence] = None,
                    scale_coding: Optional[str] = None,
                    encode_tier: str = "fast",
                    H=None,
                    X=None,
                    damp: float = 0.1,
                    row_weight: Optional[torch.Tensor] = None,
                    h_shrinkage: float = 0.0) -> dict:
    """Fit codebook indices + scales to ``w``.  Returns a fields dict consumed by
    ``nvfp4_cb_assemble_bytes`` and ``nvfp4_cb_reconstruct``.

    encode_tier: 'fast' = RTN-nearest (kernel-parity); 'quality' = CB-GPTQ
    (needs H or X — the production path).  ``w`` may be (rows,Kin) or (E,out,Kin).

    ``H`` / ``X`` may be SHARED across the stack ((Kin,Kin) / (n,Kin)) or
    PER-EXPERT ((E,Kin,Kin) / (E,n,Kin), a sequence of E tensors, or a callable
    ``e -> (Kin,Kin)``); see :func:`_hessian_blocks` for which stacks each form
    is admissible for.  A per-expert source is resolved one expert at a time, so
    a sequence/callable of CPU tensors keeps only one (Kin,Kin) block resident.
    The codebook is NOT re-fitted per expert (it is pooled and shared across the
    stack by construction), so a per-expert H can only re-order assignment and
    error propagation — that is the whole claim, and it is a correctness fix,
    not an accuracy knob.

    ``h_shrinkage`` λ ∈ [0,1] blends each per-expert Hessian toward the pooled
    mean, ``H_e <- (1-λ)·H_e + λ·mean_e H_e``.  λ=0 (default) is the pure
    per-expert form; λ=1 reproduces the mean-expert H exactly.  It exists for
    rarely-routed experts whose own gram is rank-starved — the estimator, not
    the space, is what shrinkage repairs.  Computing the pool costs one extra
    pass over the source.

    ``row_weight`` (§13.5): accepted for API stability but a per-row scalar is
    PROVABLY assignment-invariant (argmin over codebook entries is unchanged by
    scaling a row's distances) — REAP-saliency weighting must be applied at
    pooled codebook LEARNING instead: scale each expert's rows' ``wv`` passed to
    ``learn_codebook`` (it index_adds across rows, so row weights shift the
    centroids toward salient experts).  See §13.5 for the verified recipe.
    """
    k = int(k)
    w2d, lead = _flatten_rows(w)
    w2d = w2d.float()
    rows, Kin = w2d.shape
    if Kin % SUPERBLOCK != 0:
        raise ValueError(f"in_features {Kin} not a multiple of {SUPERBLOCK}")
    n_sb = Kin // SUPERBLOCK
    dev = w2d.device
    n_sub = _default_n_sub(grid, mode)

    if codebook is None:
        codebook = _resolve_codebook(k, grid, mode, None, dev)
    sub_tables = list(codebook) if isinstance(codebook, (list, tuple)) \
        else [codebook]

    fields = {"grid": grid, "mode": mode, "k": k, "n_sub": n_sub,
              "scale_coding": scale_coding, "lead_shape": lead, "in_f": Kin}

    # ---- scales -------------------------------------------------------------
    if grid == "fp8":
        # per-output-channel scale; value tile lives on the E4M3 grid.
        ws = (w2d.abs().amax(dim=1) / FP8_MAX).clamp_min(1e-12)      # (rows,)
        scale_exp = ws[:, None].expand(rows, Kin)
        fields["weight_scale"] = ws
        fields["scales"] = ws            # fp8: "scales" == per-channel weight_scale
    else:  # fp4
        amax_g = _group_amax(w2d)                                    # (rows,ng)
        if scale_coding == SCALE_CODING_TWO_TIER:
            _, compose, legal = _two_tier_tables(dev)
            se, codes, realized = _fit_v2_scales(
                amax_g.reshape(rows, n_sb, 16), compose, legal)
            fields["super_e"] = se
            fields["sub_codes"] = codes
            group_scale = realized.reshape(rows, n_sb * 16)          # (rows,ng)
        else:
            realized, plane = _fit_v1_scales(amax_g)
            fields["v1_plane"] = plane                               # (rows,ng)
            group_scale = realized
        scale_exp = group_scale.repeat_interleave(FP4_GROUP, dim=1)  # (rows,Kin)
        fields["scales"] = group_scale

    # ---- Hessian regime (quality tier) --------------------------------------
    lam = float(h_shrinkage)
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"h_shrinkage must be in [0,1], got {lam}")
    blocks = (_hessian_blocks(H, X, lead, rows, Kin)
              if encode_tier == "quality" else [])
    is_activation = H is None and X is not None
    fields["h_regime"] = (
        "none" if not blocks
        else "shared" if len(blocks) == 1
        else f"per_expert:{len(blocks)}"
        + (f":shrink{lam:g}" if lam > 0.0 else "")
    )
    h_pool = None
    if len(blocks) > 1 and lam > 0.0:
        h_pool = torch.zeros(Kin, Kin, device=dev)
        for _, _, src in blocks:
            h_pool += _hessian_block_tensor(src, is_activation, dev)
        h_pool /= len(blocks)

    # ---- row weights (quality tier) -----------------------------------------
    rw = None
    if encode_tier == "quality" and row_weight is not None:
        rw = row_weight.reshape(-1).float().to(dev).clamp_min(0)
        if len(lead) == 2 and rw.numel() == lead[0]:       # (E,) -> per-out-row
            rw = rw.repeat_interleave(lead[1])
        if rw.numel() != rows:
            raise ValueError(f"row_weight numel {rw.numel()} != rows {rows}")

    # ---- assignment ---------------------------------------------------------
    if blocks:
        # CB-GPTQ dominant lever: weight-domain OBS + codeword-batched assignment
        # (+ §13.4 weighted assignment: wv now reaches the codeword step).
        # OBS propagation is row-independent given H, so a per-expert H is just
        # this loop over the stack's expert row-blocks; ONE block reproduces the
        # previous whole-stack call exactly.
        nvec = Kin // VEC_DIM
        value = torch.empty(rows, Kin, device=dev)
        codewords = torch.zeros(rows, nvec, dtype=torch.int64, device=dev)
        indices = torch.zeros(rows, nvec, max(len(sub_tables), 1),
                              dtype=torch.int64, device=dev)
        for r0, r1, src in blocks:
            h_e = _hessian_block_tensor(src, is_activation, dev)
            if h_pool is not None:
                h_e = (1.0 - lam) * h_e + lam * h_pool
            se = scale_exp[r0:r1]
            # per-element importance ~ h[c]*scale[r,c]^2 (diagonal-H weighted VQ)
            wv = torch.diagonal(h_e).clamp_min(0)[None, :] * se * se
            if rw is not None:
                wv = rw[r0:r1, None] * wv
            value[r0:r1], codewords[r0:r1], indices[r0:r1] = _cb_gptq(
                w2d[r0:r1], h_e, sub_tables, se, mode, k, grid,
                damp=damp, wv=wv)
            del h_e
    else:
        wv = None
        if rw is not None:
            wv = rw[:, None] * torch.ones(1, Kin, device=dev)
        u = w2d / scale_exp
        codewords, value, indices = _assign_value_tile(
            u, sub_tables, mode, k, grid, wv=wv)

    fields["codewords"] = codewords                                # (rows,nvec)
    fields["indices"] = indices                                    # (rows,nvec,n_sub)
    fields["value"] = value                                        # (rows,Kin)
    fields["rows"] = rows
    return fields


def _reassign_value_tile(value: torch.Tensor, sub_tables: list, mode: str,
                         k: int, grid: str):
    """After CB-GPTQ produces an on-grid value tile, recover the codewords/indices
    it corresponds to (exact nearest — the tile is already a codebook gather)."""
    return _assign_value_tile(value, sub_tables, mode, k, grid)


def nvfp4_cb_assemble_bytes(fields: dict, k: int, grid: str = "fp4",
                            mode: str = "product") -> torch.Tensor:
    """Pack fitted ``fields`` into the on-disk byte layout.  Returns uint8 of
    shape (rows, n_sb*type_size), or (E, out, n_sb*type_size) if the source was
    a 3D expert stack."""
    k = int(k)
    codewords = fields["codewords"]                     # (rows, nvec)
    rows, nvec = codewords.shape
    n_sb = nvec // 32
    scale_coding = fields.get("scale_coding")
    ts = nvfp4_cb_type_size(k, grid, scale_coding)
    dev = codewords.device

    cw_sb = codewords.reshape(rows, n_sb, 32)
    index_bytes = _pack_index_bytes(cw_sb, k)           # (rows,n_sb,4k)

    packed = torch.zeros(rows, n_sb, ts, dtype=torch.uint8, device=dev)
    packed[:, :, :4 * k] = index_bytes

    if grid == "fp8":
        pass  # no scale plane
    elif scale_coding == SCALE_CODING_TWO_TIER:
        se = fields["super_e"]                           # (rows,n_sb)
        codes = fields["sub_codes"]                      # (rows,n_sb,16)
        packed[:, :, 4 * k] = se.to(torch.uint8)
        lo = (codes[:, :, 0::2] & 0xF).to(torch.uint8)   # even groups -> low nib
        hi = (codes[:, :, 1::2] & 0xF).to(torch.uint8)   # odd groups  -> high nib
        packed[:, :, 4 * k + 1:4 * k + 9] = lo | (hi << 4)
    else:  # v1
        plane = fields["v1_plane"].reshape(rows, n_sb, 16)
        packed[:, :, 4 * k:4 * k + 16] = plane

    # Always FLAT (rows, n_sb*ts): a 3D expert stack packs to (E*out, bytes) and
    # the exporter reshapes to (E, out, bytes) with its known E/out.
    return packed.reshape(rows, n_sb * ts).contiguous()


def nvfp4_cb_pack(w: torch.Tensor, k: int, grid: str = "fp4",
                  mode: str = "product",
                  codebook: Optional[Sequence] = None,
                  scale_coding: Optional[str] = None,
                  encode_tier: str = "fast",
                  H=None,
                  X=None,
                  damp: float = 0.1,
                  h_shrinkage: float = 0.0):
    """Fit + assemble in one call.  Returns (packed_bytes, fields)."""
    fields = nvfp4_cb_fields(w, k, grid=grid, mode=mode, codebook=codebook,
                             scale_coding=scale_coding, encode_tier=encode_tier,
                             H=H, X=X, damp=damp, h_shrinkage=h_shrinkage)
    packed = nvfp4_cb_assemble_bytes(fields, k, grid=grid, mode=mode)
    return packed, fields


# --------------------------------------------------------------------------- #
# Public decode path                                                           #
# --------------------------------------------------------------------------- #
def nvfp4_cb_unpack(packed: torch.Tensor, k: int, grid: str, mode: str,
                    shape, codebook: Optional[Sequence] = None,
                    scales: Optional[torch.Tensor] = None,
                    scale_coding: Optional[str] = None) -> dict:
    """Inverse of assemble: extract indices + scales from packed bytes.  Returns
    a fields dict consumable by ``nvfp4_cb_reconstruct``.

    ``shape`` = (N, in_f).  ``scales`` supplies fp8 per-channel weight_scale
    (shape (N,) or (N,1)); ignored for fp4 (scales are in-band).  ``scale_coding``
    ("two_tier"/"v1"/None) may be given explicitly; otherwise it is auto-detected
    from the per-superblock byte count."""
    k = int(k)
    N, in_f = int(shape[0]), int(shape[1])
    # accept 3D expert stacks by flattening the expert axis.
    if packed.dim() == 3:
        E, out, rb = packed.shape
        packed2 = packed.reshape(E * out, rb)
        lead = (E, out)
    else:
        packed2 = packed
        lead = (packed2.shape[0],)
    if grid == "fp4":
        if scale_coding == SCALE_CODING_TWO_TIER:
            scale_coding = SCALE_CODING_TWO_TIER
        elif scale_coding in (None,) and \
                packed2.shape[1] // (in_f // SUPERBLOCK) == 4 * k + 9:
            scale_coding = SCALE_CODING_TWO_TIER      # auto-detect v2
        else:
            scale_coding = None                       # v1
    else:
        scale_coding = None
    ts = nvfp4_cb_type_size(k, grid, scale_coding)
    n_sb = in_f // SUPERBLOCK
    n_sub = _default_n_sub(grid, mode)
    dev = packed2.device

    codewords = _unpack_index_bytes(packed2, k, ts)       # (rows, n_sb*32)
    indices = _indices_from_codewords(codewords, k, mode, n_sub)

    fields = {"grid": grid, "mode": mode, "k": k, "n_sub": n_sub,
              "scale_coding": scale_coding, "lead_shape": lead, "in_f": in_f,
              "codewords": codewords, "indices": indices, "rows": packed2.shape[0]}

    if grid == "fp8":
        if scales is None:
            raise ValueError("fp8 unpack requires per-channel weight_scale")
        ws = scales.reshape(-1).float().to(dev)
        fields["weight_scale"] = ws
        fields["scales"] = ws
    else:
        blk = packed2.reshape(packed2.shape[0], n_sb, ts)
        if scale_coding == SCALE_CODING_TWO_TIER:
            _, compose, _ = _two_tier_tables(dev)
            se = blk[:, :, 4 * k].to(torch.int64)                 # (rows,n_sb)
            sub = blk[:, :, 4 * k + 1:4 * k + 9].to(torch.int64)  # (rows,n_sb,8)
            lo = sub & 0xF
            hi = (sub >> 4) & 0xF
            codes = torch.stack([lo, hi], dim=-1).reshape(
                packed2.shape[0], n_sb, 16)
            comp = compose.reshape(256, 16)
            gs = comp[se[..., None].expand_as(codes), codes].reshape(
                packed2.shape[0], n_sb * 16)
        else:  # v1
            plane = blk[:, :, 4 * k:4 * k + 16].contiguous()
            gs = plane.view(_E4M3).float().reshape(packed2.shape[0], n_sb * 16)
        fields["scales"] = gs
    return fields


def nvfp4_cb_reconstruct(fields: dict, k: int, grid: str = "fp4",
                         mode: str = "product",
                         codebook: Optional[Sequence] = None) -> torch.Tensor:
    """Render the (rows, in_f) weight from fields: value tile * scale.  Returns a
    2D tensor (the decoders are all per-row); expert stacks are reconstructed
    per-expert by the caller."""
    k = int(k)
    if codebook is None:
        codebook = _resolve_codebook(k, grid, mode, None,
                                     fields["codewords"].device)
    sub_tables = list(codebook) if isinstance(codebook, (list, tuple)) \
        else [codebook]

    if "value" in fields and fields["value"] is not None \
            and fields["value"].shape[0] == fields["codewords"].shape[0]:
        value = fields["value"]
    else:
        value = _decode_value_tile(fields["codewords"], sub_tables, mode, k)

    rows, Kin = value.shape
    if grid == "fp8":
        ws = fields["weight_scale"].reshape(rows, 1)
        w = value * ws
    else:
        gs = fields["scales"]                              # (rows, Kin//16)
        scale_exp = gs.repeat_interleave(FP4_GROUP, dim=1)
        w = value * scale_exp
    # Restore the source's leading shape: a 3D (E,out,in) stack reconstructs to
    # (E, out, in); a dense 2D weight stays (rows, in).
    lead = fields.get("lead_shape", (rows,))
    if len(lead) == 2:
        w = w.reshape(lead[0], lead[1], Kin)
    return w.contiguous()
