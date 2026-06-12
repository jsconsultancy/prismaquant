"""Pin PrismaQuant MXFP6 stored bytes against amd-quark Pack_fp6 (the literal
implementation behind vLLM mxfp6_utils.dequant_mxfp6). quark"s package
__init__ chain is unimportable under torch 2.11 (torch.ao.quantization.pt2e
was removed), so we exec the verbatim PackMethod/Pack_fp6 class sources
extracted via AST from the installed wheel — the reference math itself is
untouched quark code."""
import ast, sys, torch
sys.path.insert(0, "/repo")
from prismaquant.mx_formats import fp6_decode_table, pack_fp6_codes
from prismaquant.export_native_compressed import (
    quantize_dequantize_mxfp6, _mxfp6_dequantize_2d,
)

SRC = "/usr/local/lib/python3.12/dist-packages/quark/torch/utils/pack.py"
tree = ast.parse(open(SRC).read())
keep = [n for n in tree.body if (
    (isinstance(n, ast.FunctionDef) and n.name in ("_pack", "_unpack")) or
    (isinstance(n, ast.ClassDef) and n.name in ("PackMethod", "Pack_fp6"))
)]
ns = {"torch": torch, "Tensor": torch.Tensor, "reduce": __import__("functools").reduce}
exec(compile(ast.Module(body=keep, type_ignores=[]), SRC, "exec"), ns)
Pack_fp6 = ns["Pack_fp6"]

VARIANTS = {"MXFP6_E3M2": ("fp6_e3m2", 3, 2), "MXFP6_E2M3": ("fp6_e2m3", 2, 3)}
ok = True
for fmt, (variant, e_bits, m_bits) in VARIANTS.items():
    pm = Pack_fp6(None, variant, e_bits, m_bits)
    table = fp6_decode_table(variant)

    codes = torch.arange(64, dtype=torch.uint8).reshape(2, 32)
    vals = table[codes.long()]
    quark_packed = pm.pack(vals.clone(), reorder=False)
    mine_packed = pack_fp6_codes(codes)
    p_ok = torch.equal(quark_packed.to(torch.uint8), mine_packed)
    print(f"[{fmt}] quark Pack_fp6.pack(values) == my packed bytes: {p_ok}")
    ok &= p_ok

    quark_vals = pm.unpack(mine_packed, reorder=False)
    u_ok = torch.equal(quark_vals.to(torch.float32), vals)
    print(f"[{fmt}] quark Pack_fp6.unpack(my bytes) == decode table: {u_ok}")
    ok &= u_ok

    # Full reference dequant exactly as vLLM mxfp6_utils._dequant_mxfp6:
    # unpack to values, then * 2**(uint8 scale - 127) per 32-group.
    torch.manual_seed(42)
    W = torch.randn(8, 128, dtype=torch.float32) * 1.75
    wp, ws = quantize_dequantize_mxfp6(W, fmt)
    ref_vals = pm.unpack(wp, reorder=False).to(torch.float32)
    ref_scale = 2.0 ** (ws.view(torch.uint8).to(torch.int16) - 127).to(torch.float32)
    ref_dq = ref_vals * ref_scale.repeat_interleave(32, dim=1)
    mine_dq = _mxfp6_dequantize_2d(wp, ws, fmt)
    d_ok = torch.equal(ref_dq, mine_dq)
    print(f"[{fmt}] vllm-mxfp6_utils-style quark dequant == exporter dequant: {d_ok}"
          f" (max|diff|={float((ref_dq-mine_dq).abs().max()):.3e})")
    ok &= d_ok

    torch.manual_seed(7)
    Wg = torch.randn(2, 64, dtype=torch.float32)
    gp, gs = quantize_dequantize_mxfp6(Wg, fmt)
    print(f"[{fmt}] GOLDEN packed_hex={gp.flatten().numpy().tobytes().hex()}")
    print(f"[{fmt}] GOLDEN scale_hex={gs.flatten().numpy().tobytes().hex()}")

print("ALL_OK" if ok else "MISMATCH")
