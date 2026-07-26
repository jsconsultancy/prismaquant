"""CPU unit tests for the streaming-teacher layer loop (task #38, residual #1).

These exercise the PURE stream-and-evict loop, the lossless activation offload,
and the bounded-disk render-cache LRU on a tiny SYNTHETIC checkpoint, with no
GPU and no heavy PrismaQuant deps (torch + safetensors only).  The load-bearing
assertion is bit-identity: streaming layer-by-layer from disk, evicting each
layer before the next loads, must produce the EXACT same final hidden state as a
conventional all-layers-resident forward.  That is the correctness guarantee the
Spark validation gate then re-proves against a real BF16 teacher.

The module is loaded straight from its file path so the test does not trigger
``prismaquant/__init__`` (which imports ``compressed_tensors``, absent on the
source-only Windows box).  If torch is unavailable the tests skip cleanly and
should be run on the Spark instead.
"""
import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "prismaquant" / "streaming_teacher_kl.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "_streaming_teacher_kl_under_test", _MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    # Register under a private name so dataclass/typing lookups resolve.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


stk = _load_module()


# ---------------------------------------------------------------------------
# A tiny synthetic "checkpoint": one weight tensor per layer on disk.
# ---------------------------------------------------------------------------
def _write_synthetic_checkpoint(tmp_path: Path, num_layers: int, hidden: int):
    from safetensors.torch import save_file
    torch.manual_seed(1234)
    for L in range(num_layers):
        # A gentle contraction so repeated matmuls stay finite/stable.
        W = torch.randn(hidden, hidden, dtype=torch.float32) * (0.3 / hidden ** 0.5)
        save_file({"weight": W}, str(tmp_path / f"layer_{L}.safetensors"))


def _resident_forward(tmp_path: Path, num_layers: int, hidden0: torch.Tensor):
    """All-layers-resident reference: load every layer up front, then forward."""
    from safetensors import safe_open
    weights = []
    for L in range(num_layers):
        with safe_open(str(tmp_path / f"layer_{L}.safetensors"), framework="pt") as f:
            weights.append(f.get_tensor("weight"))
    h = hidden0
    for W in weights:
        h = torch.tanh(h @ W.T)
    return h


class _SyntheticLayer(torch.nn.Module):
    """A stand-in decoder layer whose weight is bound/unbound per stream step."""

    def __init__(self, hidden: int):
        super().__init__()
        self.weight = None  # installed transiently, evicted after forward

    def forward(self, h):
        return torch.tanh(h @ self.weight.T)


def test_stream_layer_loop_bit_identical_to_resident(tmp_path):
    num_layers, hidden, tokens = 6, 8, 4
    _write_synthetic_checkpoint(tmp_path, num_layers, hidden)
    torch.manual_seed(7)
    hidden0 = torch.randn(1, tokens, hidden, dtype=torch.float32)

    reference = _resident_forward(tmp_path, num_layers, hidden0.clone())

    from safetensors import safe_open

    layer = _SyntheticLayer(hidden)
    installed = {"count": 0, "max_resident": 0, "resident": 0}

    def load_and_install(L):
        with safe_open(str(tmp_path / f"layer_{L}.safetensors"), framework="pt") as f:
            layer.weight = f.get_tensor("weight")
        installed["count"] += 1
        installed["resident"] += 1
        installed["max_resident"] = max(
            installed["max_resident"], installed["resident"])
        return "cold"

    def forward_layer(L, h):
        return layer(h)

    def unload(L):
        layer.weight = None  # evict: no layer weight persists past its forward
        installed["resident"] -= 1

    streamed = stk.stream_layer_loop(
        hidden0.clone(), num_layers,
        load_and_install=load_and_install,
        forward_layer=forward_layer,
        unload=unload,
    )

    # Bit-identity (same ops, same order, same fp32 data) -> exact equality.
    assert torch.equal(streamed, reference)
    assert installed["count"] == num_layers
    # The eviction invariant: never more than ONE layer's weights resident.
    assert installed["max_resident"] == 1
    assert layer.weight is None


def test_stream_layer_loop_with_activation_offload_is_lossless(tmp_path):
    num_layers, hidden, tokens = 5, 8, 4
    _write_synthetic_checkpoint(tmp_path, num_layers, hidden)
    torch.manual_seed(11)
    hidden0 = torch.randn(1, tokens, hidden, dtype=torch.float32)
    reference = _resident_forward(tmp_path, num_layers, hidden0.clone())

    from safetensors import safe_open

    layer = _SyntheticLayer(hidden)

    def load_and_install(L):
        with safe_open(str(tmp_path / f"layer_{L}.safetensors"), framework="pt") as f:
            layer.weight = f.get_tensor("weight")
        return "cold"

    offload = stk.ActivationOffload(
        tmp_path / "act.memmap", hidden0.shape, torch.float32)
    streamed = stk.stream_layer_loop(
        hidden0.clone(), num_layers,
        load_and_install=load_and_install,
        forward_layer=lambda L, h: layer(h),
        unload=lambda L: setattr(layer, "weight", None),
        activation_offload=offload,
    )
    # Offload only relocates bytes; the value must be unchanged.
    assert torch.equal(streamed, reference)
    offload.close()


def test_stream_layer_loop_zero_layers_is_identity():
    h = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
    out = stk.stream_layer_loop(
        h, 0,
        load_and_install=lambda L: (_ for _ in ()).throw(AssertionError("called")),
        forward_layer=lambda L, x: x,
        unload=lambda L: None,
    )
    assert torch.equal(out, h)


def test_activation_offload_roundtrip_bit_exact(tmp_path):
    t = torch.randn(1, 4, 8, dtype=torch.float32)
    off = stk.ActivationOffload(tmp_path / "a.memmap", t.shape, torch.float32)
    back = off.roundtrip(0, t)
    assert torch.equal(back, t)
    off.close()


def test_activation_offload_shape_mismatch_passthrough(tmp_path):
    off = stk.ActivationOffload(tmp_path / "b.memmap", (1, 4, 8), torch.float32)
    other = torch.randn(1, 4, 16, dtype=torch.float32)  # different shape
    back = off.roundtrip(0, other)
    assert back is other  # unchanged, not offloaded
    off.close()


# ---------------------------------------------------------------------------
# Render-cache disk LRU (gap #2).
# ---------------------------------------------------------------------------
def _make_shard(path: Path, mb: int):
    path.write_bytes(b"\0" * (mb * 1024 * 1024))
    return path


def test_render_cache_lru_evicts_least_recently_used(tmp_path):
    budget_gb = 3 / 1024  # 3 MiB budget
    lru = stk.RenderCacheDiskLRU(tmp_path, budget_gb)
    f0 = _make_shard(tmp_path / "layer0.bin", 2)
    lru.touch(0, [f0])
    lru.enforce()
    assert f0.exists()  # 2 MiB <= 3 MiB budget

    f1 = _make_shard(tmp_path / "layer1.bin", 2)
    lru.touch(1, [f1])
    freed = lru.enforce()
    # 4 MiB > 3 MiB budget -> evict LRU (layer 0), keep layer 1.
    assert not f0.exists()
    assert f1.exists()
    assert freed >= 2 * 1024 * 1024
    assert lru.evictions == 1


def test_render_cache_lru_protects_current_layer(tmp_path):
    lru = stk.RenderCacheDiskLRU(tmp_path, 3 / 1024)
    f0 = _make_shard(tmp_path / "l0.bin", 2)
    f1 = _make_shard(tmp_path / "l1.bin", 2)
    lru.touch(0, [f0])
    lru.touch(1, [f1])
    # Protect layer 0 (LRU) -> it must survive; layer 1 evicted instead.
    lru.enforce(protect=[0])
    assert f0.exists()
    assert not f1.exists()


def test_render_cache_lru_zero_budget_is_unbounded(tmp_path):
    lru = stk.RenderCacheDiskLRU(tmp_path, 0)
    f0 = _make_shard(tmp_path / "big.bin", 5)
    lru.touch(0, [f0])
    lru.enforce()
    assert f0.exists()  # budget 0 -> no eviction
    assert lru.evictions == 0


def test_streaming_matches_resident_through_real_hf_layer(tmp_path):
    """Task #38 Gate-A regression: the streaming teacher must reproduce a
    RESIDENT HF forward through the REAL decoder layer (rope + attention +
    mask), not merely the toy-linear ``stream_layer_loop`` above.

    Two independent fp32 checks on a tiny 2-layer Qwen3 (exact, not bf16-limited):

      (A) ROPE CORRECTNESS — the streaming rotary ``inv_freq`` equals the analytic
          default rope ``theta**(-2i/dim)``.  Catches a streaming rope-init
          regression with no dependence on a resident model.
      (B) FORWARD MATCH — with rope MATCHED on both sides, streaming last-token
          log-probs match the resident forward to < 1e-3.  A mask/position/
          attention reconstruction bug in ``_call_layer`` /
          ``_compute_attention_mask`` / ``_compute_position_embeddings`` blows
          this up and makes the divergence grow with sequence position.

    ``from_pretrained`` can leave the non-persistent ``inv_freq`` buffer zeroed
    (observed on the transformers build in the Spark eugr image — models loaded
    that way apply NO rope; this is exactly what task #38 Gate A first
    mis-attributed to the streaming forward), so the resident's rope is re-init'd
    the same way the streaming path does before comparing.  Needs transformers +
    the full prismaquant import chain, so it skips on the source-only box.
    """
    pytest.importorskip("transformers")
    try:
        from prismaquant.streaming_teacher_kl import (
            StreamingTeacher, compute_streaming_teacher_ref_log_probs)
        from prismaquant.streaming_model import _init_rotary_inplace
        from prismaquant.layer_streaming import _get_rotary
    except Exception as exc:  # compressed_tensors / heavy deps absent
        pytest.skip(f"full prismaquant import chain unavailable: {exc}")
    import torch.nn.functional as F
    from transformers import Qwen3Config, Qwen3ForCausalLM, AutoModelForCausalLM

    mp = tmp_path / "tiny"
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=128, rope_theta=10000.0,
        tie_word_embeddings=False, attn_implementation="eager")
    torch.manual_seed(0)
    Qwen3ForCausalLM(cfg).to(torch.float32).eval().save_pretrained(mp)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # (A) rope correctness — independent of any resident model.
    dim, theta = 16, 10000.0
    analytic = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    teacher = StreamingTeacher.build(
        str(mp), device=device, dtype=torch.float32,
        offload_folder=str(tmp_path / "off0"), log_prefix="[t]")
    inv = _get_rotary(teacher.ctx.base_model).inv_freq.detach().cpu().float()
    teacher.shutdown()
    assert (inv - analytic).abs().max().item() < 1e-5, "streaming rope-init regression"

    # (B) forward match with rope matched on both sides.
    torch.manual_seed(1)
    calib = torch.randint(0, cfg.vocab_size, (2, 24), dtype=torch.int64)
    s = compute_streaming_teacher_ref_log_probs(
        str(mp), [calib], device=device, dtype=torch.float32,
        kl_scope="full_sequence", cache_path=None,
        offload_folder=str(tmp_path / "off1"), log_prefix="[t]")[0]
    model = AutoModelForCausalLM.from_pretrained(
        str(mp), dtype=torch.float32, low_cpu_mem_usage=False).to(device).eval()
    base = model.model if hasattr(model, "model") else model
    _init_rotary_inplace(base, device, torch.float32)  # match rope (see docstring)
    maxdiff = 0.0
    with torch.no_grad():
        for i, sw in enumerate(s):
            rw = F.log_softmax(
                model(calib[i:i + 1].to(device)).logits.float(), dim=-1)
            maxdiff = max(
                maxdiff,
                (sw.float().squeeze(0) - rw.float().squeeze(0)).abs().max().item())
    assert maxdiff < 1e-3, (
        f"streaming diverges from resident through the real HF layer "
        f"(max|Δ|={maxdiff:.3e}) — mask/position/attention reconstruction bug")


# ---------------------------------------------------------------------------
# Audit pass A regressions (findings 10b/10c/10d/10g/10h).
# ---------------------------------------------------------------------------
def test_render_cache_lru_touch_unions_shards(tmp_path):
    """finding 10h: a layer rendered in several calls must keep EVERY shard
    tracked. Replacing the set under-counted the budget and leaked the earlier
    shards on eviction (they were never deleted)."""
    lru = stk.RenderCacheDiskLRU(tmp_path, 3 / 1024)       # 3 MiB budget
    a = _make_shard(tmp_path / "l0_a.bin", 2)
    b = _make_shard(tmp_path / "l0_b.bin", 2)
    lru.touch(0, [a])
    lru.touch(0, [b])                                      # second shard, same layer
    assert lru._layers[0]["files"] == {a, b}
    assert lru._layers[0]["bytes"] == 4 * 1024 * 1024
    lru.enforce()
    # 4 MiB > 3 MiB and layer 0 is the only candidate -> BOTH shards deleted.
    assert not a.exists() and not b.exists()


def _fake_ckpt(tmp_path, name="m", shard_bytes=b"\x00" * 16, index=b'{"a": 1}'):
    d = tmp_path / name
    d.mkdir()
    (d / "model.safetensors.index.json").write_bytes(index)
    (d / "model-00001-of-00001.safetensors").write_bytes(shard_bytes)
    return d


def test_model_fingerprint_tracks_index_and_shards(tmp_path):
    """finding 10c: two checkpoints with the same total byte count must NOT
    share a fingerprint (the pre-audit key was path|total_bytes)."""
    a = _fake_ckpt(tmp_path, "a", index=b'{"weight_map": {"x": "s"}}')
    fa = stk._model_fingerprint(str(a))
    # same sizes, DIFFERENT index content -> different fingerprint
    (a / "model.safetensors.index.json").write_bytes(b'{"weight_map": {"y": "s"}}')
    assert stk._model_fingerprint(str(a)) != fa
    # a repacked shard (same size, new mtime) also changes it
    b = _fake_ckpt(tmp_path, "b", index=b'{"weight_map": {"x": "s"}}')
    fb = stk._model_fingerprint(str(b))
    import os as _os
    st = (b / "model-00001-of-00001.safetensors").stat()
    _os.utime(b / "model-00001-of-00001.safetensors",
              ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))
    assert stk._model_fingerprint(str(b)) != fb


def test_cache_key_includes_dtype_and_scope(tmp_path):
    """finding 10d: a bf16 run must not reuse an fp32 teacher cache."""
    d = _fake_ckpt(tmp_path)
    calib = [torch.arange(8, dtype=torch.int64).reshape(1, 8)]
    k16 = stk.streaming_teacher_cache_key(str(d), calib, kl_scope="last_token",
                                          dtype=torch.bfloat16)
    k32 = stk.streaming_teacher_cache_key(str(d), calib, kl_scope="last_token",
                                          dtype=torch.float32)
    kfs = stk.streaming_teacher_cache_key(str(d), calib,
                                          kl_scope="full_sequence",
                                          dtype=torch.bfloat16)
    assert len({k16, k32, kfs}) == 3


def test_cache_meta_validation_refuses_mismatch(tmp_path):
    """finding 10b: an EXPLICIT .safetensors cache path carries no key in its
    name, so the stored meta is the only guard against reusing another model's
    (or calib's, or scope's) teacher reference."""
    want = {"model_fingerprint": "aaaa", "calib_fingerprint": "bbbb",
            "kl_scope": "last_token", "dtype": "bfloat16"}
    cf = tmp_path / "ref.safetensors"
    stk._validate_cache_meta(dict(want), want=want, cache_file=cf)   # exact match
    for field in want:
        bad = dict(want, **{field: "DIFFERENT"})
        with pytest.raises(ValueError, match=field):
            stk._validate_cache_meta(bad, want=want, cache_file=cf)
    # a cache written by an older build has no calib fingerprint at all
    legacy = {"kl_scope": "last_token"}
    with pytest.raises(ValueError, match="MISSING"):
        stk._validate_cache_meta(legacy, want=want, cache_file=cf)


def test_activation_offload_engages_uses_the_real_threshold(monkeypatch):
    """finding 10g: callers must ask for the module's decision, not assume it."""
    monkeypatch.setenv("STREAMING_TEACHER_ACT_MEMMAP_MIN_GB", "1")
    G = 1024 ** 3
    # 2 GiB of [N,T,H] bf16 -> engages
    assert stk.activation_offload_engages(
        n_windows=1, seqlen=1, hidden_size=G, dtype_bytes=2)
    # a few MiB -> does not
    assert not stk.activation_offload_engages(
        n_windows=8, seqlen=512, hidden_size=4096, dtype_bytes=2)


# ---------------------------------------------------------------------------
# ROPE GENERALIZATION (task #38 follow-up: close the streaming-teacher rope gap)
#
# The streaming teacher used to rebuild DEFAULT rope only. These tests pin the
# generalized construction in `prismaquant/rope_streaming.py` against
# transformers' OWN rotary modules built from the SAME config: for each variant
# the streaming-built `inv_freq`, `attention_scaling` and the `cos`/`sin`
# returned at sample positions must match the reference EXACTLY.
#
# `rope_streaming` is loaded from its file path (like `stk` above) so these run
# on the source-only Windows box without `prismaquant/__init__`.
#
# Reference models: transformers' real rotary CLASSES are instantiated directly
# (`Qwen3RotaryEmbedding`, `Qwen3_5MoeTextRotaryEmbedding`,
# `Gemma3RotaryEmbedding`) rather than whole tiny models -- a rotary is a
# standalone `nn.Module` taking only a config, so this exercises the real HF
# code with none of the cost. Where a modeling import is unavailable the test
# skips and the registry-level test below (`resolve_rope_init_fn`, which needs
# only `transformers.modeling_rope_utils`) still covers the wiring.
# ---------------------------------------------------------------------------
_PQ_DIR = Path(__file__).resolve().parents[1] / "prismaquant"
_PQ_PKG = "_pq_streaming_under_test"


def _pq_module(name: str):
    """Load ``prismaquant/<name>.py`` under a PRIVATE package.

    Giving the stand-in package a `__path__` makes the modules' intra-package
    relative imports (`from .rope_streaming import ...`) resolve, while
    `prismaquant/__init__` — which imports `compressed_tensors`, absent on the
    source-only Windows box — never runs. Private name, so nothing else in the
    session sees a half-built `prismaquant`.
    """
    full = f"{_PQ_PKG}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    if _PQ_PKG not in sys.modules:
        pkg = types.ModuleType(_PQ_PKG)
        pkg.__path__ = [str(_PQ_DIR)]
        pkg.__spec__ = importlib.machinery.ModuleSpec(
            _PQ_PKG, None, is_package=True)
        sys.modules[_PQ_PKG] = pkg
    spec = importlib.util.spec_from_file_location(full, _PQ_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    return mod


rope = _pq_module("rope_streaming")

CPU = torch.device("cpu")
_SAMPLE_POSITIONS = [0, 1, 7, 63]


def _stub_sklearn_if_broken():
    """transformers' modeling imports pull `sklearn` (via generation utils).

    On this box the installed sklearn has a numpy-ABI mismatch and raises on
    import, which would make every modeling import unavailable. sklearn is
    irrelevant to rope, so substitute a stub *only when the real one is
    unusable*; a healthy install is left untouched.
    """
    try:
        import sklearn.metrics  # noqa: F401
        return
    except Exception:  # noqa: BLE001 - broken or absent install
        pass
    import importlib.machinery as _machinery
    import types as _types
    for name in ("sklearn", "sklearn.metrics"):
        mod = _types.ModuleType(name)
        mod.__path__ = []
        mod.__spec__ = _machinery.ModuleSpec(name, None, is_package=True)
        sys.modules[name] = mod
    sys.modules["sklearn.metrics"].roc_curve = lambda *a, **k: None
    sys.modules["sklearn"].metrics = sys.modules["sklearn.metrics"]


def _hf(module_path: str, *names):
    """Import transformers modeling attributes, or skip the test."""
    pytest.importorskip("transformers")
    import importlib
    try:
        mod = importlib.import_module(module_path)
    except Exception:  # noqa: BLE001
        _stub_sklearn_if_broken()
        try:
            mod = importlib.import_module(module_path)
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"transformers modeling unavailable ({module_path}): {exc}")
    try:
        return tuple(getattr(mod, n) for n in names)
    except AttributeError as exc:
        pytest.skip(f"{module_path} lacks {exc}")


def _meta_clone(cls, cfg, **kw):
    """Build the rotary the way the streaming skeleton does: on `meta`.

    This is what `init_empty_weights()` produces -- python attributes
    (`rope_type`, `mrope_section`, `attention_scaling`) are real because
    `__init__` runs, but every registered buffer is a meta tensor.
    """
    with torch.device("meta"):
        rot = cls(cfg, **kw)
    assert rope.has_meta_buffers(rot), "fixture is not on meta"
    return rot


def _assert_same_cos_sin(streamed, reference, cfg_hidden=64, **fwd):
    x = torch.zeros(1, len(_SAMPLE_POSITIONS), cfg_hidden, dtype=torch.float32)
    pos = torch.tensor([_SAMPLE_POSITIONS], dtype=torch.int64)
    with torch.no_grad():
        c_s, s_s = streamed(x, pos, **fwd)
        c_r, s_r = reference(x, pos, **fwd)
    assert c_s.shape == c_r.shape
    assert torch.equal(c_s, c_r), "cos mismatch vs HF reference rotary"
    assert torch.equal(s_s, s_r), "sin mismatch vs HF reference rotary"
    return c_s


def _qwen3_config(**rope_parameters):
    (Qwen3Config,) = _hf("transformers.models.qwen3.configuration_qwen3",
                         "Qwen3Config")
    return Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, max_position_embeddings=2048,
        rope_parameters=rope_parameters)


# --- variant 1: default rope (the HY3 lane -- must not change) -------------
def test_rope_default_matches_hf_and_analytic():
    """Plain rope routes through the SAME construction as before.

    Belt and braces: equality against transformers' own rotary AND against the
    closed-form `theta**(-2i/dim)` that the #38 Gate-A test asserts, plus the
    mode string, so a config quietly changing lanes is caught.
    """
    (Qwen3RotaryEmbedding,) = _hf(
        "transformers.models.qwen3.modeling_qwen3", "Qwen3RotaryEmbedding")
    cfg = _qwen3_config(rope_type="default", rope_theta=10000.0)

    reference = Qwen3RotaryEmbedding(cfg)
    streamed = _meta_clone(Qwen3RotaryEmbedding, cfg)
    mode = rope.init_rotary_module(streamed, cfg, CPU, torch.float32)

    assert mode == "single:default", f"plain rope changed lanes: {mode!r}"
    assert not rope.has_meta_buffers(streamed)
    assert torch.equal(streamed.inv_freq, reference.inv_freq)
    assert torch.equal(streamed.original_inv_freq, reference.original_inv_freq)
    assert streamed.attention_scaling == reference.attention_scaling == 1.0

    dim = 32
    analytic = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
    assert (streamed.inv_freq - analytic).abs().max().item() < 1e-6

    _assert_same_cos_sin(streamed, reference)


# --- variant 2: partial rotary ---------------------------------------------
def test_rope_partial_rotary_uses_the_models_own_default_fn():
    """`partial_rotary_factor` must come from the MODEL CLASS's default fn.

    Qwen3.5/3.6-MoE's `compute_default_rope_parameters` honours
    `partial_rotary_factor`; Llama's identically-named staticmethod does not.
    A local copy of "the" default formula would therefore rotate the full head
    dim and produce an `inv_freq` of the wrong LENGTH.
    """
    (Qwen3_5MoeTextConfig,) = _hf(
        "transformers.models.qwen3_5_moe.configuration_qwen3_5_moe",
        "Qwen3_5MoeTextConfig")
    (Rotary,) = _hf("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
                    "Qwen3_5MoeTextRotaryEmbedding")
    cfg = Qwen3_5MoeTextConfig(
        vocab_size=128, hidden_size=64, num_attention_heads=4,
        num_key_value_heads=2, head_dim=128, num_hidden_layers=2,
        max_position_embeddings=2048,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.25})

    reference = Rotary(cfg)
    streamed = _meta_clone(Rotary, cfg)
    mode = rope.init_rotary_module(streamed, cfg, CPU, torch.float32)

    assert mode == "single:default"
    assert streamed.inv_freq.numel() == int(128 * 0.25) // 2 == 16
    assert streamed.inv_freq.numel() != 128 // 2, "partial rotary was ignored"
    assert torch.equal(streamed.inv_freq, reference.inv_freq)
    _assert_same_cos_sin(streamed, reference)


# --- variant 3: YaRN (+ partial rotary) ------------------------------------
def test_rope_yarn_matches_hf_and_differs_from_the_old_default_only_path():
    """YaRN: scaled frequencies AND a non-unit `attention_scaling`.

    Also pins the bug being fixed: the pre-existing default-only construction
    produces a DIFFERENT tensor (here even a different length, because YaRN
    honours `partial_rotary_factor=0.5` and the class's default fn does not)
    with `attention_scaling` silently 1.0 instead of YaRN's attention factor --
    a second, independent error, since that factor multiplies cos/sin.
    """
    (Qwen3RotaryEmbedding,) = _hf(
        "transformers.models.qwen3.modeling_qwen3", "Qwen3RotaryEmbedding")
    cfg = _qwen3_config(rope_type="yarn", rope_theta=500000.0, factor=8.0,
                        original_max_position_embeddings=256,
                        partial_rotary_factor=0.5)

    reference = Qwen3RotaryEmbedding(cfg)
    streamed = _meta_clone(Qwen3RotaryEmbedding, cfg)
    mode = rope.init_rotary_module(streamed, cfg, CPU, torch.float32)

    assert mode == "single:yarn"
    assert torch.equal(streamed.inv_freq, reference.inv_freq)
    assert streamed.attention_scaling == reference.attention_scaling
    assert streamed.attention_scaling != 1.0, "YaRN attention factor dropped"
    _assert_same_cos_sin(streamed, reference)

    # what the OLD (default-only) construction would have produced
    old_inv, old_scaling = Qwen3RotaryEmbedding.compute_default_rope_parameters(
        cfg, CPU)
    assert old_scaling == 1.0
    assert old_inv.numel() != streamed.inv_freq.numel()


# --- variant 4: mRoPE -------------------------------------------------------
def test_rope_mrope_matches_hf_reference():
    """mRoPE (Qwen3.6-35B class: `mrope_section` + `partial_rotary_factor`).

    mRoPE needs no frequency work of its own -- the interleaving lives in the
    rotary's `forward` and `mrope_section` is a plain attribute set by
    `__init__` (which DOES run on a meta skeleton). What it needs is the right
    `inv_freq`, i.e. one that honours `partial_rotary_factor`. Comparing the
    forward output (not just `inv_freq`) exercises `apply_interleaved_mrope`
    end to end.
    """
    (Qwen3_5MoeTextConfig,) = _hf(
        "transformers.models.qwen3_5_moe.configuration_qwen3_5_moe",
        "Qwen3_5MoeTextConfig")
    (Rotary,) = _hf("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
                    "Qwen3_5MoeTextRotaryEmbedding")
    cfg = Qwen3_5MoeTextConfig(
        vocab_size=128, hidden_size=64, num_attention_heads=4,
        num_key_value_heads=2, head_dim=128, num_hidden_layers=2,
        max_position_embeddings=2048,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0,
                         "partial_rotary_factor": 0.25,
                         "mrope_section": [11, 11, 10],
                         "mrope_interleaved": True})

    reference = Rotary(cfg)
    streamed = _meta_clone(Rotary, cfg)
    rope.init_rotary_module(streamed, cfg, CPU, torch.float32)

    assert list(streamed.mrope_section) == [11, 11, 10]
    assert streamed.inv_freq.numel() == 16
    assert torch.equal(streamed.inv_freq, reference.inv_freq)
    # forward with 2D (text) position_ids: the rotary broadcasts to the 3 grids
    _assert_same_cos_sin(streamed, reference)
    assert rope.describe_rope(streamed, cfg)["mrope_section"] == [11, 11, 10]


# --- variant 5: two rope configs keyed by layer type (the Laguna shape) -----
def test_rope_dual_config_by_layer_type_matches_hf_reference():
    """poolside/Laguna-S-2.1 shape: YaRN+partial on the full-attention layers,
    default full-rotary on the sliding-window layers, in ONE rotary module with
    `<layer_type>_inv_freq` buffers (the Gemma3 dialect).

    The two types produce cos/sin of DIFFERENT WIDTH here (16 vs 32), which is
    why a single-rope streaming context cannot merely pick one: `_call_layer`
    must receive the `{layer_type: (cos, sin)}` mapping.
    """
    (Gemma3TextConfig,) = _hf(
        "transformers.models.gemma3.configuration_gemma3", "Gemma3TextConfig")
    (Gemma3RotaryEmbedding,) = _hf(
        "transformers.models.gemma3.modeling_gemma3", "Gemma3RotaryEmbedding")

    layer_types = ["full_attention"] + ["sliding_attention"] * 3
    cfg = Gemma3TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, max_position_embeddings=2048, sliding_window=512,
        layer_types=layer_types,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0})
    # Assigned post-construction: transformers 5.3.0's per-layer-type YaRN
    # VALIDATOR reads `self.rope_parameters['original_max_position_embeddings']`
    # from the top level instead of the per-type dict and raises. The rotary
    # itself handles the nested form correctly -- see the runbook note.
    cfg.rope_parameters = {
        "full_attention": {"rope_type": "yarn", "rope_theta": 500000.0,
                           "factor": 8.0,
                           "original_max_position_embeddings": 256,
                           "partial_rotary_factor": 0.5},
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
    }

    reference = Gemma3RotaryEmbedding(cfg)
    streamed = _meta_clone(Gemma3RotaryEmbedding, cfg)
    mode = rope.init_rotary_module(streamed, cfg, CPU, torch.float32)

    assert mode.startswith("per_layer_type:"), mode
    assert "full_attention=yarn" in mode and "sliding_attention=default" in mode
    assert not rope.has_meta_buffers(streamed)

    widths = {}
    for lt in ("full_attention", "sliding_attention"):
        assert torch.equal(getattr(streamed, f"{lt}_inv_freq"),
                           getattr(reference, f"{lt}_inv_freq"))
        assert torch.equal(getattr(streamed, f"{lt}_original_inv_freq"),
                           getattr(reference, f"{lt}_original_inv_freq"))
        assert (getattr(streamed, f"{lt}_attention_scaling")
                == getattr(reference, f"{lt}_attention_scaling"))
        widths[lt] = _assert_same_cos_sin(streamed, reference,
                                          layer_type=lt).shape[-1]

    assert streamed.full_attention_attention_scaling != 1.0    # YaRN factor
    assert streamed.sliding_attention_attention_scaling == 1.0  # plain
    assert widths["full_attention"] != widths["sliding_attention"], (
        "fixture no longer exercises differing rotary widths")

    desc = rope.describe_rope(streamed, cfg)
    assert desc["shape"] == "per_layer_type"
    assert desc["layer_types"]["full_attention"]["rope_type"] == "yarn"
    assert desc["layer_types"]["full_attention"]["partial_rotary_factor"] == 0.5


# --- variant 6: TWO sibling rotary modules (Laguna's ACTUAL dialect) -------
#
# Task #51 LG-B read `modeling_laguna.py` directly: Laguna-S-2.1 is NOT the
# Gemma3 single-module `<lt>_inv_freq` dialect that variant 5 covers. It is the
# Gemma2 TWO-MODULE dialect — one `LagunaRotaryEmbedding` class instantiated
# twice as `model.rotary_emb` (YaRN, theta=500000, factor=128,
# partial_rotary_factor=0.5) and `model.swa_rotary_emb` (default rope,
# theta=10000, full rotary), each with PLAIN `inv_freq` buffers, each built
# from its own flattened single-type sub-config, and `forward(x, position_ids)`
# with NO `layer_type=` kwarg. Layers carry `attention_type`, not `layer_type`.
#
# Both dialects must keep working; variant 5 stays.
def _laguna_shaped_base():
    """A base model with Laguna's rotary + layer shape, built from HF parts.

    `Qwen3RotaryEmbedding` is used as the stand-in for `LagunaRotaryEmbedding`
    because it has exactly the shape LG-B documented — single-rope, plain
    `inv_freq`/`original_inv_freq`, `forward(x, position_ids)` — so the
    reference it provides is transformers' real code, not a mock.
    """
    (Qwen3RotaryEmbedding,) = _hf(
        "transformers.models.qwen3.modeling_qwen3", "Qwen3RotaryEmbedding")

    full_cfg = _qwen3_config(rope_type="yarn", rope_theta=500000.0, factor=8.0,
                             original_max_position_embeddings=256,
                             partial_rotary_factor=0.5)
    swa_cfg = _qwen3_config(rope_type="default", rope_theta=10000.0)

    class _Cfg:
        layer_types = ["full_attention"] + ["sliding_attention"] * 3
        sliding_window = 512

    base = torch.nn.Module()
    base.config = _Cfg()
    # meta-built, exactly like the streaming skeleton
    base.rotary_emb = _meta_clone(Qwen3RotaryEmbedding, full_cfg)
    base.swa_rotary_emb = _meta_clone(Qwen3RotaryEmbedding, swa_cfg)
    references = {
        "full_attention": Qwen3RotaryEmbedding(full_cfg),
        "sliding_attention": Qwen3RotaryEmbedding(swa_cfg),
    }
    return base, references


def test_laguna_two_module_dialect_initializes_and_routes_both_ropes():
    """LG-B gap 1+2: discovery, per-module init, and per-type routing.

    Pre-fix, `_ROTARY_ATTR_LAYER_TYPE` had no `swa_rotary_emb` entry, so
    `rotaries_by_layer_type` returned its "not my case" `{}`, the streaming
    context fell back to the single-rotary lane, and ALL 36 sliding layers
    would have received the full-attention YaRN rope.
    """
    base, references = _laguna_shaped_base()

    found = dict(rope.find_rotary_modules(base))
    assert set(found) == {"rotary_emb", "swa_rotary_emb"}

    modes = {name: rope.init_rotary_module(
        mod, getattr(mod, "config", None), CPU, torch.float32)
        for name, mod in found.items()}
    assert modes == {"rotary_emb": "single:yarn",
                     "swa_rotary_emb": "single:default"}, modes
    for mod in found.values():
        assert rope.unusable_freq_buffers(mod, CPU) == []

    mapping = rope.rotaries_by_layer_type(base)
    assert set(mapping) == {"full_attention", "sliding_attention"}
    assert mapping["full_attention"] is base.rotary_emb
    assert mapping["sliding_attention"] is base.swa_rotary_emb

    # each type's frequencies match ITS OWN reference, exactly
    for lt, ref in references.items():
        assert torch.equal(mapping[lt].inv_freq, ref.inv_freq), lt
        assert mapping[lt].attention_scaling == ref.attention_scaling, lt
    assert base.rotary_emb.attention_scaling != 1.0        # YaRN factor
    assert base.swa_rotary_emb.attention_scaling == 1.0    # plain
    assert base.rotary_emb.inv_freq.numel() != base.swa_rotary_emb.inv_freq.numel()

    # forward-time: a per-type mapping, each entry equal to its own reference
    x = torch.zeros(1, len(_SAMPLE_POSITIONS), 64, dtype=torch.float32)
    pos = torch.tensor([_SAMPLE_POSITIONS], dtype=torch.int64)
    pe = rope.build_position_embeddings(base, x, pos)
    assert isinstance(pe, dict) and set(pe) == set(references)
    with torch.no_grad():
        for lt, ref in references.items():
            c_r, s_r = ref(x, pos)
            assert torch.equal(pe[lt][0], c_r), lt
            assert torch.equal(pe[lt][1], s_r), lt
    assert pe["full_attention"][0].shape[-1] != pe["sliding_attention"][0].shape[-1]


def test_laguna_attention_type_attribute_routes_rope_and_mask_in_call_layer():
    """LG-B gap 3: `_call_layer` raised on layer 0 before this fix.

    `LagunaDecoderLayer` sets `self.attention_type`, not `layer_type`, so
    `_layer_attention_type` returned None and `_call_layer` raised
    "per-layer attention mask requires a known layer_type" on the FIRST layer —
    a hard blocker to running Gate A at all. Asserts the raise is gone and that
    each layer receives ITS OWN rope and mask.
    """
    try:
        ls = _pq_module("layer_streaming")
    except Exception as exc:  # noqa: BLE001 - safetensors/accelerate absent
        pytest.skip(f"layer_streaming unavailable: {exc}")

    class _LagunaLayer(torch.nn.Module):
        """Records what it was handed. Mirrors `LagunaDecoderLayer`: the type
        lives in `attention_type` at the layer level."""

        def __init__(self, attention_type):
            super().__init__()
            self.attention_type = attention_type
            self.seen = None

        def forward(self, hidden_states, **kw):
            self.seen = (kw["position_embeddings"], kw["attention_mask"])
            return hidden_states

    assert ls._layer_attention_type(_LagunaLayer("sliding_attention")) == \
        "sliding_attention"

    pe = {"full_attention": ("cos_full", "sin_full"),
          "sliding_attention": ("cos_swa", "sin_swa")}
    masks = {"full_attention": "mask_full", "sliding_attention": "mask_swa"}
    hidden = torch.zeros(1, 4, 8)

    for lt in ("full_attention", "sliding_attention"):
        layer = _LagunaLayer(lt)
        out = ls._call_layer(layer, hidden, position_embeddings=pe,
                             attention_mask=masks, position_ids=None)
        assert out is hidden
        assert layer.seen == (pe[lt], masks[lt]), lt

    # the pre-fix failure mode: a layer with NO recognizable type still raises
    class _Untyped(torch.nn.Module):
        def forward(self, hidden_states, **kw):
            return hidden_states

    with pytest.raises(RuntimeError, match="layer_type"):
        ls._call_layer(_Untyped(), hidden, position_embeddings=pe,
                       attention_mask=masks, position_ids=None)


# --- registry wiring (needs only transformers.modeling_rope_utils) ---------
def test_resolve_rope_init_fn_uses_transformers_registry():
    """Every scaled rope type resolves to transformers' OWN function, and
    default rope resolves to the rotary CLASS's own staticmethod. No local
    reimplementation anywhere. Runs even when modeling imports are unavailable.
    """
    pytest.importorskip("transformers")
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    class _Rotary(torch.nn.Module):
        @staticmethod
        def compute_default_rope_parameters(config=None, device=None,
                                            seq_len=None):
            return torch.ones(4), 1.0

    rot = _Rotary()
    for rope_type, fn in ROPE_INIT_FUNCTIONS.items():
        if rope_type == "default":
            continue  # v4 layout: the class staticmethod still wins
        assert rope.resolve_rope_init_fn(rot, rope_type) is fn, rope_type
    for name in ("default", "", None):
        assert (rope.resolve_rope_init_fn(rot, name)
                is _Rotary.compute_default_rope_parameters)
    # at minimum the variants this work targets must be reachable
    assert {"yarn", "linear", "dynamic"} <= set(ROPE_INIT_FUNCTIONS)


# --- failure mode: never leave a silently-unrotated skeleton ---------------
def test_unresolvable_rope_raises_instead_of_leaving_meta_buffers():
    """The inv_freq-zeroed episode in reverse: a rope this module cannot build
    must FAIL LOUDLY. A meta/zero `inv_freq` means "no rope", which yields a
    plausible-looking but badly wrong teacher distribution."""
    class _Cfg:
        rope_parameters = {"rope_type": "nonexistent-custom-rope",
                           "rope_theta": 10000.0}

    class _OpaqueRotary(torch.nn.Module):
        """Custom rope type with no registry entry, no
        `compute_default_rope_parameters`, and an `__init__` that cannot be
        re-run (many `trust_remote_code` rotaries consume constructor state
        that is gone by the time the skeleton exists)."""

        def __init__(self, config, device=None):
            if self.__dict__.get("_built"):
                raise RuntimeError("this class cannot be re-inited")
            super().__init__()
            self.config = config
            self.rope_type = config.rope_parameters["rope_type"]
            self.register_buffer("inv_freq", torch.empty(4, device=device),
                                 persistent=False)
            self._built = True

    cfg = _Cfg()
    with torch.device("meta"):
        rot = _OpaqueRotary(cfg)
    assert rope.has_meta_buffers(rot)
    with pytest.raises(rope.RopeInitError):
        rope.init_rotary_module(rot, cfg, CPU, torch.float32)
    # non-strict callers get a mode back and can decide for themselves
    assert rope.init_rotary_module(rot, cfg, CPU, torch.float32,
                                   strict=False) == "noop"


def test_zeroed_inv_freq_is_rebuilt_and_never_accepted():
    """The #38 failure mode itself: a build that leaves the non-persistent
    `inv_freq` ZEROED applies NO rope, which looks plausible and is badly wrong
    (Gate A first mis-attributed it to the streaming forward). The streaming
    init must overwrite such a buffer, and the post-condition must refuse to
    return while one is still zero."""
    (Qwen3RotaryEmbedding,) = _hf(
        "transformers.models.qwen3.modeling_qwen3", "Qwen3RotaryEmbedding")
    cfg = _qwen3_config(rope_type="default", rope_theta=10000.0)

    reference = Qwen3RotaryEmbedding(cfg)
    broken = Qwen3RotaryEmbedding(cfg)
    with torch.no_grad():
        broken.inv_freq.zero_()
        broken.original_inv_freq.zero_()
    assert rope.unusable_freq_buffers(broken, CPU) == [
        "inv_freq:all-zero", "original_inv_freq:all-zero"]

    assert rope.init_rotary_module(broken, cfg, CPU, torch.float32) == "single:default"
    assert rope.unusable_freq_buffers(broken, CPU) == []
    assert torch.equal(broken.inv_freq, reference.inv_freq)
    _assert_same_cos_sin(broken, reference)


# --- rotary discovery / per-module dialect ---------------------------------
class _FakeRotary(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = float(value)

    def forward(self, hidden, position_ids):
        n = position_ids.shape[-1]
        return (torch.full((1, n, 4), self.value),
                torch.full((1, n, 4), self.value))


def test_single_rotary_model_keeps_the_existing_single_rope_path():
    """Non-regression guard for the HY3 lane: one rotary => no per-type dict,
    so `_compute_position_embeddings` reaches its unchanged single-rope code."""
    base = torch.nn.Module()
    base.rotary_emb = _FakeRotary(1.0)
    assert [n for n, _ in rope.find_rotary_modules(base)] == ["rotary_emb"]
    assert rope.rotaries_by_layer_type(base) == {}
    assert rope.build_position_embeddings(
        base, torch.zeros(1, 2, 4), torch.arange(2).unsqueeze(0)) is None


def test_two_rotary_module_dialect_yields_per_layer_type_embeddings():
    """`rotary_emb` + `rotary_emb_local` (Gemma2-style, and a plausible shape
    for a custom hybrid): each attention type must get ITS OWN rope, not the
    first module's applied to every layer."""
    base = torch.nn.Module()
    base.rotary_emb = _FakeRotary(1.0)
    base.rotary_emb_local = _FakeRotary(2.0)

    mapping = rope.rotaries_by_layer_type(base)
    assert set(mapping) == {"full_attention", "sliding_attention"}

    pe = rope.build_position_embeddings(
        base, torch.zeros(1, 2, 4), torch.arange(2).unsqueeze(0))
    assert set(pe) == {"full_attention", "sliding_attention"}
    assert pe["full_attention"][0].flatten()[0].item() == 1.0
    assert pe["sliding_attention"][0].flatten()[0].item() == 2.0
