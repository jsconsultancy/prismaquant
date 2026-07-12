"""Hy3 profile — Tencent Hunyuan-V3 MoE (``model_type=hy_v3``).

Covers:
  - ``HYV3ForCausalLM`` (text-only MoE, tencent/Hy3 + tencent/Hy3-FP8)

Verified against the REAL ``tencent/Hy3`` checkpoint (99-shard safetensors,
47,138-key index, downloaded + inspected in-container on the DGX 2026-07-08),
the in-container ``transformers.models.hy_v3.modeling_hy_v3`` source, the
in-container vLLM registry, and Tencent's own vLLM deploy README:

  - 298.8B total / ~21B active. 80 layers, ``first_k_dense_replace=1`` so layer 0
    is a PURE dense SwiGLU FFN (``model.layers.0.mlp.(gate|up|down)_proj`` only —
    no experts/router/shared/bias) and layers 1..79 are 192-expert top-8 MoE with
    ``num_shared_experts=1``.
  - Sigmoid router (``moe_router_use_sigmoid``) with an expert-bias correction
    (``moe_router_enable_expert_bias``); ``route_norm``; ``router_scaling_factor``.
  - GQA attention (64 heads / 8 KV, head_dim 128) with ``qk_norm``. NO linear-attn
    / mamba (pure attention — unlike Qwen3.5's hybrid). Text-only: no vision tower.
  - Experts ship PER-EXPERT numbered on disk, FLAT naming (no ``language_model.``
    umbrella): ``model.layers.N.mlp.experts.{i}.(gate|up|down)_proj.weight``.
    Confirmed live module: ``HYV3Experts`` exposes PACKED 3D ``gate_up_proj`` /
    ``down_proj`` parameters — ``layer_streaming``'s generic
    ``_pack_per_expert_into_packed`` bridges the two at layer-load, driven by this
    profile's ``packed_experts`` spec + ``per_expert_moe_regex`` — so the raw
    checkpoint streams directly, NO out-of-band pre-pack (this is what makes the
    597 GB source tractable on the 121 GB box; see running-prismaquant).
  - Disk naming DIFFERS from the live transformers module for three MoE leaves
    (confirmed in-container; `checkpoint_to_live_name` / the spec's
    `recipe_to_source` bridge both directions — see the module-level table below):
    router gate, shared expert, and the expert-bias buffer.
  - MTP: ``num_nextn_predict_layers=1`` (~3.8B). Kept BF16 in production
    (``MTP_FORMAT=BF16``), so it is a passthrough head, not deeply quantized.
    Confirmed: appended as checkpoint-only ``model.layers.{num_hidden_layers}.*``
    (a near-complete cloned decoder layer, own attention + own 192-expert MoE)
    — NOT a separate ``mtp.`` prefix like Qwen3.5/DeepSeek-V4. Confirmed via
    ``transformers.HYV3Model.__init__`` that the live body has EXACTLY
    ``num_hidden_layers`` decoder layers (0..79) — index 80 has no live
    counterpart under any interpretation; vLLM serves MTP via a separate
    ``HYV3MTPModel`` class (present in the container's vLLM registry).

DISK -> LIVE naming table (the actual gap this profile bridges; everything
else is identity):

    disk ``mlp.router.gate.weight``        <-> live ``mlp.gate.weight``
    disk ``mlp.shared_mlp.{proj}.weight``  <-> live ``mlp.shared_experts.{proj}.weight``
    disk ``mlp.expert_bias``               <-> live ``mlp.e_score_correction_bias``
    disk ``model.layers.{N}.*`` (N = num_hidden_layers, appended MTP)  -> dropped
      from the body probe entirely (own code path, matches the "MTP has its own
      synthesis path" convention `_build_weight_map` documents for every profile)

Because Hy3 is otherwise Qwen3.5-MoE minus multimodal minus linear-attn, the
profile is thin: fused groups + packed-expert splits + per-expert regex + pins
all come from ``specs/hy_v3.json``, and the fused-sibling promotion / body
name-remap auto-derive from the vLLM ``HYV3ForCausalLM`` class
(``packed_modules_mapping`` + ``hf_to_vllm_mapper``). The one thing the static
declarative spec CANNOT express is the numeric MTP-layer-index exclusion (it
depends on ``num_hidden_layers``, a checkpoint-specific config value) — that
needs the ``bind_config`` hook (see below).

Confirmed working in-container (2026-07-07/08 on-box validation):
  - vLLM 0.23.1rc1 has both ``HYV3ForCausalLM`` and ``HYV3MTPModel`` registered.
  - ``python -m prismaquant.model_profiles.validate`` — 8/8 checks pass on
    ``tiny-random/hy3``, including MTP module construction
    (``_MtpModule`` with 15 parameters) via ``build_mtp_module`` below.
  - ``HYV3Experts`` confirmed as the live packed-experts container class name.
"""
from __future__ import annotations

import copy
import re

from .base import ModelProfile

# Confirmed against the in-container transformers HYV3 source (2026-07-07).
_HYV3_MODELING = "transformers.models.hy_v3.modeling_hy_v3"
_HYV3_DECODER_LAYER = "HYV3DecoderLayer"
_HYV3_RMSNORM = "HYV3RMSNorm"

# Keys unique to the appended MTP layer ANYWHERE in the real 47,138-key
# tencent/Hy3 index (verified 2026-07-08: each occurs exactly once, all four
# at `model.layers.80.*`). Config-free fallback for when `bind_config` hasn't
# run yet — see `checkpoint_to_live_name`.
_MTP_ONLY_MARKERS = ("eh_proj", "enorm", "hnorm", "final_layernorm")

# disk -> live substring renames for the three MoE leaves whose checkpoint
# naming differs from the live transformers module (confirmed in-container).
_DISK_TO_LIVE = (
    ("mlp.router.gate.", "mlp.gate."),
    ("mlp.shared_mlp.", "mlp.shared_experts."),
)


class HyV3Profile(ModelProfile):

    def __init__(self) -> None:
        super().__init__()
        # Populated by `bind_config` (called automatically by
        # registry._resolve for any profile obtained via detect_profile /
        # profile_from_config — the normal pipeline path). None means
        # "config not seen yet" -> checkpoint_to_live_name falls back to the
        # config-free marker-only MTP exclusion (see module docstring).
        self._mtp_layer_index: int | None = None

    @classmethod
    def matches(cls, model_type: str, architectures: list[str]) -> bool:
        if model_type in {"hy_v3", "hyv3", "hunyuan_v3"}:
            return True
        for arch in architectures:
            a = arch.lower()
            if a.startswith("hyv3") or a.startswith("hy_v3") \
                    or ("hunyuan" in a and "v3" in a):
                return True
        return False

    @property
    def name(self) -> str:
        return "hy_v3"

    def bind_config(self, cfg) -> None:
        """Learn ``num_hidden_layers`` so `checkpoint_to_live_name` can drop
        the FULL appended MTP layer (not just its four unique marker keys —
        see module docstring). `cfg` may be a dict (from config.json) or an
        HF config object; missing/None is handled gracefully (falls back to
        the marker-only exclusion, which is conservative but never wrong —
        it just leaves a few MTP body-shaped keys unrenamed rather than
        mis-dropping a real body layer)."""
        if cfg is None:
            return
        n = cfg.get("num_hidden_layers") if isinstance(cfg, dict) \
            else getattr(cfg, "num_hidden_layers", None)
        if n is not None:
            self._mtp_layer_index = int(n)

    def checkpoint_to_live_name(self, ckpt_key: str, *,
                                multimodal: bool = False) -> str | None:
        """Disk -> live rename (see the module-level table). Two MTP
        exclusion tiers: (1) the four keys unique to the MTP layer anywhere
        in the checkpoint, dropped unconditionally — config-free, always
        correct; (2) once `bind_config` has learned `num_hidden_layers`,
        the FULL appended layer (`model.layers.{num_hidden_layers}.*`,
        including the self_attn/mlp keys that are structurally
        indistinguishable from a real body layer by name alone) is
        dropped too. Real body layers (0..num_hidden_layers-1) always
        rename normally regardless of binding state."""
        if any(marker in ckpt_key for marker in _MTP_ONLY_MARKERS):
            return None
        if self._mtp_layer_index is not None:
            if ckpt_key.startswith(f"model.layers.{self._mtp_layer_index}."):
                return None
        k = ckpt_key
        for disk, live in _DISK_TO_LIVE:
            if disk in k:
                k = k.replace(disk, live)
                break
        if k.endswith("mlp.expert_bias"):
            k = k[: -len("expert_bias")] + "e_score_correction_bias"
        return k

    def source_passthrough_prefixes(self) -> tuple[str, ...]:
        """The appended MTP layer is copied verbatim from source at export
        time (never round-tripped through the live model), keyed by its
        checkpoint-side prefix — dynamic on `num_hidden_layers` (learned via
        `bind_config`), since the spec's static prefix list can't express a
        numeric threshold. Falls back to the static spec (empty for hy_v3)
        if binding hasn't happened."""
        if self._mtp_layer_index is not None:
            return (f"model.layers.{self._mtp_layer_index}.",)
        return super().source_passthrough_prefixes()

    def vllm_architecture_class(self) -> str | None:
        """Read ``packed_modules_mapping`` + ``hf_to_vllm_mapper`` from vLLM's
        HYV3 class (present when vLLM is built from main, per Tencent's deploy
        README). The base auto-derives ``fused_sibling_group`` and the body part
        of ``to_vllm_internal_name`` from these. MTP names are passed through
        verbatim by ``specs/hy_v3.json`` ``naming.recipe_to_vllm``."""
        return "HYV3ForCausalLM"

    # ------------------------------------------------------------
    # MTP  (num_nextn_predict_layers=1)
    # ------------------------------------------------------------
    def has_mtp(self) -> bool:
        return True

    # mtp_layer_count: base reads ``num_nextn_predict_layers`` from the config,
    # which is exactly how Hy3 reports its single MTP layer — no override needed.

    def build_mtp_module(self, text_config):
        """Replica of the HYV3 MTP forward for Fisher probing, mirroring vLLM's
        MTP predictor (same shape as Qwen3.5's):

            e = pre_fc_norm_embedding(inputs_embeds)
            h = pre_fc_norm_hidden(body_hidden_states)
            h = fc(cat([e, h]));  h = layers[0](h, ...);  return norm(h)

        RESOLVE-ON-BOX (item 4): the transformers HYV3 class names + the exact
        pre-norm layout are provisional. While ``MTP_FORMAT=BF16`` keeps the head
        as a BF16 passthrough this replica is only used for optional probing, so a
        loud failure here does not corrupt the exported weights. If HYV3's MTP
        forward differs, adjust this method (and drop the xfail in the tests)."""
        import importlib

        import torch
        import torch.nn as nn

        try:
            mod = importlib.import_module(_HYV3_MODELING)
            DecoderLayer = getattr(mod, _HYV3_DECODER_LAYER)
            RMSNorm = getattr(mod, _HYV3_RMSNORM)
        except (ImportError, AttributeError) as exc:  # pragma: no cover - on-box
            raise NotImplementedError(
                "HyV3Profile.build_mtp_module: could not import the HYV3 MTP "
                f"primitives ({_HYV3_MODELING}.{_HYV3_DECODER_LAYER}/"
                f"{_HYV3_RMSNORM}). Confirm the transformers HYV3 module + class "
                "names on the box and update prismaquant/model_profiles/hy_v3.py "
                "(see docs/HY3-PROFILE-RESOLVE-ONBOX.md, item 4)."
            ) from exc

        mtp_cfg = _single_layer_full_attention_config(text_config)
        hidden = mtp_cfg.hidden_size
        eps = mtp_cfg.rms_norm_eps

        class _MtpModule(nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.fc = nn.Linear(hidden * 2, hidden, bias=False)
                self.layers = nn.ModuleList([DecoderLayer(cfg, layer_idx=0)])
                self.norm = RMSNorm(hidden, eps=eps)
                self.pre_fc_norm_hidden = RMSNorm(hidden, eps=eps)
                self.pre_fc_norm_embedding = RMSNorm(hidden, eps=eps)

            def forward(self, inputs_embeds, body_hidden_states,
                        position_embeddings, causal_mask, position_ids):
                e = self.pre_fc_norm_embedding(inputs_embeds)
                h = self.pre_fc_norm_hidden(body_hidden_states)
                h = torch.cat([e, h], dim=-1)
                h = self.fc(h)
                h = self.layers[0](
                    hidden_states=h,
                    position_embeddings=position_embeddings,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_values=None,
                    use_cache=False,
                )
                if isinstance(h, tuple):
                    h = h[0]
                return self.norm(h)

        return _MtpModule(mtp_cfg)

    def mtp_objective_example(self) -> str:
        return ("CE(lm_head(MTP(embed_{t+1}, body_hidden_t)), ids_{t+2}) — "
                "the next-token aux-loss the Hy3 MTP head was trained under.")


def _single_layer_full_attention_config(text_config):
    """Shallow-copy the text config pinned to one full-attention decoder layer —
    what vLLM's MTP predictor instantiates."""
    cfg = copy.deepcopy(text_config)
    if hasattr(cfg, "layer_types"):
        cfg.layer_types = ["full_attention"]
    cfg.num_hidden_layers = 1
    return cfg
