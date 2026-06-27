"""NemotronH profile (NVIDIA's hybrid Mamba-2 / attention / MoE family).

Covers:
  - NemotronHForCausalLM (NVIDIA-Nemotron-3-Nano-30B-A3B and siblings,
    model_type=nemotron_h)

NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 is a 52-layer hybrid whose layer mix
is driven by ``config.hybrid_override_pattern`` (one char per layer):

  - ``M`` -> Mamba-2 SSM mixer  (``backbone.layers.X.mixer`` = NemotronHMamba2)
  - ``E`` -> MLP / MoE mixer     (``backbone.layers.X.mixer`` = MLP or NemotronHMoE)
  - ``*`` -> attention mixer     (``backbone.layers.X.mixer`` = NemotronHAttention)

Every block has a pre-mixer RMSNorm (``backbone.layers.X.norm``). The MoE
blocks hold 128 routed experts (top-6) plus one shared expert; routing is
done by ``mixer.gate`` with an ``e_score_correction_bias``.

Quantizable Linears vs BF16-pinned SSM-native params
----------------------------------------------------
Quantizable (real ``nn.Linear`` 2D weights — the allocator Fisher-probes
and bit-allocates these):

  - attention   : ``mixer.{q_proj,k_proj,v_proj,o_proj}``
                  (fused as ``qkv_proj`` + ``o_proj`` by vLLM)
  - Mamba in/out: ``mixer.in_proj`` / ``mixer.out_proj``
  - routed MoE  : ``mixer.experts.J.{up_proj,down_proj}``  (NON-gated,
                  Squared-ReLU; per-expert 2-D Linears, NOT a packed 3-D
                  tensor and NOT a gated gate_up split)
  - shared MoE  : ``mixer.shared_experts.{up_proj,down_proj}``

BF16-pinned (SSM-native parameters that are NOT ``nn.Linear`` and that vLLM
keeps in high precision; emitting compressed-tensors scales for them would
make the artifact unloadable, and the allocator never sees them as quant
targets because they are not Linears):

  - ``mixer.conv1d``   (depthwise Conv1d, stateful)
  - ``mixer.A_log`` (-> vLLM ``mixer.A``), ``mixer.D``, ``mixer.dt_bias``
                       (SSM state / time-step parameters)
  - all RMSNorms (``norm``, ``mixer.norm``, ``backbone.norm_f``)
  - the router ``mixer.gate`` (loaded unquantized as the FusedMoE router)
  - embeddings (``backbone.embeddings`` -> vLLM ``model.embed_tokens``)
    and ``lm_head``

This split mirrors the official ``nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8``
release, which FP8-quantizes the expert + Mamba in/out projections and keeps
the SSM-native params, conv1d, norms, gate, embeddings and lm_head in BF16.

vLLM serviceability
-------------------
NemotronH's MoE is non-gated (``is_act_and_mul=False``). vLLM gained
compressed-tensors non-gated MoE support in PR #32257 (merged 2026-01-16,
released in v0.20.0+), so a compressed-tensors FP8 / NVFP4 artifact with the
experts quantized and the SSM layers BF16 is serveable on vLLM >= 0.20.0
(current release v0.23.0). The default serving profile ``vllm_packed_moe``
already allows ``FP8_E4M3`` / ``NVFP4`` for ``.experts.`` tensors.

Naming
------
vLLM's ``NemotronHForCausalLM`` exposes::

    packed_modules_mapping = {qkv_proj: [q_proj, k_proj, v_proj]}
    hf_to_vllm_mapper      = WeightsMapper(
        orig_to_new_prefix={"backbone": "model"},
        orig_to_new_substr={"A_log": "A", "embeddings": "embed_tokens"})

So the ``qkv_proj`` fused-sibling group and the ``backbone.`` -> ``model.``
prefix remap auto-derive from the vLLM class via the base implementations;
no hand-coded patterns. There is no ``gate_up`` fusion (non-gated MLP) and
no MTP head.

Text-only family: no multimodal umbrella, so ``live_to_recipe_name`` /
``source_tensor_name`` stay identity and ``has_mtp`` stays False.
"""
from __future__ import annotations

from .base import ModelProfile


class NemotronHProfile(ModelProfile):

    @classmethod
    def matches(cls, model_type: str, architectures: list[str]) -> bool:
        if model_type in {"nemotron_h", "nemotron-h"}:
            return True
        for arch in architectures:
            if arch.startswith("NemotronH"):
                return True
        return False

    @property
    def name(self) -> str:
        return "nemotron_h"

    def vllm_architecture_class(self) -> str | None:
        # `NemotronHForCausalLM` is in the live vLLM registry and exposes:
        #   packed_modules_mapping = {qkv_proj: [q_proj, k_proj, v_proj]}
        #   hf_to_vllm_mapper      = WeightsMapper(
        #       orig_to_new_prefix={"backbone": "model"}, ...)
        # Fused-sibling promotion (qkv) and the `backbone.` -> `model.`
        # prefix remap auto-derive from these via the base implementations.
        return "NemotronHForCausalLM"

    # `source_tensor_name`, `export_tensor_name`, `live_to_recipe_name`,
    # `to_vllm_internal_name`, `per_expert_moe_regex`, `pinned_names`, and
    # `fused_sibling_group` all resolve from specs/nemotron_h.json + the
    # vLLM class via the base implementations. The spec declares:
    #   - per_expert_regex matching ...mixer.experts.J.(up|down)_proj
    #   - the qkv_proj fused group (parity with packed_modules_mapping)
    #   - pins for embed/lm_head/all norms/conv1d/SSM params/router gate
    # No further overrides are required.

    # ------------------------------------------------------------
    # MTP — NemotronH has no Multi-Token-Prediction head.
    # ------------------------------------------------------------
    def has_mtp(self) -> bool:
        return False
