"""CPU wiring check for the MXFP6 Tier-2 MoE method, in the DERIVED image.

Verifies (without a GPU) that with PRISMAQUANT_MXFP6_TIER2=1 the MoE method
keeps the packed expert tensors resident, never builds the parent's
unquantized kernel, and pins the layer-protocol properties the FusedMoE
layer consults on the functional-apply path. The Triton kernels themselves
are exercised by tier2_gpu_check.py.

Run: docker run --rm -v <fork>:/repo -e PYTHONPATH=/repo \
       dgx-vllm-eugr-nightly-mxfp6:latest python3 /repo/tools/dgx_ops/mxfp6/tier2_cpu_check.py
"""
import os, sys, torch, torch.nn as nn
sys.path.insert(0, "/repo")
os.environ["PRISMAQUANT_MXFP6_TIER2"] = "1"
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29513")
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.config import VllmConfig, DeviceConfig
from vllm.config.vllm import set_current_vllm_config
init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo")
with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
    initialize_model_parallel(1, 1, backend="gloo")
    import vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method as _uq
    _uq.select_unquantized_moe_backend = lambda moe_config: (None, None)  # CPU stub
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w6a16_mxfp6 import (
        CompressedTensorsW6A16Mxfp6MoEMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.mxfp6_dequant import (
        dequant_mxfp6, dequant_mxfp6_bytegather,
    )
    from prismaquant.export_native_compressed import quantize_dequantize_mxfp6_packed

    E, H, I = 4, 64, 96
    pc = FusedMoEParallelConfig(tp_size=1, pcp_size=1, dp_size=1, ep_size=1,
                                tp_rank=0, pcp_rank=0, dp_rank=0, ep_rank=0,
                                sp_size=1, use_ep=False, all2all_backend="naive",
                                enable_eplb=False)
    moe = FusedMoEConfig(num_experts=E, experts_per_token=2, hidden_dim=H,
                         intermediate_size_per_partition=I, num_local_experts=E,
                         num_logical_experts=E, activation="silu",
                         device=torch.device("cpu"),
                         routing_method=RoutingMethodType.TopK,
                         moe_parallel_config=pc, in_dtype=torch.bfloat16)
    for fmt, variant in (("MXFP6_E3M2", "fp6_e3m2"), ("MXFP6_E2M3", "fp6_e2m3")):
        m = CompressedTensorsW6A16Mxfp6MoEMethod(moe, variant)
        assert m.tier2, "env knob not honored"
        layer = nn.Module()
        def loader(param, loaded, *a, **k): param.data.copy_(loaded)
        m.create_weights(layer, E, H, I, torch.bfloat16, weight_loader=loader)
        torch.manual_seed(7)
        W13 = torch.randn(E, 2 * I, H); W2 = torch.randn(E, H, I)
        wp13, ws13 = quantize_dequantize_mxfp6_packed(W13, fmt)
        wp2, ws2 = quantize_dequantize_mxfp6_packed(W2, fmt)
        layer.w13_weight_packed.data.copy_(wp13); layer.w13_weight_scale.data.copy_(ws13)
        layer.w2_weight_packed.data.copy_(wp2); layer.w2_weight_scale.data.copy_(ws2)
        m.process_weights_after_loading(layer)
        # Tier-2 contract: packed params retained, no dequant BF16 weights.
        assert hasattr(layer, "w13_weight_packed") and hasattr(layer, "w2_weight_packed")
        assert hasattr(layer, "w13_weight_scale") and hasattr(layer, "w2_weight_scale")
        assert not hasattr(layer, "w13_weight") and not hasattr(layer, "w2_weight")
        assert torch.equal(layer.w13_weight_packed.data, wp13)
        assert m.moe_kernel is None, "tier2 must not build the unquantized kernel"
        assert m.is_monolithic is False
        assert m.maybe_make_prepare_finalize(None) is None, \
            "single-GPU tier2 must not get a prepare/finalize"
        try:
            m.apply_monolithic(layer, None, None)
            raise AssertionError("apply_monolithic must raise in tier2")
        except RuntimeError:
            pass
        # The bytegather twin (the kernel's exact decode math) agrees with
        # the reference dequant on the loaded layer tensors.
        for wp, ws in ((layer.w13_weight_packed.data, layer.w13_weight_scale.data),
                       (layer.w2_weight_packed.data, layer.w2_weight_scale.data)):
            ref = dequant_mxfp6(wp, ws, variant, torch.bfloat16)
            tw = dequant_mxfp6_bytegather(wp, ws, variant, torch.bfloat16)
            assert torch.equal(ref, tw)
        print(f"[{fmt}] tier2 wiring OK: packed retained, protocol pinned, decode parity")

    # Negative control: without the env knob the method is Tier-1.
    os.environ["PRISMAQUANT_MXFP6_TIER2"] = "0"
    m1 = CompressedTensorsW6A16Mxfp6MoEMethod(moe, "fp6_e2m3")
    assert not m1.tier2
    print("negative control OK: knob off -> tier1")
print("TIER2_CPU_CHECK_OK")
