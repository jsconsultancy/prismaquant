import os, sys, torch, torch.nn as nn
sys.path.insert(0, "/repo")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29512")
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.config import VllmConfig, DeviceConfig
from vllm.config.vllm import set_current_vllm_config
init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo")
with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
    initialize_model_parallel(1, 1, backend="gloo")
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )
    import vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method as _uq
    _uq.select_unquantized_moe_backend = lambda moe_config: (None, None)  # CPU stub; GPU serve uses the real oracle
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w6a16_mxfp6 import (
        CompressedTensorsW6A16Mxfp6MoEMethod,
    )
    from prismaquant.export_native_compressed import (
        quantize_dequantize_mxfp6_packed, _mxfp6_dequantize_2d,
    )

    E, H, I = 4, 64, 96
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig, RoutingMethodType,
    )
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
        layer = nn.Module()
        def loader(param, loaded, *a, **k): param.data.copy_(loaded)
        m.create_weights(layer, E, H, I, torch.bfloat16, weight_loader=loader)
        torch.manual_seed(5)
        W13 = torch.randn(E, 2 * I, H); W2 = torch.randn(E, H, I)
        wp13, ws13 = quantize_dequantize_mxfp6_packed(W13, fmt)
        wp2, ws2 = quantize_dequantize_mxfp6_packed(W2, fmt)
        assert tuple(layer.w13_weight_packed.shape) == tuple(wp13.shape), (layer.w13_weight_packed.shape, wp13.shape)
        assert tuple(layer.w2_weight_packed.shape) == tuple(wp2.shape)
        assert tuple(layer.w13_weight_scale.shape) == tuple(ws13.shape)
        assert tuple(layer.w2_weight_scale.shape) == tuple(ws2.shape)
        layer.w13_weight_packed.data.copy_(wp13); layer.w13_weight_scale.data.copy_(ws13)
        layer.w2_weight_packed.data.copy_(wp2); layer.w2_weight_scale.data.copy_(ws2)
        # skip parent kernel setup (GPU-only) — validate OUR dequant stage only
        orig = UnquantizedFusedMoEMethod.process_weights_after_loading
        UnquantizedFusedMoEMethod.process_weights_after_loading = lambda self, layer: None
        try:
            m.process_weights_after_loading(layer)
        finally:
            UnquantizedFusedMoEMethod.process_weights_after_loading = orig
        assert not hasattr(layer, "w13_weight_packed")
        exp13 = torch.stack([_mxfp6_dequantize_2d(wp13[e], ws13[e], fmt) for e in range(E)]).to(torch.bfloat16)
        exp2 = torch.stack([_mxfp6_dequantize_2d(wp2[e], ws2[e], fmt) for e in range(E)]).to(torch.bfloat16)
        assert torch.equal(layer.w13_weight.data, exp13), "w13 dequant mismatch"
        assert torch.equal(layer.w2_weight.data, exp2), "w2 dequant mismatch"
        print(f"[{fmt}] MoE method create+load+dequant parity OK (variant={m.variant})")
print("MOE_CPU_CHECK_OK")
