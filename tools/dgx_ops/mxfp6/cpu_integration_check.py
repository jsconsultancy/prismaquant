import os, sys, torch, torch.nn as nn
sys.path.insert(0, "/repo")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29511")
from vllm.distributed import (
    init_distributed_environment, initialize_model_parallel,
)
init_distributed_environment(world_size=1, rank=0, local_rank=0,
                             backend="gloo")
from vllm.config import VllmConfig
from vllm.config.vllm import set_current_vllm_config
from vllm.config import DeviceConfig
with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
    initialize_model_parallel(1, 1, backend="gloo")
from compressed_tensors.quantization import QuantizationArgs
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from prismaquant.export_native_compressed import (
    MXFP6_E3M2_SCHEME, MXFP6_E2M3_SCHEME,
    quantize_dequantize_mxfp6, _mxfp6_dequantize_2d,
)

cfg = CompressedTensorsConfig.from_config({
    "quant_method": "compressed-tensors",
    "format": "mixed-precision",
    "config_groups": {
        "group_0": dict(MXFP6_E3M2_SCHEME,
                        targets=["re:^model[.]layers[.]0[.]self_attn[.]q_proj$"]),
    },
    "ignore": [],
    "quantization_status": "compressed",
})

for fmt, scheme_dict in (("MXFP6_E3M2", MXFP6_E3M2_SCHEME),
                         ("MXFP6_E2M3", MXFP6_E2M3_SCHEME)):
    wq = QuantizationArgs.model_validate(scheme_dict["weights"])
    scheme = cfg._get_scheme_from_parts(
        weight_quant=wq, input_quant=None, format=scheme_dict["format"])
    layer = nn.Module()
    def loader(param, loaded): param.data.copy_(loaded)
    scheme.create_weights(layer, [8], 128, torch.bfloat16, loader)
    torch.manual_seed(3)
    W = torch.randn(8, 128)
    wp, ws = quantize_dequantize_mxfp6(W, fmt)
    layer.weight_packed.data.copy_(wp)
    layer.weight_scale.data.copy_(ws)
    scheme.process_weights_after_loading(layer)
    assert not hasattr(layer, "weight_packed")
    assert layer.weight.dtype == torch.bfloat16
    expected = _mxfp6_dequantize_2d(wp, ws, fmt).to(torch.bfloat16)
    assert torch.equal(layer.weight.data, expected), "dequant mismatch"
    x = torch.randn(2, 128, dtype=torch.bfloat16)
    y = scheme.apply_weights(layer, x, None)
    assert torch.equal(y, torch.nn.functional.linear(x, expected)), "gemm mismatch"
    print(f"[{fmt}] scheme={type(scheme).__name__} variant={scheme.variant} "
          f"load+dequant+gemm parity OK")

wq = QuantizationArgs.model_validate(MXFP6_E3M2_SCHEME["weights"])
try:
    cfg._get_scheme_from_parts(weight_quant=wq, input_quant=None,
                               format="mxfp4-pack-quantized")
    print("FAIL: variant-string guard did not raise")
except ValueError as e:
    print("variant-string guard raises as designed:", str(e)[:70], "...")
print("CPU_INTEGRATION_OK")
