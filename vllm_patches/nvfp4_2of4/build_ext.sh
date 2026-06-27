#!/bin/bash
# Build the nvfp4-2of4 torch extension inside the dgx-vllm container.
# Run on the DGX host:  bash /home/jason/nvfp4-2of4-serve/build_ext.sh
set -e
DIR=/home/jason/nvfp4-2of4-serve
CUTLASS=/home/jason/nvfp4bench/third_party/cutlass
IMG=ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest

docker run --rm --gpus all --ipc=host \
  -v "$DIR":/d -v "$CUTLASS":/cutlass \
  -e CUTLASS_DIR=/cutlass \
  -w /d "$IMG" bash -lc '
    set -e
    echo "[build] torch: $(python3 -c "import torch;print(torch.__version__)")"
    echo "[build] nvcc: $(nvcc --version | tail -2 | head -1)"
    rm -rf build *.so prismaquant_nvfp4_2of4*.so
    python3 setup_nvfp4_2of4.py build_ext --inplace 2>&1 | tail -50
    echo "[build] EXIT_$?"
    ls -la *.so 2>&1 || echo "no .so produced"
  '
