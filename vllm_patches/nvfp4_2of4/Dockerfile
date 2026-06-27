# Derived image: eugr-nightly + PrismaQuant NVFP4 2:4-sparse (W4A4-2of4) serving
# bridge. The served scheme (CompressedTensorsW4A4Sparse2of4Nvfp4) is backed by
# the GB10 sm_121a 2:4 block-scaled sparse GEMM + CUTLASS StructuredSparseCompressor
# in the `prismaquant_nvfp4_2of4` CUDA extension, which is AOT-compiled below (the
# only compiled artifact in this overlay — nvcc codegen for compute_121a does not
# need a GPU at build time; running it does).
FROM ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest AS ext-builder

# Pin CUTLASS to the tag the M2 sparse GEMM + compressor were validated against
# (sparse Sm120 support; matches /home/jason/nvfp4bench/third_party/cutlass).
ARG CUTLASS_TAG=v4.2.1
RUN git clone --filter=blob:none --branch ${CUTLASS_TAG} --depth 1 \
        https://github.com/NVIDIA/cutlass.git /opt/cutlass

# `bdist_wheel` needs the wheel package; the base image may not carry it.
RUN pip install --no-cache-dir wheel

COPY nvfp4_2of4_ext.cu setup_nvfp4_2of4.py /opt/nvfp4-2of4/
RUN cd /opt/nvfp4-2of4 \
    && CUTLASS_DIR=/opt/cutlass python3 setup_nvfp4_2of4.py bdist_wheel \
    && ls -la dist/

FROM ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest

# Install the AOT-built extension wheel (top-level module `prismaquant_nvfp4_2of4`).
COPY --from=ext-builder /opt/nvfp4-2of4/dist/*.whl /opt/nvfp4-2of4-patch/
RUN pip install --no-deps /opt/nvfp4-2of4-patch/*.whl

# Overlay the W4A4-2of4 scheme + apply the compressed_tensors.py insertions.
# NOTE: `install.py` is run WITHOUT --verify-import here: --verify-import imports
# the prismaquant_nvfp4_2of4 CUDA ext, which needs a GPU at runtime, and `docker
# build` has none. The copy + anchor insertions + py_compile checks all run at
# build time; verify the ext import + scheme dispatch at RUN time with --gpus all:
#   docker run --rm --gpus all <img> python3 /opt/nvfp4-2of4-patch/install.py --verify-import
COPY compressed_tensors_w4a4_2of4_nvfp4.py install.py /opt/nvfp4-2of4-patch/
RUN python3 /opt/nvfp4-2of4-patch/install.py
