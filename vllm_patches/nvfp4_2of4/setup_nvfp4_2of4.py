# SPDX-License-Identifier: Apache-2.0
# [nvfp4-2of4] PrismaQuant NVFP4 2:4-sparse serving extension build (sm_121a AOT).
"""Build: CUTLASS_DIR=/cutlass python3 setup_nvfp4_2of4.py build_ext --inplace"""
import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

cutlass = os.environ.get("CUTLASS_DIR", "/cutlass")

setup(
    name="prismaquant-nvfp4-2of4",
    version="0.1.0",
    description=(
        "SM120/121 2:4-structured-sparse NVFP4 block-scaled GEMM + CUTLASS "
        "StructuredSparseCompressor for PrismaQuant W4A4-2of4 serving (GB10)"
    ),
    ext_modules=[
        CUDAExtension(
            "prismaquant_nvfp4_2of4",
            ["nvfp4_2of4_ext.cu"],
            include_dirs=[
                f"{cutlass}/include",
                f"{cutlass}/tools/util/include",
            ],
            extra_compile_args={
                "cxx": ["-O2", "-std=c++17"],
                "nvcc": [
                    "-gencode=arch=compute_121a,code=sm_121a",
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",
                    "-O2",
                    "-std=c++17",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
