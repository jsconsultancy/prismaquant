# SPDX-License-Identifier: Apache-2.0
# [mxfp6-patch] PrismaQuant MXFP6 Tier-3 extension build (sm_121a AOT).
"""Build: CUTLASS_DIR=/opt/cutlass python3 setup_tier3.py bdist_wheel"""
import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

cutlass = os.environ.get("CUTLASS_DIR", "/opt/cutlass")

setup(
    name="prismaquant-mxfp6-tier3",
    version="0.1.0",
    description=(
        "SM121 grouped block-scaled GEMM (MXFP8 x MXFP6 e2m3 -> BF16) "
        "for PrismaQuant MXFP6 Tier-3 serving"
    ),
    ext_modules=[
        CUDAExtension(
            "prismaquant_mxfp6_tier3",
            ["tier3_ext.cu"],
            include_dirs=[
                f"{cutlass}/include",
                f"{cutlass}/tools/util/include",
            ],
            extra_compile_args={
                "cxx": ["-O2"],
                "nvcc": [
                    "-gencode=arch=compute_121a,code=sm_121a",
                    "--expt-relaxed-constexpr",
                    "-O2",
                    "-std=c++17",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
