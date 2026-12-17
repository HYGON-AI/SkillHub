# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Build only the packaged eager-mode example in a writable scratch directory."""
import os
from pathlib import Path
from setuptools import setup
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

if not torch.version.hip:
    raise RuntimeError("a HIP build of PyTorch is required")
root = Path(os.environ["CK_ROOT"]).expanduser().resolve()
archs = os.environ["PYTORCH_ROCM_ARCH"].split(";")
if len(archs) != 1 or archs[0].split(":")[0] not in {"gfx928","gfx92a","gfx936","gfx938"}:
    raise ValueError("select one target from the CK Universal example")
inc = root / "include"
for header in ("ck/config.h", "ck_tile/ops/gemm.hpp",
               "ck_tile/ops/gemm/kernel/gemm_universal_adapter.hpp"):
    if not (inc / header).is_file():
        raise FileNotFoundError(inc / header)
setup(
    name="ck_rr_lab",
    version="0.1.0",
    ext_modules=[CUDAExtension(
        name="ck_rr_lab",
        sources=["rr_gemm.cu"],
        include_dirs=[str(inc), str(root / "library" / "include")],
        extra_compile_args={"cxx": ["-O2"],
                            "nvcc": ["-O3", "-Wno-bit-int-extension"]},
    )],
    cmdclass={"build_ext": BuildExtension},
)
