"""Source package; set PCFC_BUILD_CUDA=1 to build the retained detection ops."""
import os
from pathlib import Path
from setuptools import setup, find_packages

ext_modules = []
cmdclass = {}
if os.environ.get("PCFC_BUILD_CUDA") == "1":
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    roots = [
        "pcdet/ops/iou3d_nms",
        "pcdet/ops/roiaware_pool3d",
        "pcdet/ops/pointnet2/pointnet2_stack",
    ]
    names = ["iou3d_nms_cuda", "roiaware_pool3d_cuda", "pointnet2_stack_cuda"]
    for root, name in zip(roots, names):
        sources = sorted(
            str(p)
            for p in (Path(root) / "src").glob("*")
            if p.suffix in [".cpp", ".cu"]
        )
        ext_modules.append(CUDAExtension(root.replace("/", ".") + "." + name, sources))
    cmdclass = {"build_ext": BuildExtension}
setup(
    name="pointcloud-feature-coding",
    version="0.2.0",
    packages=find_packages(),
    python_requires=">=3.9",
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
