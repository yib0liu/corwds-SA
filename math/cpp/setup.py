from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

here = Path(__file__).parent

ext = Pybind11Extension(
    "trajopt_grad_hess",
    [
        str(here / "bindings.cpp"),
        str(here / "bspline.cpp"),
        str(here / "grid_sdf.cpp"),
        str(here / "grad_hess_core.cpp"),
    ],
    include_dirs=[str(here)],
    cxx_std=17,
    extra_compile_args=["-O3", "-ffast-math"],
)

setup(
    name="trajopt_grad_hess",
    ext_modules=[ext],
    cmdclass={"build_ext": build_ext},
)
