from pathlib import Path
import runpy

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

here = Path(__file__).resolve().parent

# Use the verified Python coefficient table as the single source for both backends.
for name, width, filename in (("quartic", 5, "coefficients.py"), ("cubic", 4, "cubic_coefficients.py")):
    tables = runpy.run_path(str(here.parent / "src/spline_basis" / filename))["COEFFICIENTS"]
    rows = ["    {\n" + "\n".join(
        "        {" + ", ".join(repr(float(value)) for value in row) + "},"
        for row in span) + "\n    }," for n in sorted(tables) for span in tables[n]]
    header = (f"// Generated from src/spline_basis/{filename}; do not edit.\n"
              "#pragma once\nnamespace mathnew {\n"
              f"inline constexpr double {name}_coefficients[][{width}][{width}] = {{\n" +
              "\n".join(rows) + "\n};\n}  // namespace mathnew\n")
    (here / f"{name}_coefficients.h").write_text(header)

setup(
    name="mathnew-cpp",
    version="0.1.0",
    packages=[],
    package_dir={"mathnew": str(here.parent)},
    ext_modules=[Pybind11Extension(
        "mathnew._cpp",
        [str(here / name) for name in ("bindings.cpp", "bspline.cpp", "reparam_curve.cpp", "energy.cpp", "pair_collision.cpp", "attraction.cpp")],
        include_dirs=[str(here)],
        depends=[str(here / name) for name in ("quartic_coefficients.h", "cubic_coefficients.h",
                 "pair_geometry.h", "attraction.h", "pair_collision.h", "bspline.h", "reparam_curve.h", "energy.h")],
        cxx_std=17,
        # Finite/domain checks must remain valid; do not enable fast-math.
        extra_compile_args=["-O3"],
    )],
    cmdclass={"build_ext": build_ext},
)
