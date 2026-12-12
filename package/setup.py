"""Bundle the native runtime and its weights into a platform wheel.

A wheel build runs ``optimized_inference/tools/build.py`` (the PGO release
build and all of its contracts) and copies the library and both checksummed
weight files into ``dpdfnet_native/_native``. Set ``DPDFNET_NATIVE_BUILD_DIR`` to a
directory holding an already built library to skip that step, as CI does
after building in MSYS2 on Windows.

The library is loaded with ctypes, not imported, so the wheel works with any
Python 3 and is tagged ``py3-none-<platform>``. Editable installs bundle
nothing: the package then finds the library in ``optimized_inference/build``.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist
from setuptools.dist import Distribution

HERE = Path(__file__).resolve().parent
NATIVE_SOURCE = HERE.parent / "optimized_inference"
sys.path.insert(0, str(HERE / "src"))
from dpdfnet_native.models import LIBRARY_NAME, MODEL_REGISTRY, checked_weights


class build_py_with_native(build_py):
    def run(self) -> None:
        super().run()
        if self.editable_mode:
            return
        if not (NATIVE_SOURCE / "CMakeLists.txt").is_file():
            raise SystemExit(
                "dpdfnet-native bundles a native library built from the repository's "
                "optimized_inference directory, which this source tree (an sdist?) "
                "lacks. Build the wheel directly from a repository checkout: "
                "pip install ./package, pip wheel ./package or python -m build --wheel package."
            )
        library = self._native_library()
        lib = ctypes.CDLL(str(library))
        target = Path(self.build_lib) / "dpdfnet_native" / "_native"
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(library, target / LIBRARY_NAME)
        for model in MODEL_REGISTRY.values():
            weights = NATIVE_SOURCE / "models" / model.name / "weights.f32"
            _, data = checked_weights(lib, model.native_id, weights)
            (target / f"{model.name}.f32").write_bytes(data)

    def _native_library(self) -> Path:
        prebuilt = os.environ.get("DPDFNET_NATIVE_BUILD_DIR")
        if prebuilt:
            # Use an absolute path: build frontends may run this from package/.
            library = Path(prebuilt).expanduser().resolve() / LIBRARY_NAME
            if not library.is_file():
                raise SystemExit(f"DPDFNET_NATIVE_BUILD_DIR has no {LIBRARY_NAME}: {library}")
            return library
        build_dir = Path(self.get_finalized_command("build").build_temp).resolve() / "native"
        subprocess.run(
            [
                sys.executable,
                str(NATIVE_SOURCE / "tools" / "build.py"),
                "--build-dir",
                str(build_dir),
                "--jobs",
                str(os.cpu_count() or 2),
            ],
            check=True,
        )
        return build_dir / LIBRARY_NAME


class no_sdist(sdist):
    """Releases are wheels only.

    A source distribution cannot build: it would lack optimized_inference.
    On a platform without a wheel, pip would try it and fail to compile,
    instead of reporting that no distribution matches.
    """

    def run(self) -> None:
        raise SystemExit(
            "dpdfnet-native is released as wheels only; build one with "
            "pip wheel ./package or python -m build --wheel package."
        )


class BinaryDistribution(Distribution):
    """Platform-specific: the wheel carries a native library."""

    def has_ext_modules(self) -> bool:
        return True


class platform_wheel(bdist_wheel):
    def get_tag(self) -> tuple[str, str, str]:
        _python, _abi, platform = super().get_tag()
        return "py3", "none", platform


setup(
    distclass=BinaryDistribution,
    cmdclass={"build_py": build_py_with_native, "bdist_wheel": platform_wheel, "sdist": no_sdist},
)
