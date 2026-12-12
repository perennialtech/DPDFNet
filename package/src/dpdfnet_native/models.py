from __future__ import annotations

from dataclasses import asdict, dataclass
import ctypes as ct
import hashlib
import os
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelInfo:
    name: str
    sample_rate: int
    frame_ms: float
    description: str
    native_id: int


MODEL_REGISTRY = {
    f"dpdfnet{size}_48khz_hr": ModelInfo(
        name=f"dpdfnet{size}_48khz_hr",
        sample_rate=48000,
        frame_ms=20.0,
        description=f"High-resolution 48 kHz DPDFNet-{size} model.",
        native_id=size,
    )
    for size in (2, 8)
}

DEFAULT_MODEL = "dpdfnet2_48khz_hr"

LIBRARY_NAME = "libdpdfnet.dll" if os.name == "nt" else "libdpdfnet.so"

# Wheels bundle the library and weights here.
_BUNDLED_DIR = Path(__file__).resolve().with_name("_native")
# In a source checkout (an editable install), fall back to the C runtime's own
# build and model directories: package/src/dpdfnet -> repository root.
_SOURCE_DIR = Path(__file__).resolve().parents[3] / "optimized_inference"


def get_model_info(model: str) -> ModelInfo:
    try:
        return MODEL_REGISTRY[model]
    except KeyError as exc:
        supported = ", ".join(supported_models())
        raise ValueError(f"Unsupported model '{model}'. Supported: {supported}") from exc


def supported_models() -> list[str]:
    return sorted(MODEL_REGISTRY)


def _first_file(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def find_native_library() -> Path | None:
    """The native library: ``DPDFNET_NATIVE_LIBRARY``, the wheel's copy, or a source build."""
    override = os.environ.get("DPDFNET_NATIVE_LIBRARY")
    if override:
        return _first_file([Path(override).expanduser()])
    return _first_file([_BUNDLED_DIR / LIBRARY_NAME, _SOURCE_DIR / "build" / LIBRARY_NAME])


def find_weights(model: str) -> Path | None:
    """The checksummed weights for *model*: the wheel's copy or the source tree's."""
    name = get_model_info(model).name
    return _first_file(
        [
            _BUNDLED_DIR / f"{name}.f32",
            _SOURCE_DIR / "models" / name / "weights.f32",
        ]
    )


def native_library_path() -> Path:
    library = find_native_library()
    if library is None:
        override = os.environ.get("DPDFNET_NATIVE_LIBRARY")
        where = (
            f"DPDFNET_NATIVE_LIBRARY={override!r} is not a file"
            if override
            else ("this installation does not include it")
        )
        raise FileNotFoundError(
            f"The native DPDFNet library was not found: {where}. Install a dpdfnet-native "
            "wheel for Linux or Windows x86-64, or build optimized_inference "
            "(python optimized_inference/tools/build.py) and point "
            "DPDFNET_NATIVE_LIBRARY at the built library."
        )
    return library


def weights_path(model: str) -> Path:
    weights = find_weights(model)
    if weights is None:
        raise FileNotFoundError(f"Native weights for '{model}' were not found in this installation.")
    return weights


def available_model_entries() -> list[dict[str, Any]]:
    library_found = find_native_library() is not None
    rows = []
    for model in MODEL_REGISTRY.values():
        weights = find_weights(model.name)
        rows.append(
            dict(
                asdict(model),
                weights_path=str(weights) if weights else None,
                ready=library_found and weights is not None,
            )
        )
    return rows


class _ModelInfo(ct.Structure):
    _fields_ = [
        ("abi_version", ct.c_uint32),
        ("name", ct.c_char_p),
        ("weights_sha256", ct.c_char_p),
        ("sample_rate", ct.c_uint32),
        ("hop_samples", ct.c_uint32),
        ("spectrum_floats", ct.c_size_t),
        ("state_floats", ct.c_size_t),
        ("weight_floats", ct.c_size_t),
    ]


def checked_weights(lib: ct.CDLL, model_id: int, path: Path) -> tuple[_ModelInfo, bytes]:
    """Check the exact files used by both wheel assembly and inference."""
    lib.dpdfnet_get_model_info.argtypes = [ct.c_int]
    lib.dpdfnet_get_model_info.restype = ct.POINTER(_ModelInfo)
    ptr = lib.dpdfnet_get_model_info(model_id)
    if not ptr or ptr.contents.abi_version != 1:
        raise RuntimeError("Incompatible native DPDFNet library ABI")
    info = ptr.contents
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != info.weights_sha256.decode("ascii"):
        raise ValueError("Native model weights failed the library SHA-256 check")
    if len(data) != info.weight_floats * 4:
        raise ValueError("Native model weight count does not match the library")
    return info, data
