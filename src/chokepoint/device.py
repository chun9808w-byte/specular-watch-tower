import ctypes
import importlib.util
import logging
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

_CUDA_DLL_HANDLES: dict[Path, object] = {}
_TENSORRT_DIRECTORY_HANDLES: dict[Path, object] = {}
_TENSORRT_LIBRARY_HANDLES: dict[str, object] = {}
ProviderSpec = str | tuple[str, dict[str, Any]]


@lru_cache(maxsize=1)
def _cuda_driver_library():
    # Query the installed driver directly; this needs no CUDA Python package or
    # nvidia-smi subprocess and does not create a GPU inference context.
    return ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")


@lru_cache(maxsize=16)
def _cuda_device_identity(device_id: int) -> dict | None:
    """Read each selected GPU once per process, including its physical identity."""
    try:
        driver = _cuda_driver_library()

        def call(name, argtypes, *args):
            function = getattr(driver, name)
            function.argtypes = argtypes
            function.restype = ctypes.c_int
            if function(*args) != 0:
                raise RuntimeError("CUDA identity query failed")

        integer_pointer = ctypes.POINTER(ctypes.c_int)
        call("cuInit", [ctypes.c_uint], 0)
        gpu, major, minor, version = (ctypes.c_int() for _ in range(4))
        call("cuDeviceGet", [integer_pointer, ctypes.c_int], ctypes.byref(gpu), device_id)
        name = ctypes.create_string_buffer(256)
        call("cuDeviceGetName", [ctypes.c_void_p, ctypes.c_int, ctypes.c_int], name, 256, gpu)
        call(
            "cuDeviceComputeCapability", [integer_pointer, integer_pointer, ctypes.c_int],
            ctypes.byref(major), ctypes.byref(minor), gpu,
        )
        memory = ctypes.c_size_t()
        memory_function = "cuDeviceTotalMem_v2" if hasattr(driver, "cuDeviceTotalMem_v2") else (
            "cuDeviceTotalMem"
        )
        call(
            memory_function, [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int],
            ctypes.byref(memory), gpu,
        )
        uuid = (ctypes.c_ubyte * 16)()
        uuid_function = "cuDeviceGetUuid_v2" if hasattr(driver, "cuDeviceGetUuid_v2") else (
            "cuDeviceGetUuid"
        )
        call(uuid_function, [ctypes.c_void_p, ctypes.c_int], ctypes.byref(uuid), gpu)
        call("cuDriverGetVersion", [integer_pointer], ctypes.byref(version))
        if not name.value or major.value <= 0 or memory.value <= 0 or not any(uuid):
            return None
        return {
            "uuid": bytes(uuid).hex(),
            "name": name.value.decode("utf-8", errors="replace"),
            "compute_capability": [major.value, minor.value],
            "memory_bytes": memory.value,
            "cuda_driver_version": version.value,
        }
    except (OSError, AttributeError, RuntimeError, ValueError):
        return None


@lru_cache(maxsize=16)
def tensorrt_cache_identity(onnxruntime_version: str, device_id: int = 0) -> dict | None:
    """Identify engine compatibility after the TensorRT libraries are loaded.

    ORT's native cache suffix distinguishes compute capabilities, but engines
    can also differ between GPU models/memory capacities and runtime versions.
    Return None when identity cannot be established so callers disable engine
    cache reuse rather than share an ambiguous namespace across computers.
    """
    gpu = _cuda_device_identity(device_id)
    library = _TENSORRT_LIBRARY_HANDLES.get(_tensorrt_libraries()[0])
    if gpu is None or library is None or not onnxruntime_version:
        return None
    try:
        version_function = library.getInferLibVersion
        version_function.argtypes = []
        version_function.restype = ctypes.c_int32
        version = version_function()
        if version <= 0:
            return None
        build = None
        if hasattr(library, "getInferLibBuildVersion"):
            build_function = library.getInferLibBuildVersion
            build_function.argtypes = []
            build_function.restype = ctypes.c_int32
            build = build_function()
    except (AttributeError, OSError, ValueError):
        return None
    return {
        "format": 2,
        "platform": sys.platform,
        "onnxruntime": onnxruntime_version,
        "tensorrt": version,
        "tensorrt_build": build,
        "gpu": gpu,
    }


def prepare_cuda_runtime(ort) -> None:
    """Resolve pip-installed NVIDIA DLLs for this process, preserving system settings.

    cuDNN loads subsidiary engine DLLs lazily. Windows needs their package bin
    folders in the process search path as well as the main DLL preloaded by ORT.
    """
    bins = []
    if os.name == "nt":
        spec = importlib.util.find_spec("nvidia")
        for package_root in (spec.submodule_search_locations or []) if spec else []:
            bins.extend(
                sorted(path.resolve() for path in Path(package_root).glob("*/bin") if path.is_dir())
            )
        for directory in bins:
            if directory not in _CUDA_DLL_HANDLES:
                _CUDA_DLL_HANDLES[directory] = os.add_dll_directory(str(directory))
        if bins:
            current = os.environ.get("PATH", "").split(os.pathsep)
            present = {part.casefold() for part in current}
            new = [str(path) for path in bins if str(path).casefold() not in present]
            os.environ["PATH"] = os.pathsep.join(new + current)
    if hasattr(ort, "preload_dlls"):
        if bins:
            ort.preload_dlls(directory="")
        else:
            ort.preload_dlls()


def provider_names(providers) -> list[str]:
    """Normalize ORT's string and (provider, options) forms without mutating them."""
    result = []
    for provider in providers:
        if isinstance(provider, str):
            result.append(provider)
        elif (
            isinstance(provider, tuple)
            and len(provider) == 2
            and isinstance(provider[0], str)
            and isinstance(provider[1], dict)
        ):
            result.append(provider[0])
        else:
            raise ValueError("ONNX providers must be names or (name, options) tuples")
    return result


def _tensorrt_directories() -> list[Path]:
    candidates = []
    configured = os.environ.get("CHOKEPOINT_TENSORRT_LIB_DIR")
    if configured:
        candidates.append(Path(configured).expanduser())
    for package in ("tensorrt_libs", "tensorrt_cu12_libs", "tensorrt", "nvidia"):
        try:
            spec = importlib.util.find_spec(package)
        except (ImportError, ValueError):
            spec = None
        for directory in (spec.submodule_search_locations or []) if spec else []:
            candidates.append(Path(directory))
    directories = []
    for candidate in candidates:
        for directory in (
            candidate,
            candidate / "bin",
            candidate / "lib",
            candidate / "libs",
            candidate / "tensorrt_libs",
        ):
            if directory.is_dir():
                resolved = directory.resolve()
                if resolved not in directories:
                    directories.append(resolved)
    return directories


def _tensorrt_libraries() -> tuple[str, ...]:
    if os.name == "nt":
        return "nvinfer_10.dll", "nvinfer_plugin_10.dll", "nvonnxparser_10.dll"
    return "libnvinfer.so.10", "libnvinfer_plugin.so.10", "libnvonnxparser.so.10"


def tensorrt_runtime_status(ort=None) -> dict:
    """Separate advertised EP, discovered SDK files and loaded DLLs.

    Discovery is cheap and does not load the SDK merely to paint a status page.
    A true ``libraries_found`` does not prove provider activation or inference.
    Use a strict model execution check before reporting TensorRT as active.
    """
    if ort is None:
        try:
            import onnxruntime as ort
        except ImportError:
            return {
                "provider_advertised": False,
                "libraries_found": False,
                "libraries_loaded": False,
                "missing_libraries": list(_tensorrt_libraries()),
            }
    directories = _tensorrt_directories()
    directories.extend(Path(part) for part in os.environ.get("PATH", "").split(os.pathsep) if part)
    missing = [
        name
        for name in _tensorrt_libraries()
        if name not in _TENSORRT_LIBRARY_HANDLES
        and not any((directory / name).is_file() for directory in directories)
    ]
    return {
        "provider_advertised": "TensorrtExecutionProvider" in ort.get_available_providers(),
        "libraries_found": not missing,
        "libraries_loaded": all(
            name in _TENSORRT_LIBRARY_HANDLES for name in _tensorrt_libraries()
        ),
        "missing_libraries": missing,
    }


def prepare_tensorrt_runtime(ort) -> None:
    """Locate TensorRT 10 SDK libraries for this process, without global changes."""
    prepare_cuda_runtime(ort)
    directories = _tensorrt_directories()
    if os.name == "nt":
        for directory in directories:
            if directory not in _TENSORRT_DIRECTORY_HANDLES:
                _TENSORRT_DIRECTORY_HANDLES[directory] = os.add_dll_directory(str(directory))
        if directories:
            current = os.environ.get("PATH", "").split(os.pathsep)
            present = {part.casefold() for part in current}
            added = [str(path) for path in directories if str(path).casefold() not in present]
            os.environ["PATH"] = os.pathsep.join(added + current)
    missing = []
    for name in _tensorrt_libraries():
        if name in _TENSORRT_LIBRARY_HANDLES:
            continue
        path = next(
            (directory / name for directory in directories if (directory / name).is_file()), name
        )
        try:
            loader = ctypes.WinDLL if os.name == "nt" else ctypes.CDLL
            _TENSORRT_LIBRARY_HANDLES[name] = loader(str(path))
        except OSError:
            missing.append(name)
    if missing:
        raise RuntimeError(
            "TensorRT 10 SDK libraries could not be loaded: "
            + ", ".join(missing)
            + ". Install the TensorRT version matching ONNX Runtime or set "
            "CHOKEPOINT_TENSORRT_LIB_DIR to its library directory. "
            "TensorRT provider advertisement alone is insufficient; see docs/TENSORRT.md."
        )


def select_providers(
    device: str, *, tensorrt_options: dict[str, Any] | None = None
) -> list[ProviderSpec]:
    if device not in {"auto", "cpu", "cuda", "tensorrt"}:
        raise ValueError("Device must be auto, cpu, cuda or tensorrt")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "ONNX Runtime is missing. Install this project with the [cpu] or [gpu] extra; "
            "see README.md."
        ) from exc

    available = ort.get_available_providers()
    if device == "tensorrt":
        if not {"TensorrtExecutionProvider", "CUDAExecutionProvider"}.issubset(available):
            raise RuntimeError(
                "TensorRT provider is unavailable. Install the compatible ONNX Runtime GPU "
                "and TensorRT SDK; see docs/TENSORRT.md, or use --device cuda/cpu."
            )
        options = {
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(Path("runs/tensorrt-cache").resolve()),
            "trt_fp16_enable": False,
            "trt_max_workspace_size": 512 * 1024 * 1024,
            "trt_builder_optimization_level": 0,
            "trt_timing_cache_enable": True,
            "trt_force_timing_cache": False,
            **(tensorrt_options or {}),
        }
        options.setdefault(
            "trt_timing_cache_path", str(Path(options["trt_engine_cache_path"]) / "timing")
        )
        providers = [
            ("TensorrtExecutionProvider", options),
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
        logging.getLogger(__name__).info("Requested ONNX providers: %s", provider_names(providers))
        return providers
    if device == "cuda" and "CUDAExecutionProvider" not in available:
        raise RuntimeError(
            "CUDA provider is unavailable. Install onnxruntime-gpu and its matching CUDA/cuDNN "
            "runtime (see README), or use --device cpu."
        )
    if device in {"auto", "cuda"} and "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    logging.getLogger(__name__).info("Requested ONNX providers: %s", providers)
    return providers
