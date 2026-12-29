from __future__ import annotations

import importlib
import os
import platform
import sys
import threading
from importlib import metadata
from pathlib import Path
from typing import Any, NoReturn

_IS_WINDOWS = platform.system() == "Windows"
_NVIDIA_PACKAGE_NAMES = (
    "cudnn",
    "cublas",
    "cuda_runtime",
    "cuda_nvrtc",
    "cuda_cupti",
    "cufft",
    "curand",
    "cusolver",
    "cusparse",
    "nvjitlink",
    "nvtx",
    "cufile",
)
# Tracks DLL search paths already registered via os.add_dll_directory on Windows
# so we don't leak handles or re-register on every call.
_REGISTERED_DLL_DIRS: set[str] = set()
_CV2_IMPORT_LOCK = threading.RLock()
_OPENCV_DISTRIBUTIONS = frozenset(
    {
        "opencv-python",
        "opencv-contrib-python",
        "opencv-python-headless",
        "opencv-contrib-python-headless",
    }
)


class MLDependencyError(RuntimeError):
    pass


def _installed_opencv_distributions() -> list[str]:
    """Return installed OpenCV wheel distributions that share the ``cv2`` namespace."""
    installed: list[str] = []
    for distribution in metadata.distributions():
        name = distribution.metadata.get("Name", "").lower()
        if name in _OPENCV_DISTRIBUTIONS:
            installed.append(name)
    return sorted(set(installed))


# Attributes that only exist once OpenCV's native extension module has loaded
# successfully. When two OpenCV wheels were ever installed side by side, one
# uninstall can silently delete files the other wheel also owns (they share the
# same on-disk ``cv2`` package layout), leaving a ``cv2`` module that imports
# without error but is missing most of its real contents.
_CV2_REQUIRED_ATTRS = ("imwrite", "imread", "imdecode", "CV_8U")


def _opencv_corrupted_error(
    missing: list[str], installed: list[str] | None = None
) -> MLDependencyError:
    attrs = ", ".join(missing)
    conflict_detail = ""
    if installed and len(installed) > 1:
        conflict_detail = (
            " Multiple OpenCV wheels are installed ("
            f"{', '.join(installed)}); their shared files may have been overwritten."
        )
    return MLDependencyError(
        "The installed OpenCV package is missing core attributes "
        f"({attrs}).{conflict_detail} This usually means one OpenCV uninstall "
        "deleted files another OpenCV distribution still needs.\n"
        "Close YOLOmatic, then run: uv sync --reinstall-package opencv-python-headless\n"
        "If the problem remains, run: uv pip uninstall opencv-python "
        "opencv-python-headless opencv-contrib-python opencv-contrib-python-headless\n"
        "Then run: uv sync"
    )


def _candidate_site_packages() -> list[Path]:
    paths: list[Path] = []
    for raw_path in sys.path:
        if not raw_path:
            continue
        path = Path(raw_path)
        if path.name == "site-packages" and path.exists():
            paths.append(path)
    return paths


def _runtime_library_environment_name() -> str:
    if _IS_WINDOWS:
        return "PATH"
    if platform.system() == "Darwin":
        return "DYLD_LIBRARY_PATH"
    return "LD_LIBRARY_PATH"


def _candidate_nvidia_lib_dirs() -> list[Path]:
    # Windows wheels put DLLs under `nvidia/<pkg>/bin`; Linux/macOS wheels under
    # `nvidia/<pkg>/lib`. Also include `lib/x64` because some older wheels and
    # tooling stage Windows DLLs there. Scanning both keeps the helper portable.
    subdirs = ("bin", "lib", "lib/x64") if _IS_WINDOWS else ("lib",)
    discovered: list[Path] = []
    for site_packages in _candidate_site_packages():
        for package_name in _NVIDIA_PACKAGE_NAMES:
            for subdir in subdirs:
                lib_dir = site_packages / "nvidia" / package_name / subdir
                if lib_dir.exists() and lib_dir.is_dir():
                    discovered.append(lib_dir)
    unique_dirs: list[Path] = []
    seen: set[Path] = set()
    for path in discovered:
        resolved_path = path.resolve()
        if resolved_path not in seen:
            seen.add(resolved_path)
            unique_dirs.append(resolved_path)
    return unique_dirs


def _torch_bundled_lib_dirs() -> list[Path]:
    # Windows torch wheels bundle their CUDA DLLs in `torch/lib/`. Adding this
    # directory as a DLL search path mirrors what `import torch` already does
    # internally and helps subprocess inspectors that haven't imported torch yet.
    discovered: list[Path] = []
    for site_packages in _candidate_site_packages():
        for relative in (Path("torch/lib"), Path("torch/bin")):
            candidate = site_packages / relative
            if candidate.exists() and candidate.is_dir():
                discovered.append(candidate.resolve())
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in discovered:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def _register_windows_dll_dir(directory: Path) -> None:
    # Python >= 3.8 on Windows ignores PATH when resolving DLLs for imported
    # extension modules. `os.add_dll_directory` is the only mechanism that
    # actually works for torch's bundled CUDA libraries.
    add_dll_directory = getattr(os, "add_dll_directory", None)
    if add_dll_directory is None:
        return
    key = str(directory)
    if key in _REGISTERED_DLL_DIRS:
        return
    if not directory.exists() or not directory.is_dir():
        return
    try:
        add_dll_directory(key)
    except (OSError, FileNotFoundError):
        return
    _REGISTERED_DLL_DIRS.add(key)


def prepare_ml_runtime() -> list[Path]:
    env_var_name = _runtime_library_environment_name()
    path_separator = os.pathsep
    existing = [
        item for item in os.environ.get(env_var_name, "").split(path_separator) if item
    ]
    updated = existing[:]
    added_paths: list[Path] = []

    candidate_dirs: list[Path] = []
    candidate_dirs.extend(_candidate_nvidia_lib_dirs())
    if _IS_WINDOWS:
        candidate_dirs.extend(_torch_bundled_lib_dirs())

    for lib_dir in candidate_dirs:
        lib_dir_str = str(lib_dir)
        if lib_dir_str not in updated:
            updated.append(lib_dir_str)
            added_paths.append(lib_dir)
        if _IS_WINDOWS:
            _register_windows_dll_dir(lib_dir)

    if updated != existing:
        os.environ[env_var_name] = path_separator.join(updated)
    return added_paths


def _raise_dependency_error(module_name: str, error: Exception) -> NoReturn:
    prepare_ml_runtime()
    message = str(error)
    if "libcudnn.so.9" in message:
        raise MLDependencyError(
            "PyTorch could not load cuDNN (missing libcudnn.so.9). "
            "Your current .venv appears to have an incomplete NVIDIA runtime installation. "
            "Re-sync or reinstall the CUDA/cuDNN runtime packages in this .venv, then retry."
        ) from error
    raise MLDependencyError(
        f"Required ML dependency '{module_name}' could not be imported: {message}"
    ) from error


def import_module_or_raise(module_name: str) -> Any:
    prepare_ml_runtime()
    try:
        return importlib.import_module(module_name)
    except Exception as error:
        _raise_dependency_error(module_name, error)


def import_torch() -> Any:
    return import_module_or_raise("torch")


def import_ultralytics_yolo() -> Any:
    ultralytics_module = import_module_or_raise("ultralytics")
    try:
        return ultralytics_module.YOLO
    except AttributeError as error:
        raise MLDependencyError(
            "ultralytics.YOLO is not available in the installed package."
        ) from error


def import_ultralytics_settings() -> Any:
    ultralytics_module = import_module_or_raise("ultralytics")
    try:
        return ultralytics_module.settings
    except AttributeError as error:
        raise MLDependencyError(
            "ultralytics.settings is not available in the installed package."
        ) from error


def import_rfdetr_module() -> Any:
    try:
        return import_module_or_raise("rfdetr")
    except MLDependencyError as error:
        raise MLDependencyError(
            f"{error}\nInstall RF-DETR support with `uv sync` after adding "
            "`rfdetr[train,onnx,loggers,plus]` to the project dependencies."
        ) from error


def import_rfdetr_model_class(class_name: str) -> Any:
    rfdetr_module = import_rfdetr_module()
    try:
        return getattr(rfdetr_module, class_name)
    except AttributeError as error:
        extra_hint = ""
        if class_name in {"RFDETRAtto", "RFDETRFemto", "RFDETRPico", "RFDETRXLarge", "RFDETR2XLarge"}:
            extra_hint = " Plus detection models require the `rfdetr[plus]` extra."
        elif class_name == "RFDETRKeypointPreview":
            extra_hint = (
                " RF-DETR keypoint/pose is a preview feature; upgrade with "
                "`uv sync` to a recent rfdetr release that ships RFDETRKeypointPreview."
            )
        raise MLDependencyError(
            f"RF-DETR model class '{class_name}' is not available in the installed package."
            f"{extra_hint}"
        ) from error


def import_detectron2() -> Any:
    try:
        return import_module_or_raise("detectron2")
    except MLDependencyError as error:
        raise MLDependencyError(
            f"{error}\nDetectron2 support is optional. Install a Detectron2 build "
            "compatible with your Python, PyTorch, and CUDA versions to train "
            "Detectron2 models."
        ) from error


def extra_install_hint(extra: str) -> str:
    """How to install one of YOLOmatic's optional dependency groups."""
    return (
        f"Install it with `uv tool install 'yolomatic[{extra}]'` "
        f"(or `uv sync --extra {extra}` in a source checkout)."
    )


def import_sam_transformers() -> Any:
    """Import transformers, validating that Sam3TrackerModel (added in 5.8) is present."""
    try:
        mod = import_module_or_raise("transformers")
        if not hasattr(mod, "Sam3TrackerModel"):
            raise MLDependencyError(
                "The installed transformers version does not include Sam3TrackerModel. "
                "SAM 3 requires transformers>=5.8. Run: uv sync"
            )
        return mod
    except MLDependencyError as error:
        raise MLDependencyError(
            f"{error}\nSAM 3 requires transformers>=5.8 and accelerate>=0.26. "
            + extra_install_hint("sam")
        ) from error


def import_eomt_transformers() -> Any:
    """Import transformers, validating that the EoMT-DINOv3 model class is present."""
    try:
        import_module_or_raise("accelerate")
        mod = import_module_or_raise("transformers")
        if not hasattr(mod, "EomtDinov3ForUniversalSegmentation"):
            raise MLDependencyError(
                "The installed transformers version does not include EomtDinov3ForUniversalSegmentation."
            )
        return mod
    except MLDependencyError as error:
        raise MLDependencyError(
            f"{error}\nEoMT requires transformers>=5.8 and accelerate>=0.26. "
            + extra_install_hint("eomt")
        ) from error


def import_cv2() -> Any:
    """Import OpenCV once at a time, recovering a known partial-import state.

    OpenCV's Python bootstrap can expose a partially initialized ``cv2`` module
    on Windows.  Retrying while another thread is importing or purging that
    module makes the failure substantially more likely, so both operations are
    deliberately serialized.
    """
    prepare_ml_runtime()
    with _CV2_IMPORT_LOCK:
        installed = _installed_opencv_distributions()
        try:
            module = importlib.import_module("cv2")
        except AttributeError as error:
            if "gapi_wip_gst_GStreamerPipeline" not in str(error) and "cv2" not in str(error):
                _raise_dependency_error("cv2", error)

            for mod_name in tuple(sys.modules):
                if mod_name == "cv2" or mod_name.startswith("cv2."):
                    sys.modules.pop(mod_name, None)
            try:
                module = importlib.import_module("cv2")
            except Exception as retry_error:
                _raise_dependency_error("cv2", retry_error)
        except Exception as error:
            _raise_dependency_error("cv2", error)

        missing = [attr for attr in _CV2_REQUIRED_ATTRS if not hasattr(module, attr)]
        if missing:
            raise _opencv_corrupted_error(missing, installed)
        return module


def check_hf_auth() -> str | None:
    """Return the active HuggingFace token, or None if not authenticated.

    Checks in order: HF_TOKEN env var, HUGGING_FACE_HUB_TOKEN env var,
    huggingface-cli cached token at ~/.huggingface/token.
    """
    import os
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    token_file = Path.home() / ".huggingface" / "token"
    if token_file.exists():
        content = token_file.read_text().strip()
        if content:
            return content
    return None


def _patch_tensorrt_compatibility() -> None:
    """Apply a patch for TensorRT 10/11 compatibility where BuilderFlag.FP16 and INT8 are removed."""
    import importlib.util

    # Only worth doing (and only safe to pay for an eager torch import) when
    # TensorRT is installed; this runs on every YOLOmatic start-up.
    if importlib.util.find_spec("tensorrt") is None:
        return
    try:
        prepare_ml_runtime()
        import torch
        if torch.cuda.is_available():
            try:
                torch.cuda.init()
            except Exception:
                pass
        import tensorrt as trt
        if not hasattr(trt.BuilderFlag, "FP16"):
            # Map FP16 and INT8 to a harmless valid BuilderFlag member (e.g. TF32 or REFIT)
            # to prevent legacy calls in third-party libraries like ultralytics from crashing.
            harmless_flag = (
                getattr(trt.BuilderFlag, "TF32", None)
                or getattr(trt.BuilderFlag, "REFIT", None)
                or getattr(trt.BuilderFlag, "DEBUG", None)
            )
            if harmless_flag is not None:
                trt.BuilderFlag.FP16 = harmless_flag
                trt.BuilderFlag.INT8 = harmless_flag
    except (ImportError, AttributeError, TypeError):
        pass


# Run patch immediately when dependency library is loaded
_patch_tensorrt_compatibility()
