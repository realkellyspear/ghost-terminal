#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Kelly Spear
# SPDX-License-Identifier: GPL-3.0-or-later
"""
=======================================================================
 GHoSt Terminal â€” GPU Hosted Static Terminal
 A streamlined, fully-offline GGUF model loader and chat window.
=======================================================================
  - Hardware target : Local GPU (CUDA / Vulkan) with safe CPU fallback
  - Bind target     : 127.0.0.1 only (strict isolation, zero telemetry)
  - Core engine     : llama-cpp-python
  - API schema      : OpenAI-compatible (/v1/chat/completions)
  - Extras          : Piper read-aloud voices (downloaded on first use)
=======================================================================
"""

import argparse
import csv
import ctypes
import importlib.metadata
import importlib.util
import inspect
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
import sys
import gc
import json
import time
import uuid
import logging
import traceback
import threading
import shutil
import subprocess
import tempfile
import io
import re
import secrets
import socket
import urllib.request
from urllib.parse import quote
import wave
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, Literal, Sequence, Set, Tuple

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, model_validator
from gguf import GGUFReader, LlamaFileType

try:
    from model_registry import (
        SUITE_PATHS_FILE,
        add_suite_model_dir,
        get_all_model_dirs,
        parse_split_gguf_name,
        remove_suite_model_dir,
        resolve_model_file,
        resolve_model_parts,
        scan_gguf_inventory,
    )
except ImportError:
    SUITE_PATHS_FILE = Path.home() / ".ghost" / "suite_paths.json"
    add_suite_model_dir = None  # type: ignore[assignment]
    get_all_model_dirs = None  # type: ignore[assignment]
    parse_split_gguf_name = None  # type: ignore[assignment]
    remove_suite_model_dir = None  # type: ignore[assignment]
    resolve_model_file = None  # type: ignore[assignment]
    resolve_model_parts = None  # type: ignore[assignment]
    scan_gguf_inventory = None  # type: ignore[assignment]

try:
    from terminal_web import build_web_grounding_note, gather_web_context, html_to_clean_text
except ImportError:
    build_web_grounding_note = None  # type: ignore[assignment]
    gather_web_context = None  # type: ignore[assignment]
    html_to_clean_text = None  # type: ignore[assignment]

IS_FROZEN = bool(getattr(sys, "frozen", False))
APP_DIR = Path(sys.executable).resolve().parent if IS_FROZEN else Path(__file__).resolve().parent
RESOURCE_DIR = Path(getattr(sys, "_MEIPASS", APP_DIR))
BACKEND_ROOT = APP_DIR / "backends"
_DLL_DIRECTORY_HANDLES = []


def _find_nvidia_smi() -> Optional[str]:
    executable = shutil.which("nvidia-smi")
    if executable:
        return executable
    candidates = [
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
        Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _probe_nvidia_runtime() -> bool:
    executable = _find_nvidia_smi()
    if executable is None:
        return False
    try:
        result = subprocess.run(
            [executable, "--query-gpu=name", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return bool(result.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def _probe_vulkan_runtime() -> bool:
    executable = shutil.which("vulkaninfo")
    return executable is not None and bool(os.environ.get("VULKAN_SDK"))


def _cuda_runtime_dlls() -> List[Path]:
    roots = [
        Path(sys.prefix) / "Lib" / "site-packages" / "nvidia",
        Path(os.environ.get("CUDA_PATH", "")) / "bin",
    ]
    dlls = []
    for root in roots:
        if root.is_dir():
            dlls.extend(root.rglob("cublas*.dll"))
    unique = {path.name.lower(): path for path in dlls}
    return list(unique.values())


def _configure_runtime_backend() -> tuple[str, Path]:
    package_spec = importlib.util.find_spec("llama_cpp")
    if package_spec is None or package_spec.origin is None:
        raise RuntimeError("llama_cpp Python package is unavailable.")
    package_lib = Path(package_spec.origin).parent / "lib"

    candidates = {
        backend: BACKEND_ROOT / backend
        for backend in ("cuda", "vulkan", "cpu")
    }
    if not IS_FROZEN or not any(path.is_dir() for path in candidates.values()):
        candidates = {"cuda": package_lib, "vulkan": package_lib, "cpu": package_lib}

    plugins = {
        "cuda": "ggml-cuda.dll",
        "vulkan": "ggml-vulkan.dll",
        "cpu": "ggml-cpu.dll",
    }
    available = {
        name: directory.is_dir() and (directory / plugins[name]).is_file()
        for name, directory in candidates.items()
    }
    requested = os.environ.get("GHOST_BACKEND", "auto").lower()
    if requested not in {"auto", "cuda", "vulkan", "cpu"}:
        raise RuntimeError("GHOST_BACKEND must be auto, cuda, vulkan, or cpu.")

    if requested == "auto":
        if available["cuda"] and _probe_nvidia_runtime():
            selected = "cuda"
        elif available["vulkan"] and _probe_vulkan_runtime():
            selected = "vulkan"
        else:
            selected = "cpu"
    else:
        selected = requested
        if not available[selected]:
            raise RuntimeError(f"Requested {selected} backend library is not installed.")
        if selected == "cuda" and not _probe_nvidia_runtime():
            raise RuntimeError("CUDA backend was requested, but nvidia-smi found no CUDA device.")
        if selected == "vulkan" and not _probe_vulkan_runtime():
            raise RuntimeError("Vulkan backend was requested, but Vulkan SDK/runtime probing is unavailable.")

    source = candidates[selected]
    if IS_FROZEN:
        runtime_lib = RESOURCE_DIR / "llama_cpp" / "lib"
    else:
        runtime_lib = Path(tempfile.gettempdir()) / "GHoSt-Terminal" / "backends" / selected
    runtime_lib.mkdir(parents=True, exist_ok=True)
    for existing in runtime_lib.glob("*.dll"):
        existing.unlink()

    dlls = list(source.glob("*.dll"))
    if not IS_FROZEN and selected in {"cpu", "cuda"}:
        dlls.extend(_cuda_runtime_dlls())
    required = {"llama.dll", "ggml.dll", "ggml-base.dll", plugins[selected]}
    names = {item.name for item in dlls}
    missing = required - names
    if selected in {"cpu", "cuda"} and (source / "ggml-cuda.dll").is_file():
        missing_cuda = {"ggml-cuda.dll"} - names
        if missing_cuda:
            missing |= missing_cuda
        import pefile
        cuda_imports = {
            entry.dll.decode(errors="replace").lower()
            for entry in pefile.PE(str(source / "ggml-cuda.dll")).DIRECTORY_ENTRY_IMPORT
            if entry.dll.decode(errors="replace").lower().startswith("cublas")
        }
        present = {item.name.lower() for item in dlls}
        missing |= cuda_imports - present
    if missing:
        raise RuntimeError(f"{selected} backend is missing required DLLs: {sorted(missing)}")
    for item in dlls:
        shutil.copy2(item, runtime_lib / item.name)

    if os.name == "nt":
        _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(runtime_lib)))
        os.environ["PATH"] = str(runtime_lib) + os.pathsep + os.environ.get("PATH", "")
    os.environ["GGML_BACKEND_PATH"] = str(runtime_lib)
    return selected, runtime_lib


BACKEND_NAME, RUNTIME_LLAMA_LIB_DIR = _configure_runtime_backend()

from llama_cpp import Llama, llama_cpp
try:
    from llama_cpp.llama_chat_format import MTMDChatHandler
except Exception:
    MTMDChatHandler = None

if MTMDChatHandler is not None:
    class _GHoStMTMDChatHandler(MTMDChatHandler):  # type: ignore[misc]
        """MTMDChatHandler subclass that forwards Jinja enable_thinking toggles."""

        def __init__(self, *args, enable_thinking: Optional[bool] = False, **kwargs):
            super().__init__(*args, **kwargs)
            self.enable_thinking = enable_thinking

        def __call__(self, *args, **kwargs):
            if self.enable_thinking is not None:
                kwargs.setdefault("enable_thinking", self.enable_thinking)
            return super().__call__(*args, **kwargs)
else:
    _GHoStMTMDChatHandler = None  # type: ignore[assignment]

from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

# =====================================================================
# CONFIGURATION
# =====================================================================

def _find_available_port(preferred: int = 5555) -> int:
    """Honor GHOST_API_PORT, otherwise take the first free loopback port from 5555."""
    if "GHOST_API_PORT" in os.environ:
        return int(os.environ["GHOST_API_PORT"])
    for candidate in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.2)
            if probe.connect_ex(("127.0.0.1", candidate)) == 0:
                continue
        return candidate
    return preferred


def _reserve_server_socket(host: str, preferred: int = 5555) -> tuple[int, socket.socket]:
    """Bind once so another process cannot claim the chosen port before startup."""
    explicit = os.environ.get("GHOST_API_PORT")
    ports = [int(explicit)] if explicit is not None else range(preferred, preferred + 20)
    last_error = None
    for port in ports:
        if not 1 <= port <= 65535:
            raise ValueError("GHOST_API_PORT must be between 1 and 65535.")
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if os.name == "nt":
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            listener.bind((host, port))
            listener.listen(2048)
            return port, listener
        except OSError as exc:
            listener.close()
            last_error = exc
    raise OSError(f"Could not bind GHoSt Terminal to {host}: {last_error}") from last_error


HOST              = "127.0.0.1"
if __name__ == "__main__":
    PORT, SERVER_SOCKET = _reserve_server_socket(HOST)
else:
    PORT, SERVER_SOCKET = _find_available_port(5555), None
MODEL_DIR = APP_DIR / "ghost_models"
PIPER_MODEL_DIR = APP_DIR / "piper_models"
BUNDLED_STT_DIR = (APP_DIR / "stt_model") if (APP_DIR / "stt_model").is_dir() else (RESOURCE_DIR / "stt_model")
SETTINGS_PATH = APP_DIR / "ghost_terminal_settings.json"
HTML_PATH = RESOURCE_DIR / "ghost_terminal.html"
ASSET_DIR = RESOURCE_DIR / "assets"
LOG_PATH = APP_DIR / "ghost_terminal.log"
DEFAULT_N_CTX = 8192
MIN_N_CTX = 512
MAX_N_CTX = 262144
MAX_UI_MAX_TOKENS = 32768
GIB = 1024 ** 3
GPU_SAFETY_RESERVE_BYTES = 768 * 1024 ** 2
GPU_MAX_UTILIZATION = 0.95
N_THREADS         = os.cpu_count() or 8
FLASH_ATTN        = True      # Flash Attention 2 if supported by GGUF
N_BATCH           = 512

DRY_DEFAULT_BASE = 1.75
DRY_DEFAULT_ALLOWED_LENGTH = 2
DRY_DEFAULT_PENALTY_LAST_N = 1024
DRY_DEFAULT_SEQUENCE_BREAKERS = ["\n", ":", '"', "*"]

DEFAULT_SETTINGS = {
    "model": "Qwen3-14B-Q5_K_M.gguf",
    "mmproj_model": "auto",
    "chat_format": "auto",
    "system_prompt": "",
    "tts_voice": "silas",
    "mic_device": "auto",
    "flash_attn": True,
    "kv_cache_type_k": "auto",
    "kv_cache_type_v": "auto",
    "offload_kqv": None,
    "download_dir": "",
    "show_reasoning": False,
    "ui_theme": "ghost-cyan",
    "ui_icon_style": "auto",
    "web_enabled": False,
    "web_provider": "auto",
    "web_searxng_url": "",
    "web_api_key": "",
    "web_search_mode": "smart",
    "web_cite_sources": True,
    "temperature": 0.7,
    "top_p": 0.95,
    "min_p": 0.05,
    "top_k": 40,
    "repeat_penalty": 1.0,
    "presence_penalty": 0.0,
    "dry_multiplier": 0.0,
    "dry_base": 1.75,
    "dry_allowed_length": 2,
    "dry_penalty_last_n": 1024,
    "xtc_probability": 0.0,
    "xtc_threshold": 0.1,
    "mirostat_mode": 0,
    "mirostat_tau": 5.0,
    "mirostat_eta": 0.1,
    "seed": None,
    "max_tokens": 512,
    "stop_sequences": "",
    "n_ctx": DEFAULT_N_CTX,
}

# =====================================================================
# LOGGING — [GHoSt-Engine] prefix, no external handlers
# =====================================================================

log_handlers = [logging.FileHandler(LOG_PATH, encoding="utf-8")]
if sys.stdout is not None:
    log_handlers.append(logging.StreamHandler(sys.stdout))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [GHoSt-Terminal] %(levelname)s :: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=log_handlers,
)
log = logging.getLogger("ghost")

# =====================================================================
# GHoSt TERMINAL ASCII BANNER
# =====================================================================

GHOST_BANNER = r"""
   ____ _   _       ____  _   
  / ___| | | | ___ / ___|| |_ 
 | |  _| |_| |/ _ \\___ \| __|
 | |_| |  _  | (_) |___) | |_ 
  \____|_| |_|\___/|____/ \__|

     GHoSt Terminal // GPU HOSTED STATIC TERMINAL
     Local. Offline. Yours.
=========================================================
"""

GHOST_ANSI_BANNER = "\n".join([
    "",
    "\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;34;232;242;48;2;0;0;0m▄▄\033[0;38;2;0;148;186;48;2;0;0;0m▄▄\033[0;38;2;34;232;242;48;2;0;0;0m▄\033[0;38;2;0;148;186;48;2;0;0;0m▄▄▄\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;34;232;242;48;2;0;0;0m▄▄\033[0;38;2;0;148;186;48;2;0;0;0m▄\033[0;38;2;34;232;242;48;2;0;0;0m▄\033[0;38;2;0;148;186;48;2;0;0;0m▄▄▄ ▄▄▄▄▄\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;34;232;242;48;2;0;0;0m▄\033[0;38;2;0;148;186;48;2;0;0;0m▄\033[0;38;2;34;232;242;48;2;0;0;0m▄\033[0;38;2;0;148;186;48;2;0;0;0m▄     \033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;34;232;242;48;2;0;0;0m▄▄\033[0;38;2;0;148;186;48;2;0;0;0m▄\033[0;38;2;34;232;242;48;2;0;0;0m▄\033[0;38;2;0;148;186;48;2;0;0;0m▄▄▄\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;34;232;242;48;2;0;0;0m▄▄▄▄▄\033[0;38;2;0;148;186;48;2;0;0;0m▄\033[0;38;2;34;232;242;48;2;0;0;0m▄\033[0;38;2;0;148;186;48;2;0;0;0m▄▄▄▄▄▄\033[48;2;0;0;0m  \033[48;2;0;0;0m      \033[38;2;0;0;0;48;2;0;51;61m▀\033[38;2;0;0;0;48;2;22;148;168m▀\033[38;2;0;74;88;48;2;132;214;227m▀\033[38;2;3;130;148;48;2;206;241;246m▀\033[38;2;26;159;178;48;2;236;249;251m▀\033[38;2;27;160;179;48;2;236;251;252m▀\033[38;2;5;136;155;48;2;207;242;246m▀\033[38;2;0;85;98;48;2;136;220;231m▀\033[38;2;0;0;0;48;2;27;163;182m▀\033[38;2;0;0;0;48;2;0;62;72m▀\033[48;2;0;0;0m      \033[0m",
    "\033[0;38;2;0;148;186;48;2;0;0;0m  \033[0;38;2;34;232;242;48;2;0;0;0m▄▀▀\033[0;38;2;0;148;186;48;2;0;0;0m       ▓\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;34;232;242;48;2;0;0;0m█\033[0;38;2;0;148;186;48;2;0;0;0m     █\033[0;38;2;85;85;85;48;2;0;0;0m░\033[0;38;2;0;148;186;48;2;0;0;0m    █\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m  \033[0;38;2;34;232;242;48;2;0;0;0m▄▀▀\033[0;38;2;0;148;186;48;2;0;0;0m    ▀▀▄  \033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m  \033[0;38;2;34;232;242;48;2;0;0;0m▄▀▀\033[0;38;2;0;148;186;48;2;0;0;0m      ▓\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;34;232;242;48;2;0;0;0m█\033[0;38;2;0;148;186;48;2;0;0;0m           █\033[48;2;0;0;0m  \033[48;2;0;0;0m     \033[38;2;0;54;65;48;2;34;142;164m▀\033[38;2;59;175;195;48;2;238;246;248m▀\033[38;2;232;247;249;48;2;253;253;253m▀\033[38;2;252;252;252;48;2;255;255;255m▀\033[38;2;253;253;253;48;2;255;255;255m▀\033[38;2;254;254;254;48;2;255;255;255m▀\033[38;2;254;254;254;48;2;255;254;255m▀\033[38;2;254;254;254;48;2;254;254;255m▀\033[38;2;252;252;252;48;2;255;255;255m▀\033[38;2;232;246;248;48;2;253;253;253m▀\033[38;2;63;191;210;48;2;242;250;251m▀\033[38;2;0;61;71;48;2;35;159;180m▀\033[38;2;0;0;0;48;2;0;21;26m▀\033[48;2;0;0;0m    \033[0m",
    "\033[0;38;2;0;148;186;48;2;0;0;0m \033[0;38;2;34;232;242;48;2;0;0;0m█\033[0;38;2;0;148;186;48;2;0;0;0m          ▒\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;34;232;242;48;2;0;0;0m█\033[0;38;2;0;148;186;48;2;0;0;0m     █\033[0;38;2;85;85;85;48;2;0;0;0m▒\033[0;38;2;0;148;186;48;2;0;0;0m    █\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m \033[0;38;2;34;232;242;48;2;0;148;186m▒\033[0;38;2;0;148;186;48;2;0;0;0m          █ \033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m \033[0;38;2;34;232;242;48;2;0;0;0m█\033[0;38;2;0;148;186;48;2;0;0;0m         ▒\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;34;232;242;48;2;0;0;0m█\033[0;38;2;0;148;186;48;2;0;0;0m           █\033[48;2;0;0;0m  \033[38;2;0;0;0;48;2;0;40;53m▀\033[38;2;0;22;31;48;2;107;159;173m▀\033[38;2;0;27;36;48;2;104;159;172m▀\033[38;2;0;0;0;48;2;41;109;127m▀\033[38;2;0;61;77;48;2;16;118;140m▀\033[38;2;159;212;223;48;2;223;240;243m▀\033[38;2;251;251;251;48;2;254;251;255m▀\033[38;2;247;254;255;48;2;203;216;218m▀\033[38;2;193;203;206;48;2;97;123;131m▀\033[38;2;141;159;165;48;2;5;51;67m▀\033[38;2;247;246;248;48;2;116;141;149m▀\033[38;2;254;253;254;48;2;255;255;255m▀\033[38;2;254;254;254;48;2;198;208;211m▀\033[38;2;175;188;191;48;2;80;112;121m▀\033[38;2;121;150;158;48;2;0;51;69m▀\033[38;2;249;249;249;48;2;135;167;175m▀\033[38;2;170;225;233;48;2;254;251;254m▀\033[38;2;0;92;110;48;2;9;134;158m▀\033[38;2;0;57;72;48;2;127;190;204m▀\033[38;2;36;126;146;48;2;230;241;243m▀\033[38;2;56;131;150;48;2;221;242;244m▀\033[38;2;0;43;54;48;2;22;96;115m▀\033[0m",
    "\033[0;38;2;0;148;186;48;2;0;0;0m▐\033[0;38;2;34;232;242;48;2;0;0;0m▌\033[0;38;2;0;148;186;48;2;0;0;0m          ░\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m█     \033[0;38;2;85;85;85;48;2;0;148;186m░\033[0;38;2;85;85;85;48;2;0;0;0m░\033[0;38;2;0;148;186;48;2;0;0;0m    █\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;34;232;242;48;2;0;148;186m░\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;34;232;242;48;2;0;0;0m▄\033[0;38;2;0;148;186;48;2;0;0;0m     ▐▌\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;34;232;242;48;2;0;0;0m▐▌\033[0;38;2;0;148;186;48;2;0;0;0m         ░\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;34;232;242;48;2;0;0;0m▀▀▀\033[0;38;2;34;232;242;48;2;0;148;186m▓\033[0;38;2;0;148;186;48;2;0;0;0m     █▀▀▀\033[48;2;0;0;0m  \033[38;2;18;79;98;48;2;9;61;78m▀\033[38;2;217;240;243;48;2;163;211;221m▀\033[38;2;250;250;250;48;2;222;251;253m▀\033[38;2;180;206;212;48;2;191;212;217m▀\033[38;2;39;127;147;48;2;50;122;141m▀\033[38;2;248;255;255;48;2;218;238;241m▀\033[38;2;246;255;255;48;2;238;253;255m▀\033[38;2;185;204;208;48;2;234;249;251m▀\033[38;2;43;104;120;48;2;255;255;255m▀\033[38;2;62;131;149;48;2;255;255;255m▀\033[38;2;93;133;145;48;2;238;248;249m▀\033[38;2;255;255;255;48;2;255;254;255m▀\033[38;2;194;207;211;48;2;255;251;255m▀\033[38;2;52;112;127;48;2;255;255;255m▀\033[38;2;86;148;164;48;2;255;255;255m▀\033[38;2;125;171;181;48;2;233;251;253m▀\033[38;2;255;255;255;48;2;255;254;255m▀\033[38;2;39;136;156;48;2;89;157;172m▀\033[38;2;145;190;199;48;2;176;210;216m▀\033[38;2;253;253;253;48;2;213;250;252m▀\033[38;2;188;232;238;48;2;135;197;210m▀\033[38;2;28;93;110;48;2;1;51;67m▀\033[0m",
    "\033[0;38;2;34;232;242;48;2;0;148;186m░\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;34;232;242;48;2;0;0;0m▄▄▄\033[0;38;2;0;148;186;48;2;0;0;0m▄\033[0;38;2;34;232;242;48;2;0;0;0m▄\033[0;38;2;0;148;186;48;2;0;0;0m▄▄\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;148;186m░\033[0;38;2;0;148;186;48;2;0;0;0m           █\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;148;186m░\033[0;38;2;0;148;186;48;2;0;0;0m     █\033[0;38;2;85;85;85;48;2;0;0;0m▓\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;148;186m▒\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m ▀▄▄   \033[0;38;2;85;85;85;48;2;0;0;0m▀▄▀▀▀\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m   \033[0;38;2;34;232;242;48;2;0;148;186m░\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;148;186m░\033[0;38;2;0;148;186;48;2;0;0;0m   \033[48;2;0;0;0m  \033[38;2;0;22;33;48;2;0;0;0m▀\033[38;2;101;162;177;48;2;23;76;94m▀\033[38;2;177;240;252;48;2;160;225;238m▀\033[38;2;234;251;255;48;2;166;235;253m▀\033[38;2;188;216;222;48;2;223;250;255m▀\033[38;2;139;189;201;48;2;226;251;255m▀\033[38;2;232;250;253;48;2;219;246;252m▀\033[38;2;248;254;255;48;2;247;255;255m▀\033[38;2;152;171;177;48;2;126;153;161m▀\033[38;2;177;193;197;48;2;0;22;38m▀\033[38;2;242;242;241;48;2;38;91;106m▀\033[38;2;251;246;250;48;2;46;90;104m▀\033[38;2;244;241;243;48;2;40;87;101m▀\033[38;2;190;205;208;48;2;0;25;42m▀\033[38;2;104;131;140;48;2;71;104;115m▀\033[38;2;224;244;248;48;2;233;252;254m▀\033[38;2;255;250;255;48;2;237;254;255m▀\033[38;2;114;165;177;48;2;113;162;174m▀\033[38;2;129;195;210;48;2;88;187;211m▀\033[38;2;184;243;252;48;2;134;206;220m▀\033[38;2;65;134;151;48;2;0;46;62m▀\033[38;2;0;12;19;48;2;0;0;0m▀\033[0m",
    "\033[0;38;2;0;148;186;48;2;0;0;0m█     \033[0;38;2;34;232;242;48;2;0;148;186m░\033[0;38;2;0;148;186;48;2;0;0;0m     ░\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;148;186m▒\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;148;186m░\033[0;38;2;85;85;85;48;2;0;0;0m░\033[0;38;2;0;148;186;48;2;0;0;0m    \033[0;38;2;85;85;85;48;2;0;148;186m░\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;148;186m▒\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;0;0m▓░\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;148;186m▓\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;34;232;242;48;2;0;0;0m▄▄▄\033[0;38;2;0;148;186;48;2;0;0;0m ▀▄   \033[0;38;2;85;85;85;48;2;0;0;0m▀▄\033[0;38;2;0;148;186;48;2;0;0;0m \033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m   \033[0;38;2;85;85;85;48;2;0;148;186m░\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;148;186m▒\033[0;38;2;0;148;186;48;2;0;0;0m   \033[48;2;0;0;0m  \033[48;2;0;0;0m \033[38;2;0;13;22;48;2;0;0;0m▀\033[38;2;57;121;139;48;2;0;20;32m▀\033[38;2;157;235;250;48;2;50;118;136m▀\033[38;2;150;230;252;48;2;150;226;238m▀\033[38;2;195;241;253;48;2;167;234;252m▀\033[38;2;214;247;255;48;2;206;244;254m▀\033[38;2;223;247;253;48;2;209;244;254m▀\033[38;2;245;255;255;48;2;217;248;255m▀\033[38;2;101;120;129;48;2;230;240;245m▀\033[38;2;190;43;121;48;2;143;58;103m▀\033[38;2;216;67;146;48;2;255;96;181m▀\033[38;2;210;61;140;48;2;234;84;164m▀\033[38;2;51;101;112;48;2;95;145;152m▀\033[38;2;218;234;238;48;2;228;251;255m▀\033[38;2;211;247;254;48;2;189;238;251m▀\033[38;2;226;252;255;48;2;206;248;253m▀\033[38;2;115;167;179;48;2;111;169;183m▀\033[38;2;71;150;168;48;2;0;50;72m▀\033[38;2;23;83;100;48;2;0;0;0m▀  \033[0m",
    "\033[0;38;2;0;148;186;48;2;0;0;0m▐▌    \033[0;38;2;85;85;85;48;2;0;148;186m▒\033[0;38;2;0;148;186;48;2;0;0;0m     ▓\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;148;186m▓\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;148;186m▒\033[0;38;2;85;85;85;48;2;0;0;0m▒\033[0;38;2;0;148;186;48;2;0;0;0m    \033[0;38;2;85;85;85;48;2;0;148;186m▒\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;148;186m▓\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;0;0m▒\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;0;0m▐▌\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;34;232;242;48;2;0;148;186m░\033[0;38;2;0;148;186;48;2;0;0;0m         \033[0;38;2;85;85;85;48;2;0;0;0m▐▌\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m   \033[0;38;2;85;85;85;48;2;0;148;186m▒\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;148;186m▓\033[0;38;2;0;148;186;48;2;0;0;0m   \033[48;2;0;0;0m  \033[48;2;0;0;0m  \033[38;2;0;0;0;48;2;0;6;10m▀\033[38;2;0;61;81;48;2;64;131;147m▀\033[38;2;151;224;233;48;2;160;240;253m▀\033[38;2;155;234;253;48;2;135;225;252m▀\033[38;2;195;241;253;48;2;187;239;253m▀\033[38;2;195;243;255;48;2;171;237;255m▀\033[38;2;197;240;253;48;2;186;240;255m▀\033[38;2;214;248;255;48;2;189;240;254m▀\033[38;2;163;187;194;48;2;203;246;255m▀\033[38;2;72;141;146;48;2;200;234;246m▀\033[38;2;81;141;146;48;2;198;237;249m▀\033[38;2;172;203;211;48;2;193;244;255m▀\033[38;2;203;246;254;48;2;180;240;255m▀\033[38;2;178;236;251;48;2;163;235;252m▀\033[38;2;188;245;252;48;2;170;244;254m▀\033[38;2;91;153;169;48;2;62;126;143m▀\033[38;2;0;8;14;48;2;0;4;6m▀\033[48;2;0;0;0m   \033[0m",
    "\033[0;38;2;0;148;186;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;148;186m▓\033[0;38;2;0;148;186;48;2;0;0;0m    \033[0;38;2;85;85;85;48;2;0;148;186m▓\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;148;186m▒\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;0;0m█\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;148;186m▓\033[0;38;2;85;85;85;48;2;0;0;0m░\033[0;38;2;0;148;186;48;2;0;0;0m    \033[0;38;2;85;85;85;48;2;0;148;186m▓\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;148;186m▓\033[0;38;2;0;148;186;48;2;0;0;0m          \033[0;38;2;85;85;85;48;2;0;0;0m█\033[0;38;2;0;148;186;48;2;0;0;0m \033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;148;186m▒\033[0;38;2;0;148;186;48;2;0;0;0m         \033[0;38;2;85;85;85;48;2;0;0;0m█\033[0;38;2;0;148;186;48;2;0;0;0m \033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m   \033[0;38;2;85;85;85;48;2;0;148;186m▓\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;0;0m█\033[0;38;2;0;148;186;48;2;0;0;0m   \033[48;2;0;0;0m  \033[38;2;0;0;0;48;2;5;44;60m▀\033[38;2;0;2;3;48;2;42;105;123m▀\033[38;2;11;67;86;48;2;154;211;222m▀\033[38;2;164;221;229;48;2;128;220;252m▀\033[38;2;122;223;253;48;2;96;210;250m▀\033[38;2;158;229;250;48;2;109;215;252m▀\033[38;2;149;228;253;48;2;106;213;253m▀\033[38;2;152;231;255;48;2;130;222;255m▀\033[38;2;166;234;255;48;2;146;227;255m▀\033[38;2;174;236;255;48;2;152;229;255m▀\033[38;2;171;235;253;48;2;156;230;255m▀\033[38;2;173;238;255;48;2;149;227;253m▀\033[38;2;173;238;255;48;2;125;219;252m▀\033[38;2;168;234;253;48;2;119;217;253m▀\033[38;2;169;237;255;48;2;138;224;253m▀\033[38;2;145;230;252;48;2;119;224;252m▀\033[38;2;149;239;251;48;2;122;215;227m▀\033[38;2;29;91;109;48;2;3;48;66m▀\033[48;2;0;0;0m    \033[0m",
    "\033[0;38;2;0;148;186;48;2;0;0;0m  \033[0;38;2;85;85;85;48;2;0;0;0m▀▄▄\033[0;38;2;0;148;186;48;2;0;0;0m       \033[0;38;2;85;85;85;48;2;0;148;186m▓\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;0;0m█\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;0;0m█\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;0;0m█\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m  \033[0;38;2;85;85;85;48;2;0;0;0m▀▄▄\033[0;38;2;0;148;186;48;2;0;0;0m    \033[0;38;2;85;85;85;48;2;0;0;0m▄▄▀\033[0;38;2;0;148;186;48;2;0;0;0m  \033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;148;186m▓\033[0;38;2;0;148;186;48;2;0;0;0m      \033[0;38;2;85;85;85;48;2;0;0;0m▄▄▀\033[0;38;2;0;148;186;48;2;0;0;0m  \033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m   \033[0;38;2;85;85;85;48;2;0;0;0m█\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;0;0m█\033[0;38;2;0;148;186;48;2;0;0;0m   \033[48;2;0;0;0m  \033[38;2;1;50;71;48;2;0;0;0m▀\033[38;2;99;191;203;48;2;0;49;66m▀\033[38;2;141;247;253;48;2;30;118;138m▀\033[38;2;98;225;253;48;2;61;149;164m▀\033[38;2;122;234;255;48;2;53;129;146m▀\033[38;2;130;230;250;48;2;28;90;112m▀\033[38;2;125;232;254;48;2;81;168;181m▀\033[38;2;99;212;253;48;2;119;237;253m▀\033[38;2;124;219;254;48;2;82;209;254m▀\033[38;2;135;223;254;48;2;91;213;254m▀\033[38;2;118;216;252;48;2;116;229;252m▀\033[38;2;119;223;253;48;2;129;216;226m▀\033[38;2;128;235;254;48;2;39;111;131m▀\033[38;2;119;235;254;48;2;43;132;150m▀\033[38;2;84;209;249;48;2;125;248;253m▀\033[38;2;120;233;251;48;2;107;222;233m▀\033[38;2;69;155;170;48;2;6;63;83m▀\033[38;2;0;12;21;48;2;0;0;0m▀    \033[0m",
    "\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;0;0m▀▀▀▀▀▀▀▀\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;0;0m▀▀▀▀▀\033[0;38;2;0;148;186;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;0;0m▀▀▀▀▀▀▀\033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;85;85;85;48;2;0;0;0m▀▀▀▀\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;85;85;85;48;2;0;0;0m▀▀▀▀▀▀▀\033[0;38;2;0;148;186;48;2;0;0;0m     \033[0;38;2;170;170;170;48;2;0;0;0m \033[0;38;2;0;148;186;48;2;0;0;0m   \033[0;38;2;85;85;85;48;2;0;0;0m▀▀▀▀▀▀▀\033[0;38;2;0;148;186;48;2;0;0;0m   \033[48;2;0;0;0m  \033[48;2;0;0;0m   \033[38;2;0;9;16;48;2;0;0;0m▀\033[38;2;0;6;10;48;2;0;0;0m▀ \033[38;2;0;47;68;48;2;0;0;0m▀\033[38;2;86;193;207;48;2;0;49;68m▀\033[38;2;108;233;249;48;2;27;98;117m▀\033[38;2;111;224;239;48;2;17;77;95m▀\033[38;2;86;171;184;48;2;0;23;37m▀\033[38;2;5;62;83;48;2;0;0;0m▀\033[38;2;0;5;8;48;2;0;0;0m▀\033[38;2;0;26;39;48;2;0;0;0m▀\033[38;2;45;135;153;48;2;0;8;13m▀\033[38;2;21;93;113;48;2;0;0;0m▀\033[38;2;0;10;16;48;2;0;0;0m▀     \033[0m",
    "",
    "\033[38;2;34;232;242m    GHoSt \033[38;2;88;178;255mTerminal\033[38;2;170;170;170m // GPU HOSTED STATIC TERMINAL\033[0m",
    "\033[38;2;143;176;188m    Local. Offline. Yours.\033[0m",
    "\033[38;2;0;148;186m=============================================================================================\033[0m",
    "",
])


def _enable_windows_ansi_console(stream: Any = None) -> bool:
    """Enable Windows VT100 sequences and UTF-8 encoding on interactive TTY streams."""
    out = sys.stdout if stream is None else stream
    if out is None or not bool(getattr(out, "isatty", lambda: False)()):
        return False
    if os.name == "nt" and out is sys.stdout and hasattr(out, "fileno"):
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_uint32()
            if handle and kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
            if hasattr(out, "reconfigure"):
                out.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    return True


def _select_startup_banner(stream: Any = None) -> str:
    """Choose the TrueColor ANSI banner for capable TTY terminals, else plain ASCII fallback."""
    out = sys.stdout if stream is None else stream
    if out is None or not _enable_windows_ansi_console(out):
        return GHOST_BANNER
    enc = getattr(out, "encoding", None) or "utf-8"
    try:
        GHOST_ANSI_BANNER.encode(enc)
        return GHOST_ANSI_BANNER
    except (UnicodeEncodeError, LookupError):
        return GHOST_BANNER

# =====================================================================
# RUNTIME STATE — one model at a time, hard flush between loads
# =====================================================================

class EngineState:
    def __init__(self):
        self.llm: Optional[Llama] = None
        self.loaded_model: Optional[str] = None
        self.loaded_at: Optional[float] = None
        self.load_seconds: Optional[float] = None
        self.loaded_gpu_layers: Optional[int] = None
        self.loaded_context_size: Optional[int] = None
        self.loaded_kv_cache_type: Optional[str] = None
        self.loaded_kv_cache_type_k: Optional[str] = None
        self.loaded_kv_cache_type_v: Optional[str] = None
        self.loaded_offload_kqv: Optional[bool] = None
        self.loaded_chat_format: Optional[str] = None
        self.loaded_flash_attn: Optional[bool] = None
        self.loaded_mmproj: Optional[str] = None
        self.loaded_vision_capable: bool = False
        self.loaded_vram_bytes: int = 0
        self.prompt_opens_think: bool = False
        self._think_handlers: Dict[bool, Any] = {}
        self.active_sampler_config: Optional[Dict[str, Any]] = None
        self.last_turn_meta: Dict[str, Any] = {}
        self.locked = False  # coarse serialization guard
        self.busy = False
        self.streaming = False
        self.generation_id = 0
        self.abort_event = threading.Event()
        self._lease = threading.Lock()
        self._operation_lock = threading.Lock()

    def begin_operation(self) -> bool:
        """Atomically reserve the model for a load, unload, or reset operation."""
        if not self._operation_lock.acquire(blocking=False):
            return False

        with self._lease:
            if self.busy:
                self._operation_lock.release()
                return False
            self.locked = True

        return True

    def end_operation(self) -> None:
        """Release the model-operation reservation."""
        with self._lease:
            self.locked = False
        self._operation_lock.release()

    def begin_generation(self, streaming: bool) -> int:
        with self._lease:
            if self.locked:
                raise HTTPException(status_code=409, detail="Model change in progress.")
            if self.busy:
                raise HTTPException(status_code=409, detail="A generation is already in progress.")
            if self.llm is None:
                raise HTTPException(status_code=409, detail="No model resident. Open CONFIG and click MOUNT first.")
            self.busy = True
            self.streaming = streaming
            self.abort_event.clear()
            self.generation_id += 1
            return self.generation_id

    def end_generation(self, generation_id: Optional[int] = None) -> None:
        with self._lease:
            if generation_id is not None and generation_id != self.generation_id:
                return
            self.busy = False
            self.streaming = False
            self.abort_event.clear()

    def request_abort(self) -> bool:
        with self._lease:
            if not self.busy:
                return False
            self.abort_event.set()
            return True

    @property
    def abort_requested(self) -> bool:
        return self.abort_event.is_set()


class ModelDownloadState:
    def __init__(self):
        self.running = False
        self.stage = "Idle"
        self.repo_id = ""
        self.filename = ""
        self.mmproj_filename = ""
        self.target_dir = ""
        self.downloaded_bytes = 0
        self.total_bytes = 0
        self.progress_pct = 0.0
        self.speed_mbps = 0.0
        self.error: Optional[str] = None
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "running": self.running,
                "stage": self.stage,
                "repo_id": self.repo_id,
                "filename": self.filename,
                "mmproj_filename": self.mmproj_filename,
                "target_dir": self.target_dir,
                "downloaded_bytes": self.downloaded_bytes,
                "total_bytes": self.total_bytes,
                "progress_pct": round(self.progress_pct, 1),
                "speed_mbps": round(self.speed_mbps, 2),
                "error": self.error,
            }


STATE = EngineState()
MODEL_DOWNLOAD_STATE = ModelDownloadState()
_EXTERNAL_MOUNTED_FILES: Dict[str, Path] = {}

# =====================================================================
# READ ALOUD AND REASONING NORMALIZATION
# =====================================================================

_PIPER_VOICES: Dict[str, Any] = {}
_PIPER_LOCK = threading.Lock()

DEFAULT_VOICE_URLS = {
    "silas": {
        "onnx": "https://huggingface.co/rhasspy/piper-voices/resolve/e7229f7d33/en/en_US/john/medium/en_US-john-medium.onnx",
        "json": "https://huggingface.co/rhasspy/piper-voices/resolve/e7229f7d33/en/en_US/john/medium/en_US-john-medium.onnx.json",
    },
    "kara": {
        "onnx": "https://huggingface.co/rhasspy/piper-voices/resolve/e7229f7d33/en/en_US/kristin/medium/en_US-kristin-medium.onnx",
        "json": "https://huggingface.co/rhasspy/piper-voices/resolve/e7229f7d33/en/en_US/kristin/medium/en_US-kristin-medium.onnx.json",
    },
}

_HARMONY_OPEN_RE = re.compile(
    r"(?:<\|start\|>[a-z0-9_:-]*)?<\|channel\|>(analysis|commentary)(?:<\|constrain\|>[^\s<]+)?(?:<\|message\|>)?",
    re.IGNORECASE,
)
_HARMONY_FINAL_RE = re.compile(
    r"(?:<\|end\|>)?(?:<\|start\|>[a-z0-9_:-]*)?<\|channel\|>final(?:<\|message\|>)?",
    re.IGNORECASE,
)
_HARMONY_CLOSE_RE = re.compile(r"<\|end\|>|<\|return\|>|<\|start\|>[a-z0-9_:-]*|<\|message\|>", re.IGNORECASE)


def _normalize_reasoning_tags(text: str) -> str:
    """Normalize Harmony (<|channel|>), <thought>, and [THINK] markers into standard <think> blocks."""
    out = str(text or "")
    if not out:
        return ""
    out = re.sub(r"<thought>|\[THINK\]", "<think>", out, flags=re.IGNORECASE)
    out = re.sub(r"</thought>|\[/THINK\]", "</think>", out, flags=re.IGNORECASE)
    if "<|" in out:
        open_re = globals().get("_HARMONY_OPEN_RE") or re.compile(
            r"(?:<\|start\|>[a-z0-9_:-]*)?<\|channel\|>(analysis|commentary)(?:<\|constrain\|>[^\s<]+)?(?:<\|message\|>)?",
            re.IGNORECASE,
        )
        final_re = globals().get("_HARMONY_FINAL_RE") or re.compile(
            r"(?:<\|end\|>)?(?:<\|start\|>[a-z0-9_:-]*)?<\|channel\|>final(?:<\|message\|>)?",
            re.IGNORECASE,
        )
        close_re = globals().get("_HARMONY_CLOSE_RE") or re.compile(
            r"<\|end\|>|<\|return\|>|<\|start\|>[a-z0-9_:-]*|<\|message\|>",
            re.IGNORECASE,
        )
        out = open_re.sub("<think>", out)
        out = final_re.sub("</think>", out)
        out = close_re.sub("", out)
        parts = out.split("<think>")
        if len(parts) == 1:
            out = out.replace("</think>", "")
        else:
            rebuilt = [parts[0].replace("</think>", "")]
            for idx, seg in enumerate(parts[1:], start=1):
                if idx < len(parts) - 1 and "</think>" not in seg:
                    seg = seg + "</think>"
                rebuilt.append("<think>" + seg)
            out = "".join(rebuilt)
    return out


def _strip_reasoning_blocks(text: str) -> str:
    """Remove complete, pre-opened, or unclosed reasoning blocks across all model formats."""
    norm_fn = globals().get("_normalize_reasoning_tags")
    cleaned = norm_fn(str(text)) if callable(norm_fn) else str(text)
    if norm_fn is None:
        cleaned = re.sub(r"<thought>|\[THINK\]", "<think>", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"</thought>|\[/THINK\]", "</think>", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", cleaned, flags=re.IGNORECASE)
    if re.search(r"</think>", cleaned, flags=re.IGNORECASE):
        cleaned = re.sub(r"^[\s\S]*?</think>", "", cleaned, count=1, flags=re.IGNORECASE)
    return re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)


def _clean_text_for_speech(text: str) -> str:
    """Strip reasoning blocks, code blocks, and Markdown marks so Piper speaks naturally."""
    stripper = globals().get("_strip_reasoning_blocks") or globals().get("_strip_think_blocks")
    cleaned = stripper(text) if callable(stripper) else str(text)
    cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\*+", "", cleaned)
    cleaned = re.sub(r"(?m)^#+\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _strip_think_blocks(text: str) -> str:
    """Backward-compatible wrapper removing complete, pre-opened, and normalized reasoning spans."""
    if globals().get("_strip_reasoning_blocks") is not None:
        return _strip_reasoning_blocks(text)
    cleaned = re.sub(r"<thought>|\[THINK\]", "<think>", str(text), flags=re.IGNORECASE)
    cleaned = re.sub(r"</thought>|\[/THINK\]", "</think>", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", cleaned, flags=re.IGNORECASE)
    if re.search(r"</think>", cleaned, flags=re.IGNORECASE):
        cleaned = re.sub(r"^[\s\S]*?</think>", "", cleaned, count=1, flags=re.IGNORECASE)
    return re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)


def scan_piper_voices() -> List[Dict[str, str]]:
    voices: Dict[str, str] = {"silas": "Silas", "kara": "Kara"}
    for directory in (PIPER_MODEL_DIR, RESOURCE_DIR / "piper_models"):
        if directory.is_dir():
            for f in sorted(directory.glob("*.onnx")):
                vid = f.stem.lower()
                if vid not in voices:
                    voices[vid] = vid.capitalize()
    return [{"id": k, "label": v} for k, v in voices.items()]


def _resolve_piper_model_path(voice_name: str) -> Path:
    safe_voice = Path(voice_name.strip().lower()).stem
    for path in (PIPER_MODEL_DIR / f"{safe_voice}.onnx", RESOURCE_DIR / "piper_models" / f"{safe_voice}.onnx"):
        if path.is_file():
            return path

    if safe_voice in DEFAULT_VOICE_URLS:
        PIPER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        target_onnx = PIPER_MODEL_DIR / f"{safe_voice}.onnx"
        target_json = PIPER_MODEL_DIR / f"{safe_voice}.onnx.json"
        urls = DEFAULT_VOICE_URLS[safe_voice]
        log.info(f"Downloading Piper voice '{safe_voice}' from Hugging Face to {PIPER_MODEL_DIR} ...")
        partial_onnx = target_onnx.with_suffix(".onnx.part")
        try:
            urllib.request.urlretrieve(urls["json"], str(target_json))
            urllib.request.urlretrieve(urls["onnx"], str(partial_onnx))
            os.replace(partial_onnx, target_onnx)
        except Exception:
            for leftover in (partial_onnx, target_json):
                try:
                    leftover.unlink()
                except OSError:
                    pass
            raise
        return target_onnx

    raise FileNotFoundError(f"Piper voice model '{safe_voice}.onnx' not found in {PIPER_MODEL_DIR}")


def read_aloud(text: str, voice_name: str = "silas", play_locally: bool = True) -> bytes:
    """Synthesize speech with the local Piper engine and optionally play it on this machine."""
    cleaned_text = _clean_text_for_speech(text)
    if not cleaned_text:
        raise ValueError("No speakable text in message.")

    output_dir = Path(tempfile.gettempdir()) / "GHoSt-Terminal"
    output_dir.mkdir(parents=True, exist_ok=True)

    with _PIPER_LOCK:
        model_path = _resolve_piper_model_path(voice_name)
        wav_bytes: Optional[bytes] = None
        try:
            from piper import PiperVoice

            cache_key = str(model_path.resolve())
            voice = _PIPER_VOICES.get(cache_key)
            if voice is None:
                espeak_dir = RESOURCE_DIR / "piper" / "espeak-ng-data"
                if espeak_dir.is_dir():
                    voice = PiperVoice.load(model_path, espeak_data_dir=espeak_dir)
                else:
                    voice = PiperVoice.load(model_path)
                _PIPER_VOICES[cache_key] = voice

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wav_file:
                voice.synthesize_wav(cleaned_text, wav_file)
            wav_bytes = buf.getvalue()
        except Exception as exc:
            log.warning(f"In-process PiperVoice failed, trying piper CLI: {exc}")
            if not IS_FROZEN:
                with tempfile.NamedTemporaryFile(
                    prefix="speech-", suffix=".wav", dir=output_dir, delete=False
                ) as temp_audio:
                    output_audio = Path(temp_audio.name)
                try:
                    command = [sys.executable, "-m", "piper", "-m", str(model_path), "-f", str(output_audio)]
                    subprocess.run(
                        command,
                        input=cleaned_text,
                        text=True,
                        capture_output=True,
                        check=True,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    )
                    if output_audio.is_file():
                        wav_bytes = output_audio.read_bytes()
                finally:
                    output_audio.unlink(missing_ok=True)

        if not wav_bytes:
            raise RuntimeError("Piper did not produce audio output. Is piper-tts installed?")

        if play_locally:
            try:
                import sounddevice as sd
                import soundfile as sf

                sd.stop()
                data, fs = sf.read(io.BytesIO(wav_bytes), dtype="float32")
                sd.play(data, fs)
            except Exception as exc:
                log.warning(f"Local audio playback warning: {exc}")

        return wav_bytes


def stop_read_aloud() -> None:
    try:
        import sounddevice as sd

        sd.stop()
    except Exception:
        pass


# =====================================================================
# OFFLINE SPEECH-TO-TEXT (Whisper-Base.en int8 ONNX, 0 GB GPU VRAM)
# =====================================================================

_STT_ENGINE: Optional["_WhisperSTT"] = None
_STT_LOCK = threading.Lock()
_STT_REQUIRED_FILES = (
    ("onnx/encoder_model_int8.onnx", "encoder_model_int8.onnx"),
    ("onnx/decoder_model_merged_int8.onnx", "decoder_model_merged_int8.onnx"),
    ("tokenizer.json", "tokenizer.json"),
    ("config.json", "config.json"),
    ("generation_config.json", "generation_config.json"),
)


def _has_local_stt_files(base_dir: Path) -> bool:
    return base_dir.is_dir() and all((base_dir / local_name).is_file() for _, local_name in _STT_REQUIRED_FILES)


def _resolve_stt_model_dir() -> Path:
    for candidate in (APP_DIR / "stt_model", RESOURCE_DIR / "stt_model"):
        if _has_local_stt_files(candidate):
            return candidate

    target_dir = APP_DIR / "stt_model"
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        repo_id = "onnx-community/whisper-base.en"
        log.info(f"Downloading offline Whisper-Base.en ONNX speech recognition model ({repo_id})...")
        for remote_name, local_name in _STT_REQUIRED_FILES:
            cached = Path(hf_hub_download(repo_id=repo_id, filename=remote_name))
            shutil.copy2(cached, target_dir / local_name)
        return target_dir
    except Exception as exc:
        raise RuntimeError(
            f"Offline speech recognition model is not present in {target_dir} and could not be downloaded: {exc}"
        ) from exc


class _WhisperSTT:
    """Pure ONNX Runtime + tokenizers offline Speech-to-Text (Whisper-Base.en int8, CPU, 0 VRAM)."""

    SAMPLE_RATE = 16000
    CHUNK_SAMPLES = 16000 * 30

    def __init__(self, model_dir: Optional[Path] = None):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._np = np
        resolved = Path(model_dir) if model_dir is not None else _resolve_stt_model_dir()
        self.model_dir = resolved

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
        self.encoder = ort.InferenceSession(
            str(resolved / "encoder_model_int8.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.decoder = ort.InferenceSession(
            str(resolved / "decoder_model_merged_int8.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._enc_input_name = self.encoder.get_inputs()[0].name
        self._dec_out_names = [o.name for o in self.decoder.get_outputs()]
        self.tokenizer = Tokenizer.from_file(str(resolved / "tokenizer.json"))

        cfg = json.loads((resolved / "config.json").read_text(encoding="utf-8"))
        gen_cfg = json.loads((resolved / "generation_config.json").read_text(encoding="utf-8"))
        self.n_mels = int(cfg.get("num_mel_bins") or 80)
        self.n_layers = int(cfg.get("decoder_layers") or cfg.get("num_hidden_layers") or 6)
        self.n_heads = int(cfg.get("decoder_attention_heads") or 8)
        d_model = int(cfg.get("d_model") or 512)
        self.head_dim = max(1, d_model // self.n_heads)
        self.max_steps = min(224, max(64, int(cfg.get("max_target_positions") or 448) - 8))

        self.start_id = int(gen_cfg.get("decoder_start_token_id") or cfg.get("decoder_start_token_id") or 50257)
        self.eos_id = int(gen_cfg.get("eos_token_id") or cfg.get("eos_token_id") or 50256)
        self.no_ts_id = int(gen_cfg.get("no_timestamps_token_id") or 50362)
        self.init_ids = [self.start_id, self.no_ts_id]

        suppress = [int(t) for t in (gen_cfg.get("suppress_tokens") or [])]
        begin_suppress = [int(t) for t in (gen_cfg.get("begin_suppress_tokens") or [])]
        self.suppress_ids = np.array(suppress, dtype=np.int64) if suppress else np.zeros((0,), dtype=np.int64)
        self.begin_suppress_ids = np.array(begin_suppress, dtype=np.int64) if begin_suppress else np.zeros((0,), dtype=np.int64)

        self._mel_filters = self._build_mel_filters(self.SAMPLE_RATE, 400, self.n_mels)
        self._hann = np.hanning(401)[:-1].astype(np.float32)

    def _build_mel_filters(self, sr: int, n_fft: int, n_mels: int) -> Any:
        np = self._np

        def _hz_to_mel(freq: Any) -> Any:
            f_min, f_sp = 0.0, 200.0 / 3.0
            min_log_hz, min_log_mel = 1000.0, (1000.0 - f_min) / f_sp
            logstep = np.log(6.4) / 27.0
            if np.ndim(freq) == 0:
                return min_log_mel + np.log(freq / min_log_hz) / logstep if freq >= min_log_hz else (freq - f_min) / f_sp
            out = (freq - f_min) / f_sp
            mask = freq >= min_log_hz
            out[mask] = min_log_mel + np.log(freq[mask] / min_log_hz) / logstep
            return out

        def _mel_to_hz(mel: Any) -> Any:
            f_min, f_sp = 0.0, 200.0 / 3.0
            min_log_hz, min_log_mel = 1000.0, (1000.0 - f_min) / f_sp
            logstep = np.log(6.4) / 27.0
            out = f_min + f_sp * mel
            mask = mel >= min_log_mel
            out[mask] = min_log_hz * np.exp(logstep * (mel[mask] - min_log_mel))
            return out

        fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
        mels = np.linspace(_hz_to_mel(0.0), _hz_to_mel(8000.0), n_mels + 2)
        f_pts = _mel_to_hz(mels)
        slopes = f_pts[None, :] - fft_freqs[:, None]
        down = -slopes[:, :-2] / (f_pts[1:-1] - f_pts[:-2])[None, :]
        up = slopes[:, 2:] / (f_pts[2:] - f_pts[1:-1])[None, :]
        fb = np.maximum(0.0, np.minimum(down, up))
        enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
        fb *= enorm[None, :]
        return fb.T.astype(np.float32)

    def _compute_log_mel(self, audio_16k: Any) -> Any:
        np = self._np
        padded = np.zeros(self.CHUNK_SAMPLES, dtype=np.float32)
        take = min(len(audio_16k), self.CHUNK_SAMPLES)
        padded[:take] = audio_16k[:take]
        x = np.pad(padded, (200, 200), mode="reflect")
        n_frames = 3000
        strides = (x.strides[0] * 160, x.strides[0])
        frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, 400), strides=strides)
        mag = np.abs(np.fft.rfft(frames * self._hann[None, :], n=400, axis=1)) ** 2
        mel = self._mel_filters @ mag.T
        log_spec = np.log10(np.maximum(mel, 1e-10))
        log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return np.ascontiguousarray(log_spec[None, :, :], dtype=np.float32)

    def _decode_window(self, window_16k: Any) -> str:
        np = self._np
        feats = self._compute_log_mel(window_16k)
        enc_hidden = self.encoder.run(None, {self._enc_input_name: feats})[0]

        empty_kv = np.zeros((1, self.n_heads, 0, self.head_dim), dtype=np.float32)
        past: Dict[str, Any] = {}
        for idx in range(self.n_layers):
            past[f"past_key_values.{idx}.decoder.key"] = empty_kv
            past[f"past_key_values.{idx}.decoder.value"] = empty_kv
            past[f"past_key_values.{idx}.encoder.key"] = empty_kv
            past[f"past_key_values.{idx}.encoder.value"] = empty_kv

        cur_ids = np.array([self.init_ids], dtype=np.int64)
        use_cache = np.array([False], dtype=bool)
        tokens: List[int] = []
        for step in range(self.max_steps):
            outs = self.decoder.run(
                None,
                {
                    "input_ids": cur_ids,
                    "encoder_hidden_states": enc_hidden,
                    "use_cache_branch": use_cache,
                    **past,
                },
            )
            logits = outs[0][0, -1, :].copy()
            if self.suppress_ids.size > 0:
                logits[self.suppress_ids] = -np.inf
            if step == 0 and self.begin_suppress_ids.size > 0:
                logits[self.begin_suppress_ids] = -np.inf
            nxt = int(np.argmax(logits))
            if nxt == self.eos_id:
                break
            if len(tokens) >= 4 and tokens[-4:] == [nxt, nxt, nxt, nxt]:
                break
            tokens.append(nxt)

            for out_idx, out_name in enumerate(self._dec_out_names[1:], start=1):
                past_name = out_name.replace("present.", "past_key_values.", 1)
                if step == 0 or ".decoder." in out_name:
                    past[past_name] = outs[out_idx]
            cur_ids = np.array([[nxt]], dtype=np.int64)
            use_cache = np.array([True], dtype=bool)

        return re.sub(r"\s+", " ", self.tokenizer.decode(tokens, skip_special_tokens=True)).strip()

    def _preprocess_audio(self, audio: Any, sample_rate: int) -> Any:
        np = self._np
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1).astype(np.float32)
        arr = arr.reshape(-1)
        if arr.size == 0:
            return np.zeros((0,), dtype=np.float32)

        sr = max(8000, int(sample_rate or self.SAMPLE_RATE))
        if len(arr) >= 64:
            spec = np.fft.rfft(arr)
            freqs = np.fft.rfftfreq(len(arr), d=1.0 / float(sr))
            gain = np.ones_like(freqs, dtype=np.float32)
            gain[freqs <= 65.0] = 0.0
            trans = (freqs > 65.0) & (freqs < 95.0)
            gain[trans] = 0.5 * (1.0 - np.cos(np.pi * (freqs[trans] - 65.0) / 30.0))
            arr = np.fft.irfft(spec * gain, n=len(arr)).astype(np.float32)
        else:
            arr = (arr - float(np.median(arr))).astype(np.float32)

        if sr != self.SAMPLE_RATE:
            if sr > 17500 and len(arr) >= 31:
                fc = 7200.0 / float(sr)
                taps = np.arange(-15, 16, dtype=np.float32)
                sinc = (2.0 * fc) * np.sinc(2.0 * fc * taps).astype(np.float32)
                lp = (sinc * np.hanning(31)).astype(np.float32)
                lp /= np.sum(lp)
                arr = np.convolve(arr, lp, mode="same").astype(np.float32)
            n_out = max(1, int(round(len(arr) * self.SAMPLE_RATE / sr)))
            arr = np.interp(np.linspace(0, len(arr) - 1, n_out), np.arange(len(arr)), arr).astype(np.float32)
        return arr

    def transcribe_float32(self, audio: Any, sample_rate: int = 16000) -> str:
        np = self._np
        arr = self._preprocess_audio(audio, sample_rate)
        if len(arr) < int(0.12 * self.SAMPLE_RATE):
            return ""

        peak = float(np.max(np.abs(arr)))
        if peak < 0.002:
            return ""

        hop = 800
        n_frames = max(1, len(arr) // hop)
        trimmed_frames = arr[: n_frames * hop].reshape(n_frames, hop)
        frame_rms = np.sqrt(np.mean(trimmed_frames * trimmed_frames, axis=1))
        p95_rms = float(np.percentile(frame_rms, 95))
        p10_rms = float(np.percentile(frame_rms, 10))
        if p95_rms < 0.0028 or (p95_rms < 0.006 and (p95_rms / max(1e-6, p10_rms)) < 1.55):
            return ""

        gate = max(0.0022, p95_rms * 0.12)
        active = np.where(np.abs(arr) >= gate)[0]
        if active.size == 0:
            return ""
        pad = int(0.35 * self.SAMPLE_RATE)
        start = max(0, int(active[0]) - pad)
        end = min(len(arr), int(active[-1]) + pad + 1)
        trimmed = np.ascontiguousarray(arr[start:end], dtype=np.float32)
        if len(trimmed) < int(0.12 * self.SAMPLE_RATE):
            return ""

        if p95_rms < 0.08:
            gain = min(12.0, 0.09 / max(1e-5, p95_rms))
            trimmed = np.ascontiguousarray(np.clip(trimmed * gain, -0.98, 0.98), dtype=np.float32)

        parts: List[str] = []
        pos = 0
        total = len(trimmed)
        while pos < total:
            if total - pos <= self.CHUNK_SAMPLES:
                window = trimmed[pos:total]
                pos = total
            else:
                lo = pos + int(23.0 * self.SAMPLE_RATE)
                hi = min(total, pos + int(29.5 * self.SAMPLE_RATE))
                seg = trimmed[lo:hi]
                if len(seg) >= hop:
                    nf = len(seg) // hop
                    f_e = np.mean(seg[: nf * hop].reshape(nf, hop) ** 2, axis=1)
                    split_idx = lo + int(np.argmin(f_e)) * hop
                else:
                    split_idx = pos + self.CHUNK_SAMPLES
                window = trimmed[pos:split_idx]
                pos = split_idx
            if len(window) < int(0.12 * self.SAMPLE_RATE):
                continue
            txt = self._decode_window(window)
            if txt:
                parts.append(txt)
        return re.sub(r"\s+", " ", " ".join(parts)).strip()


def _get_stt_engine() -> _WhisperSTT:
    global _STT_ENGINE
    with _STT_LOCK:
        if _STT_ENGINE is None:
            _STT_ENGINE = _WhisperSTT()
        return _STT_ENGINE


def scan_input_devices() -> List[Dict[str, Any]]:
    """Return available PC microphone input devices, deduped across host APIs."""
    devices_out: List[Dict[str, Any]] = []
    try:
        import sounddevice as sd

        all_devs = sd.query_devices()
        hostapis = sd.query_hostapis()
        default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    except Exception as exc:
        log.warning(f"Could not query audio input devices: {exc}")
        return devices_out

    seen_names: Set[str] = set()
    ordered: List[Tuple[int, int, Dict[str, Any]]] = []
    for idx, dev in enumerate(all_devs):
        if int(dev.get("max_input_channels") or 0) <= 0:
            continue
        api_idx = int(dev.get("hostapi") or 0)
        api_name = str(hostapis[api_idx].get("name") or "") if 0 <= api_idx < len(hostapis) else ""
        prio = 0 if idx == default_in else (1 if "MME" in api_name else (2 if "WASAPI" in api_name else 3))
        ordered.append((prio, idx, dev))
    ordered.sort(key=lambda t: (t[0], t[1]))

    for _prio, idx, dev in ordered:
        raw_name = re.sub(r"\s+", " ", str(dev.get("name") or f"Microphone {idx}")).strip()
        if not raw_name or raw_name.lower() in ("input ()", "microsoft sound mapper - input", "primary sound capture driver"):
            continue
        key = raw_name.lower()
        if key in seen_names:
            continue
        seen_names.add(key)
        devices_out.append({
            "id": str(idx),
            "name": raw_name,
            "default": idx == default_in,
            "default_samplerate": int(round(float(dev.get("default_samplerate") or 44100))),
            "channels": int(dev.get("max_input_channels") or 1),
        })
    return devices_out


def _resolve_input_device(device_pref: str = "auto") -> Tuple[Optional[int], Dict[str, Any]]:
    """Resolve 'auto', numeric device index, or device name substring into `(device_idx, info)`."""
    import sounddevice as sd

    pref = str(device_pref or "auto").strip()
    try:
        all_devs = sd.query_devices()
    except Exception:
        return None, {"name": "Default Microphone", "default_samplerate": 16000, "max_input_channels": 1}

    if pref and pref.lower() != "auto":
        if pref.isdigit():
            idx = int(pref)
            if 0 <= idx < len(all_devs) and int(all_devs[idx].get("max_input_channels") or 0) > 0:
                return idx, dict(all_devs[idx])
        pref_low = pref.lower()
        for idx, dev in enumerate(all_devs):
            if int(dev.get("max_input_channels") or 0) > 0:
                dname = str(dev.get("name") or "").strip().lower()
                if dname == pref_low:
                    return idx, dict(dev)
        for idx, dev in enumerate(all_devs):
            if int(dev.get("max_input_channels") or 0) > 0:
                dname = str(dev.get("name") or "").strip().lower()
                if pref_low in dname:
                    return idx, dict(dev)

    try:
        dev = sd.query_devices(kind="input") or {}
        default_idx = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
        idx_val = int(default_idx) if isinstance(default_idx, int) and default_idx >= 0 else None
        return idx_val, dict(dev)
    except Exception:
        return None, {"name": "Default Microphone", "default_samplerate": 16000, "max_input_channels": 1}


class _HostAudioRecorder:
    SAMPLE_RATE = 16000
    MAX_SECONDS = 90

    def __init__(self):
        self._buf_lock = threading.Lock()
        self._stream_lock = threading.Lock()
        self._stream: Optional[Any] = None
        self._chunks: List[Any] = []
        self._total_samples = 0
        self._max_samples = self.SAMPLE_RATE * self.MAX_SECONDS
        self.recording = False
        self.device_name = ""
        self.capture_sample_rate = self.SAMPLE_RATE

    def _stop_and_close_stream(self) -> None:
        with self._stream_lock:
            stream = self._stream
            self._stream = None
            self.recording = False
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def start(self, device_pref: str = "auto") -> str:
        import numpy as np
        import sounddevice as sd

        self._stop_and_close_stream()
        with self._buf_lock:
            self._chunks = []
            self._total_samples = 0

        dev_idx, dev_info = _resolve_input_device(device_pref)
        dev_name = str((dev_info or {}).get("name") or "Default Microphone").strip()
        native_sr = int(round(float((dev_info or {}).get("default_samplerate") or 44100)))
        max_ch = max(1, int((dev_info or {}).get("max_input_channels") or 1))

        sr_candidates: List[int] = []
        for sr in (native_sr, 48000, 44100, 16000):
            if sr and sr >= 8000 and sr not in sr_candidates:
                sr_candidates.append(sr)
        ch_candidates = [1] + ([2] if max_ch >= 2 else [])

        def _callback(indata, frames, time_info, status):
            if not self.recording:
                return
            with self._buf_lock:
                if not self.recording or self._total_samples >= self._max_samples:
                    return
                take = min(frames, self._max_samples - self._total_samples)
                if take > 0:
                    if indata.ndim > 1 and indata.shape[1] > 1:
                        mono = np.mean(indata[:take], axis=1, dtype=np.float32)
                    else:
                        mono = np.array(indata[:take, 0], dtype=np.float32, copy=True)
                    self._chunks.append(mono)
                    self._total_samples += take

        with self._stream_lock:
            self.device_name = dev_name
            last_exc: Optional[Exception] = None
            opened = False
            for ch in ch_candidates:
                if opened:
                    break
                for sr in sr_candidates:
                    self.capture_sample_rate = sr
                    self._max_samples = sr * self.MAX_SECONDS
                    self.recording = True
                    try:
                        stream = sd.InputStream(
                            device=dev_idx,
                            samplerate=sr,
                            channels=ch,
                            dtype="float32",
                            callback=_callback,
                        )
                        self._stream = stream
                        stream.start()
                        opened = True
                        log.info(f"Mic start: device={dev_name!r} sr={sr}Hz ch={ch}")
                        break
                    except Exception as exc:
                        last_exc = exc
                        self.recording = False
                        bad_stream = self._stream
                        self._stream = None
                        if bad_stream is not None:
                            try:
                                bad_stream.close()
                            except Exception:
                                pass
            if not opened:
                raise RuntimeError(f"Could not open host microphone ({dev_name}): {last_exc}") from last_exc
        return dev_name

    def stop_and_extract(self) -> Tuple[Any, float]:
        import numpy as np

        self._stop_and_close_stream()
        with self._buf_lock:
            chunks = list(self._chunks)
            self._chunks = []
            self._total_samples = 0
        sr = int(self.capture_sample_rate or self.SAMPLE_RATE)
        if not chunks:
            return np.zeros((0,), dtype=np.float32), 0.0
        samples = np.concatenate(chunks).astype(np.float32)
        return samples, round(len(samples) / max(1, sr), 2)

    def cancel(self) -> None:
        self._stop_and_close_stream()
        with self._buf_lock:
            self._chunks = []
            self._total_samples = 0


_AUDIO_REC = _HostAudioRecorder()

# =====================================================================
# DIRECTORY SCAN — dynamic model discovery
# =====================================================================

_VISION_MODEL_RE = re.compile(
    r"(?:^|[-_.])(?:vl|vision|multimodal|llava|pixtral|internvl|minicpm[-_]?v|gemma[-_]?3|gemma[-_]?4|qwen2\.5[-_]?vl|qwen3[-_]?vl)(?:$|[-_.0-9])",
    re.IGNORECASE,
)
_MMPROJ_IGNORE_TOKENS = {
    "mmproj", "model", "gguf", "f16", "fp16", "bf16", "f32", "fp32",
    "q8", "q8_0", "q4", "q4_k_m", "q4_k_s", "q5_k_m", "q6_k",
    "instruct", "chat", "it",
    "uncensored", "uncnr", "abliterated", "heretic", "balanced", "qat",
    "i1", "neo", "max", "pro", "preview", "beta", "alpha", "release",
    "vl", "vision", "multimodal",
}
_QUANT_SUFFIX_RE = re.compile(
    r"(?:[-_.](?:i?q\d(?:_[a-z0-9_]+)?|[bf]?f(?:p)?(?:16|32)))(?:\.gguf)?$",
    re.IGNORECASE,
)
_MODEL_FAMILY_RE = re.compile(
    r"(llama|qwen|gemma|mistral|pixtral|llava|minicpm|internvl|phi|deepseek|smolvlm|moondream)",
    re.IGNORECASE,
)
_PARAM_SIZE_RE = re.compile(
    r"(?:^|[^a-z0-9])(\d+(?:\.\d+)?b)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


def _is_mmproj_filename(filename: str) -> bool:
    return "mmproj" in str(filename or "").lower()


def _looks_like_vision_model(filename: str) -> bool:
    return bool(_VISION_MODEL_RE.search(str(filename or "")))


def _extract_model_families(filename: str) -> set[str]:
    return {m.group(1).lower() for m in _MODEL_FAMILY_RE.finditer(str(filename or ""))}


def _extract_param_sizes(filename: str) -> set[str]:
    return {m.group(1).lower() for m in _PARAM_SIZE_RE.finditer(str(filename or ""))}


def _family_tokens(filename: str) -> set[str]:
    stem = _QUANT_SUFFIX_RE.sub("", str(filename or ""))
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    tokens: set[str] = set()
    for tok in re.split(r"[^a-z0-9.]+", stem.lower()):
        tok = tok.strip(".")
        if not tok or tok in _MMPROJ_IGNORE_TOKENS:
            continue
        tokens.add(tok)
    return tokens


def _extra_model_paths() -> List[Path]:
    ext_map = globals().get("_EXTERNAL_MOUNTED_FILES")
    return list(ext_map.values()) if isinstance(ext_map, dict) else []


def _resolve_model_path_and_parts(model_ref: str) -> Tuple[List[Path], int]:
    """Resolve single or split `.gguf` files across local and linked model directories."""
    resolver = globals().get("resolve_model_file")
    parts_resolver = globals().get("resolve_model_parts")
    if callable(resolver) and globals().get("SUITE_PATHS_FILE") is not None:
        target = resolver(
            model_ref,
            MODEL_DIR,
            extra_files=_extra_model_paths(),
            registry_path=SUITE_PATHS_FILE,
        )
        if callable(parts_resolver):
            return parts_resolver(target)
        return [target], 1

    if "/" in model_ref or "\\" in model_ref or ".." in model_ref:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    direct = MODEL_DIR / model_ref
    if not direct.is_file():
        raise FileNotFoundError(f"Model '{model_ref}' not found in ./ghost_models.")
    return [direct], 1


def scan_mmproj_files() -> List[Dict[str, Any]]:
    """Scan configured model directories for vision projector (`*mmproj*.gguf`) files."""
    scanner = globals().get("scan_gguf_inventory")
    if callable(scanner) and globals().get("SUITE_PATHS_FILE") is not None:
        _models, mmprojs = scanner(
            MODEL_DIR,
            extra_files=_extra_model_paths(),
            registry_path=SUITE_PATHS_FILE,
            is_mmproj_fn=_is_mmproj_filename,
            looks_like_vision_fn=_looks_like_vision_model,
        )
        return mmprojs

    if not MODEL_DIR.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
    items: List[Dict[str, Any]] = []
    for f in sorted(MODEL_DIR.glob("*.gguf")):
        if not _is_mmproj_filename(f.name):
            continue
        try:
            file_size_bytes = f.stat().st_size
        except OSError:
            file_size_bytes = 0
        items.append({
            "id": f.name,
            "name": f.name,
            "path": str(f),
            "size_gb": round(file_size_bytes / (1024 ** 3), 2),
            "file_size_bytes": file_size_bytes,
            "file_size_gib": round(file_size_bytes / GIB, 3),
        })
    return items


def _resolve_mmproj_path(mmproj_ref: str) -> Optional[Path]:
    req = str(mmproj_ref or "").strip()
    if not req or req.lower() in ("auto", "none", "off", "disabled"):
        return None
    for item in scan_mmproj_files():
        if item.get("id") == req or item.get("name") == req or item.get("path") == req:
            p = Path(str(item.get("path") or ""))
            if p.is_file():
                return p
    direct = MODEL_DIR / req
    if direct.is_file():
        return direct
    return None


def _find_paired_mmproj(
    model_filename: str,
    requested_mmproj: str = "",
    strict: bool = False,
) -> Optional[str]:
    req = str(requested_mmproj or "").strip()
    if req.lower() in ("none", "off", "disabled"):
        return None
    if req and req.lower() != "auto":
        if ".." in Path(req).parts:
            if strict:
                raise HTTPException(status_code=400, detail="Invalid mmproj filename.")
            return None
        mm_items = scan_mmproj_files()
        matched = next(
            (m for m in mm_items if m.get("id") == req or m.get("name") == req or m.get("path") == req),
            None,
        )
        if matched is None:
            candidate = MODEL_DIR / req
            if not candidate.is_file() or not _is_mmproj_filename(req):
                if strict:
                    raise HTTPException(status_code=404, detail=f"Vision projector '{req}' not found.")
                return None
            return req
        if not _is_mmproj_filename(str(matched.get("name") or req)):
            if strict:
                raise HTTPException(status_code=404, detail=f"Vision projector '{req}' not found.")
            return None
        return str(matched.get("id") or req)

    mmproj_items = scan_mmproj_files()
    if not mmproj_items:
        return None

    model_leaf = Path(model_filename).name
    model_parent = ""
    try:
        model_parent = str(_resolve_model_path_and_parts(model_filename)[0][0].parent).lower()
    except Exception:
        model_parent = ""

    model_tokens = _family_tokens(model_leaf)
    model_fams = _extract_model_families(model_leaf)
    model_sizes = _extract_param_sizes(model_leaf)
    is_vision = _looks_like_vision_model(model_leaf)
    best_name: Optional[str] = None
    best_score = 0

    for item in mmproj_items:
        cand = str(item.get("id") or "")
        cand_leaf = str(item.get("name") or Path(cand).name)
        cand_fams = _extract_model_families(cand_leaf)
        if model_fams and cand_fams and not (model_fams & cand_fams):
            continue
        cand_sizes = _extract_param_sizes(cand_leaf)
        if model_sizes and cand_sizes and not (model_sizes & cand_sizes):
            continue

        cand_tokens = _family_tokens(cand_leaf)
        shared = model_tokens & cand_tokens
        if not shared:
            continue
        distinctive = [t for t in shared if not t.isdigit() and len(t) >= 3]
        score = len(shared) * 10 + (8 if distinctive else 0)
        if is_vision and _looks_like_vision_model(cand_leaf) and distinctive:
            score += 10
        cand_path = str(item.get("path") or "")
        if model_parent and cand_path and str(Path(cand_path).parent).lower() == model_parent:
            score += 3
        if len(shared) >= 2 or (is_vision and distinctive and bool(model_fams & cand_fams)):
            if score > best_score:
                best_score = score
                best_name = cand

    return best_name


def scan_models() -> List[Dict[str, Any]]:
    """Scan local and linked model directories (recursive + shortcuts + external mounts) for GGUF files."""
    scanner = globals().get("scan_gguf_inventory")
    if callable(scanner) and globals().get("SUITE_PATHS_FILE") is not None:
        models, _mmprojs = scanner(
            MODEL_DIR,
            extra_files=_extra_model_paths(),
            registry_path=SUITE_PATHS_FILE,
            is_mmproj_fn=_is_mmproj_filename,
            looks_like_vision_fn=_looks_like_vision_model,
            pair_mmproj_fn=_find_paired_mmproj,
        )
        return models

    if not MODEL_DIR.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
    models = []
    for f in sorted(MODEL_DIR.glob("*.gguf")):
        if _is_mmproj_filename(f.name):
            continue
        try:
            file_size_bytes = f.stat().st_size
        except OSError:
            file_size_bytes = 0
        auto_mmproj = _find_paired_mmproj(f.name, "auto", strict=False)
        models.append({
            "id": f.name,
            "name": f.name,
            "path": str(f),
            "object": "model",
            "created": int(f.stat().st_mtime) if f.exists() else 0,
            "owned_by": "GHoSt-Terminal-Local",
            "part_count": 1,
            "size_gb": round(file_size_bytes / (1024 ** 3), 2),
            "file_size_bytes": file_size_bytes,
            "file_size_gib": round(file_size_bytes / GIB, 3),
            "auto_mmproj": auto_mmproj,
            "vision_likely": bool(auto_mmproj) or _looks_like_vision_model(f.name),
        })
    return models


def _gguf_value(reader: GGUFReader, key: str) -> Any:
    field = reader.fields.get(key)
    if field is None:
        return None
    value = field.contents()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return value[0]
    return value


def _probe_nvidia_gpus() -> List[Dict[str, Any]]:
    executable = _find_nvidia_smi()
    if executable is None:
        return []

    try:
        result = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("Unable to query NVIDIA VRAM with nvidia-smi: %s", exc)
        return []
    devices = []
    for row in csv.reader(result.stdout.splitlines()):
        if len(row) < 3:
            continue
        try:
            devices.append({
                "name": row[0].strip(),
                "total_bytes": int(row[1].strip()) * 1024 ** 2,
                "free_bytes": int(row[2].strip()) * 1024 ** 2,
            })
        except ValueError:
            continue
    return devices


def _probe_system_ram() -> Tuple[int, int]:
    """Return `(total_bytes, avail_bytes)` of host system RAM."""
    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys), int(stat.ullAvailPhys)
        except Exception:
            pass
    return 0, 0


def _measure_free_vram_bytes() -> int:
    try:
        return sum(max(0, int(d.get("free_bytes") or 0)) for d in _probe_nvidia_gpus())
    except Exception:
        return 0


def _get_llama_engine_info() -> Dict[str, Any]:
    """Return installed `llama-cpp-python` version, underlying `llama.cpp` version, and build flags."""
    py_ver = str(getattr(llama_cpp, "__version__", "") or "")
    if not py_ver:
        try:
            py_ver = importlib.metadata.version("llama-cpp-python")
        except Exception:
            py_ver = "unknown"
    core_ver = "unknown"
    sys_info = ""
    try:
        raw_ver = getattr(llama_cpp, "llama_version", lambda: b"")()
        if isinstance(raw_ver, (bytes, bytearray)):
            core_ver = raw_ver.decode("utf-8", errors="replace").strip() or "unknown"
        elif raw_ver:
            core_ver = str(raw_ver).strip()
    except Exception:
        core_ver = "unknown"
    try:
        raw_sys = getattr(llama_cpp, "llama_print_system_info", lambda: b"")()
        if isinstance(raw_sys, (bytes, bytearray)):
            sys_info = raw_sys.decode("utf-8", errors="replace").strip()
        elif raw_sys:
            sys_info = str(raw_sys).strip()
    except Exception:
        sys_info = ""
    return {
        "llama_cpp_python": py_ver,
        "llama_cpp": core_ver,
        "system_info": sys_info,
    }


KvCacheType = Literal["auto", "F16", "Q8_0", "Q5_1", "Q4_0"]
_KV_RATIO_PER_64 = {
    "F16": 64,
    "Q8_0": 34,
    "Q5_1": 24,
    "Q4_0": 18,
}
_KV_FALLBACK_CODES = {
    "F16": 1,
    "Q8_0": 8,
    "Q5_1": 7,
    "Q4_0": 2,
}


def _kv_type_code(kv_name: str) -> int:
    key = str(kv_name or "F16").strip().upper()
    attr = f"GGML_TYPE_{key}"
    fallback = _KV_FALLBACK_CODES.get(key, 1)
    try:
        return int(getattr(llama_cpp, attr, fallback))
    except Exception:
        return int(fallback)


def preflight_model(
    filename: str,
    context_size: int,
    flash_attn: bool = True,
    mmproj_model: str = "auto",
    kv_cache_type_k: str = "auto",
    kv_cache_type_v: str = "auto",
    offload_kqv: Optional[bool] = None,
    credit_vram_bytes: int = 0,
) -> dict:
    """Estimate conservative GPU layer offload, KV quantization, and VRAM/RAM headroom."""
    if ".." in Path(str(filename or "")).parts:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    part_resolver = globals().get("_resolve_model_path_and_parts")
    if callable(part_resolver):
        try:
            model_parts, part_count = part_resolver(filename)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        path = model_parts[0]
    else:
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid filename.")
        path = MODEL_DIR / filename
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"Model '{filename}' not found in ./ghost_models.")
        model_parts, part_count = [path], 1

    finder = globals().get("_find_paired_mmproj")
    paired_mmproj = finder(filename, mmproj_model, strict=True) if callable(finder) else None
    mmproj_bytes = 0
    if paired_mmproj:
        try:
            mm_resolver = globals().get("_resolve_mmproj_path")
            mm_path = mm_resolver(paired_mmproj) if callable(mm_resolver) else (MODEL_DIR / paired_mmproj)
            if mm_path is not None and mm_path.is_file():
                mmproj_bytes = mm_path.stat().st_size
        except OSError:
            mmproj_bytes = 0

    def _as_int(val: Any, default: int = 0) -> int:
        if val is None:
            return default
        if isinstance(val, (list, tuple)):
            vals = [_as_int(item, default) for item in val]
            return max(vals) if vals else default
        try:
            return int(val)
        except (ValueError, TypeError):
            return default

    def _as_layer_ints(val: Any, count: int, default: int = 0) -> List[int]:
        if count <= 0:
            return []
        if isinstance(val, (list, tuple)):
            if len(val) >= count:
                return [_as_int(val[i], default) for i in range(count)]
            if len(val) > 0:
                scalar = _as_int(val, default)
                return [scalar] * count
        return [_as_int(val, default)] * count

    try:
        reader = GGUFReader(path)
        part_readers = [reader] + [GGUFReader(s) for s in model_parts[1:]]
        architecture = str(_gguf_value(reader, "general.architecture") or "unknown")
        layer_count = _as_int(_gguf_value(reader, f"{architecture}.block_count"), 0)
        embedding_length = _as_int(_gguf_value(reader, f"{architecture}.embedding_length"), 0)
        head_count_raw = _gguf_value(reader, f"{architecture}.attention.head_count")
        head_count = _as_int(head_count_raw, 0)
        kv_head_raw = _gguf_value(reader, f"{architecture}.attention.head_count_kv")
        kv_head_count = _as_int(kv_head_raw, 0)
        key_len_raw = _gguf_value(reader, f"{architecture}.attention.key_length")
        if key_len_raw is None:
            key_len_raw = _gguf_value(reader, f"{architecture}.rope.dimension_count")
        key_length = _as_int(key_len_raw, 0)
        val_len_raw = _gguf_value(reader, f"{architecture}.attention.value_length")
        value_length = _as_int(val_len_raw, key_length) if val_len_raw is not None else key_length
        sliding_window_value = _gguf_value(reader, f"{architecture}.attention.sliding_window")
        sliding_window = _as_int(sliding_window_value, 0) if sliding_window_value is not None else None
        if sliding_window is not None and sliding_window <= 0:
            sliding_window = None
        swa_pattern_raw = _gguf_value(reader, f"{architecture}.attention.sliding_window_pattern")
        key_length_swa = _as_int(_gguf_value(reader, f"{architecture}.attention.key_length_swa"), 0)
        value_length_swa = _as_int(_gguf_value(reader, f"{architecture}.attention.value_length_swa"), key_length_swa)
        raw_model_context = _gguf_value(reader, f"{architecture}.context_length")
        model_context_length = _as_int(raw_model_context, 0) if raw_model_context is not None else None
        if model_context_length is not None and model_context_length <= 0:
            model_context_length = None
        conv_kernel = _as_int(_gguf_value(reader, f"{architecture}.ssm.conv_kernel"), 0)
        ssm_inner_size = _as_int(_gguf_value(reader, f"{architecture}.ssm.inner_size"), 0)
        ssm_state_size = _as_int(_gguf_value(reader, f"{architecture}.ssm.state_size"), 0)
        ssm_group_count = _as_int(_gguf_value(reader, f"{architecture}.ssm.group_count"), 0)
        file_type = _gguf_value(reader, "general.file_type")
        metadata_parameter_count = _gguf_value(reader, "general.parameter_count")
        tensor_parameter_count = sum(int(tensor.n_elements) for pr in part_readers for tensor in pr.tensors)
        parameter_count = _as_int(metadata_parameter_count, 0) or tensor_parameter_count
        weight_bytes = sum(int(tensor.n_bytes) for pr in part_readers for tensor in pr.tensors)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not read GGUF metadata: {exc}") from exc

    if layer_count <= 0:
        raise HTTPException(status_code=422, detail="GGUF does not declare a valid block count.")

    head_count_per_layer = _as_layer_ints(head_count_raw, layer_count, head_count)
    kv_heads_per_layer = _as_layer_ints(kv_head_raw, layer_count, kv_head_count)
    key_len_per_layer = _as_layer_ints(key_len_raw, layer_count, key_length)
    val_len_per_layer = _as_layer_ints(val_len_raw, layer_count, value_length)
    for idx in range(layer_count):
        if key_len_per_layer[idx] <= 0:
            hc = head_count_per_layer[idx] or head_count
            if hc > 0 and embedding_length % hc == 0:
                key_len_per_layer[idx] = embedding_length // hc
        if val_len_per_layer[idx] <= 0:
            val_len_per_layer[idx] = key_len_per_layer[idx]

    if sliding_window is not None:
        if isinstance(swa_pattern_raw, (list, tuple)) and len(swa_pattern_raw) == layer_count:
            swa_flags = [bool(flag) for flag in swa_pattern_raw]
        else:
            swa_flags = [True] * layer_count
    else:
        swa_flags = [False] * layer_count

    if key_length <= 0 and head_count > 0 and embedding_length % head_count == 0:
        key_length = embedding_length // head_count
    if value_length <= 0:
        value_length = key_length

    try:
        quantization = LlamaFileType(int(file_type)).name if file_type is not None else "unknown"
    except ValueError:
        quantization = f"unknown({file_type})"

    layer_weight_bytes = [0] * layer_count
    non_layer_bytes = 0
    key_layers = set()
    value_layers = set()
    fused_qkv_layers = set()
    ssm_layers = set()
    nextn_layers = set()
    ssm_conv1d_dim = 0
    has_ssm_state = any(key.startswith(f"{architecture}.ssm.") for key in reader.fields)
    for pr in part_readers:
        for tensor in pr.tensors:
            parts = tensor.name.split(".")
            if len(parts) >= 3 and parts[0] == "blk":
                try:
                    index = int(parts[1])
                except ValueError:
                    non_layer_bytes += int(tensor.n_bytes)
                    continue
                if 0 <= index < layer_count:
                    layer_weight_bytes[index] += int(tensor.n_bytes)
                    if parts[2] == "nextn":
                        nextn_layers.add(index)
                    elif parts[2].startswith("ssm_"):
                        ssm_layers.add(index)
                        if parts[2] == "ssm_conv1d" and len(parts) >= 4 and parts[3] == "weight":
                            dims = [int(d) for d in getattr(tensor, "shape", ())]
                            if len(dims) == 2:
                                ssm_conv1d_dim = dims[1] if dims[0] == conv_kernel else max(dims)
                    if len(parts) >= 4 and parts[2] == "attn_k" and parts[3] == "weight":
                        key_layers.add(index)
                    if len(parts) >= 4 and parts[2] == "attn_v" and parts[3] == "weight":
                        value_layers.add(index)
                    if len(parts) >= 4 and parts[2] == "attn_qkv" and parts[3] == "weight":
                        fused_qkv_layers.add(index)
                else:
                    non_layer_bytes += int(tensor.n_bytes)
            else:
                non_layer_bytes += int(tensor.n_bytes)

    attention_layers = (key_layers & value_layers) - nextn_layers
    if architecture == "gemma4" and key_layers:
        attention_layers = key_layers - nextn_layers
    if not attention_layers and architecture in {"qwen2", "qwen3"}:
        attention_layers = set(range(layer_count)) - nextn_layers
    if not attention_layers and architecture == "phi3" and len(fused_qkv_layers) == layer_count:
        attention_layers = fused_qkv_layers - nextn_layers

    ssm_state_bytes = 0
    ssm_supported = True
    if has_ssm_state or ssm_layers:
        conv_dim = ssm_conv1d_dim or (ssm_inner_size + 2 * ssm_group_count * ssm_state_size)
        ssm_supported = bool(ssm_layers) and conv_kernel > 0 and conv_dim > 0 and ssm_inner_size > 0 and ssm_state_size > 0
        if ssm_supported:
            r_bytes_per_layer = max(0, conv_kernel - 1) * conv_dim * 4
            s_bytes_per_layer = ssm_inner_size * ssm_state_size * 4
            ssm_state_bytes = len(ssm_layers) * (r_bytes_per_layer + s_bytes_per_layer)

    covered_layers = attention_layers | ssm_layers | nextn_layers
    if attention_layers:
        kv_metadata_supported = all(
            kv_heads_per_layer[idx] > 0
            and (key_length_swa if swa_flags[idx] and key_length_swa > 0 else key_len_per_layer[idx]) > 0
            and (value_length_swa if swa_flags[idx] and value_length_swa > 0 else val_len_per_layer[idx]) > 0
            for idx in attention_layers
        )
    else:
        kv_metadata_supported = kv_head_count > 0 and key_length > 0 and value_length > 0

    kv_supported = (
        len(covered_layers) == layer_count
        and (not attention_layers or kv_metadata_supported)
        and (not (has_ssm_state or ssm_layers) or ssm_supported)
        and (bool(attention_layers) or bool(ssm_layers))
    )

    ratios = globals().get("_KV_RATIO_PER_64") or {"F16": 64, "Q8_0": 34, "Q5_1": 24, "Q4_0": 18}
    kv_code_fn = globals().get("_kv_type_code") or (
        lambda nm: int(getattr(llama_cpp, f"GGML_TYPE_{nm}", {"F16": 1, "Q8_0": 8, "Q5_1": 7, "Q4_0": 2}.get(nm, 1)))
    )

    req_k = str(kv_cache_type_k or "auto").strip().upper()
    req_v = str(kv_cache_type_v or "auto").strip().upper()
    if req_k not in ("AUTO", "F16", "Q8_0", "Q5_1", "Q4_0"):
        req_k = "AUTO"
    if req_v not in ("AUTO", "F16", "Q8_0", "Q5_1", "Q4_0"):
        req_v = "AUTO"
    if req_k == "AUTO":
        req_k = "auto"
    if req_v == "AUTO":
        req_v = "auto"

    attn_k_f16_bytes = 0
    attn_v_f16_bytes = 0
    kv_method_base = "unsupported_cpu_fallback"
    if kv_supported:
        if attention_layers:
            swa_batch = int(globals().get("N_BATCH", 512))
            for idx in attention_layers:
                is_swa = swa_flags[idx] and sliding_window is not None
                eff_ctx = min(context_size, sliding_window + swa_batch) if is_swa else context_size
                k_len = key_length_swa if (is_swa and key_length_swa > 0) else key_len_per_layer[idx]
                v_len = value_length_swa if (is_swa and value_length_swa > 0) else val_len_per_layer[idx]
                attn_k_f16_bytes += eff_ctx * kv_heads_per_layer[idx] * k_len * 2
                attn_v_f16_bytes += eff_ctx * kv_heads_per_layer[idx] * v_len * 2
        if sliding_window is not None:
            kv_method_base = "hybrid_swa"
        elif ssm_layers:
            kv_method_base = "hybrid_ssm"
        else:
            kv_method_base = "dense_gqa"

    def _estimate_kv_bytes(k_name: str, v_name: str) -> int:
        if not kv_supported:
            return 0
        rk = ratios.get(k_name, 64)
        rv = ratios.get(v_name, 64)
        kb = (attn_k_f16_bytes * rk + 63) // 64
        vb = (attn_v_f16_bytes * rv + 63) // 64
        return kb + vb + ssm_state_bytes

    mmproj_reserve_bytes = int(mmproj_bytes * 1.15) if paired_mmproj else 0
    compute_reserve_bytes = int(0.5 * GIB + 0.04 * weight_bytes) + mmproj_reserve_bytes
    devices = _probe_nvidia_gpus()
    warnings: List[str] = []
    if part_count > 1:
        warnings.append(f"Split GGUF model ({part_count} parts summed for total weights).")
    if paired_mmproj:
        warnings.append(f"Paired vision projector '{paired_mmproj}' (+{round(mmproj_reserve_bytes / GIB, 2)} GiB VRAM reserve).")
    if model_context_length is not None and context_size > model_context_length:
        warnings.append(
            f"Requested context ({context_size:,}) exceeds this GGUF's declared context_length ({model_context_length:,})."
        )

    gpu_layers = 0
    gpu_weight_bytes = 0
    chosen_k = "F16" if req_k == "auto" else req_k
    chosen_v = "F16" if req_v == "auto" else req_v
    kv_cache_bytes = _estimate_kv_bytes(chosen_k, chosen_v)
    eff_offload_kqv = True if offload_kqv is None else bool(offload_kqv)
    usable_bytes = 0
    gpu_name = devices[0]["name"] if len(devices) == 1 else None
    total_bytes = devices[0]["total_bytes"] if len(devices) == 1 else 0
    raw_free_bytes = devices[0]["free_bytes"] if len(devices) == 1 else 0
    credited_bytes = max(0, int(credit_vram_bytes or 0))
    free_bytes = min(total_bytes, raw_free_bytes + credited_bytes) if total_bytes > 0 else 0
    kv_method = f"{kv_method_base}_fp16" if kv_supported else "unsupported_cpu_fallback"

    ram_probe = globals().get("_probe_system_ram")
    ram_total_bytes, ram_avail_bytes = ram_probe() if callable(ram_probe) else (0, 0)

    if BACKEND_NAME != "cuda":
        eff_offload_kqv = False
        if devices:
            warnings.append(
                f"{BACKEND_NAME.upper()} backend active; GPU layer offload is disabled. "
                "Rebuild from the CUDA .venv to enable NVIDIA GPU offload."
            )
        else:
            warnings.append(f"{BACKEND_NAME.upper()} backend active; GPU layer offload is disabled.")
    elif len(devices) == 1:
        usable_bytes = min(
            int(total_bytes * GPU_MAX_UTILIZATION),
            max(0, free_bytes - GPU_SAFETY_RESERVE_BYTES),
        )
        if not kv_supported:
            eff_offload_kqv = False
            if not kv_metadata_supported or not (attention_layers or ssm_layers):
                warnings.append("GGUF attention metadata is incomplete; GPU offload disabled for safety.")
            elif (has_ssm_state or ssm_layers) and not ssm_supported:
                warnings.append("SSM/recurrent metadata is incomplete; GPU offload disabled for safety.")
            else:
                warnings.append("KV cache layout is not supported by preflight; GPU offload disabled for safety.")
        else:
            def fitting_layers(kv_bytes: int, include_kqv: bool = True) -> tuple[int, int]:
                kv_vram = kv_bytes if include_kqv else 0
                available = usable_bytes - kv_vram - compute_reserve_bytes - non_layer_bytes
                for candidate in range(layer_count, 0, -1):
                    candidate_bytes = sum(layer_weight_bytes[layer_count - candidate:])
                    if candidate_bytes <= available:
                        return candidate, candidate_bytes
                return 0, 0

            if not eff_offload_kqv:
                gpu_layers, gpu_weight_bytes = fitting_layers(kv_cache_bytes, include_kqv=False)
                kv_method = f"{kv_method_base}_ram_kv"
                warnings.append("KV cache offloaded to system RAM (`offload_kqv=False`) to save VRAM for model layers.")
            elif req_k == "auto" and req_v == "auto":
                best_k, best_v = "F16", "F16"
                best_bytes = _estimate_kv_bytes("F16", "F16")
                best_layers, best_wbytes = fitting_layers(best_bytes, include_kqv=True)
                if flash_attn and attention_layers and best_layers < layer_count:
                    for cand_t in ("Q8_0", "Q5_1", "Q4_0"):
                        cand_bytes = _estimate_kv_bytes(cand_t, cand_t)
                        cand_layers, cand_wbytes = fitting_layers(cand_bytes, include_kqv=True)
                        if cand_layers > best_layers:
                            best_k, best_v = cand_t, cand_t
                            best_bytes = cand_bytes
                            best_layers, best_wbytes = cand_layers, cand_wbytes
                        if best_layers >= layer_count:
                            break
                chosen_k, chosen_v = best_k, best_v
                kv_cache_bytes = best_bytes
                gpu_layers, gpu_weight_bytes = best_layers, best_wbytes
                kv_method = f"{kv_method_base}_{chosen_k.lower()}" if chosen_k != "F16" else f"{kv_method_base}_fp16"
                if chosen_k != "F16":
                    warnings.append(f"KV cache stepped from FP16 to {chosen_k} before reducing GPU layer count.")
            else:
                gpu_layers, gpu_weight_bytes = fitting_layers(kv_cache_bytes, include_kqv=True)
                kv_method = f"{kv_method_base}_{chosen_k.lower()}" if chosen_k == chosen_v else f"{kv_method_base}_{chosen_k.lower()}_{chosen_v.lower()}"

            if gpu_layers == 0 and offload_kqv is None:
                ram_layers, ram_wbytes = fitting_layers(kv_cache_bytes, include_kqv=False)
                if ram_layers > 0:
                    eff_offload_kqv = False
                    gpu_layers, gpu_weight_bytes = ram_layers, ram_wbytes
                    kv_method = f"{kv_method_base}_ram_kv"
                    warnings.append("VRAM is tight; keeping KV cache in system RAM to maximize GPU layer offload.")

            if gpu_layers == 0:
                warnings.append("Model weights, KV estimate, overhead, and safety reserve leave no layer budget for GPU offload.")
    elif not devices:
        eff_offload_kqv = False
        warnings.append("nvidia-smi did not report a GPU; selecting CPU-only loading.")
    else:
        eff_offload_kqv = False
        warnings.append("Multiple GPUs are detected, but this estimator only schedules a single GPU; selecting CPU-only loading.")

    kv_cache_type = chosen_k if chosen_k == chosen_v else f"{chosen_k}/{chosen_v}"
    kv_type_k = kv_code_fn(chosen_k)
    kv_type_v = kv_code_fn(chosen_v)
    ram_kv_estimate_bytes = 0 if (eff_offload_kqv and gpu_layers > 0) else kv_cache_bytes

    if ram_total_bytes > 0 and (gpu_layers < layer_count or ram_kv_estimate_bytes > 0):
        ram_weights = max(0, weight_bytes - gpu_weight_bytes)
        if (ram_weights + ram_kv_estimate_bytes) > int(ram_total_bytes * 0.90):
            warnings.append(
                f"Requires ~{(ram_weights + ram_kv_estimate_bytes) / GIB:.1f} GiB system RAM beyond VRAM (system total: {ram_total_bytes / GIB:.1f} GiB)."
            )

    predicted_gpu_bytes = 0
    if gpu_layers:
        kv_vram_used = kv_cache_bytes if eff_offload_kqv else 0
        predicted_gpu_bytes = non_layer_bytes + gpu_weight_bytes + kv_vram_used + compute_reserve_bytes

    return {
        "model": filename,
        "mmproj_model": paired_mmproj,
        "mmproj_bytes": mmproj_bytes,
        "vision_capable": bool(paired_mmproj),
        "backend": BACKEND_NAME,
        "flash_attn": bool(flash_attn and gpu_layers > 0),
        "architecture": architecture,
        "quantization": quantization,
        "parameter_count": parameter_count,
        "weight_bytes": weight_bytes,
        "weight_gib": round(weight_bytes / GIB, 3),
        "part_count": part_count,
        "context_size": context_size,
        "model_context_length": model_context_length,
        "total_layers": layer_count,
        "attention_layers": len(attention_layers),
        "ssm_layers": len(ssm_layers),
        "n_gpu_layers": gpu_layers,
        "offload_kqv": bool(eff_offload_kqv and gpu_layers > 0),
        "kv_cache_type": kv_cache_type,
        "kv_cache_type_k": chosen_k,
        "kv_cache_type_v": chosen_v,
        "kv_type": kv_type_k,
        "kv_type_k": kv_type_k,
        "kv_type_v": kv_type_v,
        "kv_method": kv_method,
        "gpu_name": gpu_name,
        "gpu_total_bytes": total_bytes,
        "gpu_free_bytes": free_bytes,
        "raw_gpu_free_bytes": raw_free_bytes,
        "credited_vram_bytes": credited_bytes,
        "usable_vram_bytes": usable_bytes,
        "kv_cache_estimate_bytes": kv_cache_bytes,
        "ram_kv_estimate_bytes": ram_kv_estimate_bytes,
        "compute_reserve_bytes": compute_reserve_bytes,
        "non_layer_weight_bytes": non_layer_bytes,
        "gpu_layer_weight_bytes": gpu_weight_bytes,
        "predicted_gpu_bytes": predicted_gpu_bytes,
        "system_ram_total_bytes": ram_total_bytes,
        "system_ram_avail_bytes": ram_avail_bytes,
        "warnings": warnings,
        "estimate_note": "Tensor bytes are read from the GGUF index. Dense KV and hybrid SSM/recurrent state use conservative upper-bound estimates. Runtime allocations can differ; the safety reserve is applied.",
    }

# =====================================================================
# LIFECYCLE — hard unload / load
# =====================================================================

def unload_current_model() -> None:
    """Completely flush the resident model to prevent VRAM fragmentation / OOM."""
    STATE.active_sampler_config = None
    if STATE.llm is not None:
        log.info(f"Unloading resident model '{STATE.loaded_model}' ...")
        try:
            chat_handler = getattr(STATE.llm, "chat_handler", None)
            if chat_handler is not None:
                STATE.llm.chat_handler = None
                del chat_handler
            del STATE.llm  # drop reference; llama_cpp frees on __del__
        except Exception as e:
            log.warning(f"Exception during model deletion: {e}")
        STATE.llm = None
        STATE.loaded_model = None
        STATE.loaded_at = None
        STATE.loaded_gpu_layers = None
        STATE.loaded_context_size = None
        STATE.loaded_kv_cache_type = None
        STATE.loaded_kv_cache_type_k = None
        STATE.loaded_kv_cache_type_v = None
        STATE.loaded_offload_kqv = None
        STATE.loaded_chat_format = None
        STATE.loaded_flash_attn = None
        STATE.loaded_mmproj = None
        STATE.loaded_vision_capable = False
        STATE.loaded_vram_bytes = 0
        STATE.prompt_opens_think = False
        STATE._think_handlers = {}

        # Aggressive flush: GC cycles + allocator release
        for _ in range(3):
            gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)  # best-effort Linux malloc trim
        except Exception:
            pass  # non-Linux or already trimmed
        time.sleep(0.5)
        log.info("Resident model flushed. VRAM released.")


def _extract_sampler_params(
    orig_init_sampler: Any,
    s_args: Tuple[Any, ...],
    s_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "top_k": 40,
        "top_p": 0.95,
        "min_p": 0.05,
        "typical_p": 1.0,
        "temp": 0.80,
        "repeat_penalty": 1.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "tfs_z": 1.0,
        "mirostat_mode": 0,
        "mirostat_eta": 0.1,
        "mirostat_tau": 5.0,
        "penalize_nl": True,
        "logits_processor": None,
        "grammar": None,
    }
    try:
        sig = inspect.signature(orig_init_sampler)
        if any(
            p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            for p in sig.parameters.values()
        ):
            raise ValueError("variadic signature")
        bound = sig.bind(*s_args, **s_kwargs)
        bound.apply_defaults()
        defaults.update(bound.arguments)
        return defaults
    except Exception:
        param_names = list(defaults.keys())
        for idx, val in enumerate(s_args):
            if idx < len(param_names):
                defaults[param_names[idx]] = val
        defaults.update(s_kwargs)
        return defaults


def _build_custom_sampler_chain(
    llm: Any,
    orig_init_sampler: Any,
    sampler_config: Optional[Dict[str, Any]],
    *s_args: Any,
    **s_kwargs: Any,
):
    """Build custom llama.cpp sampler chain supporting native DRY, XTC, and Mirostat."""
    cfg = sampler_config or {}
    dry_mult = float(cfg.get("dry_multiplier") or 0.0)
    xtc_prob = float(cfg.get("xtc_probability") or 0.0)
    sampler = None
    if (dry_mult > 0.0 or xtc_prob > 0.0) and llm is not None and getattr(llm, "_model", None) is not None:
        try:
            from llama_cpp import _internals as llama_internals

            params = _extract_sampler_params(orig_init_sampler, s_args, s_kwargs)
            candidate = llama_internals.LlamaSampler()
            if dry_mult > 0.0 and not hasattr(candidate, "add_dry"):
                raise AttributeError("LlamaSampler.add_dry unavailable")
            if xtc_prob > 0.0 and not hasattr(candidate, "add_xtc"):
                raise AttributeError("LlamaSampler.add_xtc unavailable")

            logits_processor = params.get("logits_processor")
            if logits_processor is not None:
                import numpy as np

                def apply_func(token_data_array: llama_cpp.llama_token_data_array_p):
                    size = token_data_array.contents.size
                    data_soa = token_data_array.contents.data
                    data_soa_address = ctypes.addressof(data_soa.contents)
                    recarray = np.recarray(
                        shape=(size,),
                        dtype=np.dtype(
                            [("id", np.intc), ("logit", np.single), ("p", np.single)],
                            align=True,
                        ),
                        buf=(llama_cpp.llama_token_data * size).from_address(data_soa_address),
                    )
                    for lp in logits_processor:
                        recarray.logit[:] = lp(llm._input_ids, recarray.logit)

                candidate.add_custom(apply_func)

            if dry_mult > 0.0:
                candidate.add_dry(
                    llm._model,
                    dry_mult,
                    float(cfg.get("dry_base", DRY_DEFAULT_BASE)),
                    int(cfg.get("dry_allowed_length", DRY_DEFAULT_ALLOWED_LENGTH)),
                    int(cfg.get("dry_penalty_last_n", DRY_DEFAULT_PENALTY_LAST_N)),
                    list(cfg.get("dry_sequence_breakers") or DRY_DEFAULT_SEQUENCE_BREAKERS),
                )

            candidate.add_penalties(
                n_vocab=llm._n_vocab,
                penalty_last_n=llm.last_n_tokens_size,
                penalty_repeat=float(params["repeat_penalty"]),
                penalty_freq=float(params["frequency_penalty"]),
                penalty_present=float(params["presence_penalty"]),
            )
            grammar = params.get("grammar")
            if grammar is not None:
                candidate.add_grammar(llm._model, grammar)

            temp = float(params["temp"])
            mirostat_mode = int(cfg.get("mirostat_mode", params["mirostat_mode"]) or 0)
            mirostat_tau = float(cfg.get("mirostat_tau", params["mirostat_tau"]) or 5.0)
            mirostat_eta = float(cfg.get("mirostat_eta", params["mirostat_eta"]) or 0.1)
            if temp < 0.0:
                candidate.add_dist(llm._seed)
            elif temp == 0.0:
                candidate.add_greedy()
            elif mirostat_mode == 1:
                candidate.add_mirostat(llm._n_vocab, llm._seed, mirostat_tau, mirostat_eta, 100)
            elif mirostat_mode == 2:
                candidate.add_mirostat_v2(llm._seed, mirostat_tau, mirostat_eta)
            else:
                min_keep = 1
                candidate.add_top_k(int(params["top_k"]))
                candidate.add_typical(float(params["typical_p"]), min_keep)
                candidate.add_min_p(float(params["min_p"]), min_keep)
                candidate.add_top_p(float(params["top_p"]), min_keep)
                if xtc_prob > 0.0:
                    candidate.add_xtc(
                        xtc_prob,
                        float(cfg.get("xtc_threshold", 0.1)),
                        min_keep,
                        int(llm._seed),
                    )
                candidate.add_temp(temp)
                candidate.add_dist(llm._seed)

            sampler = candidate
        except Exception as exc:
            log.warning(f"Custom sampler fallback to default chain: {exc}")
            sampler = None

    if sampler is None:
        sampler = orig_init_sampler(*s_args, **s_kwargs)
    return sampler


def _is_vram_oom_error(exc: Exception) -> bool:
    msg = str(exc or "").lower()
    return any(
        tok in msg
        for tok in ("out of memory", "oom", "cudamalloc", "vk_error_out_of", "failed to allocate", "not enough memory")
    )


def _build_load_attempts(preflight: Dict[str, Any], context_size: int) -> List[Dict[str, Any]]:
    """Build primary attempt plus automatic progressive fallbacks if allocation or arch compat fails."""
    init_ngl = max(0, int(preflight.get("n_gpu_layers") or 0))
    init_k_name = str(preflight.get("kv_cache_type_k") or preflight.get("kv_cache_type") or "F16").split("/")[0]
    init_v_name = str(preflight.get("kv_cache_type_v") or init_k_name)
    kv_fn = globals().get("_kv_type_code") or (
        lambda nm: {"F16": 1, "Q8_0": 8, "Q5_1": 7, "Q4_0": 2}.get(str(nm).upper(), 1)
    )
    init_k_type = int(preflight.get("kv_type_k") or kv_fn(init_k_name))
    init_v_type = int(preflight.get("kv_type_v") or kv_fn(init_v_name))
    init_fa = bool(preflight.get("flash_attn", False) and init_ngl > 0)
    init_okqv = bool(preflight.get("offload_kqv", init_ngl > 0) and init_ngl > 0)
    f16_t = kv_fn("F16")
    q8_t = kv_fn("Q8_0")
    q4_t = kv_fn("Q4_0")

    attempts: List[Dict[str, Any]] = []
    seen: Set[Tuple[Any, ...]] = set()

    def add(ngl: int, tk: int, tv: int, kn: str, vn: str, fa: bool, okqv: bool, mm_gpu: bool, ctx: int, reason: Optional[str]) -> None:
        key = (ngl, tk, tv, fa, okqv, mm_gpu, ctx)
        if key not in seen:
            seen.add(key)
            attempts.append({
                "n_gpu_layers": ngl,
                "kv_type_k": tk,
                "kv_type_v": tv,
                "kv_cache_type_k": kn,
                "kv_cache_type_v": vn,
                "kv_cache_type": kn if kn == vn else f"{kn}/{vn}",
                "flash_attn": fa,
                "offload_kqv": okqv,
                "mmproj_gpu": mm_gpu,
                "n_ctx": ctx,
                "reason": reason,
            })

    add(init_ngl, init_k_type, init_v_type, init_k_name, init_v_name, init_fa, init_okqv, init_ngl > 0, context_size, None)

    if init_ngl > 0:
        if init_fa and (init_k_name != "Q4_0" or init_v_name != "Q4_0"):
            if init_k_name == "F16" and init_v_name == "F16":
                add(init_ngl, q8_t, q8_t, "Q8_0", "Q8_0", True, init_okqv, True, context_size, "Stepped KV cache down to Q8_0 during load recovery.")
            add(init_ngl, q4_t, q4_t, "Q4_0", "Q4_0", True, init_okqv, True, context_size, "Stepped KV cache down to Q4_0 during load recovery.")
        if init_okqv:
            add(init_ngl, f16_t, f16_t, "F16", "F16", False, False, True, context_size, "Moved KV cache to system RAM (`offload_kqv=False`) to save VRAM.")
        if init_fa or init_k_name != "F16" or init_v_name != "F16":
            add(init_ngl, f16_t, f16_t, "F16", "F16", False, init_okqv, True, context_size, "Retried with F16 KV and flash-attn disabled for architecture compatibility.")
        for frac, tag in ((0.75, "75%"), (0.50, "50%"), (0.25, "25%")):
            step_ngl = max(1, int(init_ngl * frac))
            if step_ngl < init_ngl:
                add(
                    step_ngl,
                    q8_t if init_k_type == f16_t else init_k_type,
                    q8_t if init_v_type == f16_t else init_v_type,
                    "Q8_0" if init_k_name == "F16" else init_k_name,
                    "Q8_0" if init_v_name == "F16" else init_v_name,
                    init_fa,
                    True,
                    frac > 0.50,
                    context_size,
                    f"Stepped down GPU offload to {step_ngl} layers ({tag}) due to tight VRAM.",
                )
                add(
                    step_ngl,
                    f16_t,
                    f16_t,
                    "F16",
                    "F16",
                    False,
                    False,
                    False,
                    context_size,
                    f"Stepped down to {step_ngl} GPU layers with KV cache in system RAM.",
                )

    add(0, f16_t, f16_t, "F16", "F16", False, False, False, context_size, "Automatically fell back to CPU + system RAM loading.")
    if context_size > 4096:
        add(0, f16_t, f16_t, "F16", "F16", False, False, False, 4096, "Automatically lowered context length to 4096 for system RAM fit.")
    return attempts


def _build_think_handlers(llm: Llama) -> tuple[Dict[bool, Any], bool]:
    """For Jinja templates with enable_thinking (e.g. Qwen3.5), create think-on/off handlers."""
    try:
        from llama_cpp import llama_chat_format as lcf
    except Exception:
        return {}, False
    template = llm.metadata.get("tokenizer.chat_template")
    active_handler = getattr(llm, "chat_handler", None)
    is_mtmd = active_handler is not None and hasattr(active_handler, "enable_thinking")
    if not template or "enable_thinking" not in template or (not is_mtmd and llm.chat_format != "chat_template.default"):
        return {}, False

    eos_id = llm.token_eos()
    bos_id = llm.token_bos()
    eos_token = llm._model.token_get_text(eos_id) if eos_id != -1 else ""
    bos_token = llm._model.token_get_text(bos_id) if bos_id != -1 else ""

    class _ToggleThinkingFormatter(lcf.Jinja2ChatFormatter):
        def __init__(self, *args, enable_thinking: bool, **kwargs):
            super().__init__(*args, **kwargs)
            self.enable_thinking = enable_thinking

        def __call__(self, **kwargs):
            kwargs.setdefault("enable_thinking", self.enable_thinking)
            return super().__call__(**kwargs)

    prompt_opens_think = False
    formatter_on = _ToggleThinkingFormatter(
        template=template,
        eos_token=eos_token,
        bos_token=bos_token,
        stop_token_ids=[eos_id] if eos_id != -1 else None,
        enable_thinking=True,
    )
    try:
        sample = formatter_on(messages=[{"role": "user", "content": "hi"}]).prompt
        prompt_opens_think = sample.rstrip().endswith("<think>")
    except Exception:
        prompt_opens_think = False

    if is_mtmd:
        return {False: active_handler, True: active_handler}, prompt_opens_think

    handlers = {}
    for enabled in (False, True):
        formatter = _ToggleThinkingFormatter(
            template=template,
            eos_token=eos_token,
            bos_token=bos_token,
            stop_token_ids=[eos_id] if eos_id != -1 else None,
            enable_thinking=enabled,
        )
        handlers[enabled] = formatter.to_chat_handler()
    return handlers, prompt_opens_think


def _apply_thinking_mode(show_reasoning: bool) -> bool:
    """Switch Jinja enable_thinking if supported; returns whether prompt pre-opened <think>."""
    if STATE.llm is not None:
        active_handler = getattr(STATE.llm, "chat_handler", None)
        if active_handler is not None and hasattr(active_handler, "enable_thinking"):
            active_handler.enable_thinking = bool(show_reasoning)
            return bool(show_reasoning and STATE.prompt_opens_think)
        if STATE._think_handlers:
            handler = STATE._think_handlers.get(bool(show_reasoning))
            if handler is not None:
                STATE.llm._chat_handlers["chat_template.default"] = handler
                return bool(show_reasoning and STATE.prompt_opens_think)
    return False


def load_model(
    filename: str,
    context_size: int,
    chat_format: str = "auto",
    flash_attn: bool = True,
    mmproj_model: str = "auto",
    kv_cache_type_k: str = "auto",
    kv_cache_type_v: str = "auto",
    offload_kqv: Optional[bool] = None,
) -> tuple[dict, float]:
    """Unload any resident model, preflight the candidate, then load with automatic OOM recovery."""
    try:
        model_parts, _part_count = _resolve_model_path_and_parts(filename)
        path = model_parts[0]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not STATE.begin_operation():
        raise HTTPException(status_code=409, detail="A model change is already in progress.")

    try:
        unload_current_model()
        preflight = preflight_model(
            filename,
            context_size,
            flash_attn=flash_attn,
            mmproj_model=mmproj_model,
            kv_cache_type_k=kv_cache_type_k,
            kv_cache_type_v=kv_cache_type_v,
            offload_kqv=offload_kqv,
        )
        paired_mmproj = preflight.get("mmproj_model")
        vram_before = _measure_free_vram_bytes()
        t0 = time.perf_counter()
        attempts = _build_load_attempts(preflight, context_size)
        last_exc: Optional[Exception] = None
        chosen: Optional[Dict[str, Any]] = None
        last_oom_failed_ngl: Optional[int] = None
        cached_handlers: Dict[bool, Any] = {}
        active_handler = None
        effective_chat_format = None if chat_format == "auto" else chat_format

        log.info(
            f"Loading '{filename}' (preflight ngl={preflight['n_gpu_layers']}, n_ctx={context_size}, "
            f"kv={preflight['kv_cache_type']}, offload_kqv={preflight['offload_kqv']}, "
            f"flash_attn={preflight['flash_attn']}, mmproj={paired_mmproj or 'none'}) ..."
        )

        try:
            for attempt_idx, attempt in enumerate(attempts):
                if (
                    last_oom_failed_ngl is not None
                    and attempt["n_gpu_layers"] >= last_oom_failed_ngl
                    and attempt["offload_kqv"]
                ):
                    continue
                if attempt_idx > 0:
                    log.warning(
                        f"Retrying '{filename}' (attempt {attempt_idx + 1}): "
                        f"ngl={attempt['n_gpu_layers']}, kv={attempt['kv_cache_type']}, "
                        f"fa={attempt['flash_attn']}, kqv_gpu={attempt['offload_kqv']}, n_ctx={attempt['n_ctx']}"
                    )
                    gc.collect()
                    time.sleep(0.2)

                chat_handler = None
                effective_chat_format = None if chat_format == "auto" else chat_format
                if paired_mmproj:
                    if _GHoStMTMDChatHandler is None:
                        msg = f"Vision projector '{paired_mmproj}' found, but MTMDChatHandler is unavailable in llama-cpp-python."
                        log.warning(msg)
                        preflight.setdefault("warnings", []).append(msg)
                        preflight["mmproj_model"] = None
                        preflight["vision_capable"] = False
                        paired_mmproj = None
                    else:
                        mm_gpu = bool(attempt["mmproj_gpu"])
                        if mm_gpu not in cached_handlers:
                            clip_path = _resolve_mmproj_path(paired_mmproj) or (MODEL_DIR / paired_mmproj)
                            try:
                                cached_handlers[mm_gpu] = _GHoStMTMDChatHandler(
                                    clip_model_path=str(clip_path),
                                    use_gpu=mm_gpu,
                                    verbose=False,
                                    enable_thinking=False,
                                )
                            except Exception as mm_exc:
                                if mm_gpu:
                                    log.warning(f"Vision mmproj GPU init failed ({mm_exc}); falling back to CPU mmproj.")
                                    try:
                                        cached_handlers[mm_gpu] = _GHoStMTMDChatHandler(
                                            clip_model_path=str(clip_path),
                                            use_gpu=False,
                                            verbose=False,
                                            enable_thinking=False,
                                        )
                                    except Exception:
                                        continue
                                else:
                                    raise
                        chat_handler = cached_handlers[mm_gpu]
                        effective_chat_format = None

                attempt_ngl = int(attempt["n_gpu_layers"])
                llama_ngl = -1 if attempt_ngl >= int(preflight["total_layers"]) > 0 else attempt_ngl
                llama_kwargs: Dict[str, Any] = {
                    "model_path": str(path),
                    "n_gpu_layers": llama_ngl,
                    "n_ctx": int(attempt["n_ctx"]),
                    "n_threads": N_THREADS,
                    "n_batch": N_BATCH,
                    "last_n_tokens_size": 1024,
                    "type_k": int(attempt["kv_type_k"]),
                    "type_v": int(attempt["kv_type_v"]),
                    "offload_kqv": bool(attempt["offload_kqv"]),
                    "flash_attn": bool(attempt["flash_attn"]),
                    "chat_format": effective_chat_format,
                    "verbose": False,
                }
                if chat_handler is not None:
                    llama_kwargs["chat_handler"] = chat_handler

                try:
                    STATE.llm = Llama(**llama_kwargs)
                    if chat_handler is not None and STATE.llm is not None:
                        try:
                            chat_handler._init_mtmd_context(STATE.llm)
                        except Exception as mm_init_exc:
                            warn_msg = (
                                f"Vision projector '{paired_mmproj}' is incompatible with '{filename}' "
                                f"and was disabled (loaded in text-only mode): {mm_init_exc}"
                            )
                            log.warning(warn_msg)
                            preflight.setdefault("warnings", []).append(warn_msg)
                            STATE.llm.chat_handler = None
                            chat_handler = None
                            paired_mmproj = None
                            preflight["mmproj_model"] = None
                            preflight["vision_capable"] = False
                    chosen = attempt
                    active_handler = chat_handler
                    break
                except Exception as exc:
                    last_exc = exc
                    STATE.llm = None
                    if _is_vram_oom_error(exc) and attempt_ngl > 0:
                        last_oom_failed_ngl = attempt_ngl
                    log.warning(f"Load attempt {attempt_idx + 1} failed: {exc}")

            if chosen is None or STATE.llm is None:
                raise last_exc or RuntimeError("All model load attempts failed.")

            llm_ref = STATE.llm
            orig_init_sampler = llm_ref._init_sampler

            def _patched_init_sampler(*s_args, **s_kwargs):
                return _build_custom_sampler_chain(
                    llm_ref,
                    orig_init_sampler,
                    STATE.active_sampler_config,
                    *s_args,
                    **s_kwargs,
                )

            llm_ref._init_sampler = _patched_init_sampler
        except Exception as exc:
            log.error(f"Load failed: {exc}")
            log.error(traceback.format_exc())
            unload_current_model()
            raise HTTPException(status_code=500, detail=f"Model load failed: {exc}") from exc

        if chosen.get("reason"):
            preflight.setdefault("warnings", []).append(chosen["reason"])
        final_ngl = int(chosen["n_gpu_layers"])
        preflight["n_gpu_layers"] = final_ngl
        preflight["kv_type_k"] = int(chosen["kv_type_k"])
        preflight["kv_type_v"] = int(chosen["kv_type_v"])
        preflight["kv_type"] = int(chosen["kv_type_k"])
        preflight["kv_cache_type_k"] = str(chosen["kv_cache_type_k"])
        preflight["kv_cache_type_v"] = str(chosen["kv_cache_type_v"])
        preflight["kv_cache_type"] = str(chosen["kv_cache_type"])
        preflight["offload_kqv"] = bool(chosen["offload_kqv"])
        preflight["flash_attn"] = bool(chosen["flash_attn"])
        preflight["context_size"] = int(chosen["n_ctx"])

        vram_after = _measure_free_vram_bytes()
        measured_vram = max(0, vram_before - vram_after) if vram_before > 0 else 0
        dt = time.perf_counter() - t0
        STATE.loaded_model = filename
        STATE.loaded_at = time.time()
        STATE.load_seconds = dt
        STATE.loaded_gpu_layers = final_ngl
        STATE.loaded_context_size = int(chosen["n_ctx"])
        STATE.loaded_kv_cache_type = str(chosen["kv_cache_type"])
        STATE.loaded_kv_cache_type_k = str(chosen["kv_cache_type_k"])
        STATE.loaded_kv_cache_type_v = str(chosen["kv_cache_type_v"])
        STATE.loaded_offload_kqv = bool(chosen["offload_kqv"])
        STATE.loaded_chat_format = chat_format
        STATE.loaded_flash_attn = bool(chosen["flash_attn"])
        STATE.loaded_mmproj = paired_mmproj
        STATE.loaded_vision_capable = bool(paired_mmproj and active_handler is not None)
        STATE.loaded_vram_bytes = (
            max(int(preflight.get("predicted_gpu_bytes") or 0), measured_vram)
            if final_ngl > 0
            else 0
        )
        STATE._think_handlers, STATE.prompt_opens_think = _build_think_handlers(STATE.llm)
        log.info(
            f"Model '{filename}' resident (ngl={STATE.loaded_gpu_layers}, kv={STATE.loaded_kv_cache_type}, "
            f"kqv_gpu={STATE.loaded_offload_kqv}, vision={STATE.loaded_vision_capable}). Load time: {dt:.2f}s"
        )
        return preflight, dt
    finally:
        STATE.end_operation()


# =====================================================================
# CURATED MODEL CATALOG & HUGGINGFACE DOWNLOADER
# =====================================================================

_MODEL_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "qwen3-8b-q4km",
        "title": "Qwen3 8B Instruct (Q4_K_M)",
        "category": "Fast General + Reasoning",
        "repo_id": "Qwen/Qwen3-8B-GGUF",
        "filename": "Qwen3-8B-Q4_K_M.gguf",
        "save_as": "Qwen3-8B-Q4_K_M.gguf",
        "mmproj_filename": None,
        "mmproj_save_as": None,
        "size_gb": 4.68,
        "vram_note": "Fits cleanly in 8 GB VRAM",
        "vision": False,
        "description": "Sharp everyday chat, coding, and toggleable reasoning at high speed.",
    },
    {
        "id": "llama-3.1-8b-q4km",
        "title": "Meta Llama 3.1 8B Instruct (Q4_K_M)",
        "category": "Balanced Companion",
        "repo_id": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "filename": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "save_as": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "mmproj_filename": None,
        "mmproj_save_as": None,
        "size_gb": 4.58,
        "vram_note": "Fits cleanly in 8 GB VRAM",
        "vision": False,
        "description": "Classic instruction-following baseline.",
    },
    {
        "id": "qwen2.5-vl-7b-q4km",
        "title": "Qwen 2.5 VL 7B Instruct + Vision (Q4_K_M)",
        "category": "Vision + OCR + Chat",
        "repo_id": "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
        "filename": "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
        "save_as": "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
        "mmproj_filename": "mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
        "mmproj_save_as": "mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
        "size_gb": 5.15,
        "vram_note": "Recommended 8-12 GB VRAM (includes mmproj)",
        "vision": True,
        "description": "Understands screenshots, documents, photos, and UI mockups.",
    },
    {
        "id": "gemma-3-4b-vision-q4km",
        "title": "Gemma 3 4B IT + Vision (Q4_K_M)",
        "category": "Compact Vision",
        "repo_id": "ggml-org/gemma-3-4b-it-GGUF",
        "filename": "gemma-3-4b-it-Q4_K_M.gguf",
        "save_as": "gemma-3-4b-it-Q4_K_M.gguf",
        "mmproj_filename": "mmproj-model-f16.gguf",
        "mmproj_save_as": "gemma-3-4b-it-mmproj-f16.gguf",
        "size_gb": 3.11,
        "vram_note": "Fits in 6 GB VRAM (includes mmproj)",
        "vision": True,
        "description": "Lightweight Google Gemma 3 model paired with its vision projector.",
    },
    {
        "id": "mistral-nemo-12b-q4km",
        "title": "Mistral Nemo 12B Instruct (Q4_K_M)",
        "category": "12B General",
        "repo_id": "bartowski/Mistral-Nemo-Instruct-2407-GGUF",
        "filename": "Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
        "save_as": "Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
        "mmproj_filename": None,
        "mmproj_save_as": None,
        "size_gb": 6.96,
        "vram_note": "Best on 12-16 GB VRAM",
        "vision": False,
        "description": "Strong 12B baseline with long-context stability.",
    },
]

_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_QUANT_QUERY_RE = re.compile(
    r"(?:^|[\s_-])((?:i?q[2-8](?:_[a-z0-9_]+)?)|f16|bf16)(?=$|[\s_-])",
    re.IGNORECASE,
)


def _search_hf_gguf_repos(query: str, limit: int = 12) -> Dict[str, Any]:
    raw = str(query or "").strip()
    if not raw:
        raise HTTPException(
            status_code=400,
            detail="Enter a model name, keyword, or owner/repo to search.",
        )
    capped_limit = max(1, min(int(limit or 12), 25))
    quant_match = _QUANT_QUERY_RE.search(raw)
    preferred_quant = quant_match.group(1).lower() if quant_match else ""

    import requests

    def _fetch(term: str) -> List[Dict[str, Any]]:
        resp = requests.get(
            "https://huggingface.co/api/models",
            params={
                "search": term,
                "filter": "gguf",
                "sort": "downloads",
                "direction": -1,
                "limit": capped_limit,
            },
            headers={"User-Agent": "GHoSt-Terminal/1.2"},
            timeout=12,
        )
        resp.raise_for_status()
        payload = resp.json()
        return payload if isinstance(payload, list) else []

    try:
        candidates = _fetch(raw)
        if len(candidates) < 3 and preferred_quant:
            broad = re.sub(r"[\s_-]+", " ", _QUANT_QUERY_RE.sub(" ", raw)).strip()
            if len(broad) >= 2 and broad.lower() != raw.lower():
                candidates = candidates + _fetch(broad)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"HuggingFace search failed: {exc}") from exc

    merged: Dict[str, Dict[str, Any]] = {}
    for item in candidates:
        if not isinstance(item, dict) or item.get("private"):
            continue
        repo_id = str(item.get("id") or "").strip()
        if not repo_id or repo_id in merged:
            continue
        merged[repo_id] = {
            "repo_id": repo_id,
            "downloads": int(item.get("downloads") or 0),
            "likes": int(item.get("likes") or 0),
            "gated": bool(item.get("gated")),
        }

    results = sorted(
        merged.values(),
        key=lambda row: (row["downloads"], row["likes"]),
        reverse=True,
    )[:capped_limit]
    return {
        "query": raw,
        "preferred_quant": preferred_quant,
        "results": results,
    }


def _validate_hf_repo_id(repo_id: str) -> str:
    clean = str(repo_id or "").strip()
    if clean.startswith("https://huggingface.co/"):
        clean = clean[len("https://huggingface.co/"):].strip("/")
    elif clean.startswith("http://huggingface.co/"):
        clean = clean[len("http://huggingface.co/"):].strip("/")
    parts = [p for p in clean.split("/") if p]
    if len(parts) >= 2:
        clean = f"{parts[0]}/{parts[1]}"
    if not _HF_REPO_ID_RE.match(clean):
        raise HTTPException(status_code=400, detail="Invalid HuggingFace repo ID. Expected 'owner/repo'.")
    return clean


def _safe_local_model_name(name: str, fallback: str = "") -> str:
    raw = Path(str(name or fallback or "").strip()).name
    if not raw or "/" in raw or "\\" in raw or ".." in raw or not raw.lower().endswith(".gguf"):
        raise HTTPException(status_code=400, detail="Model filename must end in .gguf without path separators.")
    return raw


def _resolve_download_target_dir(requested_dir: Optional[str] = None) -> Path:
    req = str(requested_dir or "").strip()
    if req:
        cand = Path(os.path.realpath(req))
        if not cand.is_dir():
            raise HTTPException(status_code=400, detail=f"Download directory does not exist: {req}")
        return cand
    settings = load_settings()
    stored = str(settings.get("download_dir") or "").strip()
    if stored:
        cand = Path(os.path.realpath(stored))
        if cand.is_dir():
            return cand
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return MODEL_DIR


def _list_hf_repo_ggufs(repo_id: str) -> Dict[str, Any]:
    clean_repo = _validate_hf_repo_id(repo_id)
    siblings: List[Tuple[str, int]] = []
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(clean_repo, files_metadata=True)
        for sib in getattr(info, "siblings", None) or []:
            rfilename = str(getattr(sib, "rfilename", "") or "")
            size_bytes = int(getattr(sib, "size", 0) or 0)
            if rfilename:
                siblings.append((rfilename, size_bytes))
    except Exception:
        import requests

        try:
            resp = requests.get(
                f"https://huggingface.co/api/models/{clean_repo}?blobs=true",
                headers={"User-Agent": "GHoSt-Terminal/1.2"},
                timeout=12,
            )
            resp.raise_for_status()
            payload = resp.json()
            for sib in payload.get("siblings") or []:
                if isinstance(sib, dict):
                    rfilename = str(sib.get("rfilename") or "")
                    size_bytes = int(sib.get("size") or 0)
                    if rfilename:
                        siblings.append((rfilename, size_bytes))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not inspect HuggingFace repo '{clean_repo}': {exc}") from exc

    raw_models: List[Dict[str, Any]] = []
    mmprojs: List[Dict[str, Any]] = []
    split_sizes: Dict[Tuple[str, int], int] = {}
    splitter = globals().get("parse_split_gguf_name")

    for rfilename, size_bytes in siblings:
        if not rfilename.lower().endswith(".gguf"):
            continue
        entry = {
            "filename": rfilename,
            "local_name": Path(rfilename).name,
            "size_bytes": size_bytes,
            "size_gb": round(size_bytes / GIB, 2),
        }
        if _is_mmproj_filename(rfilename):
            mmprojs.append(entry)
        else:
            split_info = splitter(Path(rfilename).name) if callable(splitter) else None
            if split_info:
                prefix, _part, total = split_info
                split_key = (f"{Path(rfilename).parent.as_posix()}/{prefix.lower()}", total)
                split_sizes[split_key] = split_sizes.get(split_key, 0) + size_bytes
            raw_models.append(entry)

    models: List[Dict[str, Any]] = []
    for entry in raw_models:
        split_info = splitter(entry["local_name"]) if callable(splitter) else None
        if split_info:
            prefix, part, total = split_info
            if part != 1:
                continue
            split_key = (f"{Path(entry['filename']).parent.as_posix()}/{prefix.lower()}", total)
            total_size = split_sizes.get(split_key, entry["size_bytes"])
            entry = {
                **entry,
                "size_bytes": total_size,
                "size_gb": round(total_size / GIB, 2),
                "part_count": total,
            }
        models.append(entry)
    return {"repo_id": clean_repo, "models": models, "mmprojs": mmprojs}


def _check_download_disk_space(required_bytes: int, target_dir: Optional[Path] = None, label: str = "model") -> None:
    if required_bytes <= 0:
        return
    dest_dir = Path(target_dir) if target_dir is not None else MODEL_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = int(shutil.disk_usage(dest_dir).free)
    safety_margin = 128 * 1024 * 1024
    if free_bytes < required_bytes + safety_margin:
        raise RuntimeError(
            f"Insufficient free disk space in {dest_dir} for {label} "
            f"(need ~{required_bytes / GIB:.2f} GB, only {free_bytes / GIB:.2f} GB free)."
        )


def _validate_gguf_magic(file_path: Path) -> None:
    """Ensure downloaded file starts with the 4-byte `GGUF` magic header."""
    with open(file_path, "rb") as fh:
        magic = fh.read(4)
    if magic != b"GGUF":
        raise RuntimeError(
            f"Downloaded file '{file_path.name}' does not have a valid GGUF header (found {magic!r})."
        )


def _write_hf_stream(
    resp: Any,
    part_path: Path,
    target: Path,
    stage_label: str,
    resume_offset: int,
    t_start: float,
    cancel_event: threading.Event,
) -> Path:
    content_len = int(resp.headers.get("Content-Length") or 0)
    total_bytes = (resume_offset + content_len) if content_len > 0 else 0
    downloaded = resume_offset
    mode = "ab" if resume_offset > 0 else "wb"
    session_bytes = 0

    with open(part_path, mode) as out_f:
        for chunk in resp.iter_content(chunk_size=512 * 1024):
            if cancel_event.is_set():
                raise RuntimeError("Download cancelled by user.")
            if not chunk:
                continue
            out_f.write(chunk)
            chunk_len = len(chunk)
            downloaded += chunk_len
            session_bytes += chunk_len
            elapsed = max(0.05, time.perf_counter() - t_start)
            speed_mbps = (session_bytes / (1024 * 1024)) / elapsed
            pct = (downloaded / total_bytes * 100.0) if total_bytes > 0 else 0.0
            with MODEL_DOWNLOAD_STATE._lock:
                MODEL_DOWNLOAD_STATE.stage = stage_label
                MODEL_DOWNLOAD_STATE.downloaded_bytes = downloaded
                MODEL_DOWNLOAD_STATE.total_bytes = total_bytes
                MODEL_DOWNLOAD_STATE.progress_pct = pct
                MODEL_DOWNLOAD_STATE.speed_mbps = speed_mbps

    _validate_gguf_magic(part_path)
    os.replace(part_path, target)
    return target


def _stream_hf_file(
    repo_id: str,
    remote_filename: str,
    local_filename: str,
    stage_label: str,
    cancel_event: threading.Event,
    target_dir: Optional[Path] = None,
) -> Path:
    import requests as req_lib

    dest_dir = Path(target_dir) if target_dir is not None else MODEL_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = (dest_dir / local_filename).resolve()
    if target.parent != dest_dir.resolve():
        raise ValueError("Invalid target path.")
    if target.is_file() and target.stat().st_size > 0:
        _validate_gguf_magic(target)
        return target

    part_path = target.with_name(f"{target.name}.part")
    encoded_file = quote(str(remote_filename).lstrip("/"), safe="/")
    url = f"https://huggingface.co/{repo_id}/resolve/main/{encoded_file}"

    existing = part_path.stat().st_size if part_path.is_file() else 0
    headers: Dict[str, str] = {"User-Agent": "GHoSt-Terminal/1.2"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    t_start = time.perf_counter()
    with req_lib.get(url, headers=headers, stream=True, timeout=(20, 90), allow_redirects=True) as resp:
        if resp.status_code == 416 and existing > 0:
            part_path.unlink(missing_ok=True)
            existing = 0
            headers.pop("Range", None)
            with req_lib.get(url, headers=headers, stream=True, timeout=(20, 90), allow_redirects=True) as resp2:
                resp2.raise_for_status()
                _check_download_disk_space(int(resp2.headers.get("Content-Length") or 0), dest_dir, local_filename)
                return _write_hf_stream(resp2, part_path, target, stage_label, existing, t_start, cancel_event)
        resp.raise_for_status()
        if resp.status_code == 200 and existing > 0:
            existing = 0
        _check_download_disk_space(int(resp.headers.get("Content-Length") or 0), dest_dir, local_filename)
        return _write_hf_stream(resp, part_path, target, stage_label, existing, t_start, cancel_event)


def _run_model_download_worker(
    repo_id: str,
    filename: str,
    save_as: str,
    mmproj_filename: str,
    mmproj_save_as: str,
    target_dir: Path,
) -> None:
    splitter = globals().get("parse_split_gguf_name")
    try:
        split_info = splitter(Path(filename).name) if callable(splitter) else None
        if split_info and split_info[1] == 1:
            prefix, _, total = split_info
            save_split = splitter(save_as) if callable(splitter) else None
            save_prefix = save_split[0] if save_split else prefix
            remote_dir = str(Path(filename).parent.as_posix())
            for part_idx in range(1, total + 1):
                part_name = f"{prefix}-{part_idx:05d}-of-{total:05d}.gguf"
                remote_part = f"{remote_dir}/{part_name}" if remote_dir and remote_dir != "." else part_name
                local_part = f"{save_prefix}-{part_idx:05d}-of-{total:05d}.gguf"
                _stream_hf_file(
                    repo_id=repo_id,
                    remote_filename=remote_part,
                    local_filename=local_part,
                    stage_label=f"Downloading {local_part} (part {part_idx}/{total})",
                    cancel_event=MODEL_DOWNLOAD_STATE.cancel_event,
                    target_dir=target_dir,
                )
        else:
            _stream_hf_file(
                repo_id=repo_id,
                remote_filename=filename,
                local_filename=save_as,
                stage_label=f"Downloading {save_as}",
                cancel_event=MODEL_DOWNLOAD_STATE.cancel_event,
                target_dir=target_dir,
            )
        if mmproj_filename and mmproj_save_as:
            _stream_hf_file(
                repo_id=repo_id,
                remote_filename=mmproj_filename,
                local_filename=mmproj_save_as,
                stage_label=f"Downloading vision projector {mmproj_save_as}",
                cancel_event=MODEL_DOWNLOAD_STATE.cancel_event,
                target_dir=target_dir,
            )
        with MODEL_DOWNLOAD_STATE._lock:
            MODEL_DOWNLOAD_STATE.running = False
            MODEL_DOWNLOAD_STATE.stage = "Complete"
            MODEL_DOWNLOAD_STATE.progress_pct = 100.0
            MODEL_DOWNLOAD_STATE.error = None
    except Exception as exc:
        log.warning(f"Model download stopped: {exc}")
        with MODEL_DOWNLOAD_STATE._lock:
            MODEL_DOWNLOAD_STATE.running = False
            MODEL_DOWNLOAD_STATE.stage = "Cancelled" if MODEL_DOWNLOAD_STATE.cancel_event.is_set() else "Error"
            MODEL_DOWNLOAD_STATE.error = str(exc)

# =====================================================================
# API SCHEMA — exact OpenAI-compatible request/response
# =====================================================================

class Message(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: StrictStr
    content: Any = None
    name: Optional[StrictStr] = None
    tool_call_id: Optional[StrictStr] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    function_call: Optional[Dict[str, Any]] = None


class JsonSchemaSpec(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    name: StrictStr = Field(min_length=1, max_length=128)
    schema_definition: Dict[str, Any] = Field(alias="schema")
    description: Optional[StrictStr] = None
    strict: Optional[bool] = None


class ResponseFormat(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["text", "json_object", "json_schema"]
    json_schema: Optional[JsonSchemaSpec] = None

    @model_validator(mode="after")
    def require_json_schema_payload(self):
        if self.type == "json_schema" and self.json_schema is None:
            raise ValueError("response_format.json_schema is required for json_schema output")
        return self


class ToolFunctionSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: StrictStr = Field(min_length=1, max_length=128)
    description: Optional[StrictStr] = None
    parameters: Optional[Dict[str, Any]] = None
    strict: Optional[bool] = None


class ToolSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["function"]
    function: ToolFunctionSpec

ChatFormat = Literal[
    "auto", "llama-2", "llama-3", "alpaca", "qwen", "vicuna", "oasst_llama",
    "baichuan-2", "baichuan", "openbuddy", "redpajama-incite", "snoozy",
    "phind", "intel", "open-orca", "mistrallite", "zephyr", "pygmalion",
    "chatml", "mistral-instruct", "chatglm3", "openchat", "saiga", "gemma",
]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: StrictStr
    messages: List[Message]
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_k: Optional[StrictInt] = Field(default=None, ge=0, le=200)
    repeat_penalty: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    presence_penalty: Optional[float] = Field(default=None, ge=-2.0, le=2.0)
    dry_multiplier: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    dry_base: Optional[float] = Field(default=None, ge=1.0, le=4.0)
    dry_allowed_length: Optional[StrictInt] = Field(default=None, ge=1, le=16)
    dry_penalty_last_n: Optional[StrictInt] = Field(default=None, ge=-1, le=8192)
    xtc_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    xtc_threshold: Optional[float] = Field(default=None, ge=0.0, le=0.5)
    mirostat_mode: Optional[StrictInt] = Field(default=None, ge=0, le=2)
    mirostat_tau: Optional[float] = Field(default=None, ge=0.0, le=20.0)
    mirostat_eta: Optional[float] = Field(default=None, ge=0.01, le=1.0)
    max_tokens: Optional[StrictInt] = Field(default=None, ge=1, le=MAX_N_CTX)
    max_completion_tokens: Optional[StrictInt] = Field(default=None, ge=1, le=MAX_N_CTX)
    stream: Optional[bool] = False
    stop: Optional[Union[str, List[str]]] = None
    seed: Optional[StrictInt] = None
    show_reasoning: Optional[bool] = None
    use_web: Optional[bool] = None
    web_cite_sources: Optional[bool] = None
    response_format: Optional[ResponseFormat] = None
    tools: Optional[List[ToolSpec]] = None
    tool_choice: Optional[Union[Literal["none", "auto", "required"], Dict[str, Any]]] = None


class LoadRequest(BaseModel):
    model: StrictStr = Field(min_length=1, max_length=1024)
    n_ctx: StrictInt = Field(default=DEFAULT_N_CTX, ge=MIN_N_CTX, le=MAX_N_CTX)
    chat_format: ChatFormat = "auto"
    flash_attn: bool = True
    mmproj_model: StrictStr = Field(default="auto", max_length=1024)
    kv_cache_type_k: Literal["auto", "F16", "Q8_0", "Q5_1", "Q4_0"] = "auto"
    kv_cache_type_v: Literal["auto", "F16", "Q8_0", "Q5_1", "Q4_0"] = "auto"
    offload_kqv: Optional[bool] = None


class PreflightRequest(BaseModel):
    model: StrictStr = Field(min_length=1, max_length=1024)
    n_ctx: StrictInt = Field(default=DEFAULT_N_CTX, ge=MIN_N_CTX, le=MAX_N_CTX)
    flash_attn: bool = True
    mmproj_model: StrictStr = Field(default="auto", max_length=1024)
    kv_cache_type_k: Literal["auto", "F16", "Q8_0", "Q5_1", "Q4_0"] = "auto"
    kv_cache_type_v: Literal["auto", "F16", "Q8_0", "Q5_1", "Q4_0"] = "auto"
    offload_kqv: Optional[bool] = None


class ModelDirRequest(BaseModel):
    path: StrictStr = Field(min_length=1, max_length=1024)


class ExternalModelRequest(BaseModel):
    path: StrictStr = Field(min_length=1, max_length=1024)


class ModelDownloadRequest(BaseModel):
    catalog_id: Optional[StrictStr] = Field(default=None, max_length=64)
    repo_id: Optional[StrictStr] = Field(default=None, max_length=255)
    filename: Optional[StrictStr] = Field(default=None, max_length=255)
    save_as: Optional[StrictStr] = Field(default=None, max_length=255)
    mmproj_filename: Optional[StrictStr] = Field(default=None, max_length=255)
    mmproj_save_as: Optional[StrictStr] = Field(default=None, max_length=255)
    target_dir: Optional[StrictStr] = Field(default=None, max_length=1024)


class TTSRequest(BaseModel):
    text: StrictStr = Field(min_length=1, max_length=20000)
    voice: StrictStr = Field(default="silas", max_length=64)
    play_on_host: Optional[bool] = True


class LoaderSettings(BaseModel):
    model: StrictStr = Field(default=DEFAULT_SETTINGS["model"], min_length=1, max_length=1024)
    mmproj_model: StrictStr = Field(default="auto", max_length=1024)
    chat_format: ChatFormat = "auto"
    system_prompt: StrictStr = Field(default=DEFAULT_SETTINGS["system_prompt"], max_length=12000)
    tts_voice: StrictStr = Field(default="silas", min_length=1, max_length=64)
    mic_device: StrictStr = Field(default="auto", max_length=128)
    flash_attn: bool = True
    kv_cache_type_k: Literal["auto", "F16", "Q8_0", "Q5_1", "Q4_0"] = "auto"
    kv_cache_type_v: Literal["auto", "F16", "Q8_0", "Q5_1", "Q4_0"] = "auto"
    offload_kqv: Optional[bool] = None
    download_dir: StrictStr = Field(default="", max_length=1024)
    show_reasoning: bool = False
    ui_theme: Literal["ghost-cyan", "paper-light", "phosphor-amber", "blood-moon", "stealth-mono"] = "ghost-cyan"
    ui_icon_style: Literal["auto", "custom", "minimal"] = "auto"
    web_enabled: bool = False
    web_provider: Literal["auto", "searxng", "brave", "tavily"] = "auto"
    web_searxng_url: StrictStr = Field(default="", max_length=512)
    web_api_key: StrictStr = Field(default="", max_length=512)
    web_search_mode: Literal["smart", "always", "url_only"] = "smart"
    web_cite_sources: bool = True
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    min_p: float = Field(default=0.05, ge=0.0, le=1.0)
    top_k: StrictInt = Field(default=40, ge=0, le=200)
    repeat_penalty: float = Field(default=1.0, ge=0.0, le=2.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    dry_multiplier: float = Field(default=0.0, ge=0.0, le=5.0)
    dry_base: float = Field(default=1.75, ge=1.0, le=4.0)
    dry_allowed_length: StrictInt = Field(default=2, ge=1, le=16)
    dry_penalty_last_n: StrictInt = Field(default=1024, ge=-1, le=8192)
    xtc_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    xtc_threshold: float = Field(default=0.1, ge=0.0, le=0.5)
    mirostat_mode: StrictInt = Field(default=0, ge=0, le=2)
    mirostat_tau: float = Field(default=5.0, ge=0.0, le=20.0)
    mirostat_eta: float = Field(default=0.1, ge=0.01, le=1.0)
    seed: Optional[StrictInt] = None
    max_tokens: StrictInt = Field(default=512, ge=1, le=MAX_UI_MAX_TOKENS)
    stop_sequences: StrictStr = Field(default="", max_length=2000)
    n_ctx: StrictInt = Field(default=DEFAULT_N_CTX, ge=MIN_N_CTX, le=MAX_N_CTX)


class AnthropicMessagesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: StrictStr = Field(default="ghost-local", min_length=1, max_length=255)
    messages: List[Dict[str, Any]]
    system: Optional[Union[str, List[Dict[str, Any]]]] = None
    max_tokens: StrictInt = Field(default=1024, ge=1, le=MAX_N_CTX)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_k: Optional[StrictInt] = Field(default=None, ge=0, le=200)
    stop_sequences: Optional[List[str]] = None
    stream: Optional[bool] = False
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    metadata: Optional[Dict[str, Any]] = None


def load_settings() -> dict:
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        return LoaderSettings.model_validate({**DEFAULT_SETTINGS, **data}).model_dump()
    except FileNotFoundError:
        return dict(DEFAULT_SETTINGS)
    except Exception as exc:
        log.warning("Ignoring invalid loader settings: %s", exc)
        return dict(DEFAULT_SETTINGS)


def save_settings(settings: LoaderSettings) -> dict:
    data = settings.model_dump()
    temporary_path = SETTINGS_PATH.with_name(SETTINGS_PATH.name + ".tmp")
    temporary_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary_path, SETTINGS_PATH)
    return data


app = FastAPI(title="GHoSt Terminal", version="1.1.0", docs_url=None, redoc_url=None)


@app.get("/")
def loader_page():
    if not HTML_PATH.is_file():
        raise HTTPException(status_code=500, detail=f"Terminal UI not found: {HTML_PATH}")
    return FileResponse(HTML_PATH, media_type="text/html")


@app.get("/assets/icons/{filename}")
def loader_icon_asset(filename: str):
    safe_name = Path(filename).name
    path = ASSET_DIR / "icons" / safe_name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Icon asset not found.")
    return FileResponse(path, headers={"Cache-Control": "no-cache"})


@app.get("/assets/{filename}")
def loader_asset(filename: str):
    safe_name = Path(filename).name
    path = ASSET_DIR / safe_name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Asset not found.")
    return FileResponse(path)


@app.get("/v1/settings")
def get_settings():
    return load_settings()


@app.post("/v1/settings")
def update_settings(settings: LoaderSettings):
    return save_settings(settings)


def _pick_native_directory() -> Optional[str]:
    try:
        import webview

        windows = getattr(webview, "windows", None) or []
        if windows:
            picked = windows[0].create_file_dialog(webview.FOLDER_DIALOG)
            if picked and len(picked) > 0:
                return str(picked[0])
    except Exception:
        pass
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        chosen = filedialog.askdirectory(title="Select GGUF Models Folder")
        root.destroy()
        return str(chosen) if chosen else None
    except Exception:
        return None


def _pick_native_gguf_file() -> Optional[str]:
    try:
        import webview

        windows = getattr(webview, "windows", None) or []
        if windows:
            picked = windows[0].create_file_dialog(
                webview.OPEN_DIALOG,
                allow_multiple=False,
                file_types=("GGUF Models (*.gguf)",),
            )
            if picked and len(picked) > 0:
                return str(picked[0])
    except Exception:
        pass
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        chosen = filedialog.askopenfilename(
            title="Mount External GGUF Model",
            filetypes=[("GGUF Model Files", "*.gguf"), ("All Files", "*.*")],
        )
        root.destroy()
        return str(chosen) if chosen else None
    except Exception:
        return None


def _register_external_gguf_path(raw_path: str) -> Dict[str, Any]:
    raw = str(raw_path or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="File path is empty.")
    resolved = Path(os.path.realpath(raw))
    if not resolved.is_file() or not resolved.name.lower().endswith(".gguf"):
        raise HTTPException(status_code=400, detail="Select an existing .gguf file.")
    _EXTERNAL_MOUNTED_FILES[str(resolved).lower()] = resolved
    models = scan_models()
    entry = next((m for m in models if os.path.realpath(str(m.get("path") or "")).lower() == str(resolved).lower()), None)
    return {
        "status": "registered",
        "path": str(resolved),
        "model": entry,
        "models": models,
        "mmprojs": scan_mmproj_files(),
    }


@app.get("/v1/models")
def list_models():
    models = scan_models()
    mmprojs = scan_mmproj_files()
    dirs = get_all_model_dirs(MODEL_DIR, registry_path=SUITE_PATHS_FILE) if callable(get_all_model_dirs) else [{"path": str(MODEL_DIR), "exists": MODEL_DIR.is_dir(), "builtin": True, "source": "local"}]
    log.info(f"GET /v1/models -> {len(models)} GGUF file(s), {len(mmprojs)} mmproj(s) across {len(dirs)} dir(s).")
    return {"object": "list", "data": models, "mmprojs": mmprojs, "model_dirs": dirs}


@app.get("/v1/models/dirs")
def list_model_dirs():
    dirs = get_all_model_dirs(MODEL_DIR, registry_path=SUITE_PATHS_FILE) if callable(get_all_model_dirs) else [{"path": str(MODEL_DIR), "exists": MODEL_DIR.is_dir(), "builtin": True, "source": "local"}]
    return {"registry_file": str(SUITE_PATHS_FILE), "dirs": dirs}


@app.post("/v1/models/dirs")
def add_model_dir_endpoint(req: ModelDirRequest):
    if not callable(add_suite_model_dir):
        raise HTTPException(status_code=501, detail="model_registry module is unavailable.")
    try:
        dirs = add_suite_model_dir(req.path, MODEL_DIR, registry_path=SUITE_PATHS_FILE)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"registry_file": str(SUITE_PATHS_FILE), "dirs": dirs, "models": scan_models(), "mmprojs": scan_mmproj_files()}


@app.post("/v1/models/dirs/remove")
def remove_model_dir_endpoint(req: ModelDirRequest):
    if not callable(remove_suite_model_dir):
        raise HTTPException(status_code=501, detail="model_registry module is unavailable.")
    try:
        dirs = remove_suite_model_dir(req.path, MODEL_DIR, registry_path=SUITE_PATHS_FILE)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"registry_file": str(SUITE_PATHS_FILE), "dirs": dirs, "models": scan_models(), "mmprojs": scan_mmproj_files()}


@app.post("/v1/models/dirs/pick")
def pick_model_dir_endpoint():
    if not callable(add_suite_model_dir):
        raise HTTPException(status_code=501, detail="model_registry module is unavailable.")
    chosen = _pick_native_directory()
    if not chosen:
        return {"cancelled": True, "dirs": get_all_model_dirs(MODEL_DIR, registry_path=SUITE_PATHS_FILE)}
    dirs = add_suite_model_dir(chosen, MODEL_DIR, registry_path=SUITE_PATHS_FILE)
    return {
        "cancelled": False,
        "added": chosen,
        "dirs": dirs,
        "models": scan_models(),
        "mmprojs": scan_mmproj_files(),
    }


@app.post("/v1/models/external/pick")
def pick_external_model_endpoint():
    chosen = _pick_native_gguf_file()
    if not chosen:
        return {"cancelled": True}
    payload = _register_external_gguf_path(chosen)
    payload["cancelled"] = False
    return payload


@app.post("/v1/models/external/register")
def register_external_model_endpoint(req: ExternalModelRequest):
    return _register_external_gguf_path(req.path)


@app.get("/v1/models/catalog")
def models_catalog():
    return {
        "catalog": _MODEL_CATALOG,
        "local_models": [m["id"] for m in scan_models()],
        "local_mmprojs": [m["id"] for m in scan_mmproj_files()],
        "model_dirs": get_all_model_dirs(MODEL_DIR, registry_path=SUITE_PATHS_FILE) if callable(get_all_model_dirs) else [],
    }


@app.get("/v1/models/hf-search")
def models_hf_search(q: str, limit: int = 12):
    return _search_hf_gguf_repos(q, limit=limit)


@app.get("/v1/models/hf-files")
def models_hf_files(repo_id: str):
    return _list_hf_repo_ggufs(repo_id)


@app.get("/v1/models/download/status")
def models_download_status():
    return MODEL_DOWNLOAD_STATE.snapshot()


@app.post("/v1/models/download")
def models_download_start(req: ModelDownloadRequest):
    target_dir = _resolve_download_target_dir(req.target_dir)
    if req.catalog_id:
        preset = next((c for c in _MODEL_CATALOG if c["id"] == req.catalog_id), None)
        if preset is None:
            raise HTTPException(status_code=404, detail=f"Catalog preset '{req.catalog_id}' not found.")
        repo_id = preset["repo_id"]
        filename = preset["filename"]
        save_as = preset["save_as"]
        mmproj_filename = preset.get("mmproj_filename") or ""
        mmproj_save_as = preset.get("mmproj_save_as") or ""
        try:
            _check_download_disk_space(int(float(preset.get("size_gb") or 0) * GIB), target_dir, save_as)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        if not req.repo_id or not req.filename:
            raise HTTPException(status_code=400, detail="Provide either catalog_id or repo_id + filename.")
        repo_id = _validate_hf_repo_id(req.repo_id)
        filename = str(req.filename).strip()
        if ".." in filename or filename.startswith("/") or filename.startswith("\\"):
            raise HTTPException(status_code=400, detail="Invalid remote filename.")
        save_as = _safe_local_model_name(req.save_as or Path(filename).name)
        mmproj_filename = str(req.mmproj_filename or "").strip()
        if mmproj_filename and (".." in mmproj_filename or mmproj_filename.startswith("/") or mmproj_filename.startswith("\\")):
            raise HTTPException(status_code=400, detail="Invalid remote mmproj filename.")
        mmproj_save_as = (
            _safe_local_model_name(req.mmproj_save_as or Path(mmproj_filename).name)
            if mmproj_filename
            else ""
        )

    with MODEL_DOWNLOAD_STATE._lock:
        if MODEL_DOWNLOAD_STATE.running:
            raise HTTPException(status_code=409, detail="A model download is already in progress.")
        MODEL_DOWNLOAD_STATE.cancel_event.clear()
        MODEL_DOWNLOAD_STATE.running = True
        MODEL_DOWNLOAD_STATE.stage = f"Connecting to {repo_id}..."
        MODEL_DOWNLOAD_STATE.repo_id = repo_id
        MODEL_DOWNLOAD_STATE.filename = save_as
        MODEL_DOWNLOAD_STATE.mmproj_filename = mmproj_save_as
        MODEL_DOWNLOAD_STATE.target_dir = str(target_dir)
        MODEL_DOWNLOAD_STATE.downloaded_bytes = 0
        MODEL_DOWNLOAD_STATE.total_bytes = 0
        MODEL_DOWNLOAD_STATE.progress_pct = 0.0
        MODEL_DOWNLOAD_STATE.speed_mbps = 0.0
        MODEL_DOWNLOAD_STATE.error = None

    threading.Thread(
        target=_run_model_download_worker,
        args=(repo_id, filename, save_as, mmproj_filename, mmproj_save_as, target_dir),
        daemon=True,
    ).start()
    return MODEL_DOWNLOAD_STATE.snapshot()


@app.post("/v1/models/download/cancel")
def models_download_cancel():
    MODEL_DOWNLOAD_STATE.cancel_event.set()
    return {"status": "cancelling" if MODEL_DOWNLOAD_STATE.running else "idle"}


@app.post("/v1/preflight")
def preflight_endpoint(req: PreflightRequest):
    if STATE.locked:
        raise HTTPException(status_code=409, detail="A model change is in progress.")
    credit_vram = int(STATE.loaded_vram_bytes or 0) if STATE.loaded_model else 0
    plan = preflight_model(
        req.model,
        req.n_ctx,
        flash_attn=req.flash_attn,
        mmproj_model=req.mmproj_model,
        kv_cache_type_k=req.kv_cache_type_k,
        kv_cache_type_v=req.kv_cache_type_v,
        offload_kqv=req.offload_kqv,
        credit_vram_bytes=credit_vram,
    )
    if STATE.loaded_model and credit_vram > 0:
        plan["warnings"].append(
            f"A model is currently resident; preflight credited ~{credit_vram / GIB:.2f} GiB of its VRAM."
        )
    elif STATE.loaded_model:
        plan["warnings"].append(
            "A model is currently resident; this preview uses current free VRAM."
        )
    return plan


@app.post("/v1/load")
def load_endpoint(req: LoadRequest):
    preflight, load_seconds = load_model(
        req.model,
        req.n_ctx,
        req.chat_format,
        flash_attn=req.flash_attn,
        mmproj_model=req.mmproj_model,
        kv_cache_type_k=req.kv_cache_type_k,
        kv_cache_type_v=req.kv_cache_type_v,
        offload_kqv=req.offload_kqv,
    )
    return {
        "status": "loaded",
        "model": req.model,
        "mmproj_model": STATE.loaded_mmproj,
        "vision_capable": STATE.loaded_vision_capable,
        "load_seconds": round(load_seconds, 2),
        "gpu_layers": preflight["n_gpu_layers"],
        "context": preflight["context_size"],
        "kv_cache_type": preflight["kv_cache_type"],
        "kv_cache_type_k": preflight["kv_cache_type_k"],
        "kv_cache_type_v": preflight["kv_cache_type_v"],
        "offload_kqv": preflight["offload_kqv"],
        "chat_format": req.chat_format,
        "flash_attn": preflight["flash_attn"],
        "vram_gb": round(STATE.loaded_vram_bytes / GIB, 2) if STATE.loaded_vram_bytes else 0.0,
        "preflight": preflight,
    }


@app.post("/v1/unload")
def unload_endpoint():
    if not STATE.begin_operation():
        raise HTTPException(
            status_code=409,
            detail="A model change or generation is in progress.",
        )
    try:
        unload_current_model()
    finally:
        STATE.end_operation()
    return {"status": "unloaded"}


@app.post("/v1/reset")
def reset_endpoint():
    if not STATE.begin_operation():
        raise HTTPException(
            status_code=409,
            detail="Wait for the current model operation to finish.",
        )
    try:
        if STATE.llm is None:
            raise HTTPException(status_code=409, detail="No model is loaded.")
        STATE.llm.reset()
        return {"status": "reset", "model": STATE.loaded_model}
    finally:
        STATE.end_operation()


@app.get("/v1/status")
def status():
    web_on = bool(load_settings().get("web_enabled", False))
    return {
        "engine": "GHoSt-Terminal",
        "backend": BACKEND_NAME,
        "resident_model": STATE.loaded_model,
        "mmproj_model": STATE.loaded_mmproj,
        "vision_capable": STATE.loaded_vision_capable,
        "n_gpu_layers": STATE.loaded_gpu_layers,
        "vram_gb": round(STATE.loaded_vram_bytes / GIB, 2) if STATE.loaded_vram_bytes else 0.0,
        "n_ctx": STATE.loaded_context_size,
        "kv_cache_type": STATE.loaded_kv_cache_type,
        "kv_cache_type_k": STATE.loaded_kv_cache_type_k,
        "kv_cache_type_v": STATE.loaded_kv_cache_type_v,
        "offload_kqv": STATE.loaded_offload_kqv,
        "chat_format": STATE.loaded_chat_format,
        "flash_attn": STATE.loaded_flash_attn,
        "loading": STATE.locked,
        "generating": STATE.busy,
        "models_available": len(scan_models()),
        "stt_ready": _has_local_stt_files(BUNDLED_STT_DIR),
        "web_enabled": web_on,
        "offline": not web_on,
    }


@app.get("/v1/info")
def system_info():
    """Return local-only version, engine builds, hardware summary, active model, and folder paths."""
    devices = _probe_nvidia_gpus()
    engine_fn = globals().get("_get_llama_engine_info")
    engine_versions = engine_fn() if callable(engine_fn) else {}
    dirs = get_all_model_dirs(MODEL_DIR, registry_path=SUITE_PATHS_FILE) if callable(get_all_model_dirs) else [{"path": str(MODEL_DIR), "exists": MODEL_DIR.is_dir(), "builtin": True, "source": "local"}]
    return {
        "version": app.version,
        "engine": "GHoSt-Terminal",
        "is_frozen": IS_FROZEN,
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "backend": BACKEND_NAME,
        "physical_cores": N_THREADS,
        "engine_versions": engine_versions,
        "stt_ready": _has_local_stt_files(BUNDLED_STT_DIR),
        "model_dirs": dirs,
        "gpu_devices": [
            {
                "name": str(d.get("name") or "GPU"),
                "total_gib": round(int(d.get("total_bytes") or 0) / GIB, 2),
                "free_gib": round(int(d.get("free_bytes") or 0) / GIB, 2),
            }
            for d in devices
        ],
        "resident_model": STATE.loaded_model,
        "mmproj_model": STATE.loaded_mmproj,
        "vision_capable": STATE.loaded_vision_capable,
        "n_ctx": STATE.loaded_context_size,
        "gpu_layers": STATE.loaded_gpu_layers,
        "vram_gb": round(STATE.loaded_vram_bytes / GIB, 2) if STATE.loaded_vram_bytes else 0.0,
        "kv_cache_type": STATE.loaded_kv_cache_type,
        "kv_cache_type_k": STATE.loaded_kv_cache_type_k,
        "kv_cache_type_v": STATE.loaded_kv_cache_type_v,
        "offload_kqv": STATE.loaded_offload_kqv,
        "flash_attn": STATE.loaded_flash_attn,
        "paths": {
            "app_dir": str(APP_DIR),
            "model_dir": str(MODEL_DIR),
            "suite_paths_file": str(SUITE_PATHS_FILE),
            "stt_dir": str(BUNDLED_STT_DIR),
            "piper_dir": str(PIPER_MODEL_DIR),
            "icons_dir": str(ASSET_DIR / "icons"),
            "settings_path": str(SETTINGS_PATH),
            "log_path": str(LOG_PATH),
        },
    }

app.add_middleware(
    CORSMiddleware,
    # The bundled UI is served from this exact origin.
    allow_origins=[f"http://{HOST}:{PORT}"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "x-api-key", "anthropic-version", "Authorization"],
)


class LocalOriginMiddleware:
    """Reject cross-origin browser requests, including simple requests without preflight."""

    def __init__(self, app, allowed_origin: str):
        self.app = app
        self.allowed_origin = allowed_origin

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = scope.get("headers", [])
            origins = [value for name, value in headers if name.lower() == b"origin"]
            fetch_sites = [value.lower() for name, value in headers if name.lower() == b"sec-fetch-site"]
            if any(origin != self.allowed_origin.encode("ascii") for origin in origins) or b"cross-site" in fetch_sites:
                response = Response("Cross-origin request rejected.", status_code=403, media_type="text/plain")
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


app.add_middleware(LocalOriginMiddleware, allowed_origin=f"http://{HOST}:{PORT}")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=[HOST])

# =====================================================================
# READ-ALOUD ENDPOINTS
# =====================================================================

@app.get("/v1/tts/voices")
def tts_voices_endpoint():
    return {"voices": scan_piper_voices()}


@app.post("/v1/tts")
def tts_endpoint(req: TTSRequest):
    # The server is bound to loopback, so audio always plays on this machine.
    try:
        wav_bytes = read_aloud(req.text, req.voice, play_locally=bool(req.play_on_host))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        log.error(f"TTS error: {exc}")
        raise HTTPException(status_code=500, detail=f"TTS failed: {exc}") from exc
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Cache-Control": "no-store", "X-Played-On-Host": "true" if req.play_on_host else "false"},
    )


@app.post("/v1/tts/stop")
def tts_stop_endpoint():
    stop_read_aloud()
    return {"status": "stopped"}


# =====================================================================
# VOICE DICTATION ENDPOINTS (LOCAL WHISPER ONNX, 0 GPU VRAM)
# =====================================================================

@app.get("/v1/audio/devices")
def audio_devices_endpoint():
    settings = load_settings()
    return {
        "devices": scan_input_devices(),
        "selected": settings.get("mic_device") or "auto",
    }


@app.post("/v1/audio/test")
def audio_test_endpoint(device: str = ""):
    if _AUDIO_REC.recording:
        raise HTTPException(status_code=409, detail="Stop active microphone recording before testing.")
    settings = load_settings()
    pref = device.strip() or str(settings.get("mic_device") or "auto")
    probe = _HostAudioRecorder()
    try:
        dev_name = probe.start(device_pref=pref)
        time.sleep(0.75)
        samples, duration_sec = probe.stop_and_extract()
        import numpy as np

        if samples.size > 0:
            centered = samples - float(np.median(samples))
            peak = round(float(np.max(np.abs(centered))), 5)
            rms = round(float(np.sqrt(np.mean(centered * centered))), 5)
        else:
            peak, rms = 0.0, 0.0
        return {
            "device": dev_name,
            "sample_rate": probe.capture_sample_rate,
            "duration_sec": duration_sec,
            "peak": peak,
            "rms": rms,
            "heard_signal": peak >= 0.002,
        }
    except Exception as exc:
        probe.cancel()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/audio/record/start")
def audio_record_start_endpoint():
    settings = load_settings()
    mic_pref = str(settings.get("mic_device") or "auto")
    try:
        device_name = _AUDIO_REC.start(device_pref=mic_pref)
        return {
            "status": "recording",
            "device": device_name,
            "sample_rate": _AUDIO_REC.capture_sample_rate,
        }
    except Exception as exc:
        log.error(f"Mic start error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/audio/record/stop")
def audio_record_stop_endpoint():
    capture_sr = int(_AUDIO_REC.capture_sample_rate or _AUDIO_REC.SAMPLE_RATE)
    dev_name = _AUDIO_REC.device_name or "Default Microphone"
    samples, duration_sec = _AUDIO_REC.stop_and_extract()
    import numpy as np

    if samples.size > 0:
        centered = samples - float(np.median(samples))
        peak = round(float(np.max(np.abs(centered))), 5)
        rms = round(float(np.sqrt(np.mean(centered * centered))), 5)
    else:
        peak, rms = 0.0, 0.0

    if duration_sec <= 0.05:
        return {
            "text": "",
            "duration_sec": duration_sec,
            "device": dev_name,
            "sample_rate": capture_sr,
            "peak": peak,
            "rms": rms,
            "engine": "whisper-base.en-onnx",
        }
    try:
        text = _get_stt_engine().transcribe_float32(samples, sample_rate=capture_sr)
        return {
            "text": text,
            "duration_sec": duration_sec,
            "device": dev_name,
            "sample_rate": capture_sr,
            "peak": peak,
            "rms": rms,
            "engine": "whisper-base.en-onnx",
        }
    except Exception as exc:
        log.error(f"Speech transcription failed: {exc}")
        raise HTTPException(status_code=500, detail=f"Speech transcription failed: {exc}") from exc


@app.post("/v1/audio/record/cancel")
def audio_record_cancel_endpoint():
    _AUDIO_REC.cancel()
    return {"status": "cancelled"}


@app.post("/v1/audio/transcribe")
async def audio_transcribe_endpoint(file: UploadFile = File(...)):
    import soundfile as sf

    raw_bytes = await file.read()
    if not raw_bytes or len(raw_bytes) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Audio clip is empty or exceeds 25 MB limit.")
    try:
        samples, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        text = _get_stt_engine().transcribe_float32(samples, sample_rate=int(sr))
        return {"text": text, "engine": "whisper-base.en-onnx"}
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode audio upload as WAV/OGG/FLAC ({exc}). Use [ MIC ] for live dictation.",
        ) from exc


# =====================================================================
# DOCUMENT UPLOAD EXTRACTION (EPHEMERAL, NO ARCHIVE DB)
# =====================================================================

MAX_DOC_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_DOC_FILES_PER_REQUEST = 6
_SUPPORTED_TEXT_DOC_EXTS = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".log", ".py",
    ".xml", ".yaml", ".yml", ".js", ".ts", ".jsx", ".tsx", ".css",
    ".ini", ".toml", ".cfg", ".conf", ".sh", ".ps1", ".bat",
}
_SUPPORTED_HTML_DOC_EXTS = {".html", ".htm"}


def _extract_document_text(filename: str, raw_bytes: bytes) -> str:
    """Extract readable text in-memory from uploaded PDF, HTML, or plain-text/code files."""
    safe_name = Path(filename or "document.txt").name
    suffix = Path(safe_name).suffix.lower()
    if not raw_bytes:
        return ""
    if len(raw_bytes) > MAX_DOC_UPLOAD_BYTES:
        raise ValueError(f"File '{safe_name}' exceeds the 20 MB upload limit.")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("PDF support requires pypdf to be installed.") from exc
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: List[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            extracted = (page.extract_text() or "").strip()
            if extracted:
                pages.append(f"[Page {idx}]\n{extracted}")
        return "\n\n".join(pages).strip()

    if suffix in _SUPPORTED_HTML_DOC_EXTS:
        raw_html = raw_bytes.decode("utf-8-sig", errors="replace")
        if html_to_clean_text is not None:
            title, body = html_to_clean_text(raw_html)
            return f"{title}\n\n{body}".strip() if title and body else (body or title).strip()
        return re.sub(r"<[^>]+>", " ", raw_html).strip()

    if suffix in _SUPPORTED_TEXT_DOC_EXTS or suffix == "":
        if b"\x00" in raw_bytes[:4096]:
            raise ValueError(f"File '{safe_name}' appears to be binary rather than text.")
        text_raw = raw_bytes.decode("utf-8-sig", errors="replace").strip()
        if suffix == ".json":
            try:
                parsed = json.loads(text_raw)
                return json.dumps(parsed, indent=2, ensure_ascii=False)
            except Exception:
                return text_raw
        return text_raw

    raise ValueError(
        f"Unsupported file type '{suffix or 'unknown'}' for '{safe_name}'. "
        "Upload PDF, TXT, MD, CSV, JSON, LOG, HTML, YAML, XML, or code files."
    )


def _condense_document_for_chat(safe_name: str, text: str, max_chars: int = 12000) -> str:
    """Keep huge attached files within local chat context limits via representative sections."""
    total_len = len(text)
    if total_len <= max_chars:
        return text

    open_len, mid_len, close_len = 2400, 1650, 2000
    sections = [("--- OPENING SECTION ---", text[:open_len].rstrip())]
    cursor = open_len
    tail_start = total_len - close_len
    for label, frac in (
        ("--- EARLY SECTION ---", 0.20),
        ("--- MID-EARLY SECTION ---", 0.40),
        ("--- MID-LATE SECTION ---", 0.60),
        ("--- LATE SECTION ---", 0.80),
    ):
        start = max(cursor, min(tail_start - mid_len, int(total_len * frac) - (mid_len // 2)))
        snippet = text[start : start + mid_len].strip()
        if snippet:
            sections.append((label, snippet))
        cursor = start + mid_len
    sections.append(("--- CLOSING SECTION ---", text[tail_start:].lstrip()))

    body = "\n\n".join(f"{label}\n{snippet}" for label, snippet in sections)
    return (
        f"[Large document '{safe_name}' ({total_len:,} chars total) — condensed across key sections "
        f"to fit your local context window:]\n\n{body}"
    )


@app.post("/v1/chat/extract-file")
async def chat_extract_file(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > MAX_DOC_FILES_PER_REQUEST:
        raise HTTPException(
            status_code=400,
            detail=f"Upload at most {MAX_DOC_FILES_PER_REQUEST} files at once.",
        )

    extracted_files: List[Dict[str, Any]] = []
    for up in files:
        safe_name = Path(up.filename or "document.txt").name
        raw = await up.read()
        try:
            text = _extract_document_text(safe_name, raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Could not read '{safe_name}': {exc}") from exc

        if not text:
            raise HTTPException(status_code=400, detail=f"File '{safe_name}' contained no readable text.")

        condensed = _condense_document_for_chat(safe_name, text)
        extracted_files.append({
            "name": safe_name,
            "text": condensed,
            "chars": len(text),
            "condensed": len(text) > len(condensed),
        })

    return {"files": extracted_files}


# =====================================================================
# CHAT COMPLETIONS — streaming (abortable) + non-streaming
# =====================================================================

_SAFE_DATA_IMAGE_URL_RE = re.compile(
    r"^data:image/(?:png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/=]+$",
    re.IGNORECASE,
)
_MAX_IMAGE_DATA_URL_CHARS = 12 * 1024 * 1024
_MAX_IMAGES_PER_MESSAGE = 6


def _sanitize_message_content(
    content: Any,
    max_text_chars: int = 200000,
    keep_images: bool = True,
) -> Union[str, List[Dict[str, Any]]]:
    """Validate text and safe base64 raster data-URL image parts; never allow remote/file URLs."""
    if isinstance(content, str):
        return content[:max_text_chars]
    if not isinstance(content, list):
        return str(content or "")[:max_text_chars]

    cleaned_parts: List[Dict[str, Any]] = []
    remaining_chars = max_text_chars
    image_count = 0
    for part in content:
        if not isinstance(part, dict):
            continue
        ptype = str(part.get("type") or "").strip().lower()
        if ptype == "text":
            txt = str(part.get("text") or "")
            if txt and remaining_chars > 0:
                piece = txt[:remaining_chars]
                remaining_chars -= len(piece)
                cleaned_parts.append({"type": "text", "text": piece})
        elif ptype == "image_url" and keep_images and image_count < _MAX_IMAGES_PER_MESSAGE:
            img_obj = part.get("image_url")
            url = str(img_obj.get("url") or "").strip() if isinstance(img_obj, dict) else ""
            if url and len(url) <= _MAX_IMAGE_DATA_URL_CHARS and _SAFE_DATA_IMAGE_URL_RE.match(url):
                image_count += 1
                cleaned_parts.append({"type": "image_url", "image_url": {"url": url}})

    if not cleaned_parts:
        return ""
    if all(p.get("type") == "text" for p in cleaned_parts):
        return "".join(str(p.get("text") or "") for p in cleaned_parts)
    return cleaned_parts


def _extract_message_plain_text(content: Any) -> str:
    """Return concatenated plain text from either string or OpenAI multimodal part lists."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ).strip()
    return str(content or "")


def _append_text_to_message_content(content: Any, addition: str) -> Any:
    """Append trailing text to either string or multimodal list message content."""
    if not addition:
        return content
    if isinstance(content, list):
        updated = [dict(p) if isinstance(p, dict) else p for p in content]
        for idx in range(len(updated) - 1, -1, -1):
            part = updated[idx]
            if isinstance(part, dict) and part.get("type") == "text":
                part["text"] = str(part.get("text") or "") + addition
                return updated
        updated.append({"type": "text", "text": addition.strip()})
        return updated
    return str(content or "") + addition


def _llm_web_query_rewriter(user_prompt: str) -> str:
    """Use the resident model to distill a short search query or return NONE."""
    llm = getattr(STATE, "llm", None)
    if llm is None or not hasattr(llm, "create_chat_completion"):
        return ""
    try:
        loaded_model = getattr(STATE, "loaded_model", None) or ""
        is_qwen3 = bool(loaded_model and "qwen3" in loaded_model.lower())
        sys_msg = (
            "Decide whether the user's message requires looking up external public facts, news, weather, prices, or web pages on the internet. "
            "Reply NONE for personal conversation, greetings, or questions answerable without searching online. "
            "Otherwise reply ONLY with a concise 2-7 word search query."
        )
        usr_msg = str(user_prompt or "")[:600]
        if is_qwen3:
            sys_msg += "\n/no_think"
            usr_msg += "\n/no_think"
        resp = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": usr_msg},
            ],
            temperature=0.0,
            top_p=0.9,
            max_tokens=48,
            stream=False,
        )
        raw = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        raw = _strip_think_blocks(raw)
        raw = re.sub(r"[\r\n\"'`]+", " ", raw).strip()
        norm = re.sub(r"[\s.!?]+$", "", raw).upper()
        if not raw or norm in ("NONE", "NO", "N/A", "NONE NEEDED", "NO SEARCH", "NO SEARCH NEEDED"):
            return "NONE"
        if len(raw) > 120:
            return "NONE"
        return raw
    except Exception:
        return "NONE"


def _prepare_messages(req: ChatRequest) -> tuple[List[Dict[str, Any]], bool, bool]:
    settings = load_settings()
    show_reasoning = req.show_reasoning if req.show_reasoning is not None else bool(settings.get("show_reasoning", False))
    keep_images = bool(getattr(STATE, "loaded_vision_capable", False))
    turn_sources: List[Dict[str, Any]] = []
    turn_warnings: List[str] = []
    vision_skipped = False
    messages = []
    for message in req.messages:
        dumped = message.model_dump(exclude_none=True)
        raw_content = dumped.get("content")
        if raw_content is not None:
            if (
                not keep_images
                and isinstance(raw_content, list)
                and any(isinstance(p, dict) and p.get("type") == "image_url" for p in raw_content)
            ):
                vision_skipped = True
            dumped["content"] = _sanitize_message_content(raw_content, keep_images=keep_images)
        messages.append(dumped)

    if vision_skipped:
        turn_warnings.append(
            "Loaded model does not have a vision projector (mmproj) active; attached image(s) were skipped. "
            "Pair an mmproj file or choose a vision model in CONFIG."
        )

    latest_user_msg = next((m for m in reversed(messages) if m.get("role") == "user"), None)
    latest_user_plain = _extract_message_plain_text(latest_user_msg.get("content")) if latest_user_msg else ""

    web_on = req.use_web if req.use_web is not None else bool(settings.get("web_enabled", False))
    web_cite = req.web_cite_sources if req.web_cite_sources is not None else bool(settings.get("web_cite_sources", True))
    query_core = re.sub(
        r"\[Attached File:\s*([^\]]+)\][\s\S]*?(?:\[/Attached File\]|\Z)",
        "",
        latest_user_plain,
    ).strip()

    if web_on and query_core and gather_web_context is not None:
        web_mode = str(settings.get("web_search_mode") or "smart")
        try:
            web_res = gather_web_context(
                user_text=query_core,
                provider=str(settings.get("web_provider") or "auto"),
                searxng_url=str(settings.get("web_searxng_url") or ""),
                api_key=str(settings.get("web_api_key") or ""),
                search_mode=web_mode,
                query_rewriter=None,
                max_results=4,
            )
            turn_sources = web_res.get("sources") or []
            turn_warnings.extend(web_res.get("warnings") or [])
            if web_res.get("query") or turn_sources or web_res.get("warnings"):
                log.info(
                    f"WEB LOOKUP :: mode={web_mode} query={web_res.get('query')!r} "
                    f"sources={len(turn_sources)} warnings={len(web_res.get('warnings') or [])}"
                )
            ctx_block = str(web_res.get("context_block") or "").strip()
            if ctx_block:
                note = build_web_grounding_note(cite_sources=web_cite) if build_web_grounding_note is not None else ""
                web_section = f"{note}\n{ctx_block}".strip()
                if messages and messages[0].get("role") == "system":
                    existing_sys = _extract_message_plain_text(messages[0].get("content"))
                    messages[0]["content"] = (existing_sys.rstrip() + "\n\n" + web_section).strip()
                else:
                    messages.insert(0, {"role": "system", "content": web_section})
        except Exception as exc:
            log.warning(f"Web lookup error: {exc}")
            turn_warnings.append(f"Web lookup failed: {exc}")

    if latest_user_msg is not None and "[Attached File:" in latest_user_plain:
        reminder = "[Respond directly to the attached file above by referencing its concrete details.]"
        if reminder not in latest_user_plain:
            latest_user_msg["content"] = _append_text_to_message_content(
                latest_user_msg.get("content"),
                "\n\n" + reminder,
            )

    STATE.last_turn_meta = {"sources": turn_sources, "warnings": turn_warnings}
    prepend_open_think = _apply_thinking_mode(show_reasoning)

    # Classic Qwen3 models without Jinja enable_thinking accept /no_think to stay direct.
    if not STATE._think_handlers and STATE.loaded_model and "qwen3" in STATE.loaded_model.lower() and not show_reasoning:
        for msg in messages:
            if msg.get("role") in ("system", "user"):
                content = msg.get("content")
                if isinstance(content, str):
                    if "/no_think" not in content:
                        msg["content"] = content.rstrip() + "\n/no_think"
                elif isinstance(content, list):
                    for part in reversed(content):
                        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                            if "/no_think" not in part["text"]:
                                part["text"] = part["text"].rstrip() + "\n/no_think"
                            break
    return messages, show_reasoning, prepend_open_think


def _chat_completion_args(req: ChatRequest, messages: List[Dict[str, Any]]) -> dict:
    settings = load_settings()

    def pick(name: str, fallback: Any) -> Any:
        value = getattr(req, name)
        if name in req.model_fields_set and value is not None:
            return value
        stored = settings.get(name)
        return stored if stored is not None else fallback

    stop = req.stop
    if stop is None:
        raw_stop = str(settings.get("stop_sequences") or "").strip()
        if raw_stop:
            stop = [line.strip() for line in raw_stop.splitlines() if line.strip()]

    chosen_seed = pick("seed", None)
    if chosen_seed is None:
        chosen_seed = secrets.randbelow(2**31 - 1) + 1

    resolved_max_tokens = req.max_tokens
    if resolved_max_tokens is None and req.max_completion_tokens is not None:
        resolved_max_tokens = req.max_completion_tokens
    if resolved_max_tokens is None:
        stored_max_tokens = settings.get("max_tokens")
        resolved_max_tokens = stored_max_tokens if stored_max_tokens is not None else 512

    args = {
        "messages": messages,
        "max_tokens": int(resolved_max_tokens),
        "temperature": float(pick("temperature", 0.7)),
        "top_p": float(pick("top_p", 0.95)),
        "min_p": float(pick("min_p", 0.05)),
        "top_k": int(pick("top_k", 40)),
        "repeat_penalty": float(pick("repeat_penalty", 1.0)),
        "presence_penalty": float(pick("presence_penalty", 0.0)),
        "stop": stop,
        "seed": chosen_seed,
    }
    miro_mode = int(pick("mirostat_mode", 0))
    miro_tau = float(pick("mirostat_tau", 5.0))
    miro_eta = float(pick("mirostat_eta", 0.1))
    if miro_mode in (1, 2):
        args["mirostat_mode"] = miro_mode
        args["mirostat_tau"] = miro_tau
        args["mirostat_eta"] = miro_eta

    dry_multiplier = float(pick("dry_multiplier", 0.0))
    xtc_probability = float(pick("xtc_probability", 0.0))
    state = globals().get("STATE")
    if state is not None:
        if dry_multiplier > 0.0 or xtc_probability > 0.0:
            state.active_sampler_config = {
                "dry_multiplier": dry_multiplier,
                "dry_base": float(pick("dry_base", DRY_DEFAULT_BASE if "DRY_DEFAULT_BASE" in globals() else 1.75)),
                "dry_allowed_length": int(pick("dry_allowed_length", DRY_DEFAULT_ALLOWED_LENGTH if "DRY_DEFAULT_ALLOWED_LENGTH" in globals() else 2)),
                "dry_penalty_last_n": int(pick("dry_penalty_last_n", DRY_DEFAULT_PENALTY_LAST_N if "DRY_DEFAULT_PENALTY_LAST_N" in globals() else 1024)),
                "dry_sequence_breakers": list(globals().get("DRY_DEFAULT_SEQUENCE_BREAKERS") or ["\n", ":", '"', "*"]),
                "xtc_probability": xtc_probability,
                "xtc_threshold": float(pick("xtc_threshold", 0.1)),
                "mirostat_mode": miro_mode,
                "mirostat_tau": miro_tau,
                "mirostat_eta": miro_eta,
            }
        else:
            state.active_sampler_config = None

    if req.response_format is not None:
        args["response_format"] = req.response_format.model_dump(by_alias=True, exclude_none=True)
    if req.tools is not None:
        args["tools"] = [tool.model_dump(exclude_none=True) for tool in req.tools]
    if req.tool_choice is not None:
        args["tool_choice"] = req.tool_choice
    return args


class _ChannelNormalizer:
    """Convert Harmony (<|channel|>), <thought>, and [THINK] tokens into <think>...</think> across chunks."""

    _TOKEN_RE = re.compile(
        r"(?:<\|start\|>[a-z0-9_:-]*)?<\|channel\|>(analysis|commentary|final)(?:<\|constrain\|>[^\s<]+)?(?:<\|message\|>)?|"
        r"<\|start\|>[a-z0-9_:-]*|<\|end\|>|<\|return\|>|<\|message\|>|<thought>|</thought>|\[THINK\]|\[/THINK\]",
        re.IGNORECASE,
    )
    _TAIL_RE = re.compile(
        r"(?:"
        r"(?:<\|start\|>[a-z0-9_:-]{0,24})?<\|channel\|>(?:[a-z]{0,16})(?:<\|constrain\|>[^\s<]{0,24})?(?:<\|m(?:e(?:s(?:s(?:a(?:g(?:e\|?)?)?)?)?)?)?)?|"
        r"<\|start\|>[a-z0-9_:-]{0,24}|"
        r"<\|[a-z_|]{0,16}|"
        r"<|"
        r"<t(?:h(?:o(?:u(?:g(?:h(?:t)?)?)?)?)?)?|"
        r"</t(?:h(?:o(?:u(?:g(?:h(?:t)?)?)?)?)?)?|"
        r"\[(?:t(?:h(?:i(?:n(?:k)?)?)?)?|/(?:t(?:h(?:i(?:n(?:k)?)?)?)?)?)"
        r")$",
        re.IGNORECASE,
    )

    def __init__(self):
        self.pending = ""
        self.in_reasoning = False

    def _replace_match(self, match: re.Match) -> str:
        channel = (match.group(1) or "").lower()
        token = match.group(0).lower()
        if channel in ("analysis", "commentary") or token in ("<thought>", "[think]"):
            if not self.in_reasoning:
                self.in_reasoning = True
                return "<think>"
            return ""
        if channel == "final" or token in ("</thought>", "[/think]", "<|end|>", "<|return|>"):
            if self.in_reasoning:
                self.in_reasoning = False
                return "</think>"
            return ""
        return ""

    def feed(self, text: str) -> str:
        if not text:
            return ""
        buf = self.pending + text
        self.pending = ""
        tail_match = self._TAIL_RE.search(buf)
        hold_from = tail_match.start() if tail_match else len(buf)
        ready = buf[:hold_from]
        self.pending = buf[hold_from:]
        if not ready:
            return ""
        if "<" not in ready and "[" not in ready:
            return ready
        return self._TOKEN_RE.sub(self._replace_match, ready)

    def flush(self) -> str:
        out = self._TOKEN_RE.sub(self._replace_match, self.pending) if self.pending else ""
        self.pending = ""
        if self.in_reasoning:
            self.in_reasoning = False
            out += "</think>"
        return out


class _ThinkGate:
    """Hides <think>...</think> spans from a token stream unless reasoning is enabled."""
    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self, show_reasoning: bool):
        self.show_reasoning = show_reasoning
        self.inside = False
        self.pending = ""

    @staticmethod
    def _partial_tail(text: str, tag: str) -> int:
        for size in range(min(len(text), len(tag) - 1), 0, -1):
            if text.endswith(tag[:size]):
                return size
        return 0

    def feed(self, text: str) -> str:
        if self.show_reasoning or not text:
            return text
        buf = self.pending + text
        lowered = buf.lower()
        out: List[str] = []
        cursor = 0
        self.pending = ""
        while cursor < len(buf):
            tag = self.CLOSE if self.inside else self.OPEN
            hit = lowered.find(tag, cursor)
            if hit < 0:
                tail = buf[cursor:]
                hold = self._partial_tail(tail.lower(), tag)
                if not self.inside:
                    out.append(tail[:-hold] if hold else tail)
                self.pending = tail[-hold:] if hold else ""
                break
            if not self.inside:
                out.append(buf[cursor:hit])
            cursor = hit + len(tag)
            self.inside = not self.inside
        return "".join(out)

    def flush(self) -> str:
        remainder = "" if self.inside else self.pending
        self.pending = ""
        return remainder


def _sse(payload: dict) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def _stream_generator(
    req: ChatRequest,
    messages: List[Dict[str, Any]],
    generation_id: int,
    show_reasoning: bool,
    prepend_open_think: bool = False,
):
    start = time.perf_counter()
    first_token_at: Optional[float] = None
    token_count = 0
    prompt_chars = 0
    prompt_images = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text":
                        prompt_chars += len(str(part.get("text") or ""))
                    elif part.get("type") == "image_url":
                        prompt_images += 1
        elif content is not None:
            prompt_chars += len(str(content))
    prompt_tokens_est = max(1, prompt_chars // 4 + prompt_images * 256 + len(messages) * 6)
    aborted = False
    failed = False
    stream = None
    norm_cls = globals().get("_ChannelNormalizer")
    channel_normalizer = norm_cls() if norm_cls is not None else None
    think_gate = _ThinkGate(show_reasoning)
    opened_think = False

    def delta_chunk(content: str = "", finish: Optional[str] = None, **extra) -> str:
        choice: Dict[str, Any] = {"index": 0, "delta": {"content": content} if content else {}}
        if finish:
            choice["finish_reason"] = finish
        return _sse({
            "id": f"chatcmpl-{generation_id}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": req.model,
            "choices": [choice],
            **extra,
        })

    try:
        stream_args = _chat_completion_args(req, messages)
        stream_args["stream"] = True
        llm = STATE.llm
        if llm is None:
            raise RuntimeError("No model resident.")
        stream = llm.create_chat_completion(**stream_args)
        for chunk in stream:
            if STATE.abort_requested:
                aborted = True
                break
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                delta.pop("reasoning_content", None)
                if isinstance(content, str) and content:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    if prepend_open_think and not opened_think:
                        opened_think = True
                        if not content.lstrip().lower().startswith("<think>"):
                            content = "<think>\n" + content
                    normalized = channel_normalizer.feed(content) if channel_normalizer is not None else content
                    filtered = think_gate.feed(normalized) if normalized else ""
                    if filtered:
                        delta["content"] = filtered
                        token_count += 1
                    else:
                        delta.pop("content", None)
                if not delta and choices[0].get("finish_reason") is None:
                    continue
            yield _sse(chunk)

        norm_tail = channel_normalizer.flush() if channel_normalizer is not None else ""
        residual = (think_gate.feed(norm_tail) if norm_tail else "") + think_gate.flush()
        if residual:
            if first_token_at is None:
                first_token_at = time.perf_counter()
            yield delta_chunk(residual)
        if aborted:
            yield delta_chunk(finish="stop", ghost_aborted=True)

        elapsed_now = max(0.01, time.perf_counter() - start)
        prefill_sec = max(0.0, (first_token_at - start) if first_token_at else 0.0)
        decode_now = max(0.01, elapsed_now - prefill_sec)
        rate_now = token_count / decode_now if token_count > 0 else 0.0
        n_ctx_now = int(getattr(STATE, "loaded_context_size", 0) or 0)
        total_est = prompt_tokens_est + token_count
        ctx_pct = min(100, round((total_est / n_ctx_now) * 100)) if n_ctx_now > 0 else 0
        vram_bytes = int(getattr(STATE, "loaded_vram_bytes", 0) or 0)
        turn_meta = dict(getattr(STATE, "last_turn_meta", None) or {})
        yield _sse({
            "id": f"chatcmpl-{generation_id}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": req.model,
            "choices": [],
            "ghost_meta": {
                **turn_meta,
                "tok_per_sec": round(rate_now, 1),
                "prefill_sec": round(prefill_sec, 2),
                "elapsed_sec": round(elapsed_now, 2),
                "prompt_tokens_est": total_est,
                "n_ctx": n_ctx_now,
                "ctx_pct": ctx_pct,
                "vram_gb": round(vram_bytes / (1024 ** 3), 2) if vram_bytes else 0.0,
                "gpu_layers": getattr(STATE, "loaded_gpu_layers", None),
                "chunks": token_count,
            },
        })
        yield "data: [DONE]\n\n"
    except Exception as exc:
        failed = True
        log.error(f"Streaming generation error: {exc}")
        yield _sse({"error": {"message": str(exc)}})
        yield "data: [DONE]\n\n"
    finally:
        if stream is not None:
            closer = getattr(stream, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception as exc:
                    log.warning(f"Could not close generation stream: {exc}")
        STATE.end_generation(generation_id)
        elapsed = time.perf_counter() - start
        rate = token_count / elapsed if elapsed > 0 else 0.0
        outcome = "ABORTED" if aborted else ("FAILED" if failed else "DONE")
        log.info(
            f"STREAM {outcome} :: gen={generation_id} model={req.model} chunks={token_count} "
            f"time={elapsed:.2f}s speed={rate:.2f} chunk/s"
        )


@app.post("/v1/abort")
def abort_generation():
    active = STATE.request_abort()
    streaming = bool(active and STATE.streaming)
    log.info(f"ABORT REQUEST :: gen={STATE.generation_id} active={active} streaming={streaming}")
    return {
        "status": "aborting" if active else "idle",
        "generation_id": STATE.generation_id,
        "interruptible": streaming,
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    if STATE.llm is None:
        raise HTTPException(status_code=409, detail="No model resident. Open CONFIG and click MOUNT first.")

    generation_id = STATE.begin_generation(bool(req.stream))
    STATE.last_turn_meta = {}
    try:
        messages, show_reasoning, prepend_open_think = _prepare_messages(req)
    except Exception:
        STATE.end_generation(generation_id)
        raise
    log.info(f"REQUEST :: gen={generation_id} model={req.model} stream={req.stream} msgs={len(messages)}")

    if req.stream:
        return StreamingResponse(
            _stream_generator(req, messages, generation_id, show_reasoning, prepend_open_think),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            background=BackgroundTask(STATE.end_generation, generation_id),
        )

    # ---- Non-streaming ----
    start = time.perf_counter()
    try:
        completion_args = _chat_completion_args(req, messages)
        completion_args["stream"] = False
        llm = STATE.llm
        if llm is None:
            raise RuntimeError("No model resident.")
        out = llm.create_chat_completion(**completion_args)
        try:
            message = out["choices"][0]["message"]
            if not show_reasoning:
                message.pop("reasoning_content", None)
            content = message.get("content")
            if isinstance(content, str):
                norm_fn = globals().get("_normalize_reasoning_tags")
                if not show_reasoning:
                    out["choices"][0]["message"]["content"] = _strip_think_blocks(content).strip()
                else:
                    normed = norm_fn(content) if callable(norm_fn) else content
                    if prepend_open_think and not normed.lstrip().lower().startswith("<think>"):
                        normed = "<think>\n" + normed
                    out["choices"][0]["message"]["content"] = normed
        except (KeyError, IndexError, TypeError):
            pass
    except Exception as e:
        log.error(f"Generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if hasattr(STATE, "active_sampler_config"):
            STATE.active_sampler_config = None
        STATE.end_generation(generation_id)

    elapsed = time.perf_counter() - start
    usage = out.get("usage", {})
    tps = usage.get("completion_tokens", 0) / elapsed if elapsed > 0 else 0.0
    if isinstance(out, dict):
        n_ctx_now = int(getattr(STATE, "loaded_context_size", 0) or 0)
        total_tok = int(usage.get("total_tokens") or (usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)))
        vram_bytes = int(getattr(STATE, "loaded_vram_bytes", 0) or 0)
        turn_meta = dict(getattr(STATE, "last_turn_meta", None) or {})
        out["ghost_meta"] = {
            **turn_meta,
            "tok_per_sec": round(tps, 1),
            "prefill_sec": 0.0,
            "elapsed_sec": round(elapsed, 2),
            "prompt_tokens_est": total_tok,
            "n_ctx": n_ctx_now,
            "ctx_pct": min(100, round((total_tok / n_ctx_now) * 100)) if n_ctx_now > 0 else 0,
            "vram_gb": round(vram_bytes / (1024 ** 3), 2) if vram_bytes else 0.0,
            "gpu_layers": getattr(STATE, "loaded_gpu_layers", None),
        }
    log.info(
        f"COMPLETION :: model={req.model} prompt_tok={usage.get('prompt_tokens', '?')} "
        f"completion_tok={usage.get('completion_tokens', '?')} time={elapsed:.2f}s speed={tps:.2f} tok/s"
    )
    return out


# =====================================================================
# ANTHROPIC MESSAGES API COMPATIBILITY (/v1/messages)
# =====================================================================

def _anthropic_to_openai_messages(req: AnthropicMessagesRequest) -> List[Dict[str, Any]]:
    """Translate Anthropic `/v1/messages` payload (system, image blocks, tool_use/tool_result) to OpenAI format."""
    out_msgs: List[Dict[str, Any]] = []
    if req.system is not None:
        if isinstance(req.system, str):
            sys_txt = req.system.strip()
        elif isinstance(req.system, list):
            sys_txt = "\n".join(
                str(b.get("text") or "")
                for b in req.system
                if isinstance(b, dict) and b.get("type") == "text"
            ).strip()
        else:
            sys_txt = str(req.system or "").strip()
        if sys_txt:
            out_msgs.append({"role": "system", "content": sys_txt})

    for msg in req.messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        if role not in ("user", "assistant", "system"):
            role = "user"
        raw_content = msg.get("content")
        if isinstance(raw_content, str) or raw_content is None:
            out_msgs.append({"role": role, "content": str(raw_content or "")})
            continue
        if not isinstance(raw_content, list):
            out_msgs.append({"role": role, "content": str(raw_content)})
            continue

        parts: List[Dict[str, Any]] = []
        tool_calls: List[Dict[str, Any]] = []
        pending_tool_results: List[Dict[str, Any]] = []

        for block in raw_content:
            if not isinstance(block, dict):
                continue
            btype = str(block.get("type") or "").strip().lower()
            if btype == "text":
                parts.append({"type": "text", "text": str(block.get("text") or "")})
            elif btype == "image":
                src = block.get("source") or {}
                if isinstance(src, dict) and src.get("type") == "base64":
                    mime = str(src.get("media_type") or "image/png")
                    data_b64 = str(src.get("data") or "").strip()
                    if data_b64:
                        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data_b64}"}})
            elif btype == "tool_use" and role == "assistant":
                call_id = str(block.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                tool_calls.append({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or ""),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                    },
                })
            elif btype == "tool_result":
                t_content = block.get("content")
                if isinstance(t_content, list):
                    t_text = "\n".join(
                        str(p.get("text") or "")
                        for p in t_content
                        if isinstance(p, dict) and p.get("type") == "text"
                    )
                else:
                    t_text = str(t_content or "")
                pending_tool_results.append({
                    "role": "tool",
                    "tool_call_id": str(block.get("tool_use_id") or ""),
                    "content": t_text,
                })

        if role == "assistant" and tool_calls:
            txt_only = "\n".join(p["text"] for p in parts if p.get("type") == "text").strip()
            msg_obj: Dict[str, Any] = {"role": "assistant", "content": txt_only or None, "tool_calls": tool_calls}
            out_msgs.append(msg_obj)
        elif pending_tool_results:
            if parts:
                out_msgs.append({"role": role, "content": parts[0]["text"] if len(parts) == 1 and parts[0]["type"] == "text" else parts})
            out_msgs.extend(pending_tool_results)
        elif parts:
            if all(p.get("type") == "text" for p in parts):
                out_msgs.append({"role": role, "content": "\n".join(p["text"] for p in parts)})
            else:
                out_msgs.append({"role": role, "content": parts})

    return out_msgs


def _anthropic_tools_to_openai(req: AnthropicMessagesRequest) -> Optional[List[Dict[str, Any]]]:
    if not req.tools:
        return None
    converted: List[Dict[str, Any]] = []
    for t in req.tools:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        converted.append({
            "type": "function",
            "function": {
                "name": str(t["name"]),
                "description": str(t.get("description") or ""),
                "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
            },
        })
    return converted or None


def _openai_finish_to_anthropic_stop(finish_reason: Optional[str]) -> str:
    fr = str(finish_reason or "stop").lower()
    if fr == "length":
        return "max_tokens"
    if fr in ("tool_calls", "function_call"):
        return "tool_use"
    return "end_turn"


def _openai_response_to_anthropic(req_model: str, raw_out: Dict[str, Any], message_id: str) -> Dict[str, Any]:
    choice = (raw_out.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content_blocks: List[Dict[str, Any]] = []
    text_val = msg.get("content")
    if isinstance(text_val, str) and text_val:
        content_blocks.append({"type": "text", "text": text_val})
    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments")
        try:
            parsed_input = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
        except Exception:
            parsed_input = {"raw": str(raw_args or "")}
        content_blocks.append({
            "type": "tool_use",
            "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
            "name": str(fn.get("name") or ""),
            "input": parsed_input,
        })
    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})
    usage = raw_out.get("usage") or {}
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": req_model,
        "content": content_blocks,
        "stop_reason": _openai_finish_to_anthropic_stop(choice.get("finish_reason")),
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


def _anthropic_sse(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _anthropic_stream_generator(
    req_model: str,
    chat_req: ChatRequest,
    messages: List[Dict[str, Any]],
    generation_id: int,
    show_reasoning: bool,
    prepend_open_think: bool,
):
    msg_id = f"msg_{generation_id}_{uuid.uuid4().hex[:8]}"
    norm_cls = globals().get("_ChannelNormalizer")
    channel_normalizer = norm_cls() if norm_cls is not None else None
    think_gate = _ThinkGate(show_reasoning)
    opened_think = False
    out_tokens = 0
    stop_reason = "end_turn"
    stream = None

    yield _anthropic_sse("message_start", {
        "type": "message_start",
        "message": {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": req_model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        },
    })
    yield _anthropic_sse("content_block_start", {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    })

    try:
        stream_args = _chat_completion_args(chat_req, messages)
        stream_args["stream"] = True
        llm = STATE.llm
        if llm is None:
            raise RuntimeError("No model resident.")
        stream = llm.create_chat_completion(**stream_args)
        for chunk in stream:
            if STATE.abort_requested:
                break
            choices = chunk.get("choices") or []
            if not choices:
                continue
            fr = choices[0].get("finish_reason")
            if fr:
                stop_reason = _openai_finish_to_anthropic_stop(fr)
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str) and content:
                if prepend_open_think and not opened_think:
                    opened_think = True
                    if not content.lstrip().lower().startswith("<think>"):
                        content = "<think>\n" + content
                normalized = channel_normalizer.feed(content) if channel_normalizer is not None else content
                filtered = think_gate.feed(normalized) if normalized else ""
                if filtered:
                    out_tokens += 1
                    yield _anthropic_sse("content_block_delta", {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": filtered},
                    })

        norm_tail = channel_normalizer.flush() if channel_normalizer is not None else ""
        residual = (think_gate.feed(norm_tail) if norm_tail else "") + think_gate.flush()
        if residual:
            out_tokens += 1
            yield _anthropic_sse("content_block_delta", {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": residual},
            })
    except Exception as exc:
        log.error(f"Anthropic streaming error: {exc}")
        yield _anthropic_sse("error", {"type": "error", "error": {"type": "api_error", "message": str(exc)}})
    finally:
        if stream is not None:
            closer = getattr(stream, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    pass
        if hasattr(STATE, "active_sampler_config"):
            STATE.active_sampler_config = None
        STATE.end_generation(generation_id)

    yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": 0})
    yield _anthropic_sse("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": out_tokens},
    })
    yield _anthropic_sse("message_stop", {"type": "message_stop"})


@app.post("/v1/messages")
def anthropic_messages(req: AnthropicMessagesRequest):
    """Anthropic Messages API compatible endpoint backed by the local resident GGUF engine."""
    if STATE.llm is None:
        raise HTTPException(status_code=409, detail="No model resident. Open CONFIG and click MOUNT first.")

    oa_messages = _anthropic_to_openai_messages(req)
    oa_tools = _anthropic_tools_to_openai(req)
    oa_tool_choice: Any = None
    if isinstance(req.tool_choice, dict):
        tc_type = str(req.tool_choice.get("type") or "auto").lower()
        if tc_type == "any":
            oa_tool_choice = "required"
        elif tc_type == "tool" and req.tool_choice.get("name"):
            oa_tool_choice = {"type": "function", "function": {"name": str(req.tool_choice["name"])}}
        elif tc_type in ("auto", "none"):
            oa_tool_choice = tc_type

    chat_req = ChatRequest(
        model=req.model,
        messages=[Message(**m) for m in oa_messages],
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        max_tokens=req.max_tokens,
        stop=req.stop_sequences,
        stream=bool(req.stream),
        tools=[ToolSpec(**t) for t in oa_tools] if oa_tools else None,
        tool_choice=oa_tool_choice,
    )

    generation_id = STATE.begin_generation(bool(req.stream))
    STATE.last_turn_meta = {}
    try:
        prepared, show_reasoning, prepend_open_think = _prepare_messages(chat_req)
    except Exception:
        STATE.end_generation(generation_id)
        raise

    if req.stream:
        return StreamingResponse(
            _anthropic_stream_generator(req.model, chat_req, prepared, generation_id, show_reasoning, prepend_open_think),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            background=BackgroundTask(STATE.end_generation, generation_id),
        )

    try:
        completion_args = _chat_completion_args(chat_req, prepared)
        completion_args["stream"] = False
        llm = STATE.llm
        if llm is None:
            raise RuntimeError("No model resident.")
        raw_out = llm.create_chat_completion(**completion_args)
        try:
            message = raw_out["choices"][0]["message"]
            if not show_reasoning:
                message.pop("reasoning_content", None)
            content = message.get("content")
            if isinstance(content, str):
                norm_fn = globals().get("_normalize_reasoning_tags")
                if not show_reasoning:
                    raw_out["choices"][0]["message"]["content"] = _strip_think_blocks(content).strip()
                else:
                    normed = norm_fn(content) if callable(norm_fn) else content
                    if prepend_open_think and not normed.lstrip().lower().startswith("<think>"):
                        normed = "<think>\n" + normed
                    raw_out["choices"][0]["message"]["content"] = normed
        except (KeyError, IndexError, TypeError):
            pass
        return _openai_response_to_anthropic(req.model, raw_out, f"msg_{generation_id}")
    except Exception as e:
        log.error(f"Anthropic messages error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if hasattr(STATE, "active_sampler_config"):
            STATE.active_sampler_config = None
        STATE.end_generation(generation_id)

# =====================================================================
# STARTUP
# =====================================================================

def startup_banner():
    if sys.stdout is not None:
        try:
            print(_select_startup_banner())
        except UnicodeEncodeError:
            pass
    log.info("GHoSt Terminal boot sequence initiated.")
    log.info(f"Model directory : {MODEL_DIR.resolve()}")
    log.info(f"Settings file   : {SETTINGS_PATH.resolve()}")
    log.info(f"Selected backend: {BACKEND_NAME} ({RUNTIME_LLAMA_LIB_DIR})")
    log.info(f"Bind address    : http://{HOST}:{PORT} (loopback-only, zero telemetry)")
    detected = scan_models()
    log.info(f"Default context : {DEFAULT_N_CTX}; GPU layers are selected by preflight")
    log.info(f"GGUF models detected: {len(detected)}")
    for m in detected:
        log.info(f"  -> {m['id']} ({m['size_gb']} GB)")
    if not detected:
        log.warning("No GGUF files found. Drop .gguf files into ./ghost_models and reload.")
    log.info("GHoSt Terminal online. Awaiting lifecycle commands.")


@app.on_event("startup")
def on_startup():
    startup_banner()


@app.on_event("shutdown")
def on_shutdown():
    log.info("Shutdown signal received. Stopping audio and flushing VRAM ...")
    try:
        _AUDIO_REC.cancel()
    except Exception:
        pass
    unload_current_model()
    log.info("GHoSt Terminal terminated cleanly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GHoSt Terminal - GPU Hosted Static Terminal")
    parser.add_argument("--api-only", action="store_true", help="Run the API without a desktop window")
    args = parser.parse_args()

    try:
        if args.api_only:
            server = uvicorn.Server(
                uvicorn.Config(
                    app,
                    host=HOST,
                    port=PORT,
                    log_level="warning",
                    access_log=False,
                    log_config=None,
                )
            )
            server.run(sockets=[SERVER_SOCKET])
        else:
            import webview

            server = uvicorn.Server(
                uvicorn.Config(
                    app,
                    host=HOST,
                    port=PORT,
                    log_level="warning",
                    access_log=False,
                    log_config=None,
                )
            )
            server_thread = threading.Thread(target=server.run, kwargs={"sockets": [SERVER_SOCKET]}, daemon=True)
            server_thread.start()
            deadline = time.monotonic() + 15
            while not server.started and server_thread.is_alive() and time.monotonic() < deadline:
                time.sleep(0.05)
            if not server.started:
                server.should_exit = True
                server_thread.join(timeout=5)
                raise RuntimeError(f"GHoSt Terminal API did not start on {HOST}:{PORT}.")

            try:
                webview.create_window(
                    "GHoSt Terminal",
                    f"http://{HOST}:{PORT}/",
                    width=1440,
                    height=960,
                    min_size=(900, 640),
                    background_color="#060c12",
                    resizable=True,
                )
                webview.start()
            finally:
                server.should_exit = True
                server_thread.join(timeout=10)
    except Exception as exc:
        log.exception("GHoSt Terminal failed to start")
        message = f"GHoSt Terminal could not start.\n\n{exc}\n\nDetails: {LOG_PATH}"
        if os.name == "nt":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, "GHoSt Terminal startup error", 0x10)
        else:
            print(message, file=sys.stderr)
        raise
    finally:
        if SERVER_SOCKET is not None:
            SERVER_SOCKET.close()
