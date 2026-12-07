"""Configuration, portable path resolution, and hardware profiles."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_PERSON_A = "Rosina Alba Ortori Diaz"
DEFAULT_PERSON_B = "Mario Plaza Ponte Delgado"

SUPPORTED_IMAGE_EXTENSIONS = frozenset(
    {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".webp", ".bmp"}
)
SUPPORTED_DOC_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | frozenset({".pdf"})


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    backend: str  # "hf" or "openai"
    model_id: str
    dtype: str  # "bfloat16", "float16", "auto"
    load_in_4bit: bool
    attn_implementation: str
    min_pixels: int
    max_pixels: int
    batch_size: int
    max_new_tokens: int
    vertical_margin_max_new_tokens: int
    verify_max_dim: int
    concurrency: int = 8
    api_base: str = "http://127.0.0.1:8001/v1"
    description: str = ""


PROFILES: dict[str, HardwareProfile] = {
    "5090": HardwareProfile(
        name="5090",
        backend="hf",
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        dtype="bfloat16",
        load_in_4bit=False,
        attn_implementation="sdpa",
        min_pixels=256 * 28 * 28,
        max_pixels=1960 * 2688,  # ~5.27 MP (exact multiples of 28)
        batch_size=2,
        max_new_tokens=1536,
        vertical_margin_max_new_tokens=256,
        verify_max_dim=2400,
        concurrency=2,
        description="RTX 5090 (32 GB VRAM) default: Qwen2.5-VL-7B-Instruct BF16 + CUDA 12.8 SDPA @ 5.27 MP",
    ),
    "5090-vllm": HardwareProfile(
        name="5090-vllm",
        backend="openai",
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        dtype="bfloat16",
        load_in_4bit=False,
        attn_implementation="sdpa",
        min_pixels=256 * 28 * 28,
        max_pixels=1960 * 2688,
        batch_size=8,
        max_new_tokens=1536,
        vertical_margin_max_new_tokens=256,
        verify_max_dim=2400,
        concurrency=8,
        api_base="http://127.0.0.1:8001/v1",
        description="RTX 5090 high-throughput OpenAI/vLLM client (7B or 32B-AWQ)",
    ),
    "3060": HardwareProfile(
        name="3060",
        backend="hf",
        model_id="unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit",
        dtype="float16",
        load_in_4bit=True,
        attn_implementation="sdpa",
        min_pixels=256 * 28 * 28,
        max_pixels=1008 * 1344,  # ~1.35 MP (exact multiples of 28)
        batch_size=1,
        max_new_tokens=640,
        vertical_margin_max_new_tokens=256,
        verify_max_dim=1600,
        concurrency=1,
        description="Low-VRAM laptop fallback (6 GB VRAM): 4-bit Qwen2.5-VL-3B-Instruct @ 1.35 MP",
    ),
}

DEFAULT_PROFILE_NAME = "5090"


def get_profile(name: str | None = None) -> HardwareProfile:
    key = (name or os.environ.get("ARCHIVOS_PROFILE") or DEFAULT_PROFILE_NAME).strip().lower()
    aliases = {
        "5090-bf16": "5090",
        "rtx5090": "5090",
        "3060-4bit": "3060",
        "rtx3060": "3060",
        "vllm": "5090-vllm",
    }
    key = aliases.get(key, key)
    if key not in PROFILES:
        valid = ", ".join(sorted(PROFILES.keys()))
        raise ValueError(f"Unknown hardware profile '{name}'. Choose from: {valid}")
    return PROFILES[key]


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir).expanduser().resolve()
    env_dir = os.environ.get("ARCHIVOS_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    cwd_data = Path.cwd() / "data"
    if cwd_data.exists():
        return cwd_data.resolve()
    return (REPO_ROOT / "data").resolve()


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path).expanduser().resolve()
    env_db = os.environ.get("ARCHIVOS_DB_PATH")
    if env_db:
        return Path(env_db).expanduser().resolve()
    return (Path.cwd() / "archivos_claudia.db").resolve()


def detect_gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "cuda_available": False,
        "device_name": None,
        "vram_gb": 0.0,
        "compute_capability": None,
        "torch_version": None,
        "cuda_runtime": None,
        "recommended_profile": DEFAULT_PROFILE_NAME,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_runtime"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cap = torch.cuda.get_device_capability(0)
            vram_gb = round(props.total_memory / (1024**3), 2)
            info["cuda_available"] = True
            info["device_name"] = props.name
            info["vram_gb"] = vram_gb
            info["compute_capability"] = f"sm_{cap[0]}{cap[1]}"
            info["recommended_profile"] = "5090" if vram_gb >= 18.0 else "3060"
    except Exception:
        pass
    return info
