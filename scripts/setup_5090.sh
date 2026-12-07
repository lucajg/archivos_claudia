#!/usr/bin/env bash
# One-command setup for NVIDIA RTX 5090 (Blackwell sm_120, 32 GB VRAM).
# Installs CUDA 12.8+ PyTorch wheels BEFORE package dependencies so Blackwell kernels work natively.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "==> Setting up archivos_search in $REPO_ROOT (venv: $VENV_DIR)"

if [ ! -d "$VENV_DIR" ]; then
    if command -v uv >/dev/null 2>&1; then
        echo "==> Creating virtual environment with uv"
        uv venv --seed --python "$PYTHON_BIN" "$VENV_DIR"
    else
        echo "==> Creating virtual environment with $PYTHON_BIN -m venv"
        "$PYTHON_BIN" -m venv "$VENV_DIR"
    fi
fi

"$VENV_DIR/bin/pip" install --upgrade pip

echo "==> Installing PyTorch + torchvision with CUDA 12.8 (Blackwell sm_120 support)"
# Note: On very new Python versions (e.g. 3.13+) where stable cu128 wheels may lag,
# override via: TORCH_EXTRA_ARGS="--pre" TORCH_INDEX_URL="https://download.pytorch.org/whl/nightly/cu128" ./scripts/setup_5090.sh
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
TORCH_EXTRA_ARGS="${TORCH_EXTRA_ARGS:-}"
# shellcheck disable=SC2086
"$VENV_DIR/bin/pip" install $TORCH_EXTRA_ARGS torch torchvision --index-url "$TORCH_INDEX_URL"

echo "==> Installing archivos_search package in editable mode"
"$VENV_DIR/bin/pip" install -e ".[dev]"

echo "==> Verifying CUDA + Blackwell sm_120 + bfloat16 execution"
"$VENV_DIR/bin/python" - <<'PY'
import torch

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()} (CUDA runtime: {torch.version.cuda})")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is not available. Verify NVIDIA drivers and CUDA 12.8+ compatibility.")

props = torch.cuda.get_device_properties(0)
cap = torch.cuda.get_device_capability(0)
vram_gb = props.total_memory / (1024 ** 3)
print(f"GPU 0: {props.name} | VRAM: {vram_gb:.2f} GiB | Compute Capability: sm_{cap[0]}{cap[1]}")

a = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
b = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
c = a @ b
torch.cuda.synchronize()
print(f"bfloat16 matmul check: OK (output shape={tuple(c.shape)}, mean={c.float().mean().item():.4f})")
PY

echo ""
echo "Setup complete! Activate the environment with:"
echo "  source .venv/bin/activate"
echo "Then run:"
echo "  archivos-search status"
echo "  archivos-search serve --port 8000"
