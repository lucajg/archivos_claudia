# `archivos_claudia` — Local Archival Marriage & Genealogical Search

High-resolution Vision-Language Model (VLM) indexing, Spanish paleographic & phonetic couple search, Stage-3 cropped paleographic verification, and an offline-ready FastAPI web inspector for cursive Spanish civil-registry books (`.tif`, `.jpg`, `.png`, `.webp`, `.pdf`).

Designed for **RTX 5090 (Blackwell `sm_120`, 32 GB VRAM)** running `Qwen/Qwen2.5-VL-7B-Instruct` in native `bfloat16` at ~5.27 MP (`1960×2688`) with PyTorch CUDA 12.8 SDPA (zero `flash-attn` compilation needed), plus an optional `vLLM` / OpenAI-compatible backend (`7B` or `32B-AWQ`) and a `--profile 3060` 4-bit `3B` fallback for 6 GB VRAM laptops.

---

## Quickstart on RTX 5090 (4 Steps)

### 1. Clone the repository
```bash
git clone <repo-url>
cd archivos_claudia
```

### 2. Place scanned archive folders in `./data/`
Extract or copy your archive folders into `./data/` (e.g. `data/LIBRO_E335-.../` and `data/1702019-...-001..003/`), or point to another directory with `--data-dir /path/to/data` (or `ARCHIVOS_DATA_DIR=/path/to/data`).

> Split Google Drive folders (`-001`, `-002`, `-003`) are automatically unified into canonical books in natural folio order, and all paths stored in SQLite (`archivos_claudia.db`) are relative to `data_dir`.

### 3. Run the RTX 5090 setup script
```bash
./scripts/setup_5090.sh
source .venv/bin/activate
```
*(Note: `setup_5090.sh` installs PyTorch with CUDA 12.8 `--index-url https://download.pytorch.org/whl/cu128` for Blackwell `sm_120`. On very new Python versions such as 3.13+, use `TORCH_EXTRA_ARGS="--pre" TORCH_INDEX_URL="https://download.pytorch.org/whl/nightly/cu128" ./scripts/setup_5090.sh`.)*

### 4. Index, Verify, and Inspect

**Option A — Interactive Web Inspector (recommended):**
```bash
archivos-search serve --port 8000
# Or expose over SSH tunnel / LAN:
archivos-search serve --host 0.0.0.0 --port 8000
```
Open `http://127.0.0.1:8000` to start/pause scanning, browse live hits as indexes (*índices*) are scanned first, zoom/pan/rotate raw `.tif` and `.jpg` folios with CLAHE contrast toggle, trigger Stage-3 cropped verification, and tag pages (`Match` / `Maybe` / `Dismiss`).

**Option B — Full CLI Pipeline:**
```bash
archivos-search status
archivos-search scan
archivos-search verify --top 25
archivos-search search --export reports/matches.md
```

---

## Optional High-Throughput / 32B Backend (`vLLM` / OpenAI-Compatible)

If you prefer running a local `vLLM` server on the RTX 5090:

```bash
# Terminal 1: Fast 7B (~2 min full archive) or near-human 32B-AWQ (~6 min)
# Note: 1960x2688 high-res pages use ~6.7k prompt tokens + 1.5k output tokens (> 8192), so set --max-model-len 16384
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8001 --dtype bfloat16 --max-model-len 16384
# or:
vllm serve Qwen/Qwen2.5-VL-32B-Instruct-AWQ --port 8001 --max-model-len 16384

# Terminal 2:
archivos-search scan --backend openai --api-base http://127.0.0.1:8001/v1 --model Qwen/Qwen2.5-VL-7B-Instruct --concurrency 8
```

---

## Low-VRAM Laptop Fallback (`--profile 3060`)

For 6 GB VRAM GPUs (such as an RTX 3060 Laptop):

```bash
pip install -e ".[quant,dev]"
archivos-search scan --profile 3060 --limit 4
```

---

## CLI Reference

| Command | Description |
| --- | --- |
| `archivos-search status` | Show discovered books, indexed/pending/corrupt/spine counts, detected GPU, and active profile. |
| `archivos-search scan` | Resumable VLM indexing (`Índices` first, priority 10 before priority 50) with live ETA and instant Tier 1/2/3 match alerts. |
| `archivos-search search` | Sub-50 ms Spanish paleographic & phonetic couple search across intra-page and cross-page windows, with optional `--export reports/matches.md` or `.json`. |
| `archivos-search verify` | Stage-3 full-resolution cropped paleographic verification on the top `K` hits. |
| `archivos-search serve` | Launch the offline-ready FastAPI + single-page HTML web inspector. |

Environment overrides:
- `ARCHIVOS_DATA_DIR`: Default data directory (defaults to `./data`).
- `ARCHIVOS_DB_PATH`: Default SQLite database path (defaults to `./archivos_claudia.db`).
- `ARCHIVOS_PROFILE`: Default hardware profile (`5090` or `3060`).
