"""Pluggable VLM extraction backends (HF Qwen2.5-VL 7B BF16 / 3B 4-bit, OpenAI/vLLM, Mock)."""

from __future__ import annotations

import asyncio
import base64
import io
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence

from PIL import Image

from archivos_search.config import HardwareProfile
from archivos_search.matcher import dehyphenate_and_normalize

# CRITICAL ANTI-HALLUCINATION RULE:
# Pass-1 extraction prompts MUST remain strictly blind (never mention target search names).
PASS1_BLIND_PROMPT = """Eres un paleógrafo experto en libros del Registro Civil manuscritos en español.
Examina toda la página de arriba a abajo con máximo rigor: sumillas del margen izquierdo, encabezados, líneas de índice alfabético, cuerpo completo, cláusulas de padres/ascendientes, testigos, firmas y notas marginales.
Transcribe TODOS los nombres propios y relaciones exactamente letra por letra según el trazo manuscrito, sin "corregir" ni sustituir apellidos poco comunes por apellidos frecuentes. Conserva palabras como casado, casada, esposos, contrayente, matrimonio, viudo/a, divorcio, hijo/a legítimo/a de.
Incluso si la página solo tiene una única línea manuscrita (como una página de índice alfabético), transcríbela completa. No repitas las instrucciones de esta plantilla.

Usa exactamente estas etiquetas:
TIPO: acta | indice | portada | otro
FOLIO: número de folio o página visible
FECHAS: fechas mencionadas
MARGEN: todas las sumillas o notas del margen izquierdo, separadas por ;
REGISTROS:
- Una línea por cada acta, línea de índice, pareja de esposos, pareja de padres/ascendientes o nota con sus nombres literales y estado civil
TRANSCRIPCION:
Transcripción fiel línea por línea de todo el texto manuscrito legible de la página."""

VERTICAL_MARGIN_BLIND_PROMPT = """Transcribe literalmente todas las líneas de texto manuscrito horizontal visibles en esta nota marginal del Registro Civil en español (incluyendo sentencias de divorcio, fechas, años y nombres propios)."""


@dataclass
class ParsedExtraction:
    page_type: str
    folio_str: str
    dates_str: str
    margin_text: str
    entries: list[tuple[str, str]]
    transcription: str
    raw_output: str

    def build_normalized_text(self, vertical_margin_text: str = "") -> str:
        # Avoid duplicating margin_text (parse_vlm_extraction also appends ('margen', ...) entries)
        non_margin_entries = [span for etype, span in self.entries if etype != "margen"]
        chunks = [
            self.margin_text,
            vertical_margin_text,
            "\n".join(non_margin_entries),
            self.transcription or self.raw_output,
        ]
        combined = "\n".join(c.strip() for c in chunks if c and c.strip())
        return dehyphenate_and_normalize(combined)


def parse_vlm_extraction(raw_text: str) -> ParsedExtraction:
    """Parse structured Spanish diplomatic VLM output into fields + entry spans."""
    text = (raw_text or "").strip()
    page_type = "otro"
    folio_str = ""
    dates_str = ""
    margin_text = ""
    entries: list[tuple[str, str]] = []
    transcription_lines: list[str] = []

    section: str | None = None
    header_re = re.compile(
        r"^\s*\*{0,2}(TIPO|FOLIO|FECHAS|MARGEN|REGISTROS|TRANSCRIPCI[ÓO]N)\*{0,2}\s*:\s*\*{0,2}\s*(.*)$",
        re.IGNORECASE,
    )

    for line in text.splitlines():
        m = header_re.match(line)
        if m:
            key = m.group(1).upper().replace("Ó", "O")
            val = m.group(2).strip().strip("[]").strip()
            if key == "TIPO":
                low = val.lower()
                if "indic" in low:
                    page_type = "indice"
                elif "acta" in low or "matrimon" in low:
                    page_type = "acta"
                elif "portad" in low or "carat" in low:
                    page_type = "portada"
                else:
                    page_type = "otro"
                section = None
            elif key == "FOLIO":
                folio_str = val[:120]
                section = None
            elif key == "FECHAS":
                dates_str = val[:240]
                section = None
            elif key == "MARGEN":
                margin_text = val
                section = "MARGEN"
            elif key == "REGISTROS":
                section = "REGISTROS"
                if val and val != "-":
                    entries.append(("registro", val.lstrip("-•* ").strip()))
            elif key == "TRANSCRIPCION":
                section = "TRANSCRIPCION"
                if val:
                    transcription_lines.append(val)
            continue

        if section == "MARGEN":
            stripped = line.strip()
            if stripped:
                margin_text = f"{margin_text}; {stripped}" if margin_text else stripped
        elif section == "REGISTROS":
            stripped = line.strip()
            if stripped:
                cleaned = re.sub(r"^[\-\*•\d\.\)\s]+", "", stripped).strip()
                if cleaned:
                    etype = "indice" if page_type == "indice" else "registro"
                    entries.append((etype, cleaned))
        elif section == "TRANSCRIPCION":
            transcription_lines.append(line)

    transcription = "\n".join(transcription_lines).strip()
    if not transcription and text:
        transcription = text

    if margin_text:
        for seg in margin_text.split(";"):
            s = seg.strip()
            if len(s) >= 3:
                entries.append(("margen", s))

    return ParsedExtraction(
        page_type=page_type,
        folio_str=folio_str,
        dates_str=dates_str,
        margin_text=margin_text,
        entries=entries,
        transcription=transcription,
        raw_output=text,
    )


def _pil_to_jpeg_data_url(img: Image.Image, quality: int = 90) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class BaseVLMEngine(ABC):
    """Unified interface for local HuggingFace, remote/local OpenAI-vLLM, and Mock VLM backends."""

    model_name: str

    @abstractmethod
    def infer_batch(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 1024,
        meta: Sequence[dict[str, Any]] | None = None,
    ) -> list[str]:
        """Run deterministic inference on a batch of PIL images and prompts."""

    def infer_one(
        self,
        image: Image.Image,
        prompt: str,
        *,
        max_new_tokens: int = 1024,
        meta: dict[str, Any] | None = None,
    ) -> str:
        return self.infer_batch(
            [image],
            [prompt],
            max_new_tokens=max_new_tokens,
            meta=[meta] if meta is not None else None,
        )[0]

    def close(self) -> None:
        return None


class HFQwenVLBackend(BaseVLMEngine):
    """Local HuggingFace Qwen2.5-VL backend (7B BF16 on RTX 5090; 4-bit 3B on RTX 3060)."""

    def __init__(
        self,
        profile: HardwareProfile,
        *,
        model_id: str | None = None,
    ) -> None:
        self.profile = profile
        self.model_name = model_id or profile.model_id
        self._model: Any = None
        self._processor: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }
        torch_dtype = dtype_map.get(self.profile.dtype, torch.bfloat16)

        load_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "attn_implementation": self.profile.attn_implementation,
        }

        if self.profile.load_in_4bit:
            # Pre-quantized models (e.g. unsloth/*-bnb-4bit) carry quantization_config in config.json.
            if "bnb-4bit" not in self.model_name.lower() and "4bit" not in self.model_name.lower():
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch_dtype,
                )
        else:
            # Native BF16 on RTX 5090 (transformers 5.x accepts dtype=, 4.x accepts torch_dtype=)
            load_kwargs["dtype"] = torch_dtype

        try:
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_name, **load_kwargs
            )
        except TypeError:
            if "dtype" in load_kwargs:
                load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_name, **load_kwargs
            )

        if self.profile.load_in_4bit:
            self._repair_unquantized_4bit_modules()

        self._model.eval()
        try:
            self._processor = AutoProcessor.from_pretrained(
                self.model_name,
                size={
                    "shortest_edge": self.profile.min_pixels,
                    "longest_edge": self.profile.max_pixels,
                },
            )
        except TypeError:
            self._processor = AutoProcessor.from_pretrained(
                self.model_name,
                min_pixels=self.profile.min_pixels,
                max_pixels=self.profile.max_pixels,
            )
        if hasattr(self._processor, "image_processor"):
            ip = self._processor.image_processor
            ip_size = getattr(ip, "size", None)
            if ip_size is not None and "longest_edge" in ip_size:
                ip_size["shortest_edge"] = self.profile.min_pixels
                ip_size["longest_edge"] = self.profile.max_pixels
        if hasattr(self._processor, "tokenizer"):
            self._processor.tokenizer.padding_side = "left"

    def _repair_unquantized_4bit_modules(self) -> None:
        """Work around transformers 5.x wrapping skipped full-precision merger layers in Linear4bit."""
        try:
            import bitsandbytes as bnb
            import torch
        except ImportError:
            return

        replacements: list[tuple[str, torch.nn.Linear]] = []
        for full_name, mod in self._model.named_modules():
            if isinstance(mod, bnb.nn.Linear4bit):
                qs = getattr(mod.weight, "quant_state", None)
                if qs is None and mod.weight.ndim == 2 and mod.weight.shape[1] != 1:
                    out_f, in_f = mod.weight.shape
                    lin = torch.nn.Linear(
                        in_f,
                        out_f,
                        bias=mod.bias is not None,
                        device=mod.weight.device,
                        dtype=mod.weight.dtype,
                    )
                    lin.weight = torch.nn.Parameter(mod.weight.data, requires_grad=False)
                    if mod.bias is not None:
                        lin.bias = torch.nn.Parameter(mod.bias.data, requires_grad=False)
                    replacements.append((full_name, lin))

        for full_name, lin in replacements:
            parent_path, _, attr = full_name.rpartition(".")
            parent = self._model.get_submodule(parent_path) if parent_path else self._model
            setattr(parent, attr, lin)

    def _run_batch_once(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        max_new_tokens: int,
    ) -> list[str]:
        import torch

        self._ensure_loaded()
        texts: list[str] = []
        rgb_images: list[Image.Image] = []
        for img, prompt in zip(images, prompts):
            rgb = img.convert("RGB")
            rgb_images.append(rgb)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": rgb},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            chat_text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            texts.append(chat_text)

        inputs = self._processor(
            text=texts,
            images=rgb_images,
            padding=True,
            return_tensors="pt",
        )
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

        rep_penalty = 1.08 if self.profile.load_in_4bit else 1.05
        with torch.inference_mode():
            generated_ids = self._model.generate(
                **inputs,
                do_sample=False,
                repetition_penalty=rep_penalty,
                max_new_tokens=max_new_tokens,
            )

        input_len = inputs["input_ids"].shape[1]
        trimmed = generated_ids[:, input_len:]
        decoded = self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return [d.strip() for d in decoded]

    def infer_batch(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 1024,
        meta: Sequence[dict[str, Any]] | None = None,
    ) -> list[str]:
        if not images:
            return []
        import torch

        try:
            return self._run_batch_once(images, prompts, max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(images) <= 1:
                raise
            # Automatic single-item fallback on OOM
            outputs: list[str] = []
            for img, prompt in zip(images, prompts):
                torch.cuda.empty_cache()
                outputs.extend(self._run_batch_once([img], [prompt], max_new_tokens))
            return outputs

    def close(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class OpenAICompatibleVLMBackend(BaseVLMEngine):
    """Async OpenAI-compatible vision client for vLLM / Ollama (e.g. Qwen2.5-VL-7B or 32B-AWQ)."""

    def __init__(
        self,
        *,
        api_base: str = "http://127.0.0.1:8001/v1",
        model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        api_key: str = "EMPTY",
        concurrency: int = 8,
        timeout_seconds: float = 180.0,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model_name = model_id
        self.api_key = api_key
        self.concurrency = max(1, int(concurrency))
        self.timeout_seconds = timeout_seconds

    async def _infer_batch_async(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        max_new_tokens: int,
    ) -> list[str]:
        import httpx

        sem = asyncio.Semaphore(self.concurrency)
        headers = {"Authorization": f"Bearer {self.api_key}"}

        async with httpx.AsyncClient(timeout=self.timeout_seconds, headers=headers) as client:
            async def _one(img: Image.Image, prompt: str) -> str:
                data_url = _pil_to_jpeg_data_url(img)
                payload = {
                    "model": self.model_name,
                    "temperature": 0.0,
                    "max_tokens": max_new_tokens,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": data_url}},
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ],
                }
                async with sem:
                    resp = await client.post(f"{self.api_base}/chat/completions", json=payload)
                    resp.raise_for_status()
                    body = resp.json()
                    return str(body["choices"][0]["message"]["content"]).strip()

            return list(await asyncio.gather(*[_one(img, pr) for img, pr in zip(images, prompts)]))

    def infer_batch(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 1024,
        meta: Sequence[dict[str, Any]] | None = None,
    ) -> list[str]:
        if not images:
            return []
        try:
            asyncio.get_running_loop()
            # Run inside dedicated thread if already inside an event loop (e.g. FastAPI)
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(
                    asyncio.run, self._infer_batch_async(images, prompts, max_new_tokens)
                ).result()
        except RuntimeError:
            return asyncio.run(self._infer_batch_async(images, prompts, max_new_tokens))


class MockVLMBackend(BaseVLMEngine):
    """Deterministic offline VLM backend for fast unit and integration tests."""

    def __init__(self, responses_by_substr: dict[str, str] | None = None) -> None:
        self.model_name = "mock-vlm-v1"
        self.responses_by_substr = responses_by_substr or {}
        self.call_count = 0

    def infer_batch(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 1024,
        meta: Sequence[dict[str, Any]] | None = None,
    ) -> list[str]:
        results: list[str] = []
        meta_list = list(meta) if meta is not None else [{} for _ in images]
        for idx, (img, prompt, info) in enumerate(zip(images, prompts, meta_list)):
            self.call_count += 1
            rel_path = str(info.get("rel_path", "")) if info else ""
            is_vertical = (
                bool(info and info.get("region") == "vertical_margin")
                or "nota marginal" in prompt.lower()
            )
            is_verify = "inspección paleográfica" in prompt.lower()

            if is_verify:
                results.append(
                    "LECTURA_ALTA_RESOLUCION: Inspección de trazos confirmada en alta resolución.\n"
                    "LECTURAS_ALTERNATIVAS: Ninguna divergencia significativa detectada.\n"
                    "VEREDICTO_PALEOGRAFICO: Compatible con los trazos manuscritos mostrados."
                )
                continue

            if is_vertical:
                if "00009" in rel_path:
                    results.append("Nota marginal de divorcio inscrita en el año 1959.")
                else:
                    results.append("SIN_TEXTO")
                continue

            matched = None
            for substr, canned in self.responses_by_substr.items():
                if substr and substr in rel_path:
                    matched = canned
                    break
            if matched is not None:
                results.append(matched)
            else:
                w, h = img.size
                results.append(
                    f"TIPO: acta\n"
                    f"FOLIO: {idx + 1}\n"
                    f"FECHAS: 1926\n"
                    f"MARGEN: Acta de matrimonio simulada ({w}x{h})\n"
                    f"REGISTROS:\n"
                    f"- Juan Perez Diaz casado con Maria Rosa Delgado\n"
                    f"TRANSCRIPCION:\n"
                    f"En la ciudad de Santo Domingo comparecieron Juan Perez Diaz y Maria Rosa Delgado."
                )
        return results


def create_vlm_engine(
    profile: HardwareProfile,
    *,
    backend: str | None = None,
    model_id: str | None = None,
    api_base: str | None = None,
    api_key: str = "EMPTY",
    concurrency: int | None = None,
    mock_responses: dict[str, str] | None = None,
) -> BaseVLMEngine:
    chosen = (backend or profile.backend).strip().lower()
    if chosen == "mock":
        return MockVLMBackend(responses_by_substr=mock_responses)
    if chosen == "openai":
        return OpenAICompatibleVLMBackend(
            api_base=api_base or profile.api_base,
            model_id=model_id or profile.model_id,
            api_key=api_key,
            concurrency=concurrency or profile.concurrency,
        )
    if chosen == "hf":
        return HFQwenVLBackend(profile=profile, model_id=model_id)
    raise ValueError(f"Unknown VLM backend '{chosen}'. Choose from: hf, openai, mock")
