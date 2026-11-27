#!/usr/bin/env python3
"""
MLX Serving - Unified ASR + TTS + Translate server.
Keeps models loaded in memory for fast inference.
Saves transcription/synthesis/translation history to ~/Documents/qwen3-asr-history/history/
"""
import base64
import gc
import os
import sys
import tempfile
import subprocess
import time
import json
import uuid
import threading
import re
import queue
import logging
import logging.handlers
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from pathlib import Path

import mlx.core as mx
from mlx_lm import load as mlx_load, generate as lm_generate
from mlx_audio.stt.utils import load_model as stt_load_model
from mlx_audio.stt.generate import generate_transcription
from mlx_audio.tts.utils import load_model as tts_load_fn
from mlx_audio.tts.generate import generate_audio
from mlx_vlm import load as vlm_load, generate as vlm_generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config as vlm_load_config

# Embedding engine lives in sibling bin/embeddings.py. server.py runs as a script
# (uv run bin/server.py), so its own dir is sys.path[0]; insert explicitly to be safe.
sys.path.insert(0, str(Path(__file__).parent.resolve()))
from embeddings import (
    EmbeddingEngine, load_engine, DEFAULT_EMBED_MODEL_ID, MATRYOSHKA_DIMS, resolve_task,
)

# mflux site-packages path (installed in separate uv tool venv, added to sys.path at load time)
# mflux import stays deferred because it depends on sys.path setup at runtime
MFLUX_SITE_PACKAGES = os.path.expanduser("~/.local/share/uv/tools/mflux/lib/python3.12/site-packages")

from fastapi import FastAPI, HTTPException, Query, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
import uvicorn

import shutil


# ============================================================
# Logging setup
# ============================================================
LOG_DIR = Path(os.path.expanduser("~/.openclaw/workspace/logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "mls.log"

_log_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
_file_handler = logging.handlers.RotatingFileHandler(LOG_FILE, maxBytes=10*1024*1024, backupCount=5, encoding="utf-8")
_file_handler.setFormatter(_log_formatter)
_console_handler = logging.StreamHandler()
_console_handler.setFormatter(_log_formatter)

logger = logging.getLogger("mls")
logger.setLevel(logging.INFO)
logger.addHandler(_file_handler)
logger.addHandler(_console_handler)

# Also capture uvicorn logs to file
for _uv_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
    _uv_logger = logging.getLogger(_uv_name)
    _uv_logger.addHandler(_file_handler)


# ============================================================
# ASR globals
# ============================================================
model = None
model_loading = False
load_fn = None
generate_fn = None

AVAILABLE_MODELS = [
    "mlx-community/Qwen3-ASR-0.6B-bf16",
    "mlx-community/Qwen3-ASR-1.7B-8bit",
    "mlx-community/whisper-large-v3-turbo-asr-fp16",
    "mlx-community/whisper-large-v3-asr-8bit",
]

current_model_name = "mlx-community/Qwen3-ASR-1.7B-8bit"
server_paused = False

# ============================================================
# TTS globals
# ============================================================
tts_model = None
tts_model_name = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
tts_model_loading = False
tts_server_paused = False

AVAILABLE_TTS_MODELS = [
    "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16",
    "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
    "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
    "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
]

# Han's voice clone model cache
han_speaker_embedding = None
han_ref_audio_path = None
han_ref_audio_array = None  # pre-loaded mx.array to skip disk IO per call
han_ref_text = None

# The cloned voices the Base model can speak in. Each entry is one in-context example: a clip
# and its exact transcript, loaded once and encoded once, because both are the same on every
# request and both are expensive. "han" is the default and the one every other caller already
# gets; "jiao" is the same voice family, a second person, for reading in JDH.
VOICE_CLONES = {
    "han": {
        "dir": "/Volumes/han2tb/ai-models/mlx-community/qwen3-tts-1.7B-han",
        "audio": "ref_30s.wav",
        "text": "ref_text_30s.txt",
        "label": "Han",
    },
    "jiao": {
        "dir": "/Volumes/han2tb/ai-models/mlx-community/qwen3-tts-1.7B-jiao",
        "audio": "ref_13s.wav",
        "text": "ref_text.txt",
        "label": "Jiao",
    },
}
DEFAULT_CLONE = "han"
# name -> {"audio": mx.array, "text": str, "codes": mx.array, "samples": int}
clone_refs: dict = {}

# Default TTS model path on USB drive
TTS_MODEL_PATH = "/Volumes/han2tb/ai-models/mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"

# Default voices for Qwen3-TTS
TTS_VOICES = [
    {"id": "Chelsie", "name": "Chelsie", "language": "en", "gender": "female"},
    {"id": "Ethan", "name": "Ethan", "language": "en", "gender": "male"},
    {"id": "Vivian", "name": "Vivian", "language": "zh", "gender": "female"},
]

# Supported languages
TTS_LANGUAGES = {
    "chinese": "zh",
    "english": "en",
    "german": "de",
    "italian": "it",
    "portuguese": "pt",
    "spanish": "es",
    "japanese": "ja",
    "korean": "ko",
    "french": "fr",
    "russian": "ru",
}

# ============================================================
# Translate globals
# ============================================================
translate_model = None
translate_tokenizer = None
translate_model_name = "translategemma-12b-it-8bit"
translate_model_dir = "/Volumes/han2tb/ai-models/mlx-community/translategemma-12b-it-8bit"
translate_model_loading = False
translate_server_paused = False

# ============================================================
# Vision globals
# ============================================================
vision_model = None
vision_processor = None
vision_config = None
vision_model_name = "jinaai/jina-vlm-mlx"
vision_model_loading = False
vision_server_paused = False
VISION_MODEL_PATH = "/Volumes/han2tb/ai-models/jinaai/jina-vlm-mlx"
# Vision (jina-vlm) is off by default: OpenClaw sends image work to Claude Opus 5
# on Vertex instead, and keeping the VLM unloaded frees the GPU/unified memory.
# Set MLS_VISION_ENABLED=1 to bring the local VLM back.
VISION_ENABLED = os.environ.get("MLS_VISION_ENABLED", "0").strip().lower() not in ("", "0", "false", "no", "off")

# ============================================================
# Embedding globals
# ============================================================
embedding_model = None  # EmbeddingEngine or None
embedding_model_name = "jinaai/jina-embeddings-v5-omni-small-mlx"
embedding_model_loading = False
embedding_server_paused = False
EMBEDDING_MODEL_PATH = "/Volumes/han2tb/ai-models/huggingface/hub/models--jinaai--jina-embeddings-v5-omni-small-mlx/snapshots/716c5b684db3f6ba574dd9b4f6b14af3b2eb8bda"

# Single lock for ALL GPU inference - MLX Metal cannot handle concurrent GPU access.
# Separate per-service locks allowed ASR+TTS+Translate+Image to hit the GPU
# simultaneously, causing Metal OOM crashes.
_gpu_lock = threading.Lock()
_gpu_counter_lock = threading.Lock()  # guards non-atomic counter +=/-= below
_gpu_request_count = 0
_gpu_queue_waiting = 0  # number of threads waiting to acquire _gpu_lock
_gpu_inflight = 0  # total in-flight inference requests (from HTTP entry to response)
_GPU_CACHE_CLEAR_INTERVAL = 20


@contextmanager
def _track_request():
    """Track an in-flight inference request for the queue display."""
    global _gpu_inflight
    with _gpu_counter_lock:
        _gpu_inflight += 1
    try:
        yield
    finally:
        with _gpu_counter_lock:
            _gpu_inflight -= 1


class _gpu_queue:
    """Context manager that tracks queue depth around _gpu_lock."""
    def __enter__(self):
        global _gpu_queue_waiting
        with _gpu_counter_lock:
            _gpu_queue_waiting += 1
        _gpu_lock.acquire()
        with _gpu_counter_lock:
            _gpu_queue_waiting -= 1
        return self
    def __exit__(self, *args):
        _gpu_lock.release()


def _maybe_clear_gpu_cache():
    """Clear Metal cache periodically to prevent memory buildup.
    Must be called while holding _gpu_lock."""
    global _gpu_request_count
    _gpu_request_count += 1
    if _gpu_request_count % _GPU_CACHE_CLEAR_INTERVAL == 0:
        gc.collect()
        mx.clear_cache()
        logger.info(f"Metal cache cleared (request #{_gpu_request_count})")


# Track background file translations
translate_file_jobs: dict[str, dict] = {}

# Track background file synthesis jobs
file_synth_jobs: dict[str, dict] = {}

_JOB_MAX_AGE = 3600  # prune completed jobs older than 1h
_jobs_lock = threading.Lock()  # serialize insert/delete/iterate on the job dicts

def _prune_jobs(jobs: dict):
    """Remove completed jobs older than _JOB_MAX_AGE seconds."""
    now = time.time()
    with _jobs_lock:
        stale = [k for k, v in jobs.items()
                 if v.get("status") in ("done", "error")
                 and now - v.get("_ts", 0) > _JOB_MAX_AGE]
        for k in stale:
            del jobs[k]

SUPPORTED_TRANSLATE_LANGS = {
    "af": "Afrikaans", "am": "Amharic", "ar": "Arabic", "az": "Azerbaijani",
    "be": "Belarusian", "bg": "Bulgarian", "bn": "Bengali", "bs": "Bosnian",
    "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish",
    "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
    "et": "Estonian", "fa": "Persian", "fi": "Finnish", "fr": "French",
    "ga": "Irish", "gl": "Galician", "gu": "Gujarati", "ha": "Hausa",
    "he": "Hebrew", "hi": "Hindi", "hr": "Croatian", "hu": "Hungarian",
    "hy": "Armenian", "id": "Indonesian", "ig": "Igbo", "is": "Icelandic",
    "it": "Italian", "ja": "Japanese", "jv": "Javanese", "ka": "Georgian",
    "kk": "Kazakh", "km": "Khmer", "kn": "Kannada", "ko": "Korean",
    "lo": "Lao", "lt": "Lithuanian", "lv": "Latvian", "mg": "Malagasy",
    "mi": "Maori", "mk": "Macedonian", "ml": "Malayalam", "mn": "Mongolian",
    "mr": "Marathi", "ms": "Malay", "mt": "Maltese", "my": "Burmese",
    "ne": "Nepali", "nl": "Dutch", "no": "Norwegian", "ny": "Chichewa",
    "pa": "Punjabi", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian",
    "ru": "Russian", "sd": "Sindhi", "si": "Sinhala", "sk": "Slovak",
    "sl": "Slovenian", "so": "Somali", "sq": "Albanian", "sr": "Serbian",
    "su": "Sundanese", "sv": "Swedish", "sw": "Swahili", "ta": "Tamil",
    "te": "Telugu", "tg": "Tajik", "th": "Thai", "tl": "Filipino",
    "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek",
    "vi": "Vietnamese", "yo": "Yoruba", "zh": "Chinese", "zu": "Zulu",
}

HOST = "127.0.0.1"
PORT = 18321
_SERVER_START_TIME = time.time()
PROJECT_DIR = Path(__file__).parent.parent.resolve()
HISTORY_DIR = PROJECT_DIR / "history"
TTS_OUTPUT_DIR = PROJECT_DIR / "tts_output"
VISION_OUTPUT_DIR = PROJECT_DIR / "vision_output"

@asynccontextmanager
async def lifespan(app):
    """Load models in a background thread so /health and /history are available immediately."""
    def _load_and_log(fn, name):
        try:
            with _gpu_lock:
                fn()
        except Exception as e:
            logger.error(f"Failed to load {name}: {e}")

    # Only eager-load the hot models (ASR / TTS / Embedding). Translate / Image /
    # Vision are cold (weeks-to-months idle) and are lazy-loaded on first request
    # via _ensure_translate_model / _ensure_image_model / _ensure_vision_model.
    # This frees ~tens of GB of unified memory for GLM-5.2 and skips the slow
    # Translate (~96s) load at startup.
    loaders = [
        (load_model, "ASR"),
        (load_tts_model, "TTS"),
        (load_embedding_model, "Embedding"),
    ]
    threads = []
    for fn, name in loaders:
        t = threading.Thread(target=_load_and_log, args=(fn, name), daemon=True)
        t.start()
        threads.append(t)

    def _wait_all():
        for t in threads:
            t.join()
        logger.info("All models loaded")
    threading.Thread(target=_wait_all, daemon=True).start()
    yield

app = FastAPI(title="MLX Serving", lifespan=lifespan)


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Catch-all exception handler to prevent server crashes."""
    try:
        detail = str(exc)
    except (UnicodeDecodeError, UnicodeEncodeError):
        detail = repr(exc)
    logger.error(f"Unhandled exception on {request.url.path}: {detail}", exc_info=True)
    return JSONResponse(status_code=500, content={"detail": detail})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    """Handle validation errors safely, avoiding UnicodeDecodeError."""
    try:
        detail = exc.errors()
    except (UnicodeDecodeError, UnicodeEncodeError):
        detail = [{"msg": "Request validation failed (non-UTF-8 content)"}]
    logger.warning(f"Validation error on {request.url.path}: {detail}")
    return JSONResponse(status_code=422, content={"detail": detail})


# Paths that perform GPU inference - tracked for queue display
_INFERENCE_PATHS = {
    "/transcribe", "/synthesize", "/synthesize_file",
    "/translate", "/api/image/generate",
    "/v1/chat/completions", "/api/vision/analyze",
    "/v1/embeddings", "/embed",
}

@app.middleware("http")
async def track_inflight_requests(request, call_next):
    global _gpu_inflight
    if request.url.path in _INFERENCE_PATHS:
        with _gpu_counter_lock:
            _gpu_inflight += 1
        try:
            return await call_next(request)
        finally:
            with _gpu_counter_lock:
                _gpu_inflight -= 1
    return await call_next(request)


# ============================================================
# Image Generation globals
# ============================================================
IMAGE_OUTPUT_DIR = PROJECT_DIR / "image_output"
MFLUX_MODEL_PATH = "/Volumes/han2tb/ai-models/mflux/Z-Image-Turbo-mflux-4bit/"
image_model = None
image_model_loading = False

# ============================================================
# ASR helpers
# ============================================================

def get_audio_duration(audio_path: str) -> float:
    """Get audio duration in milliseconds using ffprobe."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", audio_path],
            capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL
        )
        return float(result.stdout.strip()) * 1000
    except Exception:
        return 0.0


def save_to_history(audio_path: str, text: str, latency_ms: float, audio_duration_ms: float, model_name: str):
    """Save transcription to history (stores reference to original audio path)."""
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    day_dir = HISTORY_DIR / date_str
    day_dir.mkdir(parents=True, exist_ok=True)

    audio_src = Path(audio_path)

    record = {
        "timestamp": now.isoformat(),
        "audio_path": str(audio_src.resolve()),
        "audio_file": audio_src.name,
        "text": text,
        "latency_ms": round(latency_ms, 2),
        "audio_duration_ms": round(audio_duration_ms, 2),
        "model": model_name.split("/")[-1]
    }
    jsonl_path = day_dir / "transcripts.jsonl"
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_tts_history(text: str, voice: str, language: str, audio_path: str,
                     audio_duration_ms: float, latency_ms: float, model_name: str):
    """Save TTS generation to history."""
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    day_dir = HISTORY_DIR / date_str
    day_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "type": "tts",
        "timestamp": now.isoformat(),
        "text": text,
        "voice": voice,
        "language": language,
        "audio_path": str(Path(audio_path).resolve()),
        "audio_file": Path(audio_path).name,
        "audio_duration_ms": round(audio_duration_ms, 2),
        "latency_ms": round(latency_ms, 2),
        "model": model_name.split("/")[-1]
    }
    jsonl_path = day_dir / "tts_history.jsonl"
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_translate_history(source_text: str, translated_text: str, source_lang: str,
                           target_lang: str, latency_ms: float):
    """Save translation to history."""
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    day_dir = HISTORY_DIR / date_str
    day_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "type": "translate",
        "timestamp": now.isoformat(),
        "source_text": source_text,
        "translated_text": translated_text,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "source_lang_name": SUPPORTED_TRANSLATE_LANGS.get(source_lang, source_lang),
        "target_lang_name": SUPPORTED_TRANSLATE_LANGS.get(target_lang, target_lang),
        "latency_ms": round(latency_ms, 2),
        "model": translate_model_name,
    }
    jsonl_path = day_dir / "translate_history.jsonl"
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ============================================================
# Image Gen helpers
# ============================================================

def save_image_history(prompt: str, image_path: str, latency_ms: float, resolution: str,
                       seed: int | None = None, steps: int = 9):
    """Save image generation to history."""
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    day_dir = HISTORY_DIR / date_str
    day_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "type": "image",
        "timestamp": now.isoformat(),
        "prompt": prompt,
        "image_path": str(Path(image_path).resolve()),
        "image_file": Path(image_path).name,
        "resolution": resolution,
        "latency_ms": round(latency_ms, 2),
        "model": "z-image-turbo-8bit",
        "seed": seed,
        "steps": steps,
    }
    jsonl_path = day_dir / "image_history.jsonl"
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

# ============================================================
# Vision helpers
# ============================================================

def save_vision_history(prompt: str, image_path: str, response_text: str,
                        latency_ms: float, prompt_tokens: int = 0,
                        generation_tokens: int = 0, generation_tps: float = 0.0):
    """Save vision analysis to history."""
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    day_dir = HISTORY_DIR / date_str
    day_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "type": "vision",
        "timestamp": now.isoformat(),
        "prompt": prompt,
        "image_path": str(Path(image_path).resolve()),
        "image_file": Path(image_path).name,
        "response_text": response_text,
        "latency_ms": round(latency_ms, 2),
        "prompt_tokens": prompt_tokens,
        "generation_tokens": generation_tokens,
        "generation_tps": round(generation_tps, 2),
        "model": vision_model_name,
    }
    jsonl_path = day_dir / "vision_history.jsonl"
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ============================================================
# Embedding helpers
# ============================================================

def save_embed_history(texts: list[str], task: str, dims: int, latency_ms: float,
                       model_name: str, input_type: str | None = None):
    """Save embedding request to history. Stores a short text preview, never raw vectors."""
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    day_dir = HISTORY_DIR / date_str
    day_dir.mkdir(parents=True, exist_ok=True)

    # Preview the first few inputs (truncated) so the dashboard can show what was embedded.
    preview = [t[:280] for t in texts[:5]]
    total_chars = sum(len(t) for t in texts)

    record = {
        "type": "embed",
        "timestamp": now.isoformat(),
        "n_texts": len(texts),
        "task": task,
        "input_type": input_type,
        "dims": dims,
        "chars": total_chars,
        "preview": preview,
        "latency_ms": round(latency_ms, 2),
        "model": model_name.split("/")[-1],
    }
    jsonl_path = day_dir / "embed_history.jsonl"
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ============================================================
# Translate helpers
# ============================================================

def translate_text(text: str, source: str, target: str) -> tuple[str, float]:
    """Translate a single text. Returns (translation, elapsed_seconds).
    Thread-safe: uses _gpu_lock to serialize Metal GPU access."""
    with _gpu_queue():
        return _translate_text_impl(text, source, target)


def _translate_text_impl(text: str, source: str, target: str) -> tuple[str, float]:
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": text,
             "source_lang_code": source, "target_lang_code": target}
        ]}
    ]
    prompt = translate_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )

    t0 = time.time()
    result = lm_generate(
        translate_model, translate_tokenizer, prompt=prompt,
        max_tokens=1024, verbose=False,
    )
    elapsed = time.time() - t0

    clean = result.split("<end_of_turn>")[0].strip()
    _maybe_clear_gpu_cache()
    return clean, elapsed


def _translate_file_worker(src_path: Path, out_path: Path, source: str, target: str, delimiter: str):
    """Background worker for file translation."""
    job = translate_file_jobs[str(out_path)]
    try:
        content = src_path.read_text(encoding="utf-8")
        segments = content.split("\n") if delimiter == "\n" else content.split(delimiter)
        job["lines"] = len(segments)

        t0 = time.time()
        translated = []
        errors = 0
        for i, segment in enumerate(segments):
            stripped = segment.strip()
            if not stripped:
                translated.append("")
                continue
            try:
                result, elapsed = translate_text(stripped, source, target)
                translated.append(result)
                job["done"] = i + 1
                logger.info(f"Translate file [{i+1}/{len(segments)}] {len(stripped)}ch -> {len(result)}ch in {elapsed:.2f}s")
            except Exception as e:
                logger.error(f"Translate file [{i+1}/{len(segments)}] ERROR: {e}")
                translated.append(stripped)
                errors += 1
                job["done"] = i + 1

        total_elapsed = time.time() - t0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_text = delimiter.join(translated) if delimiter != "\n" else "\n".join(translated)
        out_path.write_text(out_text, encoding="utf-8")

        job.update({"status": "done", "errors": errors, "elapsed": round(total_elapsed, 2)})
        logger.info(f"Translate file done: {len(segments)} lines, {errors} errors, {total_elapsed:.1f}s -> {out_path}")
    except Exception as e:
        logger.error(f"Translate file worker failed: {e}")
        job.update({"status": "error", "error": str(e)})


# ============================================================
# Model loading
# ============================================================

class TranscribeRequest(BaseModel):
    path: str | None = None
    audio_base64: str | None = None
    language: str = "zh"


class TranscribeResponse(BaseModel):
    text: str
    latency_ms: float


class SynthesizeRequest(BaseModel):
    text: str
    voice: str = "Chelsie"
    language: str = "en"
    speed: float = 1.0
    format: str = "ogg"  # "ogg" (default) or "wav"
    instruct: str = None  # Voice description for VoiceDesign models


class SwitchModelRequest(BaseModel):
    model: str


class SwitchTTSModelRequest(BaseModel):
    model: str


# Translate request/response models (Google Translate compatible)
class TranslateRequest(BaseModel):
    q: str | list[str]
    source: str
    target: str
    format: str = "text"


class Translation(BaseModel):
    translatedText: str
    detectedSourceLanguage: str | None = None
    model: str = "translategemma-12b-it-8bit"


class TranslateResponseData(BaseModel):
    translations: list[Translation]


class TranslateResponse(BaseModel):
    data: TranslateResponseData


class FileTranslateRequest(BaseModel):
    file: str
    source: str
    target: str
    output: str | None = None
    delimiter: str = "\n"


class ImageGenRequest(BaseModel):
    prompt: str
    resolution: str = "1024x1024"  # WxH format or shorthand like 1024x1024
    negative_prompt: str | None = None
    seed: int | None = None
    steps: int = 9


class VisionRequest(BaseModel):
    image: str  # local file path or uploaded filename
    prompt: str = "What is in this image? Describe everything you can see."
    max_tokens: int = 512


# ============================================================
# OpenAI-compatible Embedding models
# ============================================================

class EmbeddingRequest(BaseModel):
    input: str | list[str]
    model: str = "jina-embeddings-v5-omni-small"
    input_type: str | None = None
    dimensions: int | None = None
    encoding_format: str | None = None


# ============================================================
# OpenAI-compatible Chat Completion models
# ============================================================

class ChatImageUrl(BaseModel):
    url: str
    detail: str = "auto"

class ChatContentPart(BaseModel):
    type: str  # "text" or "image_url"
    text: str | None = None
    image_url: ChatImageUrl | str | None = None

class ChatMessage(BaseModel):
    role: str
    content: str | list[ChatContentPart]

class ChatCompletionRequest(BaseModel):
    model: str = "jinaai/jina-vlm-mlx"
    messages: list[ChatMessage]
    max_tokens: int = 512
    temperature: float | None = None
    top_p: float | None = None
    stream: bool = False


def load_model(model_name: str = None):
    """Load ASR model."""
    global model, load_fn, generate_fn, current_model_name, model_loading

    if model_name:
        current_model_name = model_name

    logger.info(f"Loading ASR model {current_model_name}...")
    start = time.time()

    model_loading = True
    try:
        load_fn = stt_load_model
        generate_fn = generate_transcription
        model = stt_load_model(current_model_name)
        # One forward pass compiles the Metal kernels. Without it the first person to speak
        # after a restart pays for the shader build on top of their own clip.
        try:
            model.generate(mx.zeros((16000,), dtype=mx.float32), language="zh",
                           max_tokens=8, verbose=False)
            mx.clear_cache()
            logger.info("ASR warm-up done")
        except Exception as e:
            logger.warning(f"ASR warm-up skipped: {e}")
    finally:
        model_loading = False

    elapsed = time.time() - start
    logger.info(f"ASR model loaded in {elapsed:.2f}s")
    return model


def load_tts_model(model_name: str = None):
    """Load TTS model."""
    global tts_model, tts_model_name, tts_model_loading
    global han_speaker_embedding, han_ref_audio_path, han_ref_audio_array, han_ref_text

    if model_name:
        tts_model_name = model_name

    tts_model_loading = True
    logger.info(f"Loading TTS model {tts_model_name}...")
    start = time.time()

    try:
        # Handle Han's voice clone model
        if tts_model_name == "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16":
            # Load the Base model
            base_model_path = "/Volumes/han2tb/ai-models/mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
            if not os.path.exists(base_model_path):
                raise FileNotFoundError(f"Base model not found: {base_model_path}")
            
            logger.info("Loading Base model for Han's voice clone...")
            tts_model = tts_load_fn(model_path=base_model_path)
            
            # Load or extract speaker embedding
            han_model_dir = "/Volumes/han2tb/ai-models/mlx-community/qwen3-tts-1.7B-han"
            embedding_cache_path = os.path.join(han_model_dir, "speaker_embedding.safetensors")
            ref_audio_path = os.path.join(han_model_dir, "ref_30s.wav")
            ref_text_path = os.path.join(han_model_dir, "ref_text_30s.txt")
            reused_ref_audio_array = None

            # Try to load cached embedding first
            if os.path.exists(embedding_cache_path):
                logger.info("Loading cached speaker embedding...")
                try:
                    embedding_data = mx.load(embedding_cache_path)
                    han_speaker_embedding = embedding_data["embedding"]
                    logger.info("Cached speaker embedding loaded successfully")
                except Exception as e:
                    logger.warning(f"Failed to load cached embedding: {e}, will extract fresh")
                    han_speaker_embedding = None
            
            # Extract embedding if not cached
            if han_speaker_embedding is None:
                logger.info("Extracting speaker embedding from reference audio...")
                from mlx_audio.utils import load_audio
                
                # Load reference audio and text
                ref_audio_array = load_audio(ref_audio_path, sample_rate=24000)
                with open(ref_text_path, "r", encoding="utf-8") as f:
                    han_ref_text = f.read().strip()
                
                # Extract embedding
                han_speaker_embedding = tts_model.extract_speaker_embedding(
                    ref_audio_array, sr=24000
                )
                mx.eval(han_speaker_embedding)
                reused_ref_audio_array = ref_audio_array

                # Save to cache
                try:
                    mx.save_safetensors(
                        embedding_cache_path,
                        {"embedding": han_speaker_embedding}
                    )
                    logger.info(f"Speaker embedding cached to {embedding_cache_path}")
                except Exception as e:
                    logger.warning(f"Failed to cache embedding: {e}")
            
            # Monkey-patch extract_speaker_embedding to return cached embedding
            _orig_extract = tts_model.extract_speaker_embedding
            def _cached_extract(audio, sr=24000, _cache=han_speaker_embedding):
                return _cache
            tts_model.extract_speaker_embedding = _cached_extract
            logger.info("Patched extract_speaker_embedding to use cached embedding")

            # Pre-load reference audio as mx.array (skip disk IO per synthesis call)
            han_ref_audio_path = ref_audio_path
            if han_ref_text is None:
                with open(ref_text_path, "r", encoding="utf-8") as f:
                    han_ref_text = f.read().strip()
            if reused_ref_audio_array is not None:
                han_ref_audio_array = reused_ref_audio_array
            else:
                from mlx_audio.utils import load_audio as _load_audio
                han_ref_audio_array = _load_audio(ref_audio_path, sample_rate=24000)
            mx.eval(han_ref_audio_array)
            logger.info("Pre-loaded ref audio array for Han voice clone")

            # Every cloned voice is one clip plus its transcript, and both are the same on every
            # request: load each once, encode it once, and hand the codes back whenever that
            # same clip comes around again. Encoding is a fifth of a second before the first
            # word, on every answer, which is the difference between a reader that starts at
            # once and one that clears its throat first.
            clone_refs.clear()
            for key, clone in VOICE_CLONES.items():
                if key == DEFAULT_CLONE:
                    audio_array, text = han_ref_audio_array, han_ref_text
                else:
                    clip = os.path.join(clone["dir"], clone["audio"])
                    words = os.path.join(clone["dir"], clone["text"])
                    if not (os.path.exists(clip) and os.path.exists(words)):
                        logger.warning(f"Clone '{key}' has no reference at {clone['dir']}")
                        continue
                    from mlx_audio.utils import load_audio as _load_clone
                    audio_array = _load_clone(clip, sample_rate=24000)
                    mx.eval(audio_array)
                    with open(words, "r", encoding="utf-8") as f:
                        text = f.read().strip()
                if audio_array is None or not text:
                    continue
                clone_refs[key] = {"audio": audio_array, "text": text, "codes": None,
                                   "samples": int(audio_array.shape[0])}
                logger.info(f"Clone '{key}': {clone_refs[key]['samples'] / 24000:.1f}s reference")

            try:
                t_ref = time.time()
                for key, entry in clone_refs.items():
                    codes = tts_model.speech_tokenizer.encode(
                        mx.array(entry["audio"])[None, None, :])
                    mx.eval(codes)
                    entry["codes"] = codes
                    logger.info(f"Clone '{key}': {codes.shape[2]} reference frames cached "
                                f"in {(time.time() - t_ref) * 1000:.0f}ms")
                _orig_encode = tts_model.speech_tokenizer.encode
                _by_len = {e["samples"]: e["codes"] for e in clone_refs.values()}

                def _cached_encode(audio, _codes=_by_len, _orig=_orig_encode):
                    if getattr(audio, "ndim", 0) >= 2 and int(audio.shape[-1]) in _codes:
                        return _codes[int(audio.shape[-1])]
                    return _orig(audio)

                tts_model.speech_tokenizer.encode = _cached_encode
            except Exception as e:
                logger.warning(f"Could not cache reference codes: {e}")
        else:
            # Standard model loading
            usb_base = "/Volumes/han2tb/ai-models/mlx-community"
            usb_path = os.path.join(usb_base, tts_model_name.split("/")[-1])
            if os.path.exists(usb_path):
                model_path = usb_path
            else:
                model_path = tts_model_name

            tts_model = tts_load_fn(model_path=model_path)

        elapsed = time.time() - start
        logger.info(f"TTS model loaded in {elapsed:.2f}s")

        if hasattr(tts_model, 'get_supported_speakers'):
            speakers = tts_model.get_supported_speakers()
            if speakers:
                logger.info(f"Supported speakers: {speakers}")
        if hasattr(tts_model, 'get_supported_languages'):
            langs = tts_model.get_supported_languages()
            logger.info(f"Supported languages: {langs}")
    except Exception as e:
        logger.error(f"Failed to load TTS model: {e}")
        tts_model = None
    finally:
        tts_model_loading = False

    return tts_model


def load_translate_model():
    """Load translate model (TranslateGemma)."""
    global translate_model, translate_tokenizer, translate_model_loading

    translate_model_loading = True
    logger.info(f"Loading translate model from {translate_model_dir}...")
    start = time.time()

    try:
        translate_model, translate_tokenizer = mlx_load(translate_model_dir)
        # TranslateGemma uses <end_of_turn> (token 106) as stop signal, but
        # the tokenizer only has <eos> (token 1) in eos_token_ids. Without this
        # patch, mlx_lm.generate runs to max_tokens on every request.
        eot_id = translate_tokenizer.encode("<end_of_turn>", add_special_tokens=False)
        if eot_id and hasattr(translate_tokenizer, '_eos_token_ids'):
            translate_tokenizer._eos_token_ids = translate_tokenizer.eos_token_ids | set(eot_id)
        elif eot_id:
            translate_tokenizer.eos_token_ids = translate_tokenizer.eos_token_ids | set(eot_id)
        elapsed = time.time() - start
        logger.info(f"Translate model loaded in {elapsed:.2f}s")
    except Exception as e:
        logger.error(f"Failed to load translate model: {e}")
        translate_model = None
        translate_tokenizer = None
    finally:
        translate_model_loading = False


def load_image_model():
    """Load Z-Image-Turbo model for persistent in-memory image generation."""
    global image_model, image_model_loading

    if not os.path.isdir(MFLUX_MODEL_PATH):
        logger.warning(f"Image model not available (USB not mounted?): {MFLUX_MODEL_PATH}")
        return

    if not os.path.isdir(MFLUX_SITE_PACKAGES):
        logger.warning(f"mflux site-packages not found: {MFLUX_SITE_PACKAGES}")
        return

    # Append mflux site-packages (not insert - avoid overriding venv's numpy)
    if MFLUX_SITE_PACKAGES not in sys.path:
        sys.path.append(MFLUX_SITE_PACKAGES)

    image_model_loading = True
    logger.info(f"Loading image model from {MFLUX_MODEL_PATH}...")
    start = time.time()

    try:
        from mflux.models.z_image.variants.turbo.z_image_turbo import ZImageTurbo

        image_model = ZImageTurbo(
            quantize=4,
            model_path=MFLUX_MODEL_PATH,
        )
        elapsed = time.time() - start
        logger.info(f"Image model loaded in {elapsed:.2f}s")
    except Exception as e:
        logger.error(f"Failed to load image model: {e}")
        image_model = None
    finally:
        image_model_loading = False


def load_vision_model():
    """Load Vision-Language model (jina-vlm-mlx)."""
    global vision_model, vision_processor, vision_config, vision_model_loading

    if not os.path.isdir(VISION_MODEL_PATH):
        logger.warning(f"Vision model not available (USB not mounted?): {VISION_MODEL_PATH}")
        return

    vision_model_loading = True
    logger.info(f"Loading vision model from {VISION_MODEL_PATH}...")
    start = time.time()

    try:
        vision_model, vision_processor = vlm_load(VISION_MODEL_PATH)
        vision_config = vlm_load_config(VISION_MODEL_PATH)
        elapsed = time.time() - start
        logger.info(f"Vision model loaded in {elapsed:.2f}s")
    except Exception as e:
        logger.error(f"Failed to load vision model: {e}")
        vision_model = None
        vision_processor = None
        vision_config = None
    finally:
        vision_model_loading = False


def load_embedding_model():
    """Load jina-embeddings-v5-omni text embedding engine."""
    global embedding_model, embedding_model_loading

    if not os.path.isdir(EMBEDDING_MODEL_PATH):
        logger.warning(f"Embedding model not available (USB not mounted?): {EMBEDDING_MODEL_PATH}")
        return

    embedding_model_loading = True
    logger.info(f"Loading embedding model from {EMBEDDING_MODEL_PATH}...")
    start = time.time()

    try:
        # EMBEDDING_MODEL_PATH is an already-resolved model dir; load it directly.
        # (load_engine() expects a repo id and would re-resolve the path, failing.)
        embedding_model = EmbeddingEngine(EMBEDDING_MODEL_PATH)
        elapsed = time.time() - start
        logger.info(f"Embedding model loaded in {elapsed:.2f}s (dim={embedding_model.dim})")
    except Exception as e:
        logger.error(f"Failed to load embedding model: {e}")
        embedding_model = None
    finally:
        embedding_model_loading = False


# ============================================================
# Lazy-load helpers for cold models (Translate / Image / Vision)
# These are loaded on first request instead of at startup to save memory.
# ============================================================
_lazy_load_lock = threading.Lock()


def _ensure_translate_model():
    """Load translate model on first use. Thread-safe."""
    global translate_model
    if translate_model is not None:
        return
    with _lazy_load_lock:
        if translate_model is None:
            logger.info("Lazy-loading Translate model on first request...")
            with _gpu_lock:
                load_translate_model()


def _ensure_image_model():
    """Load image model on first use. Thread-safe."""
    global image_model
    if image_model is not None:
        return
    with _lazy_load_lock:
        if image_model is None:
            logger.info("Lazy-loading Image model on first request...")
            with _gpu_lock:
                load_image_model()


def _ensure_vision_model():
    """Load vision model on first use. Thread-safe. No-op when disabled."""
    global vision_model
    if vision_model is not None:
        return
    if not VISION_ENABLED:
        # Callers check `vision_model is None` right after this and return 503.
        logger.info("Vision request ignored: local VLM disabled (MLS_VISION_ENABLED=1 to enable)")
        return
    with _lazy_load_lock:
        if vision_model is None:
            logger.info("Lazy-loading Vision model on first request...")
            with _gpu_lock:
                load_vision_model()


def convert_wav_to_ogg(wav_path: str, ogg_path: str) -> bool:
    """Convert WAV to OGG Opus using ffmpeg. Returns True on success."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-i", wav_path, "-af", "adelay=100|100,apad=pad_dur=100ms", "-c:a", "libopus", "-b:a", "48k", ogg_path],
            capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL
        )
        return result.returncode == 0
    except Exception as e:
        logger.error(f"WAV->OGG conversion failed: {e}")
        return False


def convert_to_wav(audio_path: str) -> str:
    """Convert audio to 16kHz mono WAV for best results.

    Every ffmpeg here passes -nostdin and stdin=/dev/null, because ffmpeg polls the terminal
    for a 'q' by default. This server runs as a background job of the supervisor's terminal,
    so that poll is a read from the controlling tty by a background process group, which the
    kernel answers with SIGTTIN - and SIGTTIN stops the whole group, not just ffmpeg. The
    first transcription after a restart froze ASR, TTS and embeddings together while the port
    stayed open and every request hung (2026-11-27).
    """
    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-y", "-i", audio_path,
        "-ar", "16000", "-ac", "1", wav_path
    ], capture_output=True, stdin=subprocess.DEVNULL)
    if result.returncode != 0:
        try:
            os.unlink(wav_path)
        except OSError:
            pass
        raise FileNotFoundError(f"ffmpeg conversion failed: {result.stderr[:200]}")
    return wav_path


# ============================================================
# Health / Status endpoints
# ============================================================

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": current_model_name,
        "loaded": model is not None,
        "loading": model_loading,
        "tts_model": tts_model_name,
        "tts_loaded": tts_model is not None,
        "tts_loading": tts_model_loading,
        "translate_model": translate_model_name,
        "translate_loaded": translate_model is not None,
        "translate_loading": translate_model_loading,
        "image_model": "z-image-turbo-8bit",
        "image_loaded": image_model is not None,
        "image_loading": image_model_loading,
        "vision_enabled": VISION_ENABLED,
        "vision_model": vision_model_name,
        "vision_loaded": vision_model is not None,
        "vision_loading": vision_model_loading,
        "embedding_model": embedding_model_name,
        "embedding_loaded": embedding_model is not None and embedding_model.loaded,
        "embedding_loading": embedding_model_loading,
    }


@app.get("/api/status")
async def get_status():
    """Get ASR server status including model info."""
    return {
        "model": current_model_name,
        "model_short": current_model_name.split("/")[-1],
        "loaded": model is not None,
        "paused": server_paused,
        "available_models": AVAILABLE_MODELS
    }


# ============================================================
# ASR endpoints
# ============================================================

@app.post("/api/server/pause")
async def pause_server():
    global server_paused
    server_paused = True
    return {"status": "paused"}


@app.post("/api/server/resume")
async def resume_server():
    global server_paused
    server_paused = False
    return {"status": "active"}


@app.post("/api/server/restart")
def restart_server():
    global model
    with _gpu_lock:
        model = None
        gc.collect()
        mx.clear_cache()
        load_model()
    return {"status": "restarted", "model": current_model_name}


@app.post("/api/model/switch")
def switch_model(req: SwitchModelRequest):
    global model
    if req.model not in AVAILABLE_MODELS:
        raise HTTPException(status_code=400, detail=f"Model not available: {req.model}")
    with _gpu_lock:
        model = None
        load_model(req.model)
    return {"status": "switched", "model": current_model_name}


# ============================================================
# Model unload (eject) endpoints - free GPU / unified memory.
# Lazy models (translate / image / vision) reload on the next request;
# ASR / TTS / embed stay unloaded until a manual restart. All run as plain
# `def` so FastAPI dispatches them to the threadpool, and acquire the same
# locks the loaders use so an eject cannot race in-flight inference on Metal.
# ============================================================

@app.post("/api/server/unload")
def unload_model():
    global model
    with _gpu_lock:
        model = None
        gc.collect()
        mx.clear_cache()
    return {"status": "unloaded"}


@app.post("/api/tts/unload")
def unload_tts_model():
    global tts_model
    with _lazy_load_lock, _gpu_lock:
        tts_model = None
        gc.collect()
        mx.clear_cache()
    return {"status": "unloaded"}


@app.post("/api/translate/unload")
def unload_translate_model():
    global translate_model, translate_tokenizer
    with _lazy_load_lock, _gpu_lock:
        translate_model = None
        translate_tokenizer = None
        gc.collect()
        mx.clear_cache()
    return {"status": "unloaded"}


@app.post("/api/image/unload")
def unload_image_model():
    global image_model
    with _lazy_load_lock, _gpu_lock:
        image_model = None
        gc.collect()
        mx.clear_cache()
    return {"status": "unloaded"}


@app.post("/api/vision/unload")
def unload_vision_model():
    global vision_model, vision_processor, vision_config
    with _lazy_load_lock, _gpu_lock:
        vision_model = None
        vision_processor = None
        vision_config = None
        gc.collect()
        mx.clear_cache()
    return {"status": "unloaded"}


@app.post("/api/embed/unload")
def unload_embed_model():
    global embedding_model
    with _gpu_lock:
        embedding_model = None
        gc.collect()
        mx.clear_cache()
    return {"status": "unloaded"}


def _clean_transcript(text: str) -> str:
    """Drop the square the old per-token streaming decode left behind.

    Qwen3-ASR streams one byte-level token at a time; a Chinese character split across two
    tokens was rendered as U+FFFD by the old decode, which is never meaningful in speech.
    The decoder now buffers the tokens, but a partial from an older client or another model
    can still carry one. A lone ^ and a run of ? are the model's noise for an unclear word.
    """
    if not text:
        return text
    out = text.replace("\ufffd", "")
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\s*\^\s*", " ", out)
    out = re.sub(r"[?？]{3,}", "?", out)
    return out.strip()


def _transcribe_audio(audio_path: str, language: str = "zh") -> TranscribeResponse:
    """Core transcription logic. audio_path must exist on disk."""
    global model

    if server_paused:
        raise HTTPException(status_code=503, detail="Server is paused")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if not os.path.exists(audio_path):
        raise HTTPException(status_code=400, detail=f"Audio file not found: {audio_path}")

    start = time.time()
    wav_path = None
    txt_file = None
    try:
        wav_path = convert_to_wav(audio_path)

        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            output_path = f.name.replace(".txt", "")
        txt_file = output_path + ".txt"

        with _gpu_queue():
            segments = generate_fn(
                model=model,
                audio=wav_path,
                output_path=output_path,
                format="txt",
                verbose=False,
                language=language or "zh"
            )
            _maybe_clear_gpu_cache()

        if os.path.exists(txt_file):
            with open(txt_file, "r") as f:
                text = f.read().strip()
        else:
            if segments:
                text = " ".join(s.get("text", "") for s in segments if isinstance(s, dict))
            else:
                text = str(segments) if segments else ""
    except FileNotFoundError as e:
        logger.error(f"ASR FileNotFoundError: {e}")
        raise HTTPException(status_code=500, detail=f"Audio file processing failed: {e}")
    except Exception as e:
        logger.error(f"ASR transcription error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    finally:
        if wav_path and os.path.exists(wav_path):
            os.unlink(wav_path)
        if txt_file and os.path.exists(txt_file):
            os.unlink(txt_file)

    text = _clean_transcript(text)
    latency_ms = (time.time() - start) * 1000
    audio_duration_ms = get_audio_duration(audio_path)

    if text:
        save_to_history(audio_path, text, latency_ms, audio_duration_ms, current_model_name)

    logger.info(f"ASR: {Path(audio_path).name}, {len(text)}ch, {latency_ms:.0f}ms, audio={audio_duration_ms:.0f}ms")
    return TranscribeResponse(text=text, latency_ms=latency_ms)


def _transcribe_events(audio_path: str, language: str = "zh", cleanup_path: str | None = None):
    """Yield a transcript as it decodes, for the streaming endpoint.

    Each event carries the text accumulated so far, not a delta, so a client that joins late
    or misses one event still has the whole sentence. The final event is the authoritative
    text; the per-token decodes are only there to make the words appear while the model works.
    """
    start = time.time()
    wav_path = None
    text = ""
    first_ms = None
    try:
        if server_paused:
            raise RuntimeError("Server is paused")
        if model is None:
            raise RuntimeError("Model not loaded")
        if not os.path.exists(audio_path):
            raise RuntimeError(f"Audio file not found: {audio_path}")

        wav_path = convert_to_wav(audio_path)
        # One token at a time, with the GPU lock released before each event goes on the wire.
        # Holding it across the yield let a slow or disconnected reader keep every other
        # model waiting; the MLX cache lives in the generator, so releasing between steps is
        # safe and lets TTS/embedding work interleave.
        stream = model.generate(wav_path, language=language or "zh", stream=True)
        while True:
            with _gpu_queue():
                try:
                    result = next(stream)
                except StopIteration:
                    break
            if result.text:
                if first_ms is None:
                    first_ms = (time.time() - start) * 1000
                text += result.text
                yield {"text": text, "done": False}
        with _gpu_queue():
            _maybe_clear_gpu_cache()

        text = _clean_transcript(text)
        latency_ms = (time.time() - start) * 1000
        audio_duration_ms = get_audio_duration(audio_path)
        if text:
            save_to_history(audio_path, text, latency_ms, audio_duration_ms, current_model_name)
        logger.info(
            f"ASR stream: {Path(audio_path).name}, {len(text)}ch, "
            f"first={first_ms or 0:.0f}ms, total={latency_ms:.0f}ms, "
            f"audio={audio_duration_ms:.0f}ms")
        yield {"text": text, "done": True, "latency_ms": latency_ms}
    except Exception as e:
        logger.error(f"ASR stream error: {e}", exc_info=True)
        yield {"error": f"Transcription failed: {e}", "done": True}
    finally:
        if wav_path and os.path.exists(wav_path):
            os.unlink(wav_path)
        if cleanup_path and os.path.exists(cleanup_path):
            os.unlink(cleanup_path)


# The container names a raw body may carry, by content type. ffmpeg would sniff a webm named
# .wav anyway, but the name is what the history and any format detection read.
AUDIO_SUFFIX = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mp4": ".m4a",
                "audio/m4a": ".m4a", "audio/mpeg": ".mp3", "audio/wav": ".wav",
                "audio/x-wav": ".wav", "audio/aac": ".aac", "audio/flac": ".flac"}


@app.post("/transcribe")
async def transcribe(request: Request):
    """Transcribe audio. Accepts the clip itself (any audio/* body), a multipart file upload,
    or JSON (a path or audio_base64).

    ?stream=1 returns SSE: {text, done} events with the accumulated transcript.
    """
    ctype = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    tmp_path = None
    language = request.query_params.get("language") or "zh"
    if "multipart/form-data" in ctype:
        form = await request.form()
        file = form.get("file")
        language = form.get("language") or language
        if file is None:
            raise HTTPException(status_code=400, detail="Missing 'file' in multipart upload")
        suffix = Path(file.filename).suffix if file.filename else ".ogg"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(await file.read())
            tmp_path = f.name
        audio_path = tmp_path
    elif ctype.startswith("audio/") or ctype == "application/octet-stream":
        # The clip itself, the way the harness's /asr takes it and the way curl sends one. A
        # body that was neither multipart nor JSON used to reach request.json() below, and a
        # webm's bytes came back as a 500 with a UnicodeDecodeError in the log (2026-11-27).
        raw = await request.body()
        if not raw:
            raise HTTPException(status_code=400, detail="Audio body is empty")
        with tempfile.NamedTemporaryFile(suffix=AUDIO_SUFFIX.get(ctype, ".webm"),
                                         delete=False) as f:
            f.write(raw)
            tmp_path = f.name
        audio_path = tmp_path
    else:
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Body is neither audio, multipart, nor JSON: send the clip with an "
                       "audio/* content type, a multipart 'file' field, or {\"path\"} / "
                       "{\"audio_base64\"}")
        path = body.get("path")
        audio_base64 = body.get("audio_base64")
        language = body.get("language") or language
        if path:
            audio_path = path
        elif audio_base64:
            try:
                audio_bytes = base64.b64decode(audio_base64)
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid base64 audio")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(audio_bytes)
                tmp_path = f.name
            audio_path = tmp_path
        else:
            raise HTTPException(status_code=400, detail="Either 'path' or 'audio_base64' is required")

    if request.query_params.get("stream") in ("1", "true"):
        return StreamingResponse(
            (f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
             for ev in _transcribe_events(audio_path, language, tmp_path)),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    try:
        return await run_in_threadpool(_transcribe_audio, audio_path, language)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.get("/api/dates")
async def get_dates():
    """Get list of dates with transcription history."""
    dates = []
    if HISTORY_DIR.exists():
        for d in sorted(HISTORY_DIR.iterdir(), reverse=True):
            if d.is_dir() and (d / "transcripts.jsonl").exists():
                dates.append(d.name)
    return JSONResponse(dates)


@app.get("/api/transcripts/{date}")
async def get_transcripts(date: str):
    """Get transcripts for a specific date."""
    jsonl_path = HISTORY_DIR / date / "transcripts.jsonl"
    if not jsonl_path.exists():
        raise HTTPException(status_code=404, detail="No transcripts for this date")

    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return JSONResponse(records)


@app.get("/audio/{date}/{filename}")
async def get_audio(date: str, filename: str):
    """Serve audio file from original location or local copy."""
    jsonl_path = HISTORY_DIR / date / "transcripts.jsonl"
    if jsonl_path.exists():
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    if record.get("audio_file") == filename:
                        if "audio_path" in record:
                            original_path = Path(record["audio_path"])
                            if original_path.exists():
                                return FileResponse(original_path, media_type="audio/ogg")
                        break
    local_path = HISTORY_DIR / date / filename
    if HISTORY_DIR in local_path.resolve().parents and local_path.exists():
        return FileResponse(local_path, media_type="audio/ogg")
    raise HTTPException(status_code=404, detail="Audio file not found")


# ============================================================
# TTS endpoints
# ============================================================

@app.get("/api/tts/status")
async def get_tts_status():
    """Get TTS model status."""
    speakers = []
    languages = list(TTS_LANGUAGES.keys())
    if tts_model and hasattr(tts_model, 'get_supported_speakers'):
        speakers = tts_model.get_supported_speakers()
    if tts_model and hasattr(tts_model, 'get_supported_languages'):
        languages = tts_model.get_supported_languages()

    return {
        "model": tts_model_name,
        "model_short": tts_model_name.split("/")[-1],
        "loaded": tts_model is not None,
        "loading": tts_model_loading,
        "paused": tts_server_paused,
        "available_models": AVAILABLE_TTS_MODELS,
        "speakers": speakers,
        "languages": languages
    }


@app.post("/api/tts/model/switch")
def switch_tts_model(req: SwitchTTSModelRequest):
    """Switch TTS model."""
    global tts_model
    if req.model not in AVAILABLE_TTS_MODELS:
        raise HTTPException(status_code=400, detail=f"TTS model not available: {req.model}")
    # Serialize against in-flight synthesis (holds _gpu_lock via _gpu_queue) and
    # other lazy loads (hold _lazy_load_lock); run the GPU load under the lock so
    # it cannot race threadpool synthesis on Metal.
    with _lazy_load_lock, _gpu_lock:
        tts_model = None
        gc.collect()
        mx.clear_cache()
        load_tts_model(req.model)
    return {"status": "switched", "model": tts_model_name}


@app.get("/api/tts/voices")
async def get_tts_voices():
    """List available voices."""
    voices = list(TTS_VOICES)
    if tts_model_name == "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16":
        for key, clone in VOICE_CLONES.items():
            voices.insert(0, {"id": key, "name": clone["label"], "language": "auto",
                              "gender": "unknown", "clone": True})
    if tts_model and hasattr(tts_model, 'get_supported_speakers'):
        model_speakers = tts_model.get_supported_speakers()
        existing_ids = {v["id"] for v in voices}
        for sp in model_speakers:
            if sp not in existing_ids:
                voices.append({"id": sp, "name": sp, "language": "auto", "gender": "unknown"})
    return JSONResponse([v for v in voices])


@app.get("/api/tts/history")
def get_tts_history():
    """Get TTS generation history (all dates)."""
    all_records = []
    if HISTORY_DIR.exists():
        for d in sorted(HISTORY_DIR.iterdir(), reverse=True):
            if d.is_dir():
                jsonl_path = d / "tts_history.jsonl"
                if jsonl_path.exists():
                    with open(jsonl_path, "r", encoding="utf-8") as f:
                        for line in f:
                            if line.strip():
                                record = json.loads(line)
                                record["date"] = d.name
                                all_records.append(record)
    all_records.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
    return JSONResponse(all_records)


@app.get("/api/tts/history/{date}")
async def get_tts_history_by_date(date: str):
    """Get TTS history for a specific date."""
    jsonl_path = HISTORY_DIR / date / "tts_history.jsonl"
    if not jsonl_path.exists():
        return JSONResponse([])

    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return JSONResponse(records)


@app.get("/tts_audio/{filename}")
async def get_tts_audio(filename: str):
    """Serve TTS generated audio file."""
    audio_path = TTS_OUTPUT_DIR / filename
    if TTS_OUTPUT_DIR in audio_path.resolve().parents and audio_path.exists():
        media_type = "audio/ogg" if filename.endswith(".ogg") else "audio/wav"
        return FileResponse(audio_path, media_type=media_type)
    raise HTTPException(status_code=404, detail="Audio file not found")


@app.post("/synthesize")
def synthesize(req: SynthesizeRequest):
    """Synthesize speech from text."""
    global tts_model

    if tts_server_paused:
        raise HTTPException(status_code=503, detail="TTS server is paused")
    if tts_model is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded")
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text is empty")

    start = time.time()

    TTS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    file_id = uuid.uuid4().hex[:12]
    file_prefix = f"tts_{file_id}"
    output_file = TTS_OUTPUT_DIR / f"{file_prefix}.wav"

    try:
        lang_map = {"zh": "chinese", "en": "english", "de": "german",
                     "it": "italian", "pt": "portuguese", "es": "spanish",
                     "ja": "japanese", "ko": "korean", "fr": "french", "ru": "russian"}
        lang_code = lang_map.get(req.language, req.language)

        gen_kwargs = dict(
            text=req.text,
            model=tts_model,
            voice=req.voice,
            lang_code=lang_code,
            speed=req.speed,
            output_path=str(TTS_OUTPUT_DIR),
            file_prefix=file_prefix,
            audio_format="wav",
            join_audio=True,
            play=False,
            verbose=False,
            stt_model=None,
        )
        
        # Handle Han's voice clone model - direct model.generate() path (skip generate_audio overhead)
        if tts_model_name == "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16":
            import numpy as np
            import soundfile as sf

            # Sentence group by sentence group, for the reason _speech_segments gives: one pass
            # over a long text drifts into a lower, hoarser voice by the end of it.
            clone_key, clone = _clone_for(req.voice)
            with _gpu_queue():
                audio_chunks = []
                for piece in _speech_segments(req.text) or [req.text]:
                    for result in tts_model.generate(
                        text=piece,
                        lang_code=lang_code,
                        ref_audio=clone["audio"] if clone else han_ref_audio_array,
                        ref_text=clone["text"] if clone else han_ref_text,
                        verbose=False,
                    ):
                        if result.audio is not None:
                            audio_chunks.append(np.array(result.audio))
                _maybe_clear_gpu_cache()

            if not audio_chunks:
                raise HTTPException(status_code=500, detail="Audio generation failed - no output")

            full_audio = np.concatenate(audio_chunks)
            sf.write(str(output_file), full_audio, 24000)
            actual_file = output_file
        else:
            # VoiceDesign models require an instruct parameter
            instruct = req.instruct
            if not instruct and tts_model_name and "VoiceDesign" in tts_model_name:
                voice_defaults = {
                    "Chelsie": "A young American female speaker with a clear and friendly voice",
                    "Ethan": "A young American male speaker with a confident and natural voice",
                    "Vivian": "A young Chinese female speaker with a soft and warm voice",
                }
                instruct = voice_defaults.get(req.voice, "A young Chinese male speaker with a Beijing accent")
            if instruct:
                gen_kwargs["instruct"] = instruct

            with _gpu_queue():
                generate_audio(**gen_kwargs)
                _maybe_clear_gpu_cache()

            actual_file = None
            for candidate in [
                TTS_OUTPUT_DIR / f"{file_prefix}.wav",
                TTS_OUTPUT_DIR / f"{file_prefix}_000.wav",
            ]:
                if candidate.exists():
                    actual_file = candidate
                    break

            if actual_file is None:
                for f in TTS_OUTPUT_DIR.iterdir():
                    if f.name.startswith(file_prefix) and f.suffix == ".wav":
                        actual_file = f
                        break

        if actual_file is None:
            raise HTTPException(status_code=500, detail="Audio generation failed - no output file")

        if actual_file != output_file:
            actual_file.rename(output_file)

        final_file = output_file
        if req.format == "ogg":
            ogg_file = output_file.with_suffix(".ogg")
            if convert_wav_to_ogg(str(output_file), str(ogg_file)):
                output_file.unlink(missing_ok=True)
                final_file = ogg_file
            else:
                final_file = output_file

        latency_ms = (time.time() - start) * 1000
        audio_duration_ms = get_audio_duration(str(final_file))

        save_tts_history(
            text=req.text,
            voice=req.voice,
            language=req.language,
            audio_path=str(final_file),
            audio_duration_ms=audio_duration_ms,
            latency_ms=latency_ms,
            model_name=tts_model_name
        )

        logger.info(f"TTS: {len(req.text)}ch, voice={req.voice}, lang={req.language}, {latency_ms:.0f}ms, audio={audio_duration_ms:.0f}ms")

        return JSONResponse({
            "status": "ok",
            "audio_url": f"/tts_audio/{final_file.name}",
            "audio_file": final_file.name,
            "latency_ms": round(latency_ms, 2),
            "audio_duration_ms": round(audio_duration_ms, 2),
            "text": req.text,
            "voice": req.voice,
            "language": req.language,
            "format": "ogg" if final_file.suffix == ".ogg" else "wav",
        })

    except HTTPException:
        raise
    except Exception as e:
        latency_ms = (time.time() - start) * 1000
        logger.error(f"TTS error: {e}")
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {str(e)}")


def _clone_for(voice: str):
    """The reference a request is asking for: a named clone, or the default one.

    `voice` is the same field the stock models use for a speaker, and a clone answers to its
    own name ("han", "jiao"). Anything else - "Chelsie", or nothing - is the default clone,
    which is what every caller that has never heard of this got before there was a choice.
    """
    key = (voice or "").strip().lower()
    if key in clone_refs:
        return key, clone_refs[key]
    entry = clone_refs.get(DEFAULT_CLONE)
    return DEFAULT_CLONE, entry


class SynthesizeStreamRequest(SynthesizeRequest):
    # Seconds of audio per chunk. The talker runs at 12.5 codec tokens a second, so 1.0 is
    # twelve tokens: the first of them is on the wire a second of speech early, and the
    # decoder is restarted twelve times a minute rather than twice a second.
    streaming_interval: float = 1.0
    # Codec tokens of the previous chunk re-decoded so the seam has the context it needs.
    # The library re-decodes twenty-five, which is four times the work of the chunk it is
    # meant to smooth: eight is a third of a second of context and the seam is inaudible.
    context_tokens: int = 8


# A sentence ends at one of these. Chinese needs no space after it and Latin does, so the two
# cases are one pattern: splitting "12.8" in half was the first thing this got wrong.
_SENTENCE = re.compile(r"(?<=[。！？])\s*|(?<=[.!?])\s+")


def _speech_segments(text: str, target: int = 220) -> list:
    """The text as sentence groups of about `target` characters, in order, losing nothing.

    Every segment is generated with a fresh KV cache, and that is the point. One pass over a
    long answer drifts: measured on a 1,600-character answer, the voice fell from 123Hz to 81Hz
    over 107 seconds and the last sentence came back as "a cash that stopped being used". Cut
    into nine sentence groups, the same answer held 107-146Hz throughout and its last sentence
    transcribed exactly. The cost is one prefill per segment, about a third of a second, and it
    buys a voice that does not sink.

    A sentence longer than the target is cut at a comma rather than left whole, because one
    800-character sentence would drift like the answer it came from.
    """
    text = " ".join(text.split())
    if not text:
        return []
    pieces, current = [], ""
    for part in _SENTENCE.split(text):
        part = part.strip()
        if not part:
            continue
        if current and len(current) + 1 + len(part) > target:
            pieces.append(current)
            current = part
        else:
            current = f"{current} {part}".strip() if current else part
    if current:
        pieces.append(current)

    out = []
    for piece in pieces:
        while len(piece) > target * 1.8:
            # The last comma or Chinese comma inside the window, else the window itself.
            window = int(target * 1.2)
            cut = max(piece.rfind(",", 0, window), piece.rfind("，", 0, window),
                      piece.rfind("、", 0, window))
            if cut < target * 0.4:
                cut = window
            out.append(piece[:cut + 1].strip())
            piece = piece[cut + 1:].strip()
        if piece:
            out.append(piece)
    return out


def _icl_stream(model, text, lang_code, ref_audio, ref_text, *,
                chunk_tokens=12, context_tokens=8, max_tokens=4096, timings=None):
    """Yield the audio of one answer as it is generated, a chunk at a time.

    The text goes through the model a sentence group at a time - see _speech_segments - so the
    voice stays the same voice from the first sentence to the last, and the audio of every group
    is streamed as it is decoded rather than at the end of it. Each yield is
    `(float32 samples, is_final)`.
    """
    pieces = _speech_segments(text)
    if not pieces:
        return
    if timings is not None:
        timings["segments"] = len(pieces)
    for index, piece in enumerate(pieces):
        yield from _speak_segment(
            model, piece, lang_code, ref_audio, ref_text,
            chunk_tokens=chunk_tokens, context_tokens=context_tokens,
            max_tokens=max_tokens, last=index == len(pieces) - 1,
            timings=timings if index == 0 else None,
        )


def _speak_segment(model, text, lang_code, ref_audio, ref_text, *,
                   chunk_tokens=12, context_tokens=8, max_tokens=4096, last=False,
                   timings=None):
    """One sentence group, from its prefill to its last decoded chunk.

    The same loop mlx_audio's own `_generate_icl` runs, with the two numbers that decide its
    speed under our control: how many tokens a chunk holds and how much of the previous chunk
    is decoded again for context. Everything else - the reference prefill, the sampling, the
    repetition penalty that ICL needs, the token cap that stops a long reference from rambling -
    is the library's, copied so a change here cannot silently disagree with a change there
    about what the voice is.
    """
    import numpy as np

    config = model.config.talker_config
    eos = config.codec_eos_token_id
    suppress = [i for i in range(config.vocab_size - 1024, config.vocab_size) if i != eos]
    upsample = model.speech_tokenizer.decode_upsample_rate

    t_prep = time.time()
    input_embeds, trailing_text_hidden, tts_pad_embed, _ = (
        model._prepare_icl_generation_inputs(
            text=text, ref_audio=ref_audio, ref_text=ref_text, language=lang_code)
    )
    mx.eval(input_embeds, trailing_text_hidden, tts_pad_embed)
    if timings is not None:
        timings["prep"] = (time.time() - t_prep) * 1000
        timings["prefill_positions"] = int(input_embeds.shape[1])

    # The library's cap, kept because it is what keeps a 30-second reference from turning a
    # two-sentence answer into a minute of speech: six codec tokens per text token, at least
    # seventy-five.
    target_tokens = len(model.tokenizer.encode(text))
    limit = min(max_tokens, max(75, target_tokens * 6))

    cache = model.talker.make_cache()
    codes = []              # every codec frame generated so far in this group
    decoded = 0             # how many of them have been heard
    trailing_idx = 0
    generated = []          # the first codebook's ids, for the repetition penalty

    while len(codes) < limit:
        logits, hidden = model.talker(input_embeds, cache=cache)
        next_token = model._sample_token(
            logits, temperature=0.9, top_k=50, top_p=1.0, repetition_penalty=1.5,
            generated_tokens=generated or None, suppress_tokens=suppress, eos_token_id=eos,
        )
        token_id = int(next_token[0, 0])
        if token_id == eos:
            break
        generated.append(token_id)

        frame = [next_token]
        code_hidden = hidden[:, -1:, :]
        code_cache = model.talker.code_predictor.make_cache()
        for idx in range(config.num_code_groups - 1):
            if idx == 0:
                code_input = mx.concatenate(
                    [code_hidden, model.talker.get_input_embeddings()(next_token)], axis=1)
            else:
                code_input = model.talker.code_predictor.codec_embedding[idx - 1](frame[-1])
            code_logits, code_cache, _ = model.talker.code_predictor(
                code_input, cache=code_cache, generation_step=idx)
            frame.append(model._sample_token(code_logits, temperature=0.9, top_k=50))
        mx.eval(*frame)
        codes.append(mx.concatenate(frame, axis=1))

        if trailing_idx < trailing_text_hidden.shape[1]:
            text_embed = trailing_text_hidden[:, trailing_idx:trailing_idx + 1, :]
            trailing_idx += 1
        else:
            text_embed = tts_pad_embed
        codec_embed = model.talker.get_input_embeddings()(next_token)
        for i, code in enumerate(frame[1:]):
            codec_embed = codec_embed + model.talker.code_predictor.codec_embedding[i](code)
        input_embeds = text_embed + codec_embed
        mx.eval(input_embeds)

        if len(codes) - decoded >= chunk_tokens:
            audio = _decode_frames(model, codes, decoded, context_tokens, upsample)
            if audio is not None:
                yield audio, False
            decoded = len(codes)

    if len(codes) > decoded:
        audio = _decode_frames(model, codes, decoded, context_tokens, upsample)
        if audio is not None:
            yield audio, last
    elif last and codes:
        yield np.zeros(0, dtype=np.float32), True
    mx.clear_cache()


def _decode_frames(model, codes, decoded, context_tokens, upsample):
    """The audio of the frames after `decoded`, decoded with `context_tokens` of run-up."""
    import numpy as np

    start = max(0, decoded - context_tokens)
    window = mx.stack(codes[start:], axis=1)
    mx.eval(window)
    audio = model._decode_chunk(window, chunk_tokens=len(codes) - decoded)
    mx.eval(audio)
    trim = (decoded - start) * upsample
    if trim:
        if trim >= audio.shape[0]:
            return None
        audio = audio[trim:]
    return np.asarray(audio, dtype=np.float32).reshape(-1)


@app.post("/synthesize/stream")
async def synthesize_stream(req: SynthesizeStreamRequest, profile: bool = False):
    """Synthesize speech and stream it as it is generated: raw PCM, mono, s16le, 24 kHz.

    The same text and voice as /synthesize, but the first second of audio is on the wire while
    the rest is still being sampled, which is the whole difference between a reader that starts
    talking and one that sits silent for as long as the answer takes to speak. The body is the
    audio itself rather than base64 or a file, so a browser can play it with an AudioContext and
    nothing has to be decoded or fetched twice; the format is in the headers because a raw
    stream has nowhere else to put it.

    Nothing is written to disk and nothing goes into the history: this is a reader, not a
    generated file, and a long answer read twice should not leave two rows behind.

    Generation runs in a thread of its own and the reply only pumps its chunks out, because the
    reader stopping has to be able to stop the model. A sync generator is iterated in a thread
    pool that cannot be cancelled: the request ends, the thread keeps sampling into a closed
    socket, and it held the GPU lock for a minute after one stopped answer (measured
    2026-11-12). Here the reply is cancelled at any moment, the thread sees the flag at its next
    chunk, and the lock is back before the person has finished pressing the button.
    """
    import numpy as np

    if tts_server_paused:
        raise HTTPException(status_code=503, detail="TTS server is paused")
    if tts_model is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded")
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text is empty")

    lang_map = {"zh": "chinese", "en": "english", "de": "german",
                "it": "italian", "pt": "portuguese", "es": "spanish",
                "ja": "japanese", "ko": "korean", "fr": "french", "ru": "russian"}
    lang_code = lang_map.get(req.language, req.language)
    sample_rate = getattr(tts_model, "sample_rate", 24000) or 24000
    started = time.time()

    def pcm(audio) -> bytes:
        """One chunk of float audio as the little-endian 16-bit samples a player wants."""
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if a.size == 0:
            return b""
        return (np.clip(a, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    # Four chunks of slack: enough that the model never waits for the wire, little enough that a
    # stopped answer is not already spoken a second ahead of the person who stopped it.
    out: queue.Queue = queue.Queue(maxsize=4)
    stop = threading.Event()
    state = {"first": None, "samples": 0, "timings": {}}

    def produce():
        """The model's side: sample, decode, hand over a chunk. Stops when the reader does."""
        try:
            with _gpu_queue():
                is_base = getattr(tts_model.config, "tts_model_type", "base") == "base"
                clone_key, clone = _clone_for(req.voice)
                if is_base and clone is not None:
                    chunks = _icl_stream(
                        tts_model, req.text, lang_code, clone["audio"], clone["text"],
                        chunk_tokens=max(1, round(req.streaming_interval * 12.5)),
                        context_tokens=max(0, req.context_tokens),
                        timings=state["timings"],
                    )
                else:
                    # Another model, or a voice that needs the file-based path: the library's
                    # own loop, which is the one that knows how that model wants to be asked.
                    chunks = (
                        (np.asarray(r.audio, dtype=np.float32), getattr(r, "is_final_chunk", False))
                        for r in tts_model.generate(
                            text=req.text, voice=req.voice, instruct=req.instruct,
                            lang_code=lang_code, speed=req.speed, verbose=False,
                            stream=True, streaming_interval=req.streaming_interval,
                        ) if r.audio is not None
                    )
                for audio, _final in chunks:
                    if stop.is_set():
                        break
                    body = pcm(audio)
                    if not body:
                        continue
                    if state["first"] is None:
                        state["first"] = (time.time() - started) * 1000
                        logger.info(f"TTS stream first chunk after {state['first']:.0f}ms "
                                    f"({len(req.text)}ch, {req.language}, "
                                    f"voice {req.voice or DEFAULT_CLONE})")
                    state["samples"] += len(body) // 2
                    # A put that times out is a reader that stopped reading without closing.
                    while not stop.is_set():
                        try:
                            out.put(body, timeout=0.2)
                            break
                        except queue.Full:
                            continue
                _maybe_clear_gpu_cache()
        except Exception as e:
            # The status line is long gone by now, so a failure is said in the log and the
            # stream ends. The player treats a short stream as the end of the answer.
            logger.error(f"TTS stream error: {e}", exc_info=True)
        finally:
            try:
                out.put(None, timeout=0.5)
            except queue.Full:
                pass
            wall = time.time() - started
            audio_s = state["samples"] / sample_rate
            logger.info(
                f"TTS stream done: {len(req.text)}ch, {audio_s:.1f}s audio, "
                f"{wall:.1f}s wall, first {state['first'] or 0:.0f}ms, "
                f"RTF {wall / max(audio_s, 1e-6):.2f}"
                + (", stopped" if stop.is_set() else "")
            )
            if profile:
                logger.info(
                    f"TTS profile: prep {state['timings'].get('prep', 0):.0f}ms, "
                    f"prefill {state['timings'].get('prefill_positions', 0)} positions, "
                    f"voice {clone_key}, "
                    f"chunk {req.streaming_interval}s + {req.context_tokens} ctx, "
                    f"{audio_s * 12.5:.0f} tokens in {wall:.2f}s "
                    f"({wall * 1000 / max(audio_s * 12.5, 1):.0f}ms/token all in)"
                )

    threading.Thread(target=produce, daemon=True).start()

    async def gen():
        try:
            while True:
                body = await asyncio.to_thread(out.get)
                if body is None:
                    break
                yield body
        finally:
            # The reader stopped, or the whole answer was spoken: either way the model must not
            # keep the GPU for a paragraph nobody is listening to.
            stop.set()

    return StreamingResponse(
        gen(),
        media_type="audio/L16",
        headers={
            "x-sample-rate": str(sample_rate),
            "x-channels": "1",
            "x-encoding": "pcm_s16le",
            "cache-control": "no-store, no-transform",
            "x-accel-buffering": "no",
        },
    )


# ============================================================
# File-based TTS endpoints
# ============================================================

class SynthesizeFileRequest(BaseModel):
    file: str
    language: str = "chinese"
    voice: str = "Chelsie"
    output: str | None = None
    format: str = "ogg"


def _synthesize_file_worker(src_path: Path, out_path: Path, language: str, voice: str, fmt: str):
    """Background worker for file-based TTS synthesis."""
    job = file_synth_jobs[str(out_path)]
    t0 = time.time()

    try:
        content = src_path.read_text(encoding="utf-8")
    except Exception as e:
        job.update({"status": "error", "error": str(e)})
        return

    segments = [s.strip() for s in content.split("\n\n") if s.strip()]
    if not segments:
        segments = [s.strip() for s in content.split("\n") if s.strip()]
    if not segments:
        job.update({"status": "error", "error": "Input file is empty"})
        return

    job["segments"] = len(segments)

    lang_map = {"zh": "chinese", "en": "english", "de": "german",
                "it": "italian", "pt": "portuguese", "es": "spanish",
                "ja": "japanese", "ko": "korean", "fr": "french", "ru": "russian"}
    lang_code = lang_map.get(language, language)

    temp_dir = Path(tempfile.mkdtemp(prefix="tts_file_"))
    segment_files = []
    errors = 0

    # VoiceDesign models require instruct
    file_instruct = None
    if tts_model_name and "VoiceDesign" in tts_model_name:
        voice_defaults = {
            "Chelsie": "A young American female speaker with a clear and friendly voice",
            "Ethan": "A young American male speaker with a confident and natural voice",
            "Vivian": "A young Chinese female speaker with a soft and warm voice",
        }
        file_instruct = voice_defaults.get(voice, "A young Chinese male speaker with a Beijing accent")

    for i, segment in enumerate(segments):
        try:
            seg_prefix = f"seg_{i:04d}"
            seg_kwargs = dict(
                text=segment,
                model=tts_model,
                voice=voice,
                lang_code=lang_code,
                speed=1.0,
                output_path=str(temp_dir),
                file_prefix=seg_prefix,
                audio_format="wav",
                join_audio=True,
                play=False,
                verbose=False,
                stt_model=None,
            )
            if file_instruct:
                seg_kwargs["instruct"] = file_instruct
            with _gpu_queue():
                generate_audio(**seg_kwargs)
                _maybe_clear_gpu_cache()

            seg_file = None
            for candidate in [temp_dir / f"{seg_prefix}.wav", temp_dir / f"{seg_prefix}_000.wav"]:
                if candidate.exists():
                    seg_file = candidate
                    break
            if seg_file is None:
                for f in temp_dir.iterdir():
                    if f.name.startswith(seg_prefix) and f.suffix == ".wav":
                        seg_file = f
                        break

            if seg_file:
                segment_files.append(seg_file)
            else:
                errors += 1
                logger.error(f"TTS file [{i+1}/{len(segments)}] ERROR: no output file")
        except Exception as e:
            errors += 1
            logger.error(f"TTS file [{i+1}/{len(segments)}] ERROR: {e}")

        job["done"] = i + 1
        job["errors"] = errors

    if not segment_files:
        job.update({"status": "error", "error": "All segments failed"})
        return

    try:
        concat_list = temp_dir / "concat.txt"
        with open(concat_list, "w") as f:
            for sf in segment_files:
                f.write(f"file '{sf}'\n")

        if fmt == "ogg":
            result = subprocess.run(
                ["ffmpeg", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
                 "-c:a", "libopus", "-b:a", "48k", str(out_path)],
                capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL
            )
        else:
            result = subprocess.run(
                ["ffmpeg", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
                 "-c:a", "pcm_s16le", str(out_path)],
                capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL
            )

        if result.returncode != 0:
            job.update({"status": "error", "error": f"ffmpeg concat failed: {result.stderr[:200]}"})
            return

    except Exception as e:
        job.update({"status": "error", "error": str(e)})
        return
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    total_elapsed = time.time() - t0
    audio_duration_ms = get_audio_duration(str(out_path))
    job.update({
        "status": "done",
        "errors": errors,
        "elapsed": round(total_elapsed, 2),
        "audio_duration_ms": round(audio_duration_ms, 2),
    })
    logger.info(f"TTS file done: {len(segments)} segments, {errors} errors, {total_elapsed:.1f}s -> {out_path}")


@app.post("/synthesize/file")
async def synthesize_file(req: SynthesizeFileRequest):
    """Start background file-based TTS synthesis."""
    src_path = Path(req.file).expanduser()
    if not src_path.exists():
        raise HTTPException(status_code=400, detail=f"File not found: {req.file}")
    if tts_model is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded")

    ext = ".ogg" if req.format == "ogg" else ".wav"
    if req.output:
        out_path = Path(req.output).expanduser()
    else:
        out_path = src_path.with_suffix(ext)

    out_key = str(out_path)
    _prune_jobs(file_synth_jobs)
    with _jobs_lock:
        file_synth_jobs[out_key] = {
            "status": "running",
            "segments": 0,
            "done": 0,
            "errors": 0,
            "elapsed": 0,
            "audio_duration_ms": 0,
            "_ts": time.time(),
        }

    thread = threading.Thread(
        target=_synthesize_file_worker,
        args=(src_path, out_path, req.language, req.voice, req.format),
        daemon=True,
    )
    thread.start()

    return {"status": "started", "output": out_key}


@app.get("/synthesize/file/status")
async def synthesize_file_status(output: str):
    """Check progress of a file-based TTS job."""
    if output not in file_synth_jobs:
        raise HTTPException(status_code=404, detail=f"No job found for: {output}")
    return file_synth_jobs[output]


@app.post("/api/tts/server/pause")
async def pause_tts_server():
    global tts_server_paused
    tts_server_paused = True
    return {"status": "paused"}


@app.post("/api/tts/server/resume")
async def resume_tts_server():
    global tts_server_paused
    tts_server_paused = False
    return {"status": "active"}


@app.post("/api/tts/server/restart")
def restart_tts_server():
    global tts_model
    with _gpu_lock:
        tts_model = None
        gc.collect()
        mx.clear_cache()
        load_tts_model()
    return {"status": "restarted", "model": tts_model_name}


# ============================================================
# Translate endpoints
# ============================================================

@app.get("/api/translate/status")
async def get_translate_status():
    """Get translate model status."""
    return {
        "model": translate_model_name,
        "model_dir": translate_model_dir,
        "loaded": translate_model is not None,
        "loading": translate_model_loading,
        "paused": translate_server_paused,
        "languages_count": len(SUPPORTED_TRANSLATE_LANGS),
    }


@app.post("/api/translate/server/pause")
async def pause_translate_server():
    global translate_server_paused
    translate_server_paused = True
    return {"status": "paused"}


@app.post("/api/translate/server/resume")
async def resume_translate_server():
    global translate_server_paused
    translate_server_paused = False
    return {"status": "active"}


@app.post("/api/translate/server/restart")
def restart_translate_server():
    global translate_model, translate_tokenizer
    with _lazy_load_lock:
        with _gpu_lock:
            translate_model = None
            translate_tokenizer = None
            gc.collect()
            mx.clear_cache()
            load_translate_model()
    return {"status": "restarted", "model": translate_model_name}


@app.post("/translate", response_model=TranslateResponse)
def post_translate(req: TranslateRequest):
    if translate_server_paused:
        raise HTTPException(503, "Translate server is paused")
    _ensure_translate_model()
    if translate_model is None:
        raise HTTPException(503, "Translate model not loaded")

    texts = [req.q] if isinstance(req.q, str) else req.q
    if not texts:
        raise HTTPException(400, "q must not be empty")
    if req.source not in SUPPORTED_TRANSLATE_LANGS:
        raise HTTPException(400, f"Unsupported source language: {req.source}")
    if req.target not in SUPPORTED_TRANSLATE_LANGS:
        raise HTTPException(400, f"Unsupported target language: {req.target}")

    results = []
    for text in texts:
        translation, elapsed = translate_text(text, req.source, req.target)
        results.append(Translation(
            translatedText=translation,
            detectedSourceLanguage=req.source,
        ))
        # Save to history
        save_translate_history(text, translation, req.source, req.target, elapsed * 1000)
        logger.info(f"Translate: [{req.source}->{req.target}] {len(text)}ch -> {len(translation)}ch in {elapsed:.2f}s")
    return TranslateResponse(data=TranslateResponseData(translations=results))


@app.get("/translate", response_model=TranslateResponse)
def get_translate(
    q: list[str] = Query(...),
    source: str = Query(...),
    target: str = Query(...),
):
    if translate_server_paused:
        raise HTTPException(503, "Translate server is paused")
    _ensure_translate_model()
    if translate_model is None:
        raise HTTPException(503, "Translate model not loaded")
    if source not in SUPPORTED_TRANSLATE_LANGS:
        raise HTTPException(400, f"Unsupported source language: {source}")
    if target not in SUPPORTED_TRANSLATE_LANGS:
        raise HTTPException(400, f"Unsupported target language: {target}")

    results = []
    for text in q:
        translation, elapsed = translate_text(text, source, target)
        results.append(Translation(
            translatedText=translation,
            detectedSourceLanguage=source,
        ))
        save_translate_history(text, translation, source, target, elapsed * 1000)
        logger.info(f"Translate: [{source}->{target}] {len(text)}ch -> {len(translation)}ch in {elapsed:.2f}s")
    return TranslateResponse(data=TranslateResponseData(translations=results))


@app.post("/translate/file")
def translate_file_endpoint(req: FileTranslateRequest):
    _ensure_translate_model()
    if translate_model is None:
        raise HTTPException(503, "Translate model not loaded")

    src_path = Path(req.file).expanduser()
    if not src_path.exists():
        raise HTTPException(400, f"File not found: {req.file}")
    if req.source not in SUPPORTED_TRANSLATE_LANGS:
        raise HTTPException(400, f"Unsupported source language: {req.source}")
    if req.target not in SUPPORTED_TRANSLATE_LANGS:
        raise HTTPException(400, f"Unsupported target language: {req.target}")

    if req.output:
        out_path = Path(req.output).expanduser()
    else:
        out_path = src_path.with_suffix(f".{req.target}")

    out_key = str(out_path)
    _prune_jobs(translate_file_jobs)
    with _jobs_lock:
        translate_file_jobs[out_key] = {"status": "running", "lines": 0, "done": 0, "errors": 0, "elapsed": 0, "_ts": time.time()}

    thread = threading.Thread(
        target=_translate_file_worker,
        args=(src_path, out_path, req.source, req.target, req.delimiter),
        daemon=True,
    )
    thread.start()

    return {"status": "started", "output": out_key, "message": "Use GET /translate/file/status?output=<path> to check progress."}


@app.get("/translate/file/status")
def translate_file_status(output: str = Query(...)):
    if output not in translate_file_jobs:
        raise HTTPException(404, f"No job found for: {output}")
    return translate_file_jobs[output]


@app.get("/languages")
async def get_languages():
    return {"data": {"languages": [
        {"language": code, "name": name}
        for code, name in sorted(SUPPORTED_TRANSLATE_LANGS.items())
    ]}}


@app.get("/api/translate/history")
def get_translate_history():
    """Get translation history (all dates)."""
    all_records = []
    if HISTORY_DIR.exists():
        for d in sorted(HISTORY_DIR.iterdir(), reverse=True):
            if d.is_dir():
                jsonl_path = d / "translate_history.jsonl"
                if jsonl_path.exists():
                    with open(jsonl_path, "r", encoding="utf-8") as f:
                        for line in f:
                            if line.strip():
                                record = json.loads(line)
                                record["date"] = d.name
                                all_records.append(record)
    all_records.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
    return JSONResponse(all_records)

# ============================================================
# Image Gen endpoints
# ============================================================

@app.get("/api/image/status")
async def get_image_status():
    return {
        "model": "z-image-turbo-8bit",
        "model_path": MFLUX_MODEL_PATH,
        "loaded": image_model is not None,
        "loading": image_model_loading,
        "model_on_disk": os.path.isdir(MFLUX_MODEL_PATH),
        "available": image_model is not None,
    }

@app.post("/api/image/generate")
def generate_image(req: ImageGenRequest):
    _ensure_image_model()
    if image_model is None:
        raise HTTPException(503, "Image model not loaded (USB not mounted or load failed)")

    start = time.time()
    IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Parse resolution to width x height
    resolution = req.resolution.strip()
    try:
        if "x" in resolution.lower():
            parts = resolution.lower().split("x")
            width, height = int(parts[0]), int(parts[1])
        else:
            width = height = 1024
    except (ValueError, IndexError):
        width = height = 1024

    file_id = uuid.uuid4().hex[:12]
    output_file = IMAGE_OUTPUT_DIR / f"img_{file_id}.png"

    try:
        logger.info(f"Image gen start: {width}x{height}, steps={req.steps}, seed={req.seed}, prompt={req.prompt[:80]}")

        with _gpu_queue():
            image = image_model.generate_image(
                seed=req.seed if req.seed is not None else int(time.time()) % (2**31),
                prompt=req.prompt,
                width=width,
                height=height,
                num_inference_steps=req.steps,
            )
            # Image gen is the biggest memory consumer - always clear cache after
            gc.collect()
            mx.clear_cache()

        image.save(path=str(output_file))

        if not output_file.exists():
            raise HTTPException(500, "Image generation produced no output file")

        latency_ms = (time.time() - start) * 1000
        save_image_history(req.prompt, str(output_file), latency_ms,
                           f"{width}x{height}", seed=req.seed, steps=req.steps)

        logger.info(f"Image gen done: {latency_ms:.0f}ms -> {output_file.name}")

        return {
            "status": "ok",
            "image_url": f"/image_output/{output_file.name}",
            "image_file": output_file.name,
            "latency_ms": round(latency_ms, 2),
            "resolution": f"{width}x{height}",
            "seed": req.seed,
            "steps": req.steps,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Image gen error: {e}")
        raise HTTPException(500, f"Image generation failed: {str(e)}")

@app.get("/image_output/{filename}")
async def get_image_file(filename: str):
    """Serve generated image file."""
    image_path = IMAGE_OUTPUT_DIR / filename
    if IMAGE_OUTPUT_DIR in image_path.resolve().parents and image_path.exists():
        return FileResponse(image_path)
    raise HTTPException(404, "Image not found")

@app.get("/api/image/history")
def get_image_history():
    """Get image history."""
    all_records = []
    if HISTORY_DIR.exists():
        for d in sorted(HISTORY_DIR.iterdir(), reverse=True):
            if d.is_dir():
                jsonl_path = d / "image_history.jsonl"
                if jsonl_path.exists():
                    with open(jsonl_path, "r", encoding="utf-8") as f:
                        for line in f:
                            if line.strip():
                                record = json.loads(line)
                                record["date"] = d.name
                                all_records.append(record)
    all_records.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
    return JSONResponse(all_records)


# ============================================================
# OpenAI-compatible Chat Completions API
# ============================================================

# --- PDF rasterization (added for PDF OCR support) ---
# scale is a multiplier of the PDF's native 72 DPI, so 2.0 ~= 144 DPI. Bump
# MLS_PDF_RENDER_SCALE if OCR of dense/small text is poor; lower it if pages
# render too large/slow. These are sane defaults, tune against real documents.
PDF_RENDER_SCALE = float(os.environ.get("MLS_PDF_RENDER_SCALE", "2.0"))
PDF_MAX_PAGES = int(os.environ.get("MLS_PDF_MAX_PAGES", "50"))


def _is_pdf(path: str) -> bool:
    """True if the file is a PDF (by .pdf extension or %PDF- magic bytes)."""
    try:
        if str(path).lower().endswith(".pdf"):
            return True
        with open(path, "rb") as fh:
            return fh.read(5) == b"%PDF-"
    except Exception:
        return False


def _rasterize_pdf(path: str) -> list[str]:
    """Render each PDF page to a PNG under VISION_OUTPUT_DIR; return page PNG paths."""
    import pypdfium2 as pdfium
    VISION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(path)
    pages: list[str] = []
    try:
        total = len(pdf)
        if total > PDF_MAX_PAGES:
            logger.warning(f"[vision] PDF has {total} pages; capping at {PDF_MAX_PAGES}")
        for i in range(min(total, PDF_MAX_PAGES)):
            pil = pdf[i].render(scale=PDF_RENDER_SCALE).to_pil()
            if pil.mode != "RGB":
                pil = pil.convert("RGB")
            dest = VISION_OUTPUT_DIR / f"vision_{uuid.uuid4().hex[:12]}_p{i + 1}.png"
            pil.save(str(dest))
            pages.append(str(dest))
    finally:
        pdf.close()
    return pages


def _resolve_base64_image(data_uri: str) -> str:
    """Decode a data:...;base64,... URI (or raw base64) to a file under VISION_OUTPUT_DIR.

    Chooses a .pdf extension for PDF payloads (declared application/pdf mime or
    %PDF magic); otherwise an image extension inferred from the mime type.
    Returns the file path.
    """
    header, _, b64data = data_uri.partition(",")
    if not b64data:
        # raw base64 without a data: prefix
        header, b64data = "", data_uri
    raw = base64.b64decode(b64data)
    is_pdf = raw[:5] == b"%PDF-" or "application/pdf" in header
    if is_pdf:
        ext = ".pdf"
    else:
        ext = ".png"
        if "image/" in header:
            mime = header.split("image/")[1].split(";")[0]
            ext_map = {"png": ".png", "jpeg": ".jpg", "jpg": ".jpg", "gif": ".gif",
                        "webp": ".webp", "bmp": ".bmp", "tiff": ".tiff"}
            ext = ext_map.get(mime, f".{mime}")
    VISION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = VISION_OUTPUT_DIR / f"vision_{uuid.uuid4().hex[:12]}{ext}"
    dest.write_bytes(raw)
    return str(dest)


# Special/control tokens the VLM can leak into decoded text. mlx-vlm usually
# stops at eos, but partial/streaming decodes and PDF page loops can emit them.
_VISION_SPECIAL_TOKENS = (
    "<|endoftext|>", "<|im_start|>", "<|im_end|>",
    "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
    "<|image_pad|>", "<|video_pad|>",
)


def _strip_vision_tokens(text: str) -> str:
    """Remove VLM control tokens from generated text."""
    if not text:
        return ""
    for tok in _VISION_SPECIAL_TOKENS:
        text = text.replace(tok, "")
    return text.strip()


def _extract_chat_content(messages: list[ChatMessage]) -> tuple[str, list[str]]:
    """Extract text prompt and all media paths (images and/or PDFs) from messages.

    Returns (prompt_text, media_paths). image_url may be the OpenAI object form
    ({"url": ...}) or a bare string. PDFs are rasterized per page in the handler.
    """
    text_parts = []
    media_paths: list[str] = []

    for msg in messages:
        if msg.role == "system":
            if isinstance(msg.content, str):
                text_parts.insert(0, msg.content)
            continue
        if msg.role != "user":
            continue

        if isinstance(msg.content, str):
            text_parts.append(msg.content)
        elif isinstance(msg.content, list):
            for part in msg.content:
                if part.type == "text" and part.text:
                    text_parts.append(part.text)
                elif part.type == "image_url" and part.image_url is not None:
                    iu = part.image_url
                    url = iu if isinstance(iu, str) else iu.url
                    if url.startswith("data:"):
                        media_paths.append(_resolve_base64_image(url))
                    elif url.startswith("/") or url.startswith("~"):
                        expanded = os.path.expanduser(url)
                        if os.path.exists(expanded):
                            media_paths.append(expanded)
                        else:
                            raise ValueError(f"Media file not found: {url}")
                    elif url.startswith("http://") or url.startswith("https://"):
                        raise ValueError(
                            "HTTP URLs not supported - use base64 data URI or local file path"
                        )
                    else:
                        candidate = VISION_OUTPUT_DIR / url
                        if candidate.exists():
                            media_paths.append(str(candidate))
                        elif os.path.exists(url):
                            media_paths.append(url)
                        else:
                            raise ValueError(f"Media not found: {url}")

    prompt = "\n".join(text_parts) if text_parts else "Describe this image."
    return prompt, media_paths


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    """OpenAI-compatible chat completions endpoint for the vision model.

    Accepts images and PDFs. A PDF is rasterized to one PNG per page; every page
    (and every supplied image) is OCR'd by the VLM one at a time and the texts are
    merged into a single response. Supports stream=false (JSON) and stream=true
    (one-shot SSE), since OpenClaw's image tool sends stream=true.
    """
    global vision_model
    if vision_server_paused:
        raise HTTPException(503, "Vision server is paused")
    _ensure_vision_model()
    if vision_model is None:
        raise HTTPException(503, "Vision model failed to load")

    try:
        prompt, media_paths = _extract_chat_content(req.messages)
    except ValueError as e:
        raise HTTPException(400, str(e))

    if not media_paths:
        raise HTTPException(400, "No image or PDF provided in messages. Include an image_url content part.")

    # Expand media into a flat list of page images. PDFs -> one PNG per page.
    VISION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    page_images: list[str] = []
    for m in media_paths:
        if _is_pdf(m):
            try:
                rendered = _rasterize_pdf(m)
            except Exception as e:
                raise HTTPException(400, f"Failed to rasterize PDF: {e}")
            if not rendered:
                raise HTTPException(400, f"PDF has no renderable pages: {m}")
            page_images.extend(rendered)
        else:
            src = Path(m)
            if VISION_OUTPUT_DIR not in src.resolve().parents:
                dest = VISION_OUTPUT_DIR / f"vision_{uuid.uuid4().hex[:12]}{src.suffix}"
                shutil.copy2(m, dest)
                page_images.append(str(dest))
            else:
                page_images.append(m)

    multi = len(page_images) > 1
    start = time.time()
    prompt_tokens = 0
    generation_tokens = 0
    tps_samples = []
    page_texts: list[str] = []
    try:
        with _gpu_queue():
            for idx, img in enumerate(page_images):
                formatted = apply_chat_template(
                    vision_processor, vision_config, prompt, num_images=1
                )
                result = vlm_generate(
                    vision_model, vision_processor,
                    prompt=formatted, image=img,
                    max_tokens=req.max_tokens, verbose=False,
                )
                page_text = result.text if hasattr(result, "text") else str(result)
                page_text = _strip_vision_tokens(page_text)
                if multi:
                    page_texts.append(f"--- Page {idx + 1} ---\n{page_text}")
                else:
                    page_texts.append(page_text)
                prompt_tokens += getattr(result, "prompt_tokens", 0)
                generation_tokens += getattr(result, "generation_tokens", 0)
                tps = getattr(result, "generation_tps", 0.0)
                if tps:
                    tps_samples.append(tps)
            _maybe_clear_gpu_cache()
    except Exception as e:
        raise HTTPException(500, f"Vision generation failed: {e}")

    response_text = "\n\n".join(page_texts)
    latency_ms = (time.time() - start) * 1000
    generation_tps = sum(tps_samples) / len(tps_samples) if tps_samples else 0.0
    finish_reason = "stop"

    save_vision_history(
        prompt=prompt,
        image_path=page_images[0],
        response_text=response_text,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        generation_tokens=generation_tokens,
        generation_tps=generation_tps,
    )

    logger.info(
        f"Vision: {len(page_images)} page(s), {len(prompt)}ch prompt, "
        f"{len(response_text)}ch response in {latency_ms:.0f}ms (stream={req.stream})"
    )

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created_ts = int(time.time())
    model_name = req.model or "jinaai/jina-vlm-mlx"

    if req.stream:
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": model_name,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": response_text}, "finish_reason": None}],
        }
        done = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
        sse = f"data: {json.dumps(chunk)}\n\ndata: {json.dumps(done)}\n\ndata: [DONE]\n\n"
        return Response(content=sse, media_type="text/event-stream")

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created_ts,
        "model": model_name,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": response_text}, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": generation_tokens,
            "total_tokens": prompt_tokens + generation_tokens,
        },
    }


# ============================================================
# OpenAI-compatible Embeddings API
# ============================================================

def _embed_short_name() -> str:
    """Short model id reported back to OpenAI-style clients."""
    return embedding_model_name.split("/")[-1].replace("-mlx", "")


def _approx_token_count(texts: list[str]) -> int:
    """Approximate prompt tokens by summing whitespace-split lengths (no tokenizer)."""
    return sum(len(t.split()) for t in texts)


@app.post("/v1/embeddings")
def create_embeddings(req: EmbeddingRequest):
    """OpenAI-compatible embeddings endpoint backed by jina-embeddings-v5-omni."""
    if embedding_server_paused:
        raise HTTPException(503, "Embedding server is paused")
    if embedding_model is None or not embedding_model.loaded:
        raise HTTPException(503, "Embedding model not loaded")

    texts = [req.input] if isinstance(req.input, str) else list(req.input)
    if not texts:
        raise HTTPException(400, "input must not be empty")

    truncate_dim = req.dimensions if req.dimensions in MATRYOSHKA_DIMS else None
    task, _task_type = resolve_task(req.input_type)

    start = time.time()
    with _gpu_queue():
        vectors = embedding_model.encode(texts, req.input_type, truncate_dim)
        _maybe_clear_gpu_cache()
    latency_ms = (time.time() - start) * 1000

    dims = len(vectors[0]) if vectors else (truncate_dim or embedding_model.dim)
    prompt_tokens = _approx_token_count(texts)

    save_embed_history(texts, task, dims, latency_ms, embedding_model_name, req.input_type)
    logger.info(f"Embed: {len(texts)} texts, dims={dims}, task={task}, {latency_ms:.0f}ms")

    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": i, "embedding": vec}
            for i, vec in enumerate(vectors)
        ],
        "model": _embed_short_name(),
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
    }


@app.post("/embed")
def embed_native(req: dict):
    """Native convenience endpoint: {texts, input_type, dimensions} -> {embeddings, dim, task, latency_ms}."""
    if embedding_server_paused:
        raise HTTPException(503, "Embedding server is paused")
    if embedding_model is None or not embedding_model.loaded:
        raise HTTPException(503, "Embedding model not loaded")

    texts = req.get("texts")
    if isinstance(texts, str):
        texts = [texts]
    if not texts:
        raise HTTPException(400, "texts must not be empty")

    input_type = req.get("input_type")
    dimensions = req.get("dimensions")
    truncate_dim = dimensions if dimensions in MATRYOSHKA_DIMS else None
    task, _task_type = resolve_task(input_type)

    start = time.time()
    with _gpu_queue():
        vectors = embedding_model.encode(texts, input_type, truncate_dim)
        _maybe_clear_gpu_cache()
    latency_ms = (time.time() - start) * 1000

    dims = len(vectors[0]) if vectors else (truncate_dim or embedding_model.dim)
    save_embed_history(texts, task, dims, latency_ms, embedding_model_name, input_type)
    logger.info(f"Embed: {len(texts)} texts, dims={dims}, task={task}, {latency_ms:.0f}ms")

    return {
        "embeddings": vectors,
        "dim": dims,
        "task": task,
        "latency_ms": round(latency_ms, 2),
    }


@app.get("/v1/models")
async def list_models():
    """OpenAI-compatible model listing endpoint."""
    models = []
    if vision_model is not None:
        models.append({
            "id": vision_model_name,
            "object": "model",
            "created": 0,
            "owned_by": "local",
        })
    if embedding_model is not None and embedding_model.loaded:
        models.append({
            "id": embedding_model_name,
            "object": "model",
            "created": 0,
            "owned_by": "local",
        })
    return {"object": "list", "data": models}


# ============================================================
# Vision endpoints (internal dashboard API)
# ============================================================

@app.get("/api/vision/status")
async def get_vision_status():
    return {
        "model": vision_model_name,
        "model_short": vision_model_name.split("/")[-1],
        "loaded": vision_model is not None,
        "loading": vision_model_loading,
        "paused": vision_server_paused,
    }


@app.post("/api/vision/upload")
async def upload_vision_file(file: UploadFile = File(...)):
    """Upload image file, save to VISION_OUTPUT_DIR, return path."""
    VISION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    file_id = uuid.uuid4().hex[:12]
    ext = Path(file.filename).suffix or ".png"
    dest = VISION_OUTPUT_DIR / f"vision_{file_id}{ext}"
    content = await file.read()
    with open(dest, "wb") as f:
        f.write(content)
    return {"path": str(dest), "filename": dest.name}


@app.post("/api/vision/analyze")
def analyze_vision(req: VisionRequest):
    if vision_server_paused:
        raise HTTPException(503, "Vision server is paused")
    _ensure_vision_model()
    if vision_model is None:
        raise HTTPException(503, "Vision model not loaded")

    # Resolve image path
    image_path = req.image
    if not os.path.isabs(image_path):
        # Treat as filename in VISION_OUTPUT_DIR
        candidate = VISION_OUTPUT_DIR / image_path
        if candidate.exists():
            image_path = str(candidate)
    if not os.path.exists(image_path):
        raise HTTPException(400, f"Image not found: {req.image}")

    # Copy to vision_output if not already there, so history thumbnails work
    VISION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    src = Path(image_path)
    if VISION_OUTPUT_DIR not in src.resolve().parents:
        dest = VISION_OUTPUT_DIR / f"vision_{uuid.uuid4().hex[:12]}{src.suffix}"
        shutil.copy2(image_path, dest)
        image_path = str(dest)

    start = time.time()
    try:
        formatted = apply_chat_template(
            vision_processor, vision_config, req.prompt, num_images=1
        )
        with _gpu_queue():
            result = vlm_generate(
                vision_model, vision_processor,
                prompt=formatted, image=image_path,
                max_tokens=req.max_tokens, verbose=False,
            )
            _maybe_clear_gpu_cache()

        latency_ms = (time.time() - start) * 1000
        response_text = result.text if hasattr(result, 'text') else str(result)
        prompt_tokens = getattr(result, 'prompt_tokens', 0)
        generation_tokens = getattr(result, 'generation_tokens', 0)
        generation_tps = getattr(result, 'generation_tps', 0.0)

        save_vision_history(
            prompt=req.prompt,
            image_path=image_path,
            response_text=response_text,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            generation_tokens=generation_tokens,
            generation_tps=generation_tps,
        )

        logger.info(f"Vision: {len(req.prompt)}ch prompt, {len(response_text)}ch response in {latency_ms:.0f}ms")

        return {
            "status": "ok",
            "response": response_text,
            "latency_ms": round(latency_ms, 2),
            "image": req.image,
            "prompt": req.prompt,
            "prompt_tokens": prompt_tokens,
            "generation_tokens": generation_tokens,
            "generation_tps": round(generation_tps, 2),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Vision error: {e}", exc_info=True)
        raise HTTPException(500, f"Vision analysis failed: {str(e)}")


@app.get("/vision_output/{filename}")
async def get_vision_file(filename: str):
    """Serve uploaded/processed vision images."""
    file_path = VISION_OUTPUT_DIR / filename
    if VISION_OUTPUT_DIR in file_path.resolve().parents and file_path.exists():
        return FileResponse(file_path)
    raise HTTPException(404, "Image not found")


@app.get("/api/vision/history")
def get_vision_history():
    """Get vision history (all dates)."""
    all_records = []
    if HISTORY_DIR.exists():
        for d in sorted(HISTORY_DIR.iterdir(), reverse=True):
            if d.is_dir():
                jsonl_path = d / "vision_history.jsonl"
                if jsonl_path.exists():
                    with open(jsonl_path, "r", encoding="utf-8") as f:
                        for line in f:
                            if line.strip():
                                record = json.loads(line)
                                record["date"] = d.name
                                all_records.append(record)
    all_records.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
    return JSONResponse(all_records)


@app.post("/api/vision/server/pause")
async def pause_vision_server():
    global vision_server_paused
    vision_server_paused = True
    return {"status": "paused"}


@app.post("/api/vision/server/resume")
async def resume_vision_server():
    global vision_server_paused
    vision_server_paused = False
    return {"status": "active"}


@app.post("/api/vision/server/restart")
def restart_vision_server():
    global vision_model, vision_processor, vision_config
    with _lazy_load_lock:
        with _gpu_lock:
            vision_model = None
            vision_processor = None
            vision_config = None
            gc.collect()
            mx.clear_cache()
            load_vision_model()
    return {"status": "restarted", "model": vision_model_name}


# ============================================================
# Embedding endpoints (internal dashboard API)
# ============================================================

@app.get("/api/embed/status")
async def get_embed_status():
    return {
        "model": embedding_model_name,
        "model_short": embedding_model_name.split("/")[-1],
        "loaded": embedding_model is not None and embedding_model.loaded,
        "loading": embedding_model_loading,
        "paused": embedding_server_paused,
        "dim": embedding_model.dim if (embedding_model is not None and embedding_model.loaded) else None,
        "matryoshka_dims": sorted(MATRYOSHKA_DIMS),
    }


@app.get("/api/embed/history")
def get_embed_history():
    """Get embedding request history (all dates)."""
    all_records = []
    if HISTORY_DIR.exists():
        for d in sorted(HISTORY_DIR.iterdir(), reverse=True):
            if d.is_dir():
                jsonl_path = d / "embed_history.jsonl"
                if jsonl_path.exists():
                    with open(jsonl_path, "r", encoding="utf-8") as f:
                        for line in f:
                            if line.strip():
                                record = json.loads(line)
                                record["date"] = d.name
                                all_records.append(record)
    all_records.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
    return JSONResponse(all_records)


@app.post("/api/embed/server/pause")
async def pause_embed_server():
    global embedding_server_paused
    embedding_server_paused = True
    return {"status": "paused"}


@app.post("/api/embed/server/resume")
async def resume_embed_server():
    global embedding_server_paused
    embedding_server_paused = False
    return {"status": "active"}


@app.post("/api/embed/server/restart")
def restart_embed_server():
    global embedding_model
    with _gpu_lock:
        embedding_model = None
        gc.collect()
        mx.clear_cache()
        load_embedding_model()
    return {"status": "restarted", "model": embedding_model_name}


# ============================================================
# GPU stats endpoint
# ============================================================

_gpu_stats_cache: dict = {"data": None, "ts": 0.0}

def _get_gpu_stats() -> dict:
    """Get GPU utilization, memory, and disk stats. Cached for 2s to avoid ioreg overhead."""
    import re
    import shutil

    now = time.time()
    if _gpu_stats_cache["data"] is not None and now - _gpu_stats_cache["ts"] < 2.0:
        return _gpu_stats_cache["data"]

    stats = {
        "metal_active_mb": round(mx.get_active_memory() / 1024 / 1024),
        "metal_peak_mb": round(mx.get_peak_memory() / 1024 / 1024),
        "metal_cache_mb": round(mx.get_cache_memory() / 1024 / 1024),
    }

    # Device info
    try:
        info = mx.device_info()
        stats["device"] = info.get("device_name", "unknown")
        stats["total_memory_gb"] = round(info.get("memory_size", 0) / 1024**3, 1)
    except Exception:
        stats["device"] = "unknown"
        stats["total_memory_gb"] = 0

    # GPU utilization from ioreg (macOS Apple Silicon)
    try:
        result = subprocess.run(
            ["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
            capture_output=True, text=True, timeout=2, stdin=subprocess.DEVNULL,
        )
        out = result.stdout
        m = re.search(r'"Device Utilization %"=(\d+)', out)
        stats["gpu_utilization"] = int(m.group(1)) if m else 0
        m = re.search(r'"Renderer Utilization %"=(\d+)', out)
        stats["renderer_utilization"] = int(m.group(1)) if m else 0
        m = re.search(r'"In use system memory"=(\d+)', out)
        if m:
            stats["gpu_sys_memory_mb"] = round(int(m.group(1)) / 1024 / 1024)
        m = re.search(r'"Alloc system memory"=(\d+)', out)
        if m:
            stats["gpu_alloc_memory_mb"] = round(int(m.group(1)) / 1024 / 1024)
    except Exception:
        stats["gpu_utilization"] = 0
        stats["renderer_utilization"] = 0

    # Local disk usage (root volume)
    try:
        du = shutil.disk_usage("/")
        stats["disk_total_gb"] = round(du.total / 1024**3, 1)
        stats["disk_free_gb"] = round(du.free / 1024**3, 1)
        stats["disk_used_gb"] = round(du.used / 1024**3, 1)
    except Exception:
        pass

    # USB disk usage (if mounted)
    usb_path = "/Volumes/han2tb"
    if os.path.ismount(usb_path):
        try:
            du = shutil.disk_usage(usb_path)
            stats["usb_mounted"] = True
            stats["usb_total_gb"] = round(du.total / 1024**3, 1)
            stats["usb_free_gb"] = round(du.free / 1024**3, 1)
            stats["usb_used_gb"] = round(du.used / 1024**3, 1)
        except Exception:
            stats["usb_mounted"] = False
    else:
        stats["usb_mounted"] = False

    _gpu_stats_cache["data"] = stats
    _gpu_stats_cache["ts"] = time.time()
    return stats


@app.get("/api/gpu")
def get_gpu_stats():
    stats = _get_gpu_stats()
    # Queue count is live, not cached
    stats["gpu_queue_waiting"] = _gpu_queue_waiting
    stats["gpu_lock_held"] = _gpu_lock.locked()
    stats["gpu_inflight"] = _gpu_inflight
    stats["uptime_s"] = int(time.time() - _SERVER_START_TIME)
    return stats


# ============================================================
# Log endpoints
# ============================================================

from collections import Counter
from fastapi.responses import StreamingResponse
import asyncio

@app.get("/api/logs/histogram")
def get_log_histogram():
    """Return log line counts per minute for the last 60 minutes."""
    now = datetime.now()
    counts = Counter()
    if LOG_FILE.exists():
        try:
            with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    # Parse timestamp: "2026-02-09 12:42:21 [INFO] ..."
                    if len(line) >= 19:
                        try:
                            ts = datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S")
                            diff = (now - ts).total_seconds()
                            if 0 <= diff < 3600:
                                minute = int(diff // 60)
                                counts[minute] = counts.get(minute, 0) + 1
                        except ValueError:
                            pass
        except Exception:
            pass
    # Return array of 60 values, index 0 = most recent minute
    histogram = [counts.get(i, 0) for i in range(60)]
    return {"histogram": histogram, "total": sum(histogram)}


@app.get("/api/logs/stream")
async def stream_logs():
    """Stream log file in real-time (tail -f style via SSE)."""
    async def _generate():
        # Send last 200 lines via backward seek (avoids reading entire file)
        lines = []
        if LOG_FILE.exists():
            try:
                size = LOG_FILE.stat().st_size
                # Read last 64KB at most for tail
                chunk_size = min(size, 64 * 1024)
                with open(LOG_FILE, "rb") as f:
                    f.seek(max(0, size - chunk_size))
                    raw = f.read()
                    lines = raw.decode("utf-8", errors="replace").splitlines()
                    # Drop first partial line if we seeked mid-file
                    if size > chunk_size and lines:
                        lines = lines[1:]
            except Exception:
                pass
        for line in lines[-200:]:
            yield f"data: {json.dumps(line)}\n\n"
        # Tail for new lines using binary seek (reliable byte offsets)
        last_pos = LOG_FILE.stat().st_size if LOG_FILE.exists() else 0
        while True:
            await asyncio.sleep(0.5)
            try:
                size = LOG_FILE.stat().st_size
                if size > last_pos:
                    with open(LOG_FILE, "rb") as f:
                        f.seek(last_pos)
                        chunk = f.read()
                        last_pos = f.tell()
                    new_lines = chunk.decode("utf-8", errors="replace").splitlines()
                    for line in new_lines:
                        if line.strip():
                            yield f"data: {json.dumps(line)}\n\n"
                elif size < last_pos:
                    # File was rotated
                    last_pos = 0
            except Exception:
                pass

    return StreamingResponse(_generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ============================================================
# Server restart (re-exec process to pick up code changes)
# ============================================================

@app.post("/restart")
async def restart_process():
    """Restart the entire server process to load new code changes."""
    def _do_restart():
        time.sleep(0.5)  # let response flush
        logger.info("Server restarting via /restart endpoint")
        os.execv(sys.executable, [sys.executable] + sys.argv)
    threading.Thread(target=_do_restart, daemon=True).start()
    return {"status": "restarting"}


# ============================================================
# HTML Dashboard (served from static/index.html)
# ============================================================

STATIC_DIR = Path(__file__).parent / "static"


@app.get("/", response_class=HTMLResponse)
@app.get("/history", response_class=HTMLResponse)
async def history_page():
    """Serve the history viewer HTML page from static/index.html."""
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="Dashboard HTML not found")
    return Response(
        content=html_path.read_text(encoding="utf-8"),
        media_type="text/html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"}
    )

if __name__ == "__main__":
    logger.info(f"Starting MLX Serving on {HOST}:{PORT}")
    logger.info(f"Log file: {LOG_FILE}")
    # Limit threadpool: only 1 GPU so extra threads just waste memory waiting on _gpu_lock
    uvicorn.run(app, host=HOST, port=PORT, log_level="info", workers=1)