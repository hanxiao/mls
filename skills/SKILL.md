# Local Model (MLS - MLX Local Serving)

Six on-device ML models running on Mac Studio M3 Ultra via `http://127.0.0.1:18321`.
All models stay resident in GPU memory after server startup.

Project: `~/Documents/mls/`
Dashboard: `http://127.0.0.1:18321/history`

---

## 1. ASR (Speech-to-Text)

**Model**: Qwen3-ASR-1.7B-8bit (HuggingFace cache, `HF_HOME=/Volumes/han2tb/ai-models/huggingface`)

```
POST /transcribe
Content-Type: audio/webm          # the clip itself; any audio/*, or application/octet-stream.
                                  # ?language=en overrides the default "zh"

POST /transcribe                  # or multipart, the way the JDH harness sends it
Content-Type: multipart/form-data
file=<the clip>; language=zh

POST /transcribe                  # or JSON, for a file already on this machine
Content-Type: application/json

{
  "path": "/absolute/path/to/audio.ogg",   # required unless audio_base64 is given
  "language": "zh"                          # optional, default "zh"
}

Response:
{
  "text": "transcribed text",
  "latency_ms": 1234.56
}
```

`?stream=1` answers `text/event-stream` instead: one `data:` event per decoded step, each
carrying the text accumulated so far, ending with `{"text", "done": true, "latency_ms"}`.

Notes:
- Input: any audio format (auto-converts to WAV internally)
- `path` must be an absolute local file path, not a URL
- A body that is none of the three is a 400 that names them, never a 500
- OpenClaw voice messages already route through this via `qwen3-asr` wrapper script

---

## 2. TTS (Text-to-Speech)

**Model**: Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16 (USB: `/Volumes/One Touch/ai-models/mlx-community/`)

```
POST /synthesize
Content-Type: application/json

{
  "text": "content to speak",              # required
  "language": "chinese",                   # optional, default "en"
  "voice": "Chelsie",                      # optional, default "Chelsie"
  "speed": 1.0,                            # optional, default 1.0
  "format": "ogg",                         # optional, "ogg" (default) or "wav"
  "instruct": "A young Chinese male speaker with a Beijing accent"  # optional, for VoiceDesign model
}

Response:
{
  "status": "ok",
  "audio_url": "/tts_audio/tts_abc123.ogg",
  "audio_file": "tts_abc123.ogg",
  "latency_ms": 3400.00,
  "audio_duration_ms": 6000.00,
  "text": "content to speak",
  "voice": "Chelsie",
  "language": "chinese",
  "format": "ogg"
}
```

Download audio: `curl http://127.0.0.1:18321/tts_audio/<filename> -o output.ogg`

Cloned voices (`/api/tts/voices` lists them first while the Base model is loaded):
- `"voice": "han"` — Han, from `qwen3-tts-1.7B-han/ref_30s.wav`. The default: `/synthesize` and
  `/synthesize/stream` with no `voice`, or with any speaker name the stock models use, speak in
  this one.
- `"voice": "jiao"` — Jiao, from `qwen3-tts-1.7B-jiao/ref_13s.wav` (one of her own WeChat voice
  notes, 13.2s, with its exact transcript). Added 2026-11-12 for the JDH reader; generating the
  same English sentence through the two lands at 240Hz and 132Hz respectively.

Long text is generated a sentence group at a time (~220 characters, cut at sentence ends and
commas), each with a fresh KV cache. One pass over a 1,600-character text drifts: the voice fell
from 123Hz to 81Hz over 107 seconds and the last sentence came back as "a cash that stopped
being used". Grouped, it held 107-146Hz and the last sentence transcribed exactly, for about a
third of a second of extra prefill per group. Both `/synthesize` and `/synthesize/stream` do
this; nothing about it is optional, because the alternative is a voice that sinks.

Streaming TTS (the first second of speech leaves while the rest is still being generated):
```
POST /synthesize/stream
{
  "text": "content to speak",
  "language": "en",
  "voice": "han",              # optional, "han" (default) or "jiao"
  "streaming_interval": 1.0,   # optional, seconds of audio per chunk (default 1.0)
  "context_tokens": 8          # optional, codec tokens re-decoded for the seam (default 8)
}

Response: raw PCM, mono, s16le, `x-sample-rate` Hz (24000), `x-channels: 1`,
`x-encoding: pcm_s16le`, chunked as it is produced. Nothing is written to disk and nothing
enters the history. Closing the connection stops generation at the next chunk.
```
Measured on the M3 Ultra with the Omni indexer competing for the GPU: first chunk at 0.85s,
0.8x realtime for a 14s answer, and 0.84x for a 112-second one. The library's own loop re-decodes 25 tokens of context per
chunk (5x the decoder work at a 0.5s chunk); this one takes the context size and the chunk
size as parameters and streams through a thread, so a stopped answer releases the GPU at once.

Language codes: `chinese`, `english`, `german`, `italian`, `portuguese`, `spanish`, `japanese`, `korean`, `french`, `russian`

File-based TTS (long text):
```
POST /synthesize/file
{
  "file": "/path/to/text.txt",
  "language": "chinese",
  "voice": "Chelsie",
  "format": "ogg"
}

# Poll progress:
GET /synthesize/file/status?output=<output_path>
```

Notes:
- VoiceDesign model: use `instruct` to control voice characteristics
- Default instruct for Han's voice messages: `"A young Chinese male speaker with a Beijing accent"`
- Performance: ~3.4s generation for 6s audio (1.8x realtime)

---

## 3. Translate

**Model**: TranslateGemma-12B-8bit (USB: `/Volumes/One Touch/ai-models/mlx-community/translategemma-12b-it-8bit/`)

```
POST /translate
Content-Type: application/json

{
  "q": "text to translate",               # required, string or list of strings
  "source": "en",                          # required, ISO 639-1 code
  "target": "zh"                           # required, ISO 639-1 code
}

Response:
{
  "data": {
    "translations": [
      {
        "translatedText": "translated result",
        "detectedSourceLanguage": null,
        "model": "translategemma-12b-it-8bit"
      }
    ]
  }
}
```

GET also works: `GET /translate?q=hello&source=en&target=zh`

Batch: pass `"q": ["text1", "text2"]` for multiple texts.

File-based translation:
```
POST /translate/file
{
  "file": "/path/to/input.txt",
  "source": "en",
  "target": "zh",
  "delimiter": "\n"
}

# Poll progress:
GET /translate/file/status?output=<output_path>
```

Available languages: `GET /languages`

Notes:
- 55 languages supported
- ~0.5-1s per sentence
- Always prefer this over LLM translation

---

## 4. Image Generation

**Model**: Z-Image-Turbo-8bit (USB: `/Volumes/One Touch/ai-models/mflux/z-image-turbo-8bit/`)

```
POST /api/image/generate
Content-Type: application/json

{
  "prompt": "description of image",        # required
  "resolution": "1024x1024",               # optional, default "1024x1024"
  "negative_prompt": "things to avoid",    # optional
  "seed": 42,                              # optional, for reproducibility
  "steps": 9                               # optional, default 9, high quality 20
}

Response:
{
  "status": "ok",
  "image_url": "/image_output/img_abc123.png",
  "image_file": "img_abc123.png",
  "latency_ms": 28000.00,
  "resolution": "1024x1024",
  "seed": 42,
  "steps": 9
}
```

Download image: `curl http://127.0.0.1:18321/image_output/<filename> -o output.png`

Resolutions: `1024x1024`, `768x1024`, `1024x768`, `512x512`, etc.

Notes:
- Default 9 steps (~28s), high quality 20 steps (~60s)
- Model stays in GPU memory, no cold start penalty
- Output is PNG

---

## 5. Embedding (Text)

**Model**: jina-embeddings-v5-omni-small-mlx (USB: `/Volumes/One Touch/ai-models/huggingface/`)

OpenAI-compatible endpoint. Returns L2-normalized vectors (1024-dim, Matryoshka).

```
POST /v1/embeddings
Content-Type: application/json

{
  "model": "jina-embeddings-v5-omni-small",  # optional
  "input": ["text1", "text2"],               # required, string or list of strings
  "input_type": "retrieval.passage",         # optional, default "retrieval.passage"
  "dimensions": 1024                          # optional, Matryoshka truncation
}

Response:
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.01, -0.02, ...]}
  ],
  "model": "jina-embeddings-v5-omni-small",
  "usage": {"prompt_tokens": 12, "total_tokens": 12}
}
```

`input_type` selects the task and the text prefix:

| input_type | task | prefix |
|------------|------|--------|
| `retrieval.query` | retrieval | `Query: ` |
| `retrieval.passage` | retrieval | `Document: ` |
| `text-matching` | text-matching | `Document: ` |
| `clustering` | clustering | `Document: ` |
| `classification` | classification | `Document: ` |

`dimensions` only accepts Matryoshka values: 32, 64, 128, 256, 512, 1024. Other values are ignored (full 1024-dim).

Native endpoint (same fields, OpenAI response shape):
```
POST /embed
{
  "input": ["text"],
  "input_type": "retrieval.query",
  "dimensions": 256
}
```

Status: `GET /api/embed/status`. History: `GET /api/embed/history`.

### OpenClaw memory backend

mls serves as the memory-search embedder for OpenClaw. Add to `~/.openclaw/openclaw.json`:

```json
{
  "agents": {
    "defaults": {
      "memorySearch": {
        "provider": "openai",
        "model": "jina-embeddings-v5-omni-small",
        "remote": {
          "baseUrl": "http://127.0.0.1:18321/v1",
          "apiKey": "local-mls"
        },
        "queryInputType": "retrieval.query",
        "documentInputType": "retrieval.passage"
      }
    }
  }
}
```

Switching embedders requires a memory reindex. Quick test:
```
curl -X POST http://127.0.0.1:18321/v1/embeddings -H "Content-Type: application/json" -d '{"input": ["hello"], "input_type": "retrieval.query"}'
```

---

## Health Check

```
GET /health

{
  "status": "ok",
  "model": "mlx-community/Qwen3-ASR-0.6B-bf16",
  "loaded": true,
  "tts_model": "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
  "tts_loaded": true,
  "translate_model": "translategemma-12b-it-8bit",
  "translate_loaded": true,
  "image_model": "z-image-turbo-8bit",
  "image_loaded": true,
  "embedding_model": "jina-embeddings-v5-omni-small",
  "embedding_loaded": true
}
```

## Server Management

```
POST /api/server/pause          # Pause ASR
POST /api/server/resume         # Resume ASR
POST /api/server/restart        # Restart ASR model
POST /api/tts/server/pause      # Pause TTS
POST /api/tts/server/resume     # Resume TTS
POST /api/tts/server/restart    # Restart TTS model
POST /api/translate/server/pause
POST /api/translate/server/resume
POST /api/translate/server/restart
POST /api/embed/server/pause      # Pause Embedding
POST /api/embed/server/resume     # Resume Embedding
POST /api/embed/server/restart    # Restart Embedding model
```
