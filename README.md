<p align="center">
  <img src="assets/ghost_wordmark.png" alt="GHoSt Terminal - GPU Hosted Static Terminal" width="480">
</p>

# GHoSt Terminal

**By [Wilde Mind Press](https://wildemindpress.com)** · [GHoSt Suite (`ghost.wildemindpress.com`)](https://ghost.wildemindpress.com) · [Latest Windows Release](https://github.com/realkellyspear/ghost-terminal/releases/latest)

**GHoSt Terminal** (**G**PU **Ho**sted **St**atic **Terminal**) is a streamlined, fully local GGUF model loader and desktop chat app for Windows. Drop in a GGUF model, check how it fits your GPU, mount it, and chat. No cloud, no accounts, no telemetry.

<p align="center">
  <img src="assets/terminal-boot-banner.jpg" alt="GHoSt Terminal TrueColor ANSI cyan pixel-art boot banner in Windows PowerShell" width="720">
</p>

## See It in Action

<p align="center">
  <a href="https://youtu.be/Oe9loRo1_8E">
    <img src="https://img.youtube.com/vi/Oe9loRo1_8E/maxresdefault.jpg" alt="Watch the GHoSt Terminal demo on YouTube" width="720">
  </a>
  <br>
  <a href="https://youtu.be/Oe9loRo1_8E"><strong>▶ Watch the GHoSt Terminal Demo on YouTube</strong></a>
</p>

<p align="center">
  <img src="assets/terminal-chat.png" alt="GHoSt Terminal chat interface with rendered Markdown and offline LaTeX math" width="48%">
  <img src="assets/chat_config.png" alt="GHoSt Terminal CONFIG modal with Gemma 4 CHECK FIT VRAM preflight and auto-paired vision mmproj" width="48%">
</p>
<p align="center">
  <img src="assets/terminal-settings.png" alt="GHoSt Terminal SETTINGS modal showing five color themes and opt-in live web search" width="48%">
  <img src="assets/terminal-pdf-chat.png" alt="GHoSt Terminal Paper Light theme with ephemeral PDF attachment card" width="48%">
</p>

## Features

- **Desktop Window & Local Loopback API**: Opens in a native desktop window (pywebview + Microsoft Edge WebView2) backed by a local `llama.cpp` / FastAPI server bound strictly to `127.0.0.1` (auto-selects the first open port starting at `5555`, or override with `GHOST_API_PORT`).
- **Collapsible Sidebar, 5 UI Themes & Custom Icon Packs**: Collapsible left sidebar with live header telemetry (`prefill`, `tok/s`, `ctx %`, `VRAM`), five switchable themes (**GHoSt Cyan**, **Paper Light**, **Phosphor Amber**, **Blood Moon**, and **Stealth Mono**), and customizable PNG icons in `assets/icons/` (defaults to `auto`, using custom icons on GHoSt Cyan and minimalist monochrome line-art SVGs on other themes).
- **Hardware-Aware VRAM Preflight (`CHECK FIT`) & OOM Recovery**: Inspects GGUF tensor and architecture metadata alongside live `nvidia-smi` VRAM availability (plus resident VRAM crediting when previewing swaps) to pick a safe GPU layer count and KV-cache precision (`F16`, `Q8_0`, `Q5_1`, `Q4_0`, independent K/V, plus optional system-RAM KV offload via `offload_kqv`). Automatically steps down KV precision, Flash Attention, or GPU layers on out-of-memory errors instead of crashing loads. Supports standard transformers, hybrid SSM/DeltaNet architectures (such as Qwen3.5 and Qwen3.6), and Gemma 4 (per-layer KV lists, Sliding Window Attention, and tied-KV global layers).
- **Shared Multi-Folder Model Scanner & External Mount**: Reads and writes `%USERPROFILE%\.ghost\suite_paths.json` (`model_dirs`) alongside local `./ghost_models` and optional `GHOST_MODELS_DIR` paths so `GHostPCP`, LM Studio caches, and secondary drives share `.gguf` and `*mmproj*.gguf` files with zero copies. Recursively walks nested repos, resolves Windows junctions, symlinks, and `.lnk` shortcuts, deduplicates by canonical path, groups multi-part split GGUFs, and lets you mount standalone external files directly via **[ MOUNT EXTERNAL FILE... ]**.
- **Built-In Hugging Face GGUF Search & Resumable Downloader**: Inside **[ CONFIG ]**, search Hugging Face GGUF repositories on demand or pick starter presets with HTTP `Range` `.part` resume, automatic multi-part split GGUF fetching (`-00001-of-0000N.gguf`), and 4-byte `GGUF` magic-header validation into your chosen model folder.
- **Rich Markdown & Offline LaTeX Math**: Live-streaming and completed replies render headings, bullet/numbered lists, GFM tables, blockquotes, language-labeled code blocks with one-click **Copy**, and inline/display LaTeX math (`$O(n)$`, `$O(n^2)$`, fractions, roots) 100% offline with zero external CDNs.
- **Vision Models (`mmproj`) & Image Input**: Auto-detects and pairs same-family `*mmproj*.gguf` projectors in `ghost_models/` or linked suite folders via `MTMDChatHandler` (with eager mount validation, manual override, or text-only mode in **[ CONFIG ]**), supporting **`[ + IMG ]`**, `Ctrl+V` screenshot paste, and drag-and-drop.
- **Ephemeral Chat Document Upload (`[ + FILE ]`)**: Extracts text in-memory from `.pdf`, `.html`, `.txt`, `.md`, `.csv`, `.json`, `.log`, YAML/XML, and code files (up to 20 MB, condensed cleanly for long files) and displays collapsible attachment cards in chat without writing to any database.
- **Opt-In Live Web Search & SSRF-Safe URL Reader**: Strictly `WEB: OFF` by default, toggle on in the composer or **[ SETTINGS ]** for free DuckDuckGo + Wikipedia search, self-hosted SearXNG, Brave, or Tavily, plus clickable source pills and SSRF protection blocking local/private network URLs.
- **Flash Attention & RAM KV Offload Toggles**: Enabled by default in **[ CONFIG ]** for faster inference and to unlock quantized KV-cache compression when VRAM is tight (uncheck Flash Attention as a compatibility fallback, or uncheck **Keep KV cache in VRAM** to park weights on GPU and KV cache in system RAM).
- **Full Sampler Suite (DRY, XTC, Mirostat & Core Samplers)**: Temperature, Top P, Top K, Min P, Repetition Penalty, Presence Penalty, DRY anti-loop penalty (`dry_multiplier`, `dry_base`, `dry_allowed_length`), XTC (`xtc_probability`, `xtc_threshold`), Mirostat v1/v2, Seed, Maximum Response Tokens, Stop Sequences, Context Length, and Chat Template selection (`auto` or manual override).
- **Clean System Prompt**: Left blank by default so your models behave cleanly out of the box, or enter your own system prompt when needed.
- **Chat Controls**: Streaming responses with per-message **Stop**, **Read aloud** (speaker icon), **Copy**, **Edit**, **Redo**, and **Delete**.
- **Two-Way Offline Voice (Whisper STT + Piper TTS)**: Click **`[ MIC ]`** in the composer to dictate via bundled offline `Whisper-Base.en` int8 ONNX on CPU (0 GB GPU VRAM, configurable microphone device + signal test in **[ SETTINGS ]**). Read replies aloud offline with [Piper](https://github.com/OHF-Voice/piper1-gpl) (**Silas** and **Kara** download automatically on first click and cache in `piper_models/`).
- **Unified Reasoning Tag Normalization**: Normalizes `<think>`, `<thought>`, `[THINK]`, and OpenAI Harmony (`<|channel|>analysis`, `commentary`, `final`) blocks across streaming and non-streaming output so hidden chain-of-thought never leaks into Piper TTS playback or tool logs while toggleable in **[ CONFIG ]**.
- **OpenAI & Anthropic API Compatibility + Engine Diagnostics**: Exposes local `POST /v1/chat/completions` and `POST /v1/messages` (Anthropic Messages format with streaming SSE, tool schemas, and base64 images) on `127.0.0.1`, plus `[ INFO ]` inspection of the active `llama-cpp-python` and `llama.cpp` engine versions.
- **Persistent Settings**: Saved locally in `ghost_terminal_settings.json` beside the executable.

---

## Performance & Benchmarks

Head-to-head comparison measured on an **NVIDIA GeForce RTX 5060 Ti** (`16 GB` VRAM) running `DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.i1-Q5_K_M.gguf` (`6.19 GiB`) across three deterministic prompts (`temperature=0`, `seed=42`, `max_tokens=256`, `stream=True`, thinking disabled via `show_reasoning=False` / `--jinjathink false`).

**Matched Engine Configuration:** `33 / 33` GPU layers · `F16` KV cache · `8192` context · `512` batch size · Flash Attention `ON` · identical token counts (`207`, `256`, `256`) and output prefixes on both servers.

- **Model Mount / Cold Startup:** `2.68 s` (GHoSt Terminal `POST /v1/load` on an active Python/API process) vs. `35.64 s` (KoboldCpp `v1.125.1` standalone single-EXE cold unpack + startup + model load).

| Prompt (`in` / `out` tokens) | Metric | GHoSt Terminal (`--api-only`) | KoboldCpp `v1.125.1` |
| :--- | :--- | ---: | ---: |
| **Short** (`39` / `207`) | **Client TTFT** *(time to first token)* | **0.061 s** | 0.435 s |
| | **Decode Speed** | **60.0 tok/s** | 50.1 tok/s |
| | **Total Wall Time** | **3.513 s** | 4.417 s |
| | **Peak VRAM** *(Total / Delta)* | 7,392 MiB *(+6,521 MiB)* | **7,170 MiB *(+6,304 MiB)*** |
| **Medium** (`100` / `256`) | **Client TTFT** *(time to first token)* | **0.079 s** | 0.627 s |
| | **Decode Speed** | **60.1 tok/s** | 50.2 tok/s |
| | **Total Wall Time** | **4.342 s** | 5.875 s |
| | **Peak VRAM** *(Total / Delta)* | 7,324 MiB *(+6,453 MiB)* | **7,167 MiB *(+6,301 MiB)*** |
| **Long** (`1,528` / `256`) | **Client TTFT** *(time to first token)* | **0.543 s** | 0.657 s |
| | **Decode Speed** | **59.8 tok/s** | 49.7 tok/s |
| | **Total Wall Time** | **4.823 s** | 5.938 s |
| | **Peak VRAM** *(Total / Delta)* | 7,302 MiB *(+6,431 MiB)* | **7,171 MiB *(+6,305 MiB)*** |

*(KoboldCpp `v1.125.1` ran via `--skiplauncher --usecublas --contextsize 8192 --gpulayers 33 --quantkv f16 --batchsize 512 --jinjathink false`; decode speeds reflect GHoSt Terminal's `ghost_meta.tok_per_sec` and KoboldCpp's `/api/extra/perf` `last_eval_speed`.)*

---

## Quick Start

### Option A: Download the Standalone Windows Release (Recommended)

1. Download and extract **`GHoSt-Terminal-v1.2.0-win64.zip`** from Releases.
2. Copy one or more `.gguf` model files into the extracted `ghost_models/` folder.
3. Double-click **`GHoSt-Terminal.exe`**.
4. In **[ CONFIG ]**, select your model, click **CHECK FIT** (optional) and **MOUNT**, then click **CLOSE** (or **SAVE SETTINGS & CLOSE**) to start chatting.

- **UNLOAD** releases the resident model and frees VRAM while keeping your chat on screen.
- **NEW CHAT** clears the transcript and resets the model's active KV/context state without unloading the model.
- **SAVE & CLEAR** exports the conversation to a local Markdown transcript file before clearing the chat.

### Option B: Run From Python Source

Requires Python 3.11 on Windows (install CUDA-enabled `llama-cpp-python` + `nvidia-cublas` if using an NVIDIA GPU).

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python ghost_terminal.py
```

To run only the local OpenAI-compatible API + web UI without opening the desktop window:

```powershell
python ghost_terminal.py --api-only
```

Optional environment variables:
- `GHOST_API_PORT`: override the default port (`5555`, or next free port up to `5574`).
- `GHOST_BACKEND`: force `auto` (default), `cuda`, `vulkan`, or `cpu`.

---

## Build & Package From Source

### Build `GHoSt-Terminal.exe`

```powershell
python build_terminal.py
```

`build_terminal.py` automatically switches to `./.venv` if present and requires CUDA `llama-cpp-python` (`ggml-cuda.dll` + `cublas`) by default (pass `--cpu-only` if you intentionally want a CPU-only build). It outputs `GHoSt-Terminal.exe` and stages external backend DLLs into `backends/`.

Run the focused regression tests without loading a model:

```powershell
python -m unittest discover -s tests -v
```

### Create a Clean Distributable Release `.zip`

```powershell
python package_release.py
```

This stages files in a temporary directory and writes **`../GHoSt-Terminal-v1.2.0-win64.zip`** containing:

```text
GHoSt-Terminal/
  GHoSt-Terminal.exe
  README.md
  LICENSE
  THIRD_PARTY_NOTICES.md
  assets/
  backends/            cpu/ and cuda/ runtime DLLs
  ghost_models/        drop your *.gguf files here
  piper_models/        MODEL_CARDs + README (voices download on first use)
  stt_model/           bundled offline Whisper-Base.en ONNX speech-to-text
  source/              complete first-party source code
```

No `.gguf` model files, personal settings, or logs are included in the release archive.

### Backend Packaging Status

The builder externalizes the prebuilt DLLs from `llama-cpp-python` and `nvidia-cublas` into `backends/cpu` and `backends/cuda` rather than embedding the CUDA runtime inside the EXE. Verified on NVIDIA Windows hardware (RTX 5060 Ti); CPU-only machines without the linked CUDA/cuBLAS DLLs and Vulkan hardware are not yet certified.

---

## Privacy

The server binds to `127.0.0.1` only with zero telemetry. When `WEB: OFF` (the default), nothing leaves your machine except the one-time download of a selected Piper voice from `rhasspy/piper-voices` on Hugging Face the first time you click the speaker button. Enabling live web access is strictly opt-in per toggle, and the SSRF guard blocks local, loopback, and private network URLs.

Browser requests from other origins are rejected. The local API is not authenticated, so other programs running on the same machine can still access it; only run trusted local software while it is active.

## License

GHoSt Terminal's first-party code is licensed under **GPL-3.0-or-later** — see [LICENSE](LICENSE). Third-party components and voice models retain their respective licenses — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

***

### WILDE MIND PRESS // THE CLOUD IS A CAGE. WE BUILD THE BUNKER.

**Hub & Tools**
[Wilde Mind Press](https://wildemindpress.com) | [GHoSt Suite](https://ghost.wildemindpress.com) | [GET GHOSTED](https://ghosted.wildemindpress.com)

**Open Source Repositories**
[GHostPCP](https://github.com/realkellyspear/GHostPCP) | [GHoSt Terminal](https://github.com/realkellyspear/ghost-terminal) | [Resurrection Portal (GET GHOSTED)](https://github.com/realkellyspear/resurrection-portal)

**Dispatches & Socials**
[Substack](https://substack.com/@wildemindpress) | [Medium](https://medium.com/@realkellyspear) | [X](https://x.com/realkellyspear) | [LinkedIn](https://www.linkedin.com/in/realkellyspear)

**Direct Contact**
General: [info@wildemindpress.com](mailto:info@wildemindpress.com) | Kelly Spear: [kellyspear@wildemindpress.com](mailto:kellyspear@wildemindpress.com)
