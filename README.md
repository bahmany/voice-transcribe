# 🎙️ Voice Transcribe (AI)

Record audio from the microphone, save as **MP3**, and transcribe to text using AI — with **real-time streaming**, **speaker diarization**, **drag-and-drop batch transcription**, and a clean minimal GUI.

Supports **English** and **Persian (Farsi)**, runs on local GPU (faster-whisper) or cloud (OpenRouter), and has proxy support for API calls and model downloads.

---

## ✨ Features

### Recording
- **Record / Stop / Resume** — state-machine record button. Stop, then click **Resume** to continue recording into the same file seamlessly. Click **New** to discard and start fresh.
- **Timer** — shows recording duration (accumulated across resume segments).
- **Audio level meter** — visual feedback of mic input.
- **MP3 saving** — recordings automatically saved as MP3 (via ffmpeg).

### Transcription
- **Drag & drop** — drop one or more audio files anywhere on the window to queue them.
- **Parallel batch transcription** — files run concurrently (configurable parallel jobs). Cloud defaults to 4 parallel jobs; local GPU forces 1 to avoid VRAM contention.
- **Per-file status icons** — ⏳ queued · ▶ transcribing · 🎙 diarizing · ✓ done · ✗ error/cancelled.
- **Overall batch progress bar** + animated loading spinner with live status.
- **Cancel** button — stops queued jobs; in-flight jobs finish gracefully.
- **Model caching** — Whisper and pyannote models load once per batch and are reused across all files.

### Backends
- **Local faster-whisper** (default) — GPU-accelerated via CTranslate2 (float16), free and offline. ~87× realtime on an RTX 5080.
- **OpenRouter STT API** (optional) — cloud, paid. Requires credits at https://openrouter.ai/credits.

### Real-time streaming
When "Real-time" is checked (off by default):
- Audio is recorded continuously.
- **Adaptive VAD** detects natural speech pauses to segment utterances.
- Each complete utterance is transcribed with `beam_size=5` for high accuracy.
- Previous transcription is passed as `initial_prompt` for context continuity.
- Partial results shown every 3s for long utterances.

### Speaker diarization
When "Diarize" is checked:
- After transcription, `pyannote.audio` identifies speakers.
- Each segment is labeled: `[SPEAKER_00]`, `[SPEAKER_01]`, etc.
- Set the number of speakers in the spin box (0 = auto-detect).

### Other
- **Language selection** — auto / en / fa / ar / fr / de / es / zh.
- **Translate to English** — translates non-English speech to English text.
- **Proxy support** — defaults to `127.0.0.1:3104`, used for API calls and model downloads.
- **Copy / Save .txt / Save .mp3 / Open folder** actions.
- **Transcription history** — logged to `~/.config/voice_transcribe/history.jsonl`.

---

## 🚀 Quick start

### Prerequisites
- Python 3.10+
- An NVIDIA GPU (recommended) or CPU
- `ffmpeg` installed and on `PATH`
- A microphone

### Install

```bash
git clone https://github.com/bahmany/voice-transcribe.git
cd voice-transcribe
python3 -m venv venv
source venv/bin/activate
pip install faster-whisper sounddevice scipy numpy PyQt6
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-cccl-cu12
pip install torch torchaudio pyannote.audio   # for speaker diarization
```

### Run the GUI

```bash
./voice_transcribe_gui
```

Or run the CLI:

```bash
./voice_transcribe record              # interactive record + transcribe
./voice_transcribe record --duration 10
./voice_transcribe file /path/to/audio.mp3
./voice_transcribe record --translate  # Persian -> English
./voice_transcribe record --whisper-model base
./voice_transcribe record --backend openrouter --stt-model qwen/qwen3-asr-flash-2026-02-10
./voice_transcribe models
./voice_transcribe history
```

---

## ⚙️ Configuration

| Item | Location |
|---|---|
| Recordings | `~/.config/voice_transcribe/recordings/` (WAV + MP3) |
| History log | `~/.config/voice_transcribe/history.jsonl` |
| OpenRouter API key (cloud backend) | `~/.config/voice_transcribe/api_key.txt` (chmod 600) or `OPENROUTER_API_KEY` env var |
| HuggingFace token (diarization) | `~/.config/voice_transcribe/hf_token.txt` (chmod 600) or `HF_TOKEN` env var |

### Diarization setup
1. Get a HuggingFace token: https://huggingface.co/settings/tokens
2. Save it: `echo 'hf_xxx' > ~/.config/voice_transcribe/hf_token.txt && chmod 600 ~/.config/voice_transcribe/hf_token.txt`
3. Accept the model terms at:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0

---

## 🧰 Files

| File | Description |
|---|---|
| `voice_transcribe_gui.py` | PyQt6 GUI application (main) |
| `voice_transcribe_gui` | bash wrapper that activates the venv and launches the GUI |
| `voice_transcribe.py` | CLI version |
| `voice_transcribe` | bash wrapper for the CLI |
| `voice-transcribe.desktop` | desktop/application launcher |
| `voice-transcribe.svg` | icon |

---

## 🖥️ CUDA libraries

`ctranslate2` (used by faster-whisper) needs CUDA 12 libraries (`libcublas.so.12`, `libcudart.so.12`, `libcudnn.so.9`). These are bundled in the venv via the `nvidia-*-cu12` pip packages.

`torch` (for `pyannote.audio`) bundles its own CUDA libraries.

The wrapper scripts (`voice_transcribe_gui`, `voice_transcribe`) automatically set `LD_LIBRARY_PATH`. If you run the Python scripts directly, set it manually:

```bash
VENV=./venv/lib/python3.14/site-packages/nvidia
export LD_LIBRARY_PATH="$VENV/cublas/lib:$VENV/cuda_runtime/lib:$VENV/cudnn/lib:$LD_LIBRARY_PATH"
```

---

## 📄 License

MIT — see [LICENSE](LICENSE).
