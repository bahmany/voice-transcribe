# Voice Transcribe - AI Voice Recorder

Records audio from the microphone, saves as **MP3**, and transcribes to text
using AI. Supports **English** and **Persian (Farsi)**. Has a proper GUI window
with a record button. **Real-time streaming** and **speaker diarization**
(multiple speakers) support. Proxy support for API calls and model downloads.

## GUI Application (main)

```bash
./voice_transcribe_gui
```

Or double-click "Voice Transcribe (AI)" on the Desktop or in the application menu.

### GUI features
- **Minimal light UI** — forced white theme via Fusion style + explicit light
  QPalette (no system dark theme override). Clean layout with only essential
  controls visible. Default window 700×720.
- **Record / Pause / Resume button** — single primary button with clear state
  machine:
  - `● Record` (idle, red) → click to start recording
  - `⏸ Pause` (recording, green) → click to pause
  - `▶ Resume` (paused, blue) → click to resume
  - `● New Recording` (stopped, red) → click to discard and start fresh
- **Stop button** — appears only while recording or paused (orange). Click to
  finalize the recording. The recording is then auto-added to the file list.
- **Live checkbox** — unchecked by default. When checked, enables real-time
  streaming transcription (text appears as you speak). When paused in live
  mode, the transcribed text so far remains visible in the output area.
- **Timer** — shows recording duration (accumulated across pause/resume)
- **Audio level meter** — thin bar under the record button
- **Loading indicator** — animated spinner with live status text appears
  whenever transcription / diarization / MP3 conversion is running.
- **MP3 saving** — recordings automatically saved as MP3 via ffmpeg in a
  **background thread** (non-blocking UI).
- **Transcribe Recorded button** — transcribes the current recording and/or
  all files in the file list. Disabled until there's something to transcribe.
- **Open Files button** — opens a file dialog to import audio files. Files
  can also be drag-and-dropped anywhere on the window.
- **File list** — shows imported/recorded files with per-file status icons:
  ⏳ queued · ▶ transcribing · 🎙 diarizing · ✓ done · ✗ error/cancelled.
  Visible only when files exist. Cancel/Remove/Clear buttons manage the list.
- **Parallel batch transcription** — transcribes all files in parallel
  (configurable in Advanced). Cloud: 4 jobs default. Local GPU: forced to 1.
  Models are cached across files in a batch.
- **Output text area** — dominant area showing transcription results. Each
  file's result has a `===== filename =====` header.
- **Bottom actions** — Copy, Save .txt, Save .mp3, Folder, Clear.
- **Advanced panel** (⚙ button, hidden by default) — all advanced settings:
  - Backend selection (local Whisper GPU / OpenRouter cloud API)
  - Whisper model selection (tiny/base/small/medium/large-v3/large-v3-turbo)
  - STT model selection (for cloud backend)
  - Language selection (auto/en/fa/ar/fr/de/es/zh)
  - Translate to English
  - Speaker diarization + speakers spin box (0 = auto-detect)
  - Parallel jobs
  - Proxy field (defaults to `127.0.0.1:3104`)
- **Multi-threaded** — all long operations run in background QThreads:
  recording, real-time streaming, transcription, diarization, MP3 conversion.
  UI never blocks.

## Real-time streaming

When the "Live" checkbox is checked:
- Audio is recorded continuously
- **Adaptive VAD** detects natural speech pauses (silence) to segment utterances
- Noise floor adapts to your microphone level automatically
- Each complete utterance is transcribed with beam_size=5 for high accuracy
- Previous transcription is passed as `initial_prompt` for context continuity
- Partial results shown every 3s for long utterances
- Uses faster-whisper on GPU (very fast, minimal latency)
- After stopping, MP3 is saved
- If diarization is also enabled, a full re-transcription + diarization runs after stopping

### How it works
1. Accumulates audio in a buffer
2. Computes RMS energy every 0.3s
3. Tracks noise floor (10th percentile of recent RMS, 3s window)
4. Speech threshold = noise_floor * 3 + 0.001
5. Silence threshold = noise_floor * 1.5 + 0.0005
6. When 0.7s of silence detected after speech, transcribes the utterance
7. Passes previous text as initial_prompt for context
8. Force-transcribes if utterance exceeds 15s

## Speaker diarization

When "Speaker diarization" is checked:
- After recording stops, pyannote.audio identifies speakers
- Each transcription segment is labeled with the speaker (SPEAKER_00, SPEAKER_01, etc.)
- Output format:
  ```
  [SPEAKER_00] (0.0s)
    Hello, how are you?
  [SPEAKER_01] (2.5s)
    I'm fine, thank you.
  ```
- Set the number of speakers in the spin box (0 = auto-detect)

### Requirements for diarization
1. HuggingFace token saved at `~/.config/voice_transcribe/hf_token.txt`
2. Accept model terms at:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
3. torch + pyannote.audio installed (done)

## Backends

- **Local faster-whisper** (default): GPU-accelerated, free, offline.
  Runs on the RTX 5080 via CTranslate2 (float16). No API key needed.
- **OpenRouter STT API** (optional): cloud, paid.
  Requires credits at https://openrouter.ai/credits.

## Files

- `voice_transcribe_gui.py` — PyQt6 GUI application (main)
- `voice_transcribe_gui` — bash wrapper that activates the venv and launches GUI
- `voice_transcribe.py` — CLI version (also works)
- `voice_transcribe` — bash wrapper for CLI version
- `voice-transcribe.desktop` — desktop/application launcher
- `voice-transcribe.svg` — icon
- `venv/` — Python virtualenv with faster-whisper, sounddevice, scipy, numpy, PyQt6, torch, pyannote.audio

## CLI Usage (alternative to GUI)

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

## Proxy

The proxy field (default `127.0.0.1:3104`) is used for:
- OpenRouter API calls (cloud backend)
- HuggingFace model downloads (pyannote, whisper models)
- Local Whisper inference does NOT use proxy (it's offline)

Set via GUI proxy field, or env vars `HTTP_PROXY` / `HTTPS_PROXY` for CLI.

## Configuration

- Recordings saved to: `~/.config/voice_transcribe/recordings/` (WAV + MP3)
- History log: `~/.config/voice_transcribe/history.jsonl`
- OpenRouter API key (only for cloud backend):
  `~/.config/voice_transcribe/api_key.txt` (chmod 600) or `OPENROUTER_API_KEY` env var
- HuggingFace token (for diarization):
  `~/.config/voice_transcribe/hf_token.txt` (chmod 600) or `HF_TOKEN` env var

## Reinstall deps if needed

```bash
cd /home/mohammad/Documents/install_voice_rec
source venv/bin/activate
pip install faster-whisper sounddevice scipy numpy PyQt6
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-cccl-cu12
pip install torch torchaudio pyannote.audio
```

## CUDA libraries

ctranslate2 (used by faster-whisper) needs CUDA 12 libraries (`libcublas.so.12`,
`libcudart.so.12`, `libcudnn.so.9`). The system has CUDA 13, but ctranslate2
was built against CUDA 12, so we bundle the CUDA 12 libs in the venv via pip
packages (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`, `nvidia-cuda-runtime-cu12`).

torch 2.13.0+cu130 is also installed (for pyannote.audio) and bundles its own
CUDA 13 libraries.

The wrapper scripts (`voice_transcribe_gui`, `voice_transcribe`) automatically
set `LD_LIBRARY_PATH` to include these libs. If you run the Python script
directly (not via the wrapper), you must set it manually:

```bash
VENV=/home/mohammad/Documents/install_voice_rec/venv/lib/python3.14/site-packages/nvidia
export LD_LIBRARY_PATH="$VENV/cublas/lib:$VENV/cuda_runtime/lib:$VENV/cudnn/lib:$LD_LIBRARY_PATH"
```

## Hardware

- GPU: NVIDIA RTX 5080 (16GB VRAM) — CTranslate2 float16, ~87x realtime
- Mic: Alctron K5 USB (card 1)
- ffmpeg: installed at `/usr/bin/ffmpeg` (for WAV→MP3 conversion)
- Also installed: Audacity (GUI audio editor) at `/usr/bin/audacity`
