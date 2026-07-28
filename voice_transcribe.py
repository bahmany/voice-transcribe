#!/usr/bin/env python3
"""
Voice Transcribe - Record audio from microphone and transcribe with AI.

Primary backend: local faster-whisper (GPU-accelerated, free, offline).
  - Excellent English + Persian (Farsi) support
  - Runs on your RTX 5080 faster than real-time
  - No API key or internet required (after model download)

Optional backend: OpenRouter STT API (cloud, paid).
  - Use --backend openrouter
  - Requires credits at https://openrouter.ai/credits

Usage:
  # Interactive record (Enter to start, Enter to stop) -> transcribe
  ./voice_transcribe.py record

  # Record for a fixed duration (seconds)
  ./voice_transcribe.py record --duration 10

  # Transcribe an existing audio file
  ./voice_transcribe.py file /path/to/audio.wav

  # Translate Persian audio to English text (local Whisper)
  ./voice_transcribe.py record --translate

  # Use a specific Whisper model size
  ./voice_transcribe.py record --whisper-model large-v3

  # Use OpenRouter cloud API instead of local
  ./voice_transcribe.py record --backend openrouter --stt-model qwen/qwen3-asr-flash-2026-02-10

  # List available models
  ./voice_transcribe.py models

Configuration:
  OpenRouter API key (only needed for --backend openrouter):
    Set OPENROUTER_API_KEY env var, or create a file at
    ~/.config/voice_transcribe/api_key.txt containing your key.
"""

import argparse
import base64
import json
import os
import sys
import time
import wave
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CONFIG_DIR = Path.home() / ".config" / "voice_transcribe"
API_KEY_FILE = CONFIG_DIR / "api_key.txt"
HISTORY_FILE = CONFIG_DIR / "history.jsonl"
RECORDINGS_DIR = CONFIG_DIR / "recordings"

# Local Whisper model sizes (faster-whisper)
# tiny < base < small < medium < large-v3 (accuracy increases, speed decreases)
WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]
DEFAULT_WHISPER_MODEL = "large-v3"  # best accuracy; RTX 5080 handles it easily

# OpenRouter STT models (only used with --backend openrouter)
DEFAULT_STT_MODEL = "qwen/qwen3-asr-flash-2026-02-10"
STT_MODELS = [
    ("qwen/qwen3-asr-flash-2026-02-10", "Cheapest, excellent Persian + English"),
    ("openai/gpt-4o-mini-transcribe", "Very cheap, fast, multilingual"),
    ("openai/whisper-large-v3", "Best Persian accuracy, slightly pricier"),
    ("nvidia/parakeet-tdt-0.6b-v3", "Fast, good English"),
    ("mistralai/voxtral-mini-transcribe", "Mistral speech model"),
    ("deepgram/nova-3", "Deepgram Nova-3, low latency"),
]

# Audio recording settings - 16 kHz mono WAV is optimal for speech models
SAMPLE_RATE = 16000
CHANNELS = 1

STT_URL = "https://openrouter.ai/api/v1/audio/transcriptions"


def get_api_key() -> str:
    """Load API key from env var or config file (only needed for openrouter backend)."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    if API_KEY_FILE.exists():
        return API_KEY_FILE.read_text().strip()
    sys.exit(
        f"Error: No OpenRouter API key found.\n"
        f"  Set OPENROUTER_API_KEY env var, or save your key to:\n"
        f"  {API_KEY_FILE}\n"
        f"  Get a key at https://openrouter.ai/keys"
    )


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def record_audio(output_path: Path, duration: float | None = None) -> Path:
    """Record audio from the default microphone to a WAV file."""
    import sounddevice as sd
    import numpy as np

    print(f"\n[Recording] sample_rate={SAMPLE_RATE} channels={CHANNELS}")
    if duration is None:
        print("Press ENTER to start recording, ENTER again to stop.")
        input()
        print(">>> Recording... (press ENTER to stop)")
    else:
        print(f">>> Recording for {duration}s...")

    frames = []

    def callback(indata, frame_count, time_info, status):
        if status:
            print(f"[audio status] {status}", file=sys.stderr)
        frames.append(indata.copy())

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            callback=callback,
        ):
            if duration is None:
                input()
            else:
                time.sleep(duration)
    except KeyboardInterrupt:
        pass

    if not frames:
        sys.exit("Error: No audio captured. Check your microphone.")

    audio = np.concatenate(frames, axis=0)
    print(f"[Recorded] {len(audio)/SAMPLE_RATE:.2f}s, {len(audio)} samples")

    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # int16 = 2 bytes
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio.tobytes())

    print(f"[Saved] {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Local transcription (faster-whisper, GPU-accelerated)
# ---------------------------------------------------------------------------

def transcribe_local(
    audio_path: Path,
    whisper_model: str,
    translate: bool = False,
    language: str | None = None,
    device: str = "auto",
) -> str:
    """Transcribe using local faster-whisper (GPU if available)."""
    from faster_whisper import WhisperModel

    # Auto-select device: prefer CUDA, fall back to CPU
    if device == "auto":
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0:
                device = "cuda"
                compute_type = "float16"
            else:
                device = "cpu"
                compute_type = "int8"
        except Exception:
            device = "cpu"
            compute_type = "int8"
    else:
        compute_type = "float16" if device == "cuda" else "int8"

    task = "translate" if translate else "transcribe"
    print(f"\n[Transcribing] backend=local  model={whisper_model}  device={device}  task={task}")

    t0 = time.time()
    model = WhisperModel(whisper_model, device=device, compute_type=compute_type)
    segments, info = model.transcribe(
        str(audio_path),
        task=task,
        language=language,  # None = auto-detect
        beam_size=5,
        vad_filter=True,
    )
    print(f"[Detected language] {info.language} (p={info.language_probability:.2f})")
    print(f"[Audio duration] {info.duration:.2f}s")

    text_parts = []
    for seg in segments:
        text_parts.append(seg.text.strip())
        print(f"  [{seg.start:5.1f}s -> {seg.end:5.1f}s] {seg.text.strip()}")

    elapsed = time.time() - t0
    text = " ".join(text_parts).strip()
    print(f"[Done] {elapsed:.2f}s  (speed: {info.duration/elapsed:.1f}x real-time)")

    log_transcription(audio_path, f"local:{whisper_model}", text,
                      {"device": device, "task": task, "language": info.language})
    return text


# ---------------------------------------------------------------------------
# Cloud transcription (OpenRouter STT API)
# ---------------------------------------------------------------------------

def transcribe_openrouter(
    audio_path: Path,
    stt_model: str,
    language: str | None = None,
) -> str:
    """Send audio file to OpenRouter STT endpoint for transcription."""
    if not audio_path.exists():
        sys.exit(f"Error: Audio file not found: {audio_path}")

    ext = audio_path.suffix.lower().lstrip(".") or "wav"
    fmt_map = {"wave": "wav", "mp4": "m4a", "opus": "ogg"}
    fmt = fmt_map.get(ext, ext)

    audio_bytes = audio_path.read_bytes()
    audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
    api_key = get_api_key()

    payload = {
        "model": stt_model,
        "input_audio": {"data": audio_b64, "format": fmt},
        "temperature": 0,
    }
    if language:
        payload["language"] = language

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    print(f"\n[Transcribing] backend=openrouter  model={stt_model}  language={language or 'auto'}")
    print(f"[Sending] {len(audio_bytes)/1024:.1f} KB audio ({fmt})...")

    import requests
    try:
        resp = requests.post(STT_URL, headers=headers, json=payload, timeout=120)
    except requests.RequestException as e:
        sys.exit(f"Network error: {e}")

    if resp.status_code != 200:
        sys.exit(
            f"API error {resp.status_code}: {resp.text[:500]}\n"
            f"Hint: check your OpenRouter balance at https://openrouter.ai/credits"
        )

    data = resp.json()
    text = data.get("text", "")
    if not text:
        sys.exit(f"Empty transcription. Response: {json.dumps(data, indent=2)[:500]}")

    usage = data.get("usage", {})
    cost = usage.get("cost", 0)
    if cost:
        print(f"[Cost] ${cost}")
    log_transcription(audio_path, f"openrouter:{stt_model}", text, usage)
    return text.strip()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log_transcription(audio_path, model, text, usage):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "audio": str(audio_path),
        "model": model,
        "text": text,
        "usage": usage,
    }
    with HISTORY_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Clipboard helper
# ---------------------------------------------------------------------------

def copy_to_clipboard(text: str):
    try:
        import subprocess
        subprocess.run(["xclip", "-selection", "clipboard"],
                       input=text.encode(), check=False)
        print("Copied to clipboard.")
    except FileNotFoundError:
        try:
            import subprocess
            subprocess.run(["wl-copy"], input=text.encode(), check=False)
            print("Copied to clipboard (wl-copy).")
        except FileNotFoundError:
            print("Install xclip or wl-copy to use --copy.")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def do_transcribe(audio_path, args):
    if args.backend == "openrouter":
        text = transcribe_openrouter(audio_path, args.stt_model, args.language)
    else:
        text = transcribe_local(
            audio_path,
            whisper_model=args.whisper_model,
            translate=args.translate,
            language=args.language,
            device=args.device,
        )
    print("\n" + "=" * 60)
    print("TRANSCRIPTION:")
    print("=" * 60)
    print(text)
    print("=" * 60)
    if args.copy:
        copy_to_clipboard(text)


def cmd_record(args):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    audio_path = RECORDINGS_DIR / f"rec_{ts}.wav"
    record_audio(audio_path, duration=args.duration)
    do_transcribe(audio_path, args)
    print(f"\nAudio saved: {audio_path}")


def cmd_file(args):
    audio_path = Path(args.path).expanduser().resolve()
    do_transcribe(audio_path, args)


def cmd_models(args):
    print("LOCAL Whisper models (free, GPU-accelerated):\n")
    for m in WHISPER_MODELS:
        marker = " (default)" if m == DEFAULT_WHISPER_MODEL else ""
        print(f"  {m}{marker}")
    print("\n  Use with: --whisper-model <name>")
    print("\n---\n\nOpenRouter STT models (cloud, paid, use --backend openrouter):\n")
    for mid, note in STT_MODELS:
        marker = " (default)" if mid == DEFAULT_STT_MODEL else ""
        print(f"  {mid}{marker}")
        print(f"      {note}\n")
    if args.live:
        print("---\n\nLive STT models from OpenRouter:")
        try:
            import requests
            resp = requests.get(
                "https://openrouter.ai/api/v1/models?output_modalities=transcription",
                timeout=15,
            )
            data = resp.json()
            stt = data.get("data", [])
            print(f"\n{len(stt)} STT models available:\n")
            for m in stt:
                mid = m["id"]
                price = m.get("pricing", {}).get("prompt", "?")
                print(f"  {mid}  (prompt=${price}/tok)")
        except Exception as e:
            print(f"  (could not fetch: {e})")


def cmd_setup(args):
    """Save OpenRouter API key to config file."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if args.key:
        key = args.key
    else:
        import getpass
        key = getpass.getpass("Paste your OpenRouter API key: ").strip()
    if not key.startswith("sk-or-v1-"):
        print("Warning: key does not start with 'sk-or-v1-'. Saving anyway.")
    API_KEY_FILE.write_text(key + "\n")
    API_KEY_FILE.chmod(0o600)
    print(f"Saved to {API_KEY_FILE} (chmod 600)")


def cmd_history(args):
    """Show transcription history."""
    if not HISTORY_FILE.exists():
        print("No history yet.")
        return
    lines = HISTORY_FILE.read_text(encoding="utf-8").strip().split("\n")
    for line in lines[-args.last:]:
        r = json.loads(line)
        print(f"\n[{r['ts']}] {r['model']}")
        print(f"  audio: {r['audio']}")
        print(f"  text:  {r['text'][:200]}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def add_transcribe_args(p):
    p.add_argument("--backend", choices=["local", "openrouter"], default="local",
                   help="Transcription backend (default: local faster-whisper)")
    p.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL, choices=WHISPER_MODELS,
                   help=f"Local Whisper model size (default: {DEFAULT_WHISPER_MODEL})")
    p.add_argument("--stt-model", default=DEFAULT_STT_MODEL,
                   help=f"OpenRouter STT model id (default: {DEFAULT_STT_MODEL})")
    p.add_argument("--translate", action="store_true",
                   help="Translate audio to English (local Whisper only)")
    p.add_argument("--language", default=None,
                   help="Language code hint, e.g. 'en', 'fa', 'auto-detect if omitted'")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                   help="Compute device for local Whisper (default: auto)")
    p.add_argument("--copy", action="store_true",
                   help="Copy result to clipboard (needs xclip or wl-copy)")


def main():
    p = argparse.ArgumentParser(
        description="Record & transcribe voice with AI (local Whisper or OpenRouter).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("record", help="Record from mic and transcribe")
    pr.add_argument("--duration", type=float, default=None,
                    help="Seconds to record (default: manual Enter to stop)")
    add_transcribe_args(pr)
    pr.set_defaults(func=cmd_record)

    pf = sub.add_parser("file", help="Transcribe an existing audio file")
    pf.add_argument("path", help="Path to audio file (wav/mp3/flac/m4a/ogg/etc.)")
    add_transcribe_args(pf)
    pf.set_defaults(func=cmd_file)

    pm = sub.add_parser("models", help="List available models")
    pm.add_argument("--live", action="store_true", help="Fetch live STT models from OpenRouter")
    pm.set_defaults(func=cmd_models)

    ps = sub.add_parser("setup", help="Save OpenRouter API key (for --backend openrouter)")
    ps.add_argument("--key", default=None, help="API key (skip prompt)")
    ps.set_defaults(func=cmd_setup)

    ph = sub.add_parser("history", help="Show transcription history")
    ph.add_argument("--last", type=int, default=10, help="Number of recent entries (default: 10)")
    ph.set_defaults(func=cmd_history)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
