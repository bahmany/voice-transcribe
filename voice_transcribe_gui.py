#!/usr/bin/env python3
"""
Voice Transcribe GUI - A PyQt6 window for recording voice, saving MP3,
and transcribing to text using local Whisper (GPU) or OpenRouter API.

Minimal light UI:
  - One Record / Pause / Resume button + a Stop button
  - Live checkbox (off by default) for real-time streaming transcription
  - Transcribe Recorded button
  - Open Files button (import audio files)
  - Large output text area
  - All advanced settings (backend, model, language, diarize, proxy, etc.)
    hidden behind an Advanced toggle
  - All long operations run in background threads (multi-threaded)
"""

import json
import os
import subprocess
import sys
import time
import wave
import base64
import tempfile
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QMutex
from PyQt6.QtGui import QFont, QIcon, QTextCursor, QPalette, QColor
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QTextEdit, QComboBox, QCheckBox, QLineEdit,
    QFileDialog, QMessageBox, QFormLayout, QProgressBar,
    QStatusBar, QSpinBox, QListWidget, QListWidgetItem,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CONFIG_DIR = Path.home() / ".config" / "voice_transcribe"
API_KEY_FILE = CONFIG_DIR / "api_key.txt"
HF_TOKEN_FILE = CONFIG_DIR / "hf_token.txt"
HISTORY_FILE = CONFIG_DIR / "history.jsonl"
RECORDINGS_DIR = CONFIG_DIR / "recordings"

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]
DEFAULT_WHISPER_MODEL = "large-v3"

STT_MODELS = [
    "qwen/qwen3-asr-flash-2026-02-10",
    "openai/gpt-4o-mini-transcribe",
    "openai/whisper-large-v3",
    "nvidia/parakeet-tdt-0.6b-v3",
    "mistralai/voxtral-mini-transcribe",
    "deepgram/nova-3",
]
DEFAULT_STT_MODEL = "qwen/qwen3-asr-flash-2026-02-10"

SAMPLE_RATE = 16000
CHANNELS = 1
STT_URL = "https://openrouter.ai/api/v1/audio/transcriptions"
DEFAULT_PROXY = "127.0.0.1:3104"

AUDIO_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".webm",
    ".aac", ".wma", ".aiff", ".aif", ".mp4", ".mov", ".mkv",
}

DEFAULT_PARALLEL_LOCAL = 1
DEFAULT_PARALLEL_CLOUD = 4
MAX_PARALLEL = 16

DEFAULT_REALTIME_STREAMING = False

REALTIME_POLL_SECONDS = 0.3
REALTIME_MIN_UTTERANCE = 0.3
REALTIME_MAX_UTTERANCE = 15.0
REALTIME_SILENCE_DURATION = 0.7
REALTIME_PARTIAL_INTERVAL = 3.0
REALTIME_BEAM_SIZE = 5
REALTIME_VAD_PARAMETERS = {
    "threshold": 0.5,
    "min_silence_duration_ms": 500,
    "speech_pad_ms": 200,
}
REALTIME_NOISE_HISTORY_SECONDS = 3.0
REALTIME_NOISE_PERCENTILE = 10


def get_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    if API_KEY_FILE.exists():
        return API_KEY_FILE.read_text().strip()
    return ""


def get_hf_token() -> str:
    key = os.environ.get("HF_TOKEN", "").strip()
    if key:
        return key
    if HF_TOKEN_FILE.exists():
        return HF_TOKEN_FILE.read_text().strip()
    return ""


def get_proxy_url(proxy_str: str) -> str:
    proxy_str = proxy_str.strip()
    if not proxy_str:
        return ""
    if not proxy_str.startswith("http"):
        proxy_str = "http://" + proxy_str
    return proxy_str


# ---------------------------------------------------------------------------
# Model caches (mutex-protected for concurrent access)
# ---------------------------------------------------------------------------

_WHISPER_CACHE = {}
_WHISPER_CACHE_LOCK = QMutex()
_DIARIZE_PIPELINE_CACHE = {}
_DIARIZE_CACHE_LOCK = QMutex()


def get_whisper_model(model_name: str, device: str, compute_type: str):
    key = (model_name, device, compute_type)
    _WHISPER_CACHE_LOCK.lock()
    try:
        if key in _WHISPER_CACHE:
            return _WHISPER_CACHE[key]
    finally:
        _WHISPER_CACHE_LOCK.unlock()

    from faster_whisper import WhisperModel
    model = WhisperModel(model_name, device=device, compute_type=compute_type)

    _WHISPER_CACHE_LOCK.lock()
    try:
        if key in _WHISPER_CACHE:
            del model
            model = _WHISPER_CACHE[key]
        else:
            _WHISPER_CACHE[key] = model
        return model
    finally:
        _WHISPER_CACHE_LOCK.unlock()


def get_diarize_pipeline(hf_token: str):
    _DIARIZE_CACHE_LOCK.lock()
    try:
        if hf_token in _DIARIZE_PIPELINE_CACHE:
            return _DIARIZE_PIPELINE_CACHE[hf_token]
    finally:
        _DIARIZE_CACHE_LOCK.unlock()

    from pyannote.audio import Pipeline
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1", token=hf_token,
    )
    try:
        import torch
        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
    except Exception:
        pass

    _DIARIZE_CACHE_LOCK.lock()
    try:
        if hf_token in _DIARIZE_PIPELINE_CACHE:
            del pipeline
            pipeline = _DIARIZE_PIPELINE_CACHE[hf_token]
        else:
            _DIARIZE_PIPELINE_CACHE[hf_token] = pipeline
        return pipeline
    finally:
        _DIARIZE_CACHE_LOCK.unlock()


def resolve_device_compute():
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


# ---------------------------------------------------------------------------
# Recording thread (standard mode) — supports pause / resume / stop
# ---------------------------------------------------------------------------

class RecordingThread(QThread):
    """Records audio from microphone in a background thread.

    Supports pause/resume: when paused, audio capture continues but frames
    are discarded. When resumed, recording continues appending to the buffer.
    """
    level_update = pyqtSignal(float)
    error = pyqtSignal(str)
    paused_state = pyqtSignal(bool)

    def __init__(self, output_wav: str):
        super().__init__()
        self.output_wav = output_wav
        self._stop = False
        self._paused = False

    def stop(self):
        self._stop = True

    def pause(self):
        self._paused = True
        self.paused_state.emit(True)

    def resume(self):
        self._paused = False
        self.paused_state.emit(False)

    def is_paused(self):
        return self._paused

    def run(self):
        try:
            import sounddevice as sd
            import numpy as np
        except ImportError as e:
            self.error.emit(f"Missing audio library: {e}")
            return

        frames = []

        def callback(indata, frame_count, time_info, status):
            if self._stop:
                return
            if not self._paused:
                frames.append(indata.copy().flatten())
                level = float(np.abs(indata).max()) / 32768.0
            else:
                level = 0.0
            self.level_update.emit(level)

        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS,
                                dtype="int16", callback=callback):
                while not self._stop:
                    time.sleep(0.05)
        except Exception as e:
            self.error.emit(f"Recording error: {e}")
            return

        if not frames:
            self.error.emit("No audio captured. Check your microphone.")
            return

        audio = np.concatenate(frames, axis=0)
        with wave.open(self.output_wav, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio.tobytes())


# ---------------------------------------------------------------------------
# Real-time recording + streaming transcription thread — with pause support
# ---------------------------------------------------------------------------

class RealtimeStreamThread(QThread):
    """Records audio and transcribes in real-time using VAD-based utterance
    detection. Supports pause/resume."""
    level_update = pyqtSignal(float)
    partial_text = pyqtSignal(str)
    error = pyqtSignal(str)
    finished_recording = pyqtSignal(str)
    paused_state = pyqtSignal(bool)

    def __init__(self, output_wav: str, whisper_model: str, translate: bool,
                 language: str, proxy: str):
        super().__init__()
        self.output_wav = output_wav
        self.whisper_model = whisper_model
        self.translate = translate
        self.language = language if language and language != "auto" else None
        self.proxy = proxy
        self._stop = False
        self._paused = False

    def stop(self):
        self._stop = True

    def pause(self):
        self._paused = True
        self.paused_state.emit(True)

    def resume(self):
        self._paused = False
        self.paused_state.emit(False)

    def is_paused(self):
        return self._paused

    def run(self):
        try:
            import sounddevice as sd
            import numpy as np
        except ImportError as e:
            self.error.emit(f"Missing audio library: {e}")
            return

        if self.proxy:
            proxy_url = get_proxy_url(self.proxy)
            os.environ["HTTP_PROXY"] = proxy_url
            os.environ["HTTPS_PROXY"] = proxy_url
            os.environ["http_proxy"] = proxy_url
            os.environ["https_proxy"] = proxy_url

        try:
            device, compute_type = resolve_device_compute()
            model = get_whisper_model(self.whisper_model, device, compute_type)
            task = "translate" if self.translate else "transcribe"
        except Exception as e:
            self.error.emit(f"Failed to load Whisper model: {e}")
            return

        all_frames = []
        consumed_samples = 0
        utterance_buffer = np.array([], dtype=np.int16)
        silence_start = None
        utterance_start_time = None
        last_partial_time = 0
        previous_text = ""
        committed_parts = []
        rms_history = []
        noise_floor = 0.002

        def compute_rms(audio_chunk):
            if len(audio_chunk) == 0:
                return 0.0
            return float(np.sqrt(np.mean((audio_chunk.astype(np.float32) / 32768.0) ** 2)))

        def update_noise_floor(current_rms):
            nonlocal noise_floor
            now = time.time()
            rms_history.append((now, current_rms))
            cutoff = now - REALTIME_NOISE_HISTORY_SECONDS
            while rms_history and rms_history[0][0] < cutoff:
                rms_history.pop(0)
            if len(rms_history) >= 5:
                values = [r for _, r in rms_history]
                noise_floor = max(float(np.percentile(values, REALTIME_NOISE_PERCENTILE)), 0.0005)

        def get_speech_threshold():
            return noise_floor * 3.0 + 0.001

        def get_silence_threshold():
            return noise_floor * 1.5 + 0.0005

        def transcribe_utterance(audio_data):
            nonlocal previous_text
            if len(audio_data) < int(SAMPLE_RATE * REALTIME_MIN_UTTERANCE):
                return ""
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_wav = tmp.name
            try:
                with wave.open(tmp_wav, "wb") as wf:
                    wf.setnchannels(CHANNELS)
                    wf.setsampwidth(2)
                    wf.setframerate(SAMPLE_RATE)
                    wf.writeframes(audio_data.tobytes())
                prompt = previous_text[-200:] if previous_text else None
                segments, info = model.transcribe(
                    tmp_wav,
                    task=task,
                    language=self.language,
                    beam_size=REALTIME_BEAM_SIZE,
                    vad_filter=True,
                    vad_parameters=REALTIME_VAD_PARAMETERS,
                    initial_prompt=prompt,
                    condition_on_previous_text=True,
                    without_timestamps=True,
                    no_speech_threshold=0.6,
                )
                text = " ".join(s.text.strip() for s in segments).strip()
                if text:
                    previous_text = (previous_text + " " + text).strip()
                return text
            except Exception:
                return ""
            finally:
                try:
                    os.unlink(tmp_wav)
                except Exception:
                    pass

        def callback(indata, frame_count, time_info, status):
            if self._stop:
                return
            if not self._paused:
                all_frames.append(indata.copy().flatten())
                level = float(np.abs(indata).max()) / 32768.0
            else:
                level = 0.0
            self.level_update.emit(level)

        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS,
                                dtype="int16", callback=callback):
                while not self._stop:
                    time.sleep(REALTIME_POLL_SECONDS)

                    if self._paused:
                        # While paused, don't process audio but keep the loop alive
                        continue

                    if not all_frames:
                        continue

                    current_audio = np.concatenate(all_frames, axis=0)
                    new_samples = current_audio[consumed_samples:]
                    consumed_samples = len(current_audio)

                    if len(new_samples) == 0:
                        continue

                    utterance_buffer = np.concatenate([utterance_buffer, new_samples])

                    tail_len = min(len(utterance_buffer), int(SAMPLE_RATE * 0.3))
                    tail = utterance_buffer[-tail_len:]
                    current_rms = compute_rms(tail)
                    update_noise_floor(current_rms)

                    speech_thresh = get_speech_threshold()
                    silence_thresh = get_silence_threshold()
                    is_silence = current_rms < silence_thresh

                    utterance_duration = len(utterance_buffer) / SAMPLE_RATE

                    if is_silence:
                        if silence_start is None:
                            silence_start = time.time()
                        silence_elapsed = time.time() - silence_start
                        if (silence_elapsed >= REALTIME_SILENCE_DURATION and
                                utterance_duration >= REALTIME_MIN_UTTERANCE):
                            text = transcribe_utterance(utterance_buffer)
                            if text:
                                committed_parts.append(text)
                                full_text = " ".join(committed_parts)
                                self.partial_text.emit(full_text)
                            utterance_buffer = np.array([], dtype=np.int16)
                            silence_start = None
                            utterance_start_time = None
                    else:
                        silence_start = None
                        if utterance_start_time is None:
                            utterance_start_time = time.time()
                        now = time.time()
                        if (utterance_duration > REALTIME_PARTIAL_INTERVAL and
                                now - last_partial_time > REALTIME_PARTIAL_INTERVAL):
                            last_partial_time = now
                            text = transcribe_utterance(utterance_buffer)
                            if text:
                                full_text = " ".join(committed_parts + [text])
                                self.partial_text.emit(full_text)
                        if utterance_duration >= REALTIME_MAX_UTTERANCE:
                            text = transcribe_utterance(utterance_buffer)
                            if text:
                                committed_parts.append(text)
                                full_text = " ".join(committed_parts)
                                self.partial_text.emit(full_text)
                            utterance_buffer = np.array([], dtype=np.int16)
                            silence_start = None
                            utterance_start_time = None

        except Exception as e:
            self.error.emit(f"Recording error: {e}")
            return
        finally:
            if len(utterance_buffer) >= int(SAMPLE_RATE * REALTIME_MIN_UTTERANCE):
                text = transcribe_utterance(utterance_buffer)
                if text:
                    committed_parts.append(text)

            if all_frames:
                full_audio = np.concatenate(all_frames, axis=0)
                with wave.open(self.output_wav, "wb") as wf:
                    wf.setnchannels(CHANNELS)
                    wf.setsampwidth(2)
                    wf.setframerate(SAMPLE_RATE)
                    wf.writeframes(full_audio.tobytes())

                if committed_parts:
                    self.partial_text.emit(" ".join(committed_parts))

                self.finished_recording.emit(self.output_wav)
            else:
                self.error.emit("No audio captured.")


# ---------------------------------------------------------------------------
# Local transcription thread (post-recording)
# ---------------------------------------------------------------------------

class LocalTranscribeThread(QThread):
    finished = pyqtSignal(str, str, list)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, audio_path: str, model_name: str, translate: bool,
                 language: str, proxy: str):
        super().__init__()
        self.audio_path = audio_path
        self.model_name = model_name
        self.translate = translate
        self.language = language if language and language != "auto" else None
        self.proxy = proxy

    def run(self):
        try:
            if self.proxy:
                proxy_url = get_proxy_url(self.proxy)
                os.environ["HTTP_PROXY"] = proxy_url
                os.environ["HTTPS_PROXY"] = proxy_url
                os.environ["http_proxy"] = proxy_url
                os.environ["https_proxy"] = proxy_url

            self.progress.emit("Loading Whisper model...")
            device, compute_type = resolve_device_compute()
            model = get_whisper_model(self.model_name, device, compute_type)
            task = "translate" if self.translate else "transcribe"
            self.progress.emit(f"Transcribing on {device}...")

            segments, info = model.transcribe(
                self.audio_path,
                task=task,
                language=self.language,
                beam_size=5,
                vad_filter=True,
            )

            seg_list = []
            text_parts = []
            for seg in segments:
                seg_list.append({
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text.strip(),
                })
                text_parts.append(seg.text.strip())
                self.progress.emit(f"  [{seg.start:.1f}s] {seg.text.strip()}")

            text = " ".join(text_parts).strip()
            self.finished.emit(text, info.language, seg_list)

        except Exception as e:
            self.error.emit(f"Transcription error: {e}")


# ---------------------------------------------------------------------------
# Diarization thread (speaker identification)
# ---------------------------------------------------------------------------

class DiarizationThread(QThread):
    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, audio_path: str, segments: list, num_speakers: int,
                 proxy: str, hf_token: str):
        super().__init__()
        self.audio_path = audio_path
        self.segments = segments
        self.num_speakers = num_speakers if num_speakers > 0 else None
        self.proxy = proxy
        self.hf_token = hf_token

    def run(self):
        try:
            if self.proxy:
                proxy_url = get_proxy_url(self.proxy)
                os.environ["HTTP_PROXY"] = proxy_url
                os.environ["HTTPS_PROXY"] = proxy_url
                os.environ["http_proxy"] = proxy_url
                os.environ["https_proxy"] = proxy_url

            self.progress.emit("Loading pyannote diarization model...")

            if self.hf_token:
                os.environ["HF_TOKEN"] = self.hf_token
                os.environ["HUGGINGFACE_HUB_TOKEN"] = self.hf_token

            pipeline = get_diarize_pipeline(self.hf_token)

            try:
                import torch
                if torch.cuda.is_available():
                    self.progress.emit("Running diarization on GPU...")
                else:
                    self.progress.emit("Running diarization on CPU...")
            except Exception:
                self.progress.emit("Running diarization...")

            diarization_kwargs = {}
            if self.num_speakers:
                diarization_kwargs["num_speakers"] = self.num_speakers

            result = pipeline(self.audio_path, **diarization_kwargs)

            if hasattr(result, 'speaker_diarization'):
                diarization = result.speaker_diarization
            else:
                diarization = result

            self.progress.emit("Mapping speakers to transcription...")
            labeled_segments = []
            for seg in self.segments:
                seg_mid = (seg["start"] + seg["end"]) / 2.0
                speaker = "Speaker ?"
                for turn, _, speaker_label in diarization.itertracks(yield_label=True):
                    if turn.start <= seg_mid <= turn.end:
                        speaker = speaker_label
                        break
                labeled_segments.append({
                    "speaker": speaker,
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"],
                })

            lines = []
            current_speaker = None
            for ls in labeled_segments:
                if ls["speaker"] != current_speaker:
                    lines.append(f"\n[{ls['speaker']}] ({ls['start']:.1f}s)")
                    current_speaker = ls["speaker"]
                lines.append(f"  {ls['text']}")

            formatted = "\n".join(lines).strip()
            self.finished.emit(formatted)

        except Exception as e:
            self.error.emit(f"Diarization error: {e}\n\n"
                            f"Make sure you accepted the model terms at:\n"
                            f"  https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                            f"  https://huggingface.co/pyannote/segmentation-3.0")


# ---------------------------------------------------------------------------
# Cloud transcription thread (OpenRouter API)
# ---------------------------------------------------------------------------

class CloudTranscribeThread(QThread):
    finished = pyqtSignal(str, str, list)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, audio_path: str, model: str, language: str, proxy: str):
        super().__init__()
        self.audio_path = audio_path
        self.model = model
        self.language = language if language and language != "auto" else None
        self.proxy = proxy

    def run(self):
        try:
            import requests

            self.progress.emit("Reading audio file...")
            audio_bytes = Path(self.audio_path).read_bytes()
            audio_b64 = base64.b64encode(audio_bytes).decode("ascii")

            ext = Path(self.audio_path).suffix.lower().lstrip(".") or "wav"
            fmt_map = {"wave": "wav", "mp4": "m4a", "opus": "ogg"}
            fmt = fmt_map.get(ext, ext)

            api_key = get_api_key()
            if not api_key:
                self.error.emit("No OpenRouter API key. Run setup or add credits.")
                return

            payload = {
                "model": self.model,
                "input_audio": {"data": audio_b64, "format": fmt},
                "temperature": 0,
            }
            if self.language:
                payload["language"] = self.language

            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            proxies = None
            if self.proxy:
                proxy_url = get_proxy_url(self.proxy)
                proxies = {"http": proxy_url, "https": proxy_url}

            self.progress.emit(f"Sending to OpenRouter ({self.model})...")
            resp = requests.post(STT_URL, headers=headers, json=payload,
                                 timeout=120, proxies=proxies)

            if resp.status_code != 200:
                self.error.emit(f"API error {resp.status_code}: {resp.text[:300]}")
                return

            data = resp.json()
            text = data.get("text", "")
            lang = self.language or "auto"
            self.finished.emit(text.strip(), lang, [])

        except Exception as e:
            self.error.emit(f"API error: {e}")


# ---------------------------------------------------------------------------
# Per-file transcription worker (parallel batch)
# ---------------------------------------------------------------------------

class FileTranscribeWorker(QThread):
    started_job = pyqtSignal(str)
    finished_job = pyqtSignal(str, str, str, list)
    error_job = pyqtSignal(str, str)
    progress_job = pyqtSignal(str, str)

    def __init__(self, audio_path: str, backend_local: bool,
                 whisper_model: str, translate: bool, language: str,
                 stt_model: str, proxy: str):
        super().__init__()
        self.audio_path = audio_path
        self.backend_local = backend_local
        self.whisper_model = whisper_model
        self.translate = translate
        self.language = language if language and language != "auto" else None
        self.stt_model = stt_model
        self.proxy = proxy

    def run(self):
        self.started_job.emit(self.audio_path)
        try:
            if self.backend_local:
                self._run_local()
            else:
                self._run_cloud()
        except Exception as e:
            self.error_job.emit(self.audio_path, f"Error: {e}")

    def _run_local(self):
        if self.proxy:
            proxy_url = get_proxy_url(self.proxy)
            os.environ["HTTP_PROXY"] = proxy_url
            os.environ["HTTPS_PROXY"] = proxy_url
            os.environ["http_proxy"] = proxy_url
            os.environ["https_proxy"] = proxy_url

        self.progress_job.emit(self.audio_path, "Loading Whisper model...")
        device, compute_type = resolve_device_compute()
        model = get_whisper_model(self.whisper_model, device, compute_type)
        task = "translate" if self.translate else "transcribe"
        self.progress_job.emit(self.audio_path, f"Transcribing on {device}...")

        segments, info = model.transcribe(
            self.audio_path, task=task, language=self.language,
            beam_size=5, vad_filter=True,
        )
        seg_list, text_parts = [], []
        for seg in segments:
            seg_list.append({"start": seg.start, "end": seg.end,
                             "text": seg.text.strip()})
            text_parts.append(seg.text.strip())
        text = " ".join(text_parts).strip()
        self.finished_job.emit(self.audio_path, text, info.language, seg_list)

    def _run_cloud(self):
        import requests
        self.progress_job.emit(self.audio_path, "Reading audio file...")
        audio_bytes = Path(self.audio_path).read_bytes()
        audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
        ext = Path(self.audio_path).suffix.lower().lstrip(".") or "wav"
        fmt = {"wave": "wav", "mp4": "m4a", "opus": "ogg"}.get(ext, ext)

        api_key = get_api_key()
        if not api_key:
            self.error_job.emit(self.audio_path, "No OpenRouter API key.")
            return

        payload = {"model": self.stt_model,
                   "input_audio": {"data": audio_b64, "format": fmt},
                   "temperature": 0}
        if self.language:
            payload["language"] = self.language
        headers = {"Authorization": f"Bearer {api_key}",
                   "Content-Type": "application/json"}
        proxies = None
        if self.proxy:
            proxy_url = get_proxy_url(self.proxy)
            proxies = {"http": proxy_url, "https": proxy_url}

        self.progress_job.emit(self.audio_path, f"Sending to OpenRouter ({self.stt_model})...")
        resp = requests.post(STT_URL, headers=headers, json=payload,
                             timeout=180, proxies=proxies)
        if resp.status_code != 200:
            self.error_job.emit(self.audio_path,
                                f"API error {resp.status_code}: {resp.text[:300]}")
            return
        data = resp.json()
        text = data.get("text", "")
        self.finished_job.emit(self.audio_path, text.strip(),
                               self.language or "auto", [])


# ---------------------------------------------------------------------------
# Per-file diarization worker (parallel batch)
# ---------------------------------------------------------------------------

class FileDiarizeWorker(QThread):
    finished_job = pyqtSignal(str, str)
    error_job = pyqtSignal(str, str)
    progress_job = pyqtSignal(str, str)

    def __init__(self, audio_path: str, segments: list, num_speakers: int,
                 proxy: str, hf_token: str):
        super().__init__()
        self.audio_path = audio_path
        self.segments = segments
        self.num_speakers = num_speakers if num_speakers > 0 else None
        self.proxy = proxy
        self.hf_token = hf_token

    def run(self):
        try:
            if self.proxy:
                proxy_url = get_proxy_url(self.proxy)
                os.environ["HTTP_PROXY"] = proxy_url
                os.environ["HTTPS_PROXY"] = proxy_url
                os.environ["http_proxy"] = proxy_url
                os.environ["https_proxy"] = proxy_url
            if self.hf_token:
                os.environ["HF_TOKEN"] = self.hf_token
                os.environ["HUGGINGFACE_HUB_TOKEN"] = self.hf_token

            self.progress_job.emit(self.audio_path, "Diarizing...")
            pipeline = get_diarize_pipeline(self.hf_token)

            kwargs = {}
            if self.num_speakers:
                kwargs["num_speakers"] = self.num_speakers
            result = pipeline(self.audio_path, **kwargs)
            if hasattr(result, "speaker_diarization"):
                diarization = result.speaker_diarization
            else:
                diarization = result

            labeled = []
            for seg in self.segments:
                seg_mid = (seg["start"] + seg["end"]) / 2.0
                speaker = "Speaker ?"
                for turn, _, label in diarization.itertracks(yield_label=True):
                    if turn.start <= seg_mid <= turn.end:
                        speaker = label
                        break
                labeled.append({"speaker": speaker, "start": seg["start"],
                                "end": seg["end"], "text": seg["text"]})

            lines, current = [], None
            for ls in labeled:
                if ls["speaker"] != current:
                    lines.append(f"\n[{ls['speaker']}] ({ls['start']:.1f}s)")
                    current = ls["speaker"]
                lines.append(f"  {ls['text']}")
            self.finished_job.emit(self.audio_path, "\n".join(lines).strip())
        except Exception as e:
            self.error_job.emit(self.audio_path,
                                f"Diarization error: {e}\n\n"
                                f"Make sure you accepted the model terms at:\n"
                                f"  https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                                f"  https://huggingface.co/pyannote/segmentation-3.0")


# ---------------------------------------------------------------------------
# MP3 conversion thread (non-blocking)
# ---------------------------------------------------------------------------

class Mp3ConvertThread(QThread):
    finished = pyqtSignal(str, bool)  # (mp3_path, success)
    error = pyqtSignal(str)

    def __init__(self, wav_path: str, mp3_path: str):
        super().__init__()
        self.wav_path = wav_path
        self.mp3_path = mp3_path

    def run(self):
        try:
            result = subprocess.run(
                ["ffmpeg", "-y", "-i", self.wav_path, "-codec:a", "libmp3lame",
                 "-qscale:a", "2", self.mp3_path],
                capture_output=True, timeout=60,
            )
            success = result.returncode == 0
            self.finished.emit(self.mp3_path, success)
        except Exception as e:
            self.error.emit(str(e))


# ---------------------------------------------------------------------------
# Main GUI Window — minimal, light, multi-threaded
# ---------------------------------------------------------------------------

class VoiceTranscribeGUI(QMainWindow):
    # Light palette
    _BG = "#ffffff"
    _SURFACE = "#f6f7f9"
    _SURFACE2 = "#eef0f3"
    _ACCENT = "#2563eb"
    _ACCENT_HOVER = "#1d4ed8"
    _GREEN = "#16a34a"
    _GREEN_HOVER = "#15803d"
    _RED = "#dc2626"
    _RED_HOVER = "#b91c1c"
    _ORANGE = "#ea580c"
    _ORANGE_HOVER = "#c2410c"
    _TEXT = "#111827"
    _TEXT_DIM = "#6b7280"
    _BORDER = "#e5e7eb"

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Voice Transcribe")
        self.setMinimumSize(560, 600)
        self.resize(700, 720)

        # Force the window itself to have a white background (not just the
        # central widget). This overrides any system dark theme palette.
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(QPalette.ColorRole.Window, QColor(self._BG))
        pal.setColor(QPalette.ColorRole.WindowText, QColor(self._TEXT))
        pal.setColor(QPalette.ColorRole.Base, QColor(self._BG))
        pal.setColor(QPalette.ColorRole.Text, QColor(self._TEXT))
        self.setPalette(pal)

        # State
        self.recording_thread = None
        self.transcribe_thread = None
        self.diarize_thread = None
        self.mp3_thread = None
        self.current_wav = None
        self.current_mp3 = None
        self.recording_start_time = None
        self.realtime_text_parts = []
        self.transcription_segments = []
        self.last_transcribed_text = ""
        # Recording state: "idle" | "recording" | "paused" | "stopped"
        self.recording_state = "idle"
        self.recording_elapsed = 0.0
        self._is_realtime_session = False

        # File batch state
        self.file_queue = []
        self.current_file_path = None
        self.file_mode = False
        self.batch_paths = []
        self.batch_results = {}
        self.active_workers = []
        self.active_diarize_workers = []
        self.batch_total = 0
        self.batch_done = 0
        self.batch_cancel = False

        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

        self._build_ui()
        self._on_backend_change()
        self._apply_theme()

        self.setAcceptDrops(True)

    # ------------------------------------------------------------------
    # Theme — force light everywhere
    # ------------------------------------------------------------------

    def _apply_theme(self):
        self.setStyleSheet(f"""
            QMainWindow, QMainWindow > QWidget {{
                background-color: {self._BG};
            }}
            QWidget {{
                color: {self._TEXT};
                font-size: 13px;
                background-color: {self._BG};
            }}
            QLabel {{
                color: {self._TEXT};
                background-color: transparent;
            }}
            QComboBox, QSpinBox, QLineEdit {{
                background-color: {self._BG};
                border: 1px solid {self._BORDER};
                border-radius: 6px;
                padding: 5px 8px;
                color: {self._TEXT};
                selection-background-color: {self._ACCENT};
            }}
            QComboBox:hover, QSpinBox:hover, QLineEdit:hover {{
                border: 1px solid {self._ACCENT};
            }}
            QComboBox::drop-down {{
                border: none;
                width: 18px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {self._BG};
                border: 1px solid {self._BORDER};
                selection-background-color: {self._ACCENT};
                color: {self._TEXT};
            }}
            QCheckBox {{
                spacing: 8px;
                background-color: transparent;
            }}
            QCheckBox::indicator {{
                width: 18px;
                height: 18px;
                border-radius: 4px;
                border: 2px solid {self._BORDER};
                background: {self._BG};
            }}
            QCheckBox::indicator:hover {{
                border: 2px solid {self._ACCENT};
            }}
            QCheckBox::indicator:checked {{
                background: {self._ACCENT};
                border: 2px solid {self._ACCENT};
            }}
            QPushButton {{
                background-color: {self._BG};
                color: {self._TEXT};
                border: 1px solid {self._BORDER};
                border-radius: 8px;
                padding: 8px 14px;
            }}
            QPushButton:hover {{
                border: 1px solid {self._ACCENT};
                color: {self._ACCENT};
            }}
            QPushButton:disabled {{
                color: {self._TEXT_DIM};
                background-color: {self._SURFACE2};
            }}
            QProgressBar {{
                background-color: {self._SURFACE2};
                border: none;
                border-radius: 4px;
                text-align: center;
                color: {self._TEXT};
            }}
            QProgressBar::chunk {{
                background-color: {self._ACCENT};
                border-radius: 3px;
            }}
            QTextEdit, QListWidget {{
                background-color: {self._SURFACE};
                border: 1px solid {self._BORDER};
                border-radius: 10px;
                padding: 10px;
                color: {self._TEXT};
                selection-background-color: {self._ACCENT};
            }}
            QListWidget::item {{
                padding: 6px 4px;
                border-radius: 4px;
            }}
            QListWidget::item:selected {{
                background-color: {self._ACCENT};
                color: white;
            }}
            QStatusBar {{
                background-color: {self._SURFACE};
                color: {self._TEXT_DIM};
            }}
            QToolTip {{
                background-color: {self._TEXT};
                color: white;
                border: none;
                padding: 5px 8px;
                border-radius: 4px;
            }}
        """)

    # ------------------------------------------------------------------
    # UI construction — minimal main + collapsible Advanced
    # ------------------------------------------------------------------

    def _build_ui(self):
        central = QWidget()
        central.setAutoFillBackground(True)
        cpal = central.palette()
        cpal.setColor(QPalette.ColorRole.Window, QColor(self._BG))
        cpal.setColor(QPalette.ColorRole.Base, QColor(self._BG))
        cpal.setColor(QPalette.ColorRole.Text, QColor(self._TEXT))
        central.setPalette(cpal)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(10)
        root.setContentsMargins(20, 16, 20, 16)

        # --- Top bar: title + Advanced toggle ---
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        title = QLabel("Voice Transcribe")
        title.setStyleSheet(
            f"font-size: 18px; font-weight: 700; color: {self._TEXT};")
        top.addWidget(title)
        top.addStretch()
        self.advanced_toggle = QPushButton("⚙ Advanced")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setChecked(False)
        self.advanced_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.advanced_toggle.clicked.connect(self._toggle_advanced)
        top.addWidget(self.advanced_toggle)
        root.addLayout(top)

        # --- Advanced panel (hidden by default) ---
        self._build_advanced_panel()
        root.addWidget(self.advanced_widget)

        # --- Recording controls ---
        rec_box = QVBoxLayout()
        rec_box.setSpacing(8)

        # Record / Pause / Resume button (primary, large)
        self.record_btn = QPushButton("●  Record")
        self.record_btn.setFixedHeight(52)
        self.record_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.record_btn.setStyleSheet(self._record_btn_style("idle"))
        self.record_btn.clicked.connect(self._on_record_clicked)
        rec_box.addWidget(self.record_btn)

        # Stop button (hidden until recording or paused)
        self.stop_btn = QPushButton("■  Stop")
        self.stop_btn.setFixedHeight(40)
        self.stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {self._ORANGE};
                color: white;
                font-size: 14px;
                font-weight: 600;
                border-radius: 8px;
                border: none;
            }}
            QPushButton:hover {{ background-color: {self._ORANGE_HOVER}; }}
        """)
        self.stop_btn.clicked.connect(self._on_stop_clicked)
        self.stop_btn.setVisible(False)
        rec_box.addWidget(self.stop_btn)

        # Timer + Live checkbox row
        timer_row = QHBoxLayout()
        timer_row.setContentsMargins(0, 0, 0, 0)
        self.timer_label = QLabel("00:00")
        self.timer_label.setFixedHeight(28)
        self.timer_label.setStyleSheet(
            f"font-size: 20px; font-weight: 700; color: {self._TEXT}; "
            f"background: transparent;")
        timer_row.addWidget(self.timer_label)

        self.live_check = QCheckBox("Live")
        self.live_check.setChecked(DEFAULT_REALTIME_STREAMING)
        self.live_check.setToolTip(
            "Real-time streaming: show text as you speak (word-by-word)")
        self.live_check.setStyleSheet(
            f"font-size: 13px; font-weight: 600; color: {self._TEXT};")
        timer_row.addWidget(self.live_check)

        timer_row.addStretch()

        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet(
            f"color: {self._TEXT_DIM}; font-size: 12px; background: transparent;")
        timer_row.addWidget(self.status_label)
        rec_box.addLayout(timer_row)

        # Level meter (thin)
        self.level_bar = QProgressBar()
        self.level_bar.setMaximum(100)
        self.level_bar.setTextVisible(False)
        self.level_bar.setFixedHeight(4)
        rec_box.addWidget(self.level_bar)

        # Loading indicator (animated)
        self.loading_label = QLabel("")
        self.loading_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.loading_label.setStyleSheet(
            f"color: {self._ACCENT}; font-size: 13px; font-weight: 600; "
            f"background: transparent;")
        self.loading_label.setVisible(False)
        rec_box.addWidget(self.loading_label)
        self._loading_timer = QTimer(self)
        self._loading_timer.setInterval(400)
        self._loading_dots = 0
        self._loading_timer.timeout.connect(self._tick_loading)

        root.addLayout(rec_box)

        # --- Action buttons: Transcribe Recorded + Open Files ---
        action_row = QHBoxLayout()
        action_row.setSpacing(10)

        self.transcribe_btn = QPushButton("▶  Transcribe Recorded")
        self.transcribe_btn.setFixedHeight(42)
        self.transcribe_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.transcribe_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {self._ACCENT};
                color: white;
                font-size: 14px;
                font-weight: 600;
                border-radius: 8px;
                border: none;
            }}
            QPushButton:hover {{ background-color: {self._ACCENT_HOVER}; }}
            QPushButton:disabled {{
                background-color: {self._SURFACE2};
                color: {self._TEXT_DIM};
            }}
        """)
        self.transcribe_btn.clicked.connect(self._on_transcribe_clicked)
        self.transcribe_btn.setEnabled(False)
        action_row.addWidget(self.transcribe_btn, 1)

        self.open_files_btn = QPushButton("📁  Open Files")
        self.open_files_btn.setFixedHeight(42)
        self.open_files_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_files_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {self._BG};
                color: {self._TEXT};
                font-size: 14px;
                font-weight: 600;
                border: 2px solid {self._BORDER};
                border-radius: 8px;
            }}
            QPushButton:hover {{
                border: 2px solid {self._ACCENT};
                color: {self._ACCENT};
            }}
        """)
        self.open_files_btn.clicked.connect(self._upload_files)
        action_row.addWidget(self.open_files_btn, 1)
        root.addLayout(action_row)

        # --- File list (hidden when empty) ---
        self.drop_hint = QLabel("Drop audio files here  ·  or click Open Files")
        self.drop_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_hint.setStyleSheet(f"""
            QLabel {{
                border: 2px dashed {self._BORDER};
                border-radius: 10px;
                padding: 14px;
                color: {self._TEXT_DIM};
                font-size: 13px;
                background-color: {self._SURFACE};
            }}
        """)
        self.drop_hint.setCursor(Qt.CursorShape.PointingHandCursor)
        self.drop_hint.mousePressEvent = lambda e: self._upload_files()
        self.drop_hint.setVisible(False)
        root.addWidget(self.drop_hint)

        self.files_list = QListWidget()
        self.files_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.files_list.setAcceptDrops(True)
        self.files_list.setDragDropMode(QListWidget.DragDropMode.NoDragDrop)
        self.files_list.setMaximumHeight(110)
        self.files_list.setVisible(False)
        root.addWidget(self.files_list)

        # Batch progress (thin, hidden until running)
        self.batch_progress = QProgressBar()
        self.batch_progress.setFixedHeight(4)
        self.batch_progress.setTextVisible(False)
        self.batch_progress.setValue(0)
        self.batch_progress.setVisible(False)
        root.addWidget(self.batch_progress)

        # File list action row (compact, only visible when files exist)
        file_row = QHBoxLayout()
        file_row.setSpacing(6)
        self.cancel_batch_btn = QPushButton("Cancel")
        self.cancel_batch_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {self._RED};
                color: white;
                border-radius: 6px;
                border: none;
                padding: 5px 10px;
            }}
            QPushButton:hover {{ background-color: {self._RED_HOVER}; }}
            QPushButton:disabled {{
                background-color: {self._SURFACE2};
                color: {self._TEXT_DIM};
            }}
        """)
        self.cancel_batch_btn.setEnabled(False)
        self.cancel_batch_btn.clicked.connect(self._cancel_batch)
        file_row.addWidget(self.cancel_batch_btn)

        file_row.addStretch()

        self.remove_file_btn = QPushButton("Remove")
        self.remove_file_btn.clicked.connect(self._remove_selected_file)
        file_row.addWidget(self.remove_file_btn)

        self.clear_files_btn = QPushButton("Clear")
        self.clear_files_btn.clicked.connect(self._clear_files)
        file_row.addWidget(self.clear_files_btn)

        self.file_actions_widget = QWidget()
        self.file_actions_widget.setLayout(file_row)
        self.file_actions_widget.setVisible(False)
        root.addWidget(self.file_actions_widget)

        # --- Output text area (dominant) ---
        self.text_output = QTextEdit()
        self.text_output.setReadOnly(True)
        self.text_output.setFont(QFont("Monospace", 11))
        self.text_output.setPlaceholderText(
            "Transcription will appear here…\n\n"
            "1. Click Record to start recording\n"
            "2. Click Stop when done\n"
            "3. Click Transcribe Recorded to convert to text\n\n"
            "Or click Open Files to import audio files.")
        root.addWidget(self.text_output, 1)

        # --- Bottom action row ---
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        self.copy_btn = QPushButton("Copy")
        self.copy_btn.clicked.connect(self._copy_text)
        bottom.addWidget(self.copy_btn)

        self.save_txt_btn = QPushButton("Save .txt")
        self.save_txt_btn.clicked.connect(self._save_txt_as)
        bottom.addWidget(self.save_txt_btn)

        self.save_btn = QPushButton("Save .mp3")
        self.save_btn.clicked.connect(self._save_mp3_as)
        bottom.addWidget(self.save_btn)

        self.open_dir_btn = QPushButton("Folder")
        self.open_dir_btn.clicked.connect(self._open_recordings_dir)
        bottom.addWidget(self.open_dir_btn)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self._clear)
        bottom.addWidget(self.clear_btn)
        bottom.addStretch()
        root.addLayout(bottom)

        self.statusBar().showMessage("Ready. Click Record or Open Files.")

    def _build_advanced_panel(self):
        self.advanced_widget = QWidget()
        form = QFormLayout(self.advanced_widget)
        form.setContentsMargins(12, 8, 12, 8)
        form.setSpacing(8)
        self.advanced_widget.setStyleSheet(f"""
            QWidget {{
                background-color: {self._SURFACE};
                border: 1px solid {self._BORDER};
                border-radius: 10px;
            }}
        """)

        self.backend_combo = QComboBox()
        self.backend_combo.addItems(["local (Whisper GPU)", "openrouter (cloud API)"])
        self.backend_combo.currentIndexChanged.connect(self._on_backend_change)
        form.addRow("Backend", self.backend_combo)

        self.whisper_combo = QComboBox()
        self.whisper_combo.addItems(WHISPER_MODELS)
        self.whisper_combo.setCurrentText(DEFAULT_WHISPER_MODEL)
        form.addRow("Model", self.whisper_combo)

        self.stt_combo = QComboBox()
        self.stt_combo.addItems(STT_MODELS)
        self.stt_combo.setCurrentText(DEFAULT_STT_MODEL)
        self.stt_combo.setVisible(False)
        form.addRow("STT model", self.stt_combo)

        self.lang_combo = QComboBox()
        self.lang_combo.addItems(["auto", "en", "fa", "ar", "fr", "de", "es", "zh"])
        form.addRow("Language", self.lang_combo)

        self.translate_check = QCheckBox("Translate to English")
        form.addRow("", self.translate_check)

        mode_row = QHBoxLayout()
        self.diarize_check = QCheckBox("Speaker diarization")
        self.diarize_check.setToolTip("Identify multiple speakers")
        mode_row.addWidget(self.diarize_check)
        mode_row.addWidget(QLabel("Speakers"))
        self.num_speakers_spin = QSpinBox()
        self.num_speakers_spin.setRange(0, 20)
        self.num_speakers_spin.setValue(0)
        self.num_speakers_spin.setSpecialValueText("auto")
        self.num_speakers_spin.setToolTip("Number of speakers (0 = auto-detect)")
        mode_row.addWidget(self.num_speakers_spin)
        mode_row.addStretch()
        form.addRow("Diarize", mode_row)

        par_row = QHBoxLayout()
        self.parallel_spin = QSpinBox()
        self.parallel_spin.setRange(1, MAX_PARALLEL)
        self.parallel_spin.setValue(DEFAULT_PARALLEL_CLOUD)
        self.parallel_spin.setToolTip("Parallel file jobs (local GPU forces 1)")
        par_row.addWidget(self.parallel_spin)
        par_row.addWidget(QLabel("jobs"))
        par_row.addStretch()
        form.addRow("Parallel", par_row)

        self.proxy_edit = QLineEdit(DEFAULT_PROXY)
        self.proxy_edit.setPlaceholderText("host:port")
        form.addRow("Proxy", self.proxy_edit)

        self.advanced_widget.setVisible(False)

    def _toggle_advanced(self):
        self.advanced_widget.setVisible(self.advanced_toggle.isChecked())

    # ------------------------------------------------------------------
    # Button styles
    # ------------------------------------------------------------------

    def _record_btn_style(self, state):
        if state == "recording":
            return f"""
                QPushButton {{
                    background-color: {self._GREEN};
                    color: white;
                    font-size: 16px;
                    font-weight: 700;
                    border-radius: 10px;
                    border: none;
                }}
                QPushButton:hover {{ background-color: {self._GREEN_HOVER}; }}
            """
        elif state == "paused":
            return f"""
                QPushButton {{
                    background-color: {self._ACCENT};
                    color: white;
                    font-size: 16px;
                    font-weight: 700;
                    border-radius: 10px;
                    border: none;
                }}
                QPushButton:hover {{ background-color: {self._ACCENT_HOVER}; }}
            """
        else:  # idle or stopped
            return f"""
                QPushButton {{
                    background-color: {self._RED};
                    color: white;
                    font-size: 16px;
                    font-weight: 700;
                    border-radius: 10px;
                    border: none;
                }}
                QPushButton:hover {{ background-color: {self._RED_HOVER}; }}
            """

    def _update_record_button(self):
        s = self.recording_state
        if s == "recording":
            self.record_btn.setText("⏸  Pause")
            self.record_btn.setStyleSheet(self._record_btn_style("recording"))
            self.stop_btn.setVisible(True)
        elif s == "paused":
            self.record_btn.setText("▶  Resume")
            self.record_btn.setStyleSheet(self._record_btn_style("paused"))
            self.stop_btn.setVisible(True)
        elif s == "stopped":
            self.record_btn.setText("●  New Recording")
            self.record_btn.setStyleSheet(self._record_btn_style("idle"))
            self.stop_btn.setVisible(False)
        else:  # idle
            self.record_btn.setText("●  Record")
            self.record_btn.setStyleSheet(self._record_btn_style("idle"))
            self.stop_btn.setVisible(False)

    # ------------------------------------------------------------------
    # Loading indicator
    # ------------------------------------------------------------------

    def _start_loading(self, text="Working"):
        self._loading_text = text
        self._loading_dots = 0
        self.loading_label.setText(text + "  ◌")
        self.loading_label.setVisible(True)
        self._loading_timer.start()

    def _stop_loading(self):
        self._loading_timer.stop()
        self.loading_label.setVisible(False)
        self.loading_label.setText("")

    def _tick_loading(self):
        self._loading_dots = (self._loading_dots + 1) % 4
        spinner = ["◌", "◐", "◓", "◑"][self._loading_dots]
        self.loading_label.setText(f"{self._loading_text}  {spinner}")

    # ------------------------------------------------------------------
    # Backend change
    # ------------------------------------------------------------------

    def _on_backend_change(self):
        is_local = self.backend_combo.currentIndex() == 0
        self.whisper_combo.setVisible(is_local)
        self.stt_combo.setVisible(not is_local)
        # Show/hide labels in the form
        form = self.advanced_widget.layout()
        for i in range(form.rowCount()):
            item = form.itemAt(i, QFormLayout.ItemRole.LabelRole)
            field = form.itemAt(i, QFormLayout.ItemRole.FieldRole)
            if field and field.widget() == self.whisper_combo:
                if item and item.widget():
                    item.widget().setVisible(is_local)
            if field and field.widget() == self.stt_combo:
                if item and item.widget():
                    item.widget().setVisible(not is_local)
            if field and field.widget() == self.translate_check:
                if item and item.widget():
                    item.widget().setVisible(is_local)
        if not self.active_workers:
            self.parallel_spin.setValue(
                DEFAULT_PARALLEL_LOCAL if is_local else DEFAULT_PARALLEL_CLOUD)

    # ------------------------------------------------------------------
    # Recording state machine
    #   idle      -> [Record]  -> recording
    #   recording -> [Pause]   -> paused
    #   paused    -> [Resume]  -> recording
    #   recording/paused -> [Stop] -> stopped
    #   stopped   -> [New]     -> idle (then starts fresh recording)
    # ------------------------------------------------------------------

    def _on_record_clicked(self):
        """Primary button: cycles Record / Pause / Resume / New."""
        if self.recording_state == "idle":
            self._start_recording()
        elif self.recording_state == "recording":
            self._pause_recording()
        elif self.recording_state == "paused":
            self._resume_recording()
        elif self.recording_state == "stopped":
            # "New Recording" — discard current, start fresh
            self._reset_recording_state()
            self._start_recording()

    def _on_stop_clicked(self):
        """Stop button: finalize the recording."""
        if self.recording_state in ("recording", "paused"):
            self._stop_recording()

    def _start_recording(self):
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.current_wav = str(RECORDINGS_DIR / f"rec_{ts}.wav")
        self.current_mp3 = str(RECORDINGS_DIR / f"rec_{ts}.mp3")
        self.realtime_text_parts = []
        self.transcription_segments = []
        self.last_transcribed_text = ""
        self.recording_elapsed = 0.0
        self.text_output.clear()

        is_realtime = self.live_check.isChecked()
        is_local = self.backend_combo.currentIndex() == 0
        self._is_realtime_session = is_realtime and is_local

        if self._is_realtime_session:
            self.recording_thread = RealtimeStreamThread(
                output_wav=self.current_wav,
                whisper_model=self.whisper_combo.currentText(),
                translate=self.translate_check.isChecked(),
                language=self.lang_combo.currentText(),
                proxy=self.proxy_edit.text().strip(),
            )
            self.recording_thread.level_update.connect(self._on_level)
            self.recording_thread.partial_text.connect(self._on_partial_text)
            self.recording_thread.error.connect(self._on_recording_error)
            self.recording_thread.finished_recording.connect(self._on_realtime_done)
        else:
            self.recording_thread = RecordingThread(self.current_wav)
            self.recording_thread.level_update.connect(self._on_level)
            self.recording_thread.error.connect(self._on_recording_error)

        self.recording_thread.start()
        self.recording_start_time = time.time()
        self.recording_state = "recording"
        self._update_record_button()
        mode = "live streaming" if self._is_realtime_session else "standard"
        self.statusBar().showMessage(f"Recording ({mode})… Click Pause or Stop.")
        self._update_timer()

    def _pause_recording(self):
        if self.recording_thread and self.recording_thread.isRunning():
            self.recording_thread.pause()
            # Accumulate elapsed time up to the pause point
            if self.recording_start_time:
                self.recording_elapsed += time.time() - self.recording_start_time
                self.recording_start_time = None
        self.recording_state = "paused"
        self._update_record_button()
        self.level_bar.setValue(0)
        self.statusBar().showMessage("Paused. Click Resume to continue, Stop to finish.")
        # In live mode, the text so far is already visible in the output area
        if self._is_realtime_session and self.realtime_text_parts:
            self.status_label.setText(
                f"Paused — {len(self.realtime_text_parts)} utterance(s) transcribed")

    def _resume_recording(self):
        if self.recording_thread and self.recording_thread.isRunning():
            self.recording_thread.resume()
            self.recording_start_time = time.time()
        self.recording_state = "recording"
        self._update_record_button()
        self.statusBar().showMessage("Recording… Click Pause or Stop.")
        self._update_timer()

    def _stop_recording(self):
        if self.recording_thread and self.recording_thread.isRunning():
            self.recording_thread.stop()
            # Don't wait here — the thread's finished signal will trigger
            # _on_recording_stopped or _on_realtime_done
        # Accumulate elapsed time
        if self.recording_start_time:
            self.recording_elapsed += time.time() - self.recording_start_time
            self.recording_start_time = None
        self.recording_state = "stopped"
        self._update_record_button()
        self.level_bar.setValue(0)
        self.statusBar().showMessage("Stopping…")
        # The thread will finish and emit its signal; for standard recording,
        # we need to wait for it to complete and then process
        if self.recording_thread:
            # Use a timer to check if the thread has finished, then process
            QTimer.singleShot(100, self._check_recording_finished)

    def _check_recording_finished(self):
        """Poll until the recording thread finishes, then process the result."""
        if self.recording_thread and self.recording_thread.isRunning():
            QTimer.singleShot(100, self._check_recording_finished)
            return
        # Thread has finished
        if self._is_realtime_session:
            # RealtimeStreamThread emits finished_recording -> _on_realtime_done
            # which handles everything
            pass
        else:
            # Standard recording: the RecordingThread doesn't emit a "finished"
            # signal with data, so we handle it here
            self._on_recording_stopped()

    def _reset_recording_state(self):
        self.current_wav = None
        self.current_mp3 = None
        self.recording_elapsed = 0.0
        self.recording_start_time = None
        self.realtime_text_parts = []
        self.transcription_segments = []
        self.last_transcribed_text = ""
        self.timer_label.setText("00:00")
        self.level_bar.setValue(0)
        self.recording_state = "idle"
        self._update_record_button()
        self.transcribe_btn.setEnabled(self._can_transcribe())

    def _update_timer(self):
        if self.recording_state == "recording" and self.recording_start_time:
            elapsed = self.recording_elapsed + (time.time() - self.recording_start_time)
            mins = int(elapsed // 60)
            secs = int(elapsed % 60)
            self.timer_label.setText(f"{mins:02d}:{secs:02d}")
            QTimer.singleShot(200, self._update_timer)
        elif self.recording_state == "paused":
            # Show accumulated time while paused
            elapsed = self.recording_elapsed
            mins = int(elapsed // 60)
            secs = int(elapsed % 60)
            self.timer_label.setText(f"{mins:02d}:{secs:02d}")

    def _on_level(self, level):
        self.level_bar.setValue(int(min(level * 100 * 3, 100)))

    def _on_partial_text(self, text):
        """Real-time streaming: new text arrived."""
        self.realtime_text_parts.append(text)
        full_text = " ".join(self.realtime_text_parts)
        self.text_output.setPlainText(full_text)
        cursor = self.text_output.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.text_output.setTextCursor(cursor)
        self.status_label.setText(
            f"Live: {len(self.realtime_text_parts)} utterance(s)")

    def _on_realtime_done(self, wav_path):
        """Real-time recording finished."""
        self._on_recording_stopped()
        if self.diarize_check.isChecked():
            self._run_diarization_on_realtime()

    def _on_recording_error(self, msg):
        self.recording_state = "idle"
        self._update_record_button()
        self.level_bar.setValue(0)
        self.timer_label.setText("00:00")
        self.recording_start_time = None
        self._stop_loading()
        QMessageBox.critical(self, "Recording Error", msg)

    def _on_recording_stopped(self):
        """Standard recording finished — convert to MP3 in a background thread."""
        self.level_bar.setValue(0)

        if self.current_wav and os.path.exists(self.current_wav):
            # Convert to MP3 in a background thread (non-blocking)
            self._start_loading("Converting to MP3")
            self.status_label.setText("Converting to MP3…")
            self.mp3_thread = Mp3ConvertThread(self.current_wav, self.current_mp3)
            self.mp3_thread.finished.connect(self._on_mp3_done)
            self.mp3_thread.error.connect(self._on_mp3_error)
            self.mp3_thread.start()
        else:
            self.recording_state = "idle"
            self._update_record_button()

    def _on_mp3_done(self, mp3_path, success):
        self._stop_loading()
        if success:
            self.status_label.setText(
                f"Saved: {os.path.basename(mp3_path)}")
            self.statusBar().showMessage(
                "Recording saved. Click Transcribe Recorded, or New to discard.")
        else:
            self.status_label.setText("MP3 conversion failed. WAV saved.")
            self.current_mp3 = None
            self.statusBar().showMessage(
                "MP3 conversion failed (WAV saved). Click Transcribe Recorded.")

        # Add the recording to the file list
        self._add_recording_to_file_list()
        # Enable the Transcribe button
        self.transcribe_btn.setEnabled(True)

    def _on_mp3_error(self, msg):
        self._stop_loading()
        self.status_label.setText("MP3 conversion error.")
        self.current_mp3 = None
        self._add_recording_to_file_list()
        self.transcribe_btn.setEnabled(True)

    def _add_recording_to_file_list(self):
        audio = (self.current_mp3 if self.current_mp3
                 and os.path.exists(self.current_mp3) else self.current_wav)
        if not audio or not os.path.exists(audio):
            return
        for i in range(self.files_list.count()):
            if self.files_list.item(i).data(Qt.ItemDataRole.UserRole) == audio:
                return
        item = QListWidgetItem(f"🎙  {os.path.basename(audio)}")
        item.setData(Qt.ItemDataRole.UserRole, audio)
        item.setToolTip(audio)
        self.files_list.addItem(item)
        self.drop_hint.setVisible(False)
        self.files_list.setVisible(True)
        self.file_actions_widget.setVisible(True)

    # ------------------------------------------------------------------
    # Transcribe button — handles both recorded audio and uploaded files
    # ------------------------------------------------------------------

    def _can_transcribe(self) -> bool:
        """True if there's something to transcribe."""
        if self.files_list.count() > 0:
            return True
        if self.current_wav and os.path.exists(self.current_wav):
            return True
        return False

    def _on_transcribe_clicked(self):
        """Transcribe all files in the list (including the recording)."""
        if self.files_list.count() > 0:
            self._transcribe_files()
        elif self.current_wav and os.path.exists(self.current_wav):
            self._transcribe_single_recording()

    def _transcribe_single_recording(self):
        audio = (self.current_mp3 if self.current_mp3
                 and os.path.exists(self.current_mp3) else self.current_wav)
        if not audio or not os.path.exists(audio):
            QMessageBox.warning(self, "No Recording", "Please record something first.")
            return

        proxy = self.proxy_edit.text().strip()
        is_local = self.backend_combo.currentIndex() == 0

        if is_local:
            self.transcribe_thread = LocalTranscribeThread(
                audio_path=audio,
                model_name=self.whisper_combo.currentText(),
                translate=self.translate_check.isChecked(),
                language=self.lang_combo.currentText(),
                proxy=proxy,
            )
        else:
            self.transcribe_thread = CloudTranscribeThread(
                audio_path=audio,
                model=self.stt_combo.currentText(),
                language=self.lang_combo.currentText(),
                proxy=proxy,
            )

        self.transcribe_thread.finished.connect(self._on_transcribe_done)
        self.transcribe_thread.error.connect(self._on_transcribe_error)
        self.transcribe_thread.progress.connect(self._on_transcribe_progress)
        self._start_loading("Transcribing recording")
        self.text_output.clear()
        self.transcribe_btn.setEnabled(False)
        self.transcribe_thread.start()

    def _on_transcribe_progress(self, msg):
        self.status_label.setText(msg)
        self.statusBar().showMessage(msg)

    def _on_transcribe_done(self, text, lang, segments):
        self._stop_loading()
        self.transcription_segments = segments
        self.last_transcribed_text = text
        self.text_output.setPlainText(text)
        self.status_label.setText(f"Done (language: {lang})")
        self.statusBar().showMessage("Transcription complete.")
        self.transcribe_btn.setEnabled(self._can_transcribe())

        audio = self.current_mp3 or self.current_wav
        model = (f"local:{self.whisper_combo.currentText()}"
                 if self.backend_combo.currentIndex() == 0
                 else f"openrouter:{self.stt_combo.currentText()}")
        self._log_history(audio, model, text)

        if self.diarize_check.isChecked() and segments:
            self._run_diarization(segments)

    def _on_transcribe_error(self, msg):
        self._stop_loading()
        self.status_label.setText("Error")
        self.transcribe_btn.setEnabled(self._can_transcribe())
        QMessageBox.critical(self, "Transcription Error", msg)

    # ------------------------------------------------------------------
    # Diarization
    # ------------------------------------------------------------------

    def _run_diarization(self, segments):
        audio = (self.current_mp3 if self.current_mp3
                 and os.path.exists(self.current_mp3) else self.current_wav)
        if not audio:
            QMessageBox.warning(self, "No Audio", "No audio file to diarize.")
            return

        hf_token = get_hf_token()
        if not hf_token:
            QMessageBox.warning(self, "No HuggingFace Token",
                "Speaker diarization needs a HuggingFace token.\n"
                "Get one at https://huggingface.co/settings/tokens\n"
                "Then save it with: echo 'hf_xxx' > ~/.config/voice_transcribe/hf_token.txt")
            return

        self.diarize_thread = DiarizationThread(
            audio_path=audio,
            segments=segments,
            num_speakers=self.num_speakers_spin.value(),
            proxy=self.proxy_edit.text().strip(),
            hf_token=hf_token,
        )
        self.diarize_thread.finished.connect(self._on_diarize_done)
        self.diarize_thread.error.connect(self._on_diarize_error)
        self.diarize_thread.progress.connect(self._on_transcribe_progress)
        self.status_label.setText("Running speaker diarization…")
        self._start_loading("Diarizing")
        self.diarize_thread.start()

    def _run_diarization_on_realtime(self):
        audio = (self.current_mp3 if self.current_mp3
                 and os.path.exists(self.current_mp3) else self.current_wav)
        if not audio:
            return
        self.status_label.setText("Transcribing full audio for diarization...")
        self.transcribe_thread = LocalTranscribeThread(
            audio_path=audio,
            model_name=self.whisper_combo.currentText(),
            translate=self.translate_check.isChecked(),
            language=self.lang_combo.currentText(),
            proxy=self.proxy_edit.text().strip(),
        )
        self.transcribe_thread.finished.connect(
            lambda text, lang, segs: self._run_diarization(segs))
        self.transcribe_thread.error.connect(self._on_transcribe_error)
        self.transcribe_thread.progress.connect(self._on_transcribe_progress)
        self._start_loading("Transcribing for diarization")
        self.transcribe_thread.start()

    def _on_diarize_done(self, formatted_text):
        self._stop_loading()
        self.text_output.setPlainText(formatted_text)
        self.status_label.setText("Diarization complete.")
        self.statusBar().showMessage("Speaker diarization complete.")
        audio = self.current_mp3 or self.current_wav
        self._log_history(audio, "diarization", formatted_text)

    def _on_diarize_error(self, msg):
        self._stop_loading()
        self.status_label.setText("Diarization error")
        QMessageBox.critical(self, "Diarization Error", msg)

    # ------------------------------------------------------------------
    # Drag & drop + file upload
    # ------------------------------------------------------------------

    def _is_audio_file(self, path: str) -> bool:
        ext = os.path.splitext(path)[1].lower()
        return ext in AUDIO_EXTENSIONS

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and self._is_audio_file(url.toLocalFile()):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        files = []
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = url.toLocalFile()
                if os.path.isfile(path) and self._is_audio_file(path):
                    files.append(path)
        if files:
            self._add_files(files)
            event.acceptProposedAction()
        else:
            event.ignore()

    def _add_files(self, files):
        existing = set()
        for i in range(self.files_list.count()):
            it = self.files_list.item(i)
            existing.add(it.data(Qt.ItemDataRole.UserRole))
        added = 0
        for f in files:
            if f in existing:
                continue
            item = QListWidgetItem(f"⏳  {os.path.basename(f)}")
            item.setData(Qt.ItemDataRole.UserRole, f)
            item.setToolTip(f)
            self.files_list.addItem(item)
            existing.add(f)
            added += 1
        if added:
            self.drop_hint.setVisible(False)
            self.files_list.setVisible(True)
            self.file_actions_widget.setVisible(True)
            self.transcribe_btn.setEnabled(True)
            self.statusBar().showMessage(
                f"Added {added} file(s). {self.files_list.count()} in list. "
                f"Click Transcribe Recorded to process.")

    def _upload_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Audio Files to Transcribe",
            os.path.expanduser("~"),
            "Audio files (*.mp3 *.wav *.m4a *.flac *.ogg *.opus *.webm *.aac *.wma *.aiff *.aif *.mp4 *.mov *.mkv);;All files (*)"
        )
        if paths:
            self._add_files(paths)

    def _remove_selected_file(self):
        for item in self.files_list.selectedItems():
            self.files_list.takeItem(self.files_list.row(item))
        if self.files_list.count() == 0:
            self.transcribe_btn.setEnabled(self._can_transcribe())

    def _clear_files(self):
        if self.active_workers or self.active_diarize_workers:
            QMessageBox.warning(self, "Busy", "Stop the current batch first.")
            return
        self.files_list.clear()
        self.file_queue = []
        self.batch_progress.setValue(0)
        self.batch_progress.setVisible(False)
        self.files_list.setVisible(False)
        self.file_actions_widget.setVisible(False)
        self.transcribe_btn.setEnabled(self._can_transcribe())
        self.statusBar().showMessage("File list cleared.")

    # ------------------------------------------------------------------
    # Parallel batch transcription
    # ------------------------------------------------------------------

    def _set_file_item_status(self, path, icon, status_text=None):
        for i in range(self.files_list.count()):
            it = self.files_list.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == path:
                name = os.path.basename(path)
                it.setText(f"{icon}  {name}"
                           + (f"  — {status_text}" if status_text else ""))
                return

    def _transcribe_files(self):
        if self.active_workers or self.active_diarize_workers:
            QMessageBox.warning(self, "Busy", "A batch is already running.")
            return
        if self.transcribe_thread and self.transcribe_thread.isRunning():
            QMessageBox.warning(self, "Busy", "A transcription is already running.")
            return
        if not self.files_list.count():
            QMessageBox.warning(self, "No Files",
                                "Add audio files first (Open Files or drag & drop).")
            return

        self.batch_paths = []
        for i in range(self.files_list.count()):
            path = self.files_list.item(i).data(Qt.ItemDataRole.UserRole)
            if path and os.path.isfile(path):
                self.batch_paths.append(path)

        if not self.batch_paths:
            QMessageBox.warning(self, "No Files", "No valid audio files to transcribe.")
            return

        self.file_mode = True
        self.batch_cancel = False
        self.batch_total = len(self.batch_paths)
        self.batch_done = 0
        self.batch_results = {}
        self.active_workers = []
        self.active_diarize_workers = []
        self.batch_progress.setValue(0)
        self.batch_progress.setMaximum(self.batch_total)
        self.batch_progress.setVisible(True)
        self.text_output.clear()
        self.transcribe_btn.setEnabled(False)
        self.open_files_btn.setEnabled(False)
        self.cancel_batch_btn.setEnabled(True)
        self._start_loading(f"Transcribing {self.batch_total} file(s)")

        for p in self.batch_paths:
            self._set_file_item_status(p, "⏳", "queued")

        is_local = self.backend_combo.currentIndex() == 0
        max_jobs = self.parallel_spin.value()
        if is_local:
            max_jobs = 1
        self._batch_max_jobs = max_jobs

        proxy = self.proxy_edit.text().strip()
        self._batch_cfg = dict(
            proxy=proxy,
            backend_local=is_local,
            whisper_model=self.whisper_combo.currentText(),
            translate=self.translate_check.isChecked(),
            language=self.lang_combo.currentText(),
            stt_model=self.stt_combo.currentText(),
        )

        self.status_label.setText(
            f"Batch: 0/{self.batch_total} done ({len(self.active_workers)} active)")
        self.statusBar().showMessage(
            f"Transcribing {self.batch_total} file(s) "
            f"with up to {max_jobs} parallel job(s)…")
        self._launch_batch_workers()

    def _launch_batch_workers(self):
        if self.batch_cancel:
            return
        is_local = self._batch_cfg["backend_local"]
        while (len(self.active_workers) < self._batch_max_jobs
               and self.batch_paths):
            path = self.batch_paths.pop(0)
            self._set_file_item_status(path, "▶", "transcribing")
            worker = FileTranscribeWorker(
                audio_path=path,
                backend_local=is_local,
                whisper_model=self._batch_cfg["whisper_model"],
                translate=self._batch_cfg["translate"],
                language=self._batch_cfg["language"],
                stt_model=self._batch_cfg["stt_model"],
                proxy=self._batch_cfg["proxy"],
            )
            worker.started_job.connect(self._on_worker_started)
            worker.finished_job.connect(self._on_worker_finished)
            worker.error_job.connect(self._on_worker_error)
            worker.progress_job.connect(self._on_worker_progress)
            self.active_workers.append(worker)
            worker.start()

    def _on_worker_started(self, path):
        self._set_file_item_status(path, "▶", "transcribing")

    def _on_worker_progress(self, path, msg):
        self._set_file_item_status(path, "▶", msg)
        if hasattr(self, "_loading_text"):
            self.loading_label.setText(
                f"Transcribing {self.batch_done}/{self.batch_total}  "
                f"({len(self.active_workers)} active)")

    def _on_worker_finished(self, path, text, lang, segments):
        text = text.strip() if text else "(no speech detected)"
        self.batch_results[path] = ("ok", text, lang, segments)
        self._set_file_item_status(path, "✓", "done")
        self._append_file_output(path, text, lang)
        model = (f"local:{self._batch_cfg['whisper_model']}"
                 if self._batch_cfg["backend_local"]
                 else f"openrouter:{self._batch_cfg['stt_model']}")
        self._log_history(path, model, text)
        self._retire_worker(path)
        if (self.diarize_check.isChecked() and segments
                and self._batch_cfg["backend_local"]):
            self._start_file_diarize(path, segments)
        self._batch_advance()

    def _on_worker_error(self, path, msg):
        self.batch_results[path] = ("err", msg)
        self._set_file_item_status(path, "✗", "error")
        self._append_file_output(path, f"ERROR: {msg}\n", None, is_error=True)
        self.statusBar().showMessage(f"Error: {os.path.basename(path)}: {msg}")
        self._retire_worker(path)
        self._batch_advance()

    def _retire_worker(self, path):
        for w in list(self.active_workers):
            if w.audio_path == path:
                w.wait(2000)
                self.active_workers.remove(w)
                break
        self.batch_done += 1
        self.batch_progress.setValue(self.batch_done)
        self.status_label.setText(
            f"Batch: {self.batch_done}/{self.batch_total} done "
            f"({len(self.active_workers)} active)")

    def _batch_advance(self):
        if self.batch_cancel:
            if not self.active_workers and not self.active_diarize_workers:
                self._finish_batch()
            return
        if self.batch_paths:
            self._launch_batch_workers()
        elif not self.active_workers and not self.active_diarize_workers:
            self._finish_batch()

    def _finish_batch(self):
        self.file_mode = False
        self.transcribe_btn.setEnabled(self._can_transcribe())
        self.open_files_btn.setEnabled(True)
        self.cancel_batch_btn.setEnabled(False)
        self._stop_loading()
        errs = sum(1 for v in self.batch_results.values() if v[0] == "err")
        ok = self.batch_done - errs
        msg = f"Batch complete: {ok} ok, {errs} error(s), {self.batch_total} total."
        self.status_label.setText(msg)
        self.statusBar().showMessage(msg)
        self.batch_cancel = False

    def _cancel_batch(self):
        if not (self.active_workers or self.batch_paths
                or self.active_diarize_workers):
            return
        self.batch_cancel = True
        for p in self.batch_paths:
            self._set_file_item_status(p, "✗", "cancelled")
            self.batch_results[p] = ("err", "cancelled by user")
        self.batch_paths = []
        self.statusBar().showMessage(
            "Cancelling batch… (in-flight jobs will finish)")
        self._start_loading("Cancelling")
        if not self.active_workers and not self.active_diarize_workers:
            self._finish_batch()

    def _start_file_diarize(self, path, segments):
        hf_token = get_hf_token()
        if not hf_token:
            self._append_file_output(path,
                "DIARIZATION SKIPPED: no HuggingFace token.\n", None, is_error=True)
            self.statusBar().showMessage("Diarization skipped: no HF token.")
            return
        self._set_file_item_status(path, "🎙", "diarizing")
        w = FileDiarizeWorker(
            audio_path=path, segments=segments,
            num_speakers=self.num_speakers_spin.value(),
            proxy=self._batch_cfg["proxy"], hf_token=hf_token,
        )
        w.finished_job.connect(self._on_file_diarize_finished)
        w.error_job.connect(self._on_file_diarize_error)
        w.progress_job.connect(self._on_worker_progress)
        self.active_diarize_workers.append(w)
        w.start()

    def _on_file_diarize_finished(self, path, formatted_text):
        self._append_file_output(path, formatted_text + "\n", None)
        self._log_history(path, "diarization", formatted_text)
        self._set_file_item_status(path, "✓", "done + diarized")
        for w in list(self.active_diarize_workers):
            if w.audio_path == path:
                w.wait(2000)
                self.active_diarize_workers.remove(w)
                break
        self._batch_advance()

    def _on_file_diarize_error(self, path, msg):
        self._append_file_output(path, f"DIARIZATION ERROR: {msg}\n",
                                 None, is_error=True)
        self._set_file_item_status(path, "✓", "done (diarize failed)")
        for w in list(self.active_diarize_workers):
            if w.audio_path == path:
                w.wait(2000)
                self.active_diarize_workers.remove(w)
                break
        self._batch_advance()

    def _append_file_output(self, path, text, lang, is_error=False):
        name = os.path.basename(path)
        cursor = self.text_output.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if self.text_output.toPlainText().strip():
            cursor.insertText("\n\n")
        cursor.insertText(f"===== {name} =====\n")
        cursor.insertText(text)
        if lang and lang != "auto" and not is_error:
            cursor.insertText(f"\n[language: {lang}]\n")
        self.text_output.setTextCursor(cursor)

    # ------------------------------------------------------------------
    # Utility actions
    # ------------------------------------------------------------------

    def _copy_text(self):
        text = self.text_output.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            self.statusBar().showMessage("Copied to clipboard.")

    def _save_mp3_as(self):
        if not self.current_mp3 or not os.path.exists(self.current_mp3):
            QMessageBox.warning(self, "No MP3", "No MP3 file to save. Record first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save MP3 As", os.path.expanduser("~/recording.mp3"),
            "MP3 files (*.mp3);;All files (*)"
        )
        if path:
            import shutil
            shutil.copy2(self.current_mp3, path)
            self.statusBar().showMessage(f"Saved: {path}")

    def _save_txt_as(self):
        text = self.text_output.toPlainText()
        if not text:
            QMessageBox.warning(self, "No Text", "No text to save.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Text As", os.path.expanduser("~/transcription.txt"),
            "Text files (*.txt);;All files (*)"
        )
        if path:
            Path(path).write_text(text, encoding="utf-8")
            self.statusBar().showMessage(f"Saved: {path}")

    def _open_recordings_dir(self):
        subprocess.Popen(["xdg-open", str(RECORDINGS_DIR)])

    def _clear(self):
        self.text_output.clear()
        self.realtime_text_parts = []
        self.transcription_segments = []
        self.last_transcribed_text = ""
        self._stop_loading()
        self.status_label.setText("Ready")
        self.statusBar().showMessage("Ready.")

    def _log_history(self, audio, model, text):
        record = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "audio": str(audio),
            "model": model,
            "text": text,
        }
        try:
            with HISTORY_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def closeEvent(self, event):
        if self.recording_thread and self.recording_thread.isRunning():
            self.recording_thread.stop()
            self.recording_thread.wait(5000)
        if self.transcribe_thread and self.transcribe_thread.isRunning():
            self.transcribe_thread.wait(10000)
        if self.diarize_thread and self.diarize_thread.isRunning():
            self.diarize_thread.wait(10000)
        if self.mp3_thread and self.mp3_thread.isRunning():
            self.mp3_thread.wait(10000)
        self.batch_cancel = True
        self.batch_paths = []
        for w in list(self.active_workers):
            w.wait(5000)
        for w in list(self.active_diarize_workers):
            w.wait(5000)
        event.accept()


# ---------------------------------------------------------------------------
# Entry point — force light theme
# ---------------------------------------------------------------------------

def _force_light_env():
    """Disable KDE/GNOME dark theme integration BEFORE QApplication is created."""
    # Disable KDE platform theme plugin (forces Breeze Dark palette)
    os.environ["QT_QPA_PLATFORMTHEME"] = ""
    # Tell Qt we want a light color scheme (Qt 6.5+ reads this)
    os.environ["QT_QPA_PLATFORM"] = os.environ.get("QT_QPA_PLATFORM", "")
    # Disable KDE color scheme detection
    os.environ["KDE_FULL_SESSION"] = ""
    # Force light mode for Qt6 color scheme detection
    os.environ["QT_QPA_DISABLE_PLATFORMINTEGRATION"] = ""


def _build_light_palette() -> QPalette:
    """Build a comprehensive light palette covering ALL color roles/groups."""
    p = QPalette()
    white = QColor("#ffffff")
    surface = QColor("#f6f7f9")
    surface2 = QColor("#eef0f3")
    text = QColor("#111827")
    text_dim = QColor("#6b7280")
    border = QColor("#e5e7eb")
    accent = QColor("#2563eb")
    accent_text = QColor("#ffffff")

    # Active group
    for group in [QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive,
                  QPalette.ColorGroup.Disabled]:
        p.setColor(group, QPalette.ColorRole.Window, white)
        p.setColor(group, QPalette.ColorRole.WindowText, text)
        p.setColor(group, QPalette.ColorRole.Base, white)
        p.setColor(group, QPalette.ColorRole.AlternateBase, surface)
        p.setColor(group, QPalette.ColorRole.Text, text)
        p.setColor(group, QPalette.ColorRole.Button, white)
        p.setColor(group, QPalette.ColorRole.ButtonText, text)
        p.setColor(group, QPalette.ColorRole.Highlight, accent)
        p.setColor(group, QPalette.ColorRole.HighlightedText, accent_text)
        p.setColor(group, QPalette.ColorRole.ToolTipBase, text)
        p.setColor(group, QPalette.ColorRole.ToolTipText, white)
        p.setColor(group, QPalette.ColorRole.PlaceholderText, text_dim)
        p.setColor(group, QPalette.ColorRole.BrightText, QColor("#dc2626"))
        p.setColor(group, QPalette.ColorRole.Link, accent)
        p.setColor(group, QPalette.ColorRole.LinkVisited, QColor("#7c3aed"))
        # Light/Mid/Dark for 3D bevels
        p.setColor(group, QPalette.ColorRole.Light, QColor("#ffffff"))
        p.setColor(group, QPalette.ColorRole.Midlight, surface)
        p.setColor(group, QPalette.ColorRole.Mid, surface2)
        p.setColor(group, QPalette.ColorRole.Dark, border)
        p.setColor(group, QPalette.ColorRole.Shadow, QColor("#9ca3af"))
        # Shadow text for disabled
        if group == QPalette.ColorGroup.Disabled:
            p.setColor(group, QPalette.ColorRole.WindowText, text_dim)
            p.setColor(group, QPalette.ColorRole.Text, text_dim)
            p.setColor(group, QPalette.ColorRole.ButtonText, text_dim)

    return p


def main():
    # MUST be called before QApplication is created
    _force_light_env()

    app = QApplication(sys.argv)
    app.setApplicationName("Voice Transcribe")

    # Force Fusion style (bypasses Breeze/Oxygen dark styles)
    app.setStyle("Fusion")
    # Apply comprehensive light palette to ALL color groups
    app.setPalette(_build_light_palette())

    # Also set the default palette for any widgets created later
    QApplication.setPalette(_build_light_palette())

    icon_path = (Path.home() /
                 ".local/share/icons/hicolor/scalable/apps/voice-transcribe.svg")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    window = VoiceTranscribeGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
