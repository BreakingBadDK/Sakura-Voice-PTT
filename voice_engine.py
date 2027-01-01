"""Sakura 语音按键的硬件与模型层。

This module is intentionally independent of Sakura's private ``app.*`` modules: it only
uses Python's standard library plus the three packages declared in requirements.txt.
It is a standalone implementation.  The interaction design (a global talk key that you
hold to talk and release to send) is inspired by Pal-AI-Lab/Coopanion's public README;
no Coopanion code is copied.  The small Silero VAD span-merging approach follows the
MIT-licensed Sakura SenseVoice plugin so short natural pauses do not split a sentence.
"""
from __future__ import annotations

import ctypes
import re
import sys
import threading
import time
import wave
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

SAMPLE_RATE = 16000
MODES = ("hold", "toggle")
MODE_LABELS = {"hold": "按住说话", "toggle": "点按切换"}
LANGUAGES = ("auto", "zh", "yue", "en", "ja", "ko")
LANGUAGE_LABELS = {
    "auto": "自动检测",
    "zh": "普通话",
    "yue": "粤语",
    "en": "英语",
    "ja": "日语",
    "ko": "韩语",
}

DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": True,
    "mode": "hold",
    "hotkey": "F9",
    "device": "",
    "language": "auto",
    "maxSeconds": 60,
    "vadThreshold": 0.5,
    "beeps": True,
    "modelDir": "",
}

MIN_CAPTURE_SECONDS = 0.25
# Silence below this RMS is treated as "nothing was said" before paying for ASR.
MIN_AUDIO_RMS = 0.00025
MAX_AUDIO_SECONDS = 300
# Silero VAD force-splits a span at this length, and separate spans are decoded
# without each other's context.  SenseVoice handles up to ~30 s in one pass;
# 15 s split ordinary long sentences (and joined them with a space).  Keep a
# safety margin under 30 s and only cut genuinely long dictations.
MAX_VAD_SEGMENT_SECONDS = 28
SENSEVOICE_MODELS = ("model.int8.onnx", "tokens.txt", "silero_vad.onnx")
_SENSEVOICE_TAGS = re.compile(r"<\|[^|<>]*\|>")
_VALID_KEYS = re.compile(r"^[A-Za-z0-9_.-]+$")


class VoiceError(RuntimeError):
    """An error with a stable code and a message that is safe to show to the user."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Configuration


def _as_bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() not in {"0", "false", "no", "off", ""}


def _as_int(value: object, default: int, minimum: int, maximum: int) -> int:
    try:
        number = int(float(str(value).strip()))
    except (TypeError, ValueError, OverflowError):
        return default
    return max(minimum, min(maximum, number))


def _as_float(value: object, default: float, minimum: float, maximum: float) -> float:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError, OverflowError):
        return default
    if number != number:  # NaN
        return default
    return max(minimum, min(maximum, number))


def normalize_config(value: object) -> dict[str, Any]:
    """Return a complete, typed and bounded configuration mapping."""
    raw: Mapping[str, object] = value if isinstance(value, Mapping) else {}
    mode = str(raw.get("mode", "hold")).strip().lower()
    language = str(raw.get("language", "auto")).strip().lower()
    return {
        "enabled": _as_bool(raw.get("enabled"), True),
        "mode": mode if mode in MODES else "hold",
        "hotkey": (str(raw.get("hotkey", "F9")).strip() or "F9")[:80],
        "device": str(raw.get("device", "")).strip()[:256],
        "language": language if language in LANGUAGES else "auto",
        "maxSeconds": _as_int(raw.get("maxSeconds"), 60, 5, MAX_AUDIO_SECONDS),
        "vadThreshold": _as_float(raw.get("vadThreshold"), 0.5, 0.10, 0.95),
        "beeps": _as_bool(raw.get("beeps"), True),
        "modelDir": str(raw.get("modelDir", "")).strip()[:1024],
    }


# ---------------------------------------------------------------------------
# Hotkey parsing and global polling

_MODIFIER_KEYS = {
    "ctrl": 0x11,
    "control": 0x11,
    "lctrl": 0xA2,
    "rctrl": 0xA3,
    "shift": 0x10,
    "lshift": 0xA0,
    "rshift": 0xA1,
    "alt": 0x12,
    "lalt": 0xA4,
    "ralt": 0xA5,
    "win": 0x5B,
    "lwin": 0x5B,
    "rwin": 0x5C,
}
_NAMED_KEYS = {
    "space": 0x20,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    "backspace": 0x08,
    "insert": 0x2D,
    "delete": 0x2E,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "`": 0xC0,
    "-": 0xBD,
    "=": 0xBB,
    "[": 0xDB,
    "]": 0xDD,
    "\\": 0xDC,
    ";": 0xBA,
    "'": 0xDE,
    ",": 0xBC,
    ".": 0xBE,
    "/": 0xBF,
    "capslock": 0x14,
    "printscreen": 0x2C,
    "pause": 0x13,
}
_MODIFIER_VKS = frozenset(_MODIFIER_KEYS.values())


def parse_hotkey(expression: object) -> tuple[int, ...]:
    """Turn ``F9`` or ``Ctrl+Shift+Space`` into virtual-key codes.

    Raises ValueError for anything that is not a supported key or combination.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("说话键不能为空，例如 F9 或 Ctrl+Shift+Space。")
    parts = [part.strip() for part in expression.split("+")]
    if any(not part for part in parts):
        raise ValueError("说话键格式无效，例如 F9 或 Ctrl+Shift+Space。")
    codes: list[int] = []
    for part in parts:
        lowered = part.lower()
        if lowered in _MODIFIER_KEYS:
            code = _MODIFIER_KEYS[lowered]
        elif lowered in _NAMED_KEYS:
            code = _NAMED_KEYS[lowered]
        elif re.fullmatch(r"f(?:[1-9]|1[0-9]|2[0-4])", lowered):
            code = 0x6F + int(lowered[1:])
        elif len(part) == 1 and part.isalpha() and part.isascii():
            code = ord(part.upper())
        elif len(part) == 1 and part.isdigit() and part.isascii():
            code = ord(part)
        else:
            raise ValueError(f"无法识别说话键「{part}」。支持 F1–F24、字母、数字、Space、Tab 和常用修饰键。")
        if code not in codes:
            codes.append(code)
    if not any(code not in _MODIFIER_VKS for code in codes):
        raise ValueError("说话键需要一个普通按键，例如 F9 或 Ctrl+Shift+Space。")
    return tuple(codes)


def _get_async_key_state(vk: int) -> bool:
    """Read a key's global pressed state without consuming or blocking the key."""
    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    except AttributeError:
        return False
    try:
        return bool(int(user32.GetAsyncKeyState(int(vk))) & 0x8000)
    except Exception:
        return False


class HotkeyMonitor(threading.Thread):
    """Poll ``GetAsyncKeyState`` and report pressed/released edges.

    GetAsyncKeyState observes the keyboard globally, works while another window is in
    front, and never suppresses the key.  A low-level keyboard hook would be more
    intrusive and is deliberately avoided.
    """

    def __init__(
        self,
        keys: Sequence[int],
        on_change: Callable[[bool], object],
        *,
        poll_interval: float = 0.015,
        is_down: Callable[[int], bool] | None = None,
    ) -> None:
        super().__init__(name="sakura-voice-hotkey", daemon=True)
        self.keys = tuple(int(key) for key in keys)
        self._on_change = on_change
        self._poll_interval = max(0.005, float(poll_interval))
        self._is_down = is_down or _get_async_key_state
        self._stop_event = threading.Event()
        self.last_error = ""

    def stop(self) -> None:
        self._stop_event.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout=1.5)

    def run(self) -> None:
        previous = False
        try:
            while not self._stop_event.wait(self._poll_interval):
                active = all(bool(self._is_down(key)) for key in self.keys)
                if active != previous:
                    previous = active
                    try:
                        self._on_change(active)
                    except Exception:
                        # The callback owns its error presentation; a monitoring
                        # thread must survive a transient failure.
                        continue
        except Exception as error:  # pragma: no cover - defensive
            self.last_error = type(error).__name__


# ---------------------------------------------------------------------------
# Audio


def resolve_device_index(device: object) -> int | None:
    """Resolve a configured device name/number to a sounddevice index."""
    text = str(device or "").strip()
    if not text:
        return None
    try:
        import sounddevice as sd
    except Exception as error:  # pragma: no cover - depends on the host environment
        raise VoiceError("VOICE_AUDIO_DEPENDENCY", "还没有准备好 sounddevice，无法使用麦克风。请通过 Sakura 的插件安装功能安装本插件。") from error
    if text.isdigit():
        index = int(text)
        try:
            info = sd.query_devices(index)
        except Exception as error:
            raise VoiceError("VOICE_DEVICE_NOT_FOUND", f"没有编号为 {index} 的麦克风，请在插件设置里留空使用系统默认或重新填写设备名。") from error
        if int(info.get("max_input_channels", 0)) <= 0:
            raise VoiceError("VOICE_DEVICE_NOT_INPUT", f"设备 {text} 不是可用于录音的输入设备。")
        return index
    wanted = text.casefold()
    try:
        devices = sd.query_devices()
    except Exception as error:
        raise VoiceError("VOICE_DEVICE_QUERY_FAILED", "读取麦克风列表失败，请检查系统音频设备后重试。") from error
    exact = []
    partial = []
    for index, info in enumerate(devices):
        if int(info.get("max_input_channels", 0)) <= 0:
            continue
        name = str(info.get("name", "")).strip()
        if name.casefold() == wanted:
            exact.append(index)
        elif wanted in name.casefold():
            partial.append((name, index))
    if exact:
        return exact[0]
    if partial:
        # Prefer the shortest matching name: "麦克风 (Realtek)" wins over
        # "立体声混音 (Realtek)" when someone searches for Realtek.
        partial.sort(key=lambda item: (len(item[0]), item[1]))
        return partial[0][1]
    raise VoiceError("VOICE_DEVICE_NOT_FOUND", f"没有找到名称包含「{text}」的麦克风。请在插件设置里查看可用输入设备。")


def describe_input_devices() -> str:
    """A short, human-readable list for the settings page. Never raises."""
    try:
        import sounddevice as sd

        lines: list[str] = []
        seen: set[str] = set()
        for index, info in enumerate(sd.query_devices()):
            if int(info.get("max_input_channels", 0)) <= 0:
                continue
            name = str(info.get("name", "")).strip()
            if not name or name in seen:
                continue
            seen.add(name)
            lines.append(f"{index} · {name}")
        try:
            default = sd.query_devices(kind="input")
            head = f"系统默认输入：{default.get('name', '未知')}"
        except Exception:
            head = "系统默认输入：未知"
        if not lines:
            return head + "\n没有发现可用的麦克风。"
        return head + "\n" + "\n".join(lines[:14])
    except Exception as error:  # dependency missing or PortAudio failed
        return f"暂时读不到输入设备：{type(error).__name__}"


def resample_to_16k(samples: Any, source_rate: int) -> Any:
    """Linear-resample mono float audio to 16 kHz (adequate for speech recognition)."""
    import numpy as np

    array = np.asarray(samples, dtype=np.float32).reshape(-1)
    if source_rate == SAMPLE_RATE or array.size == 0:
        return array
    target_size = max(1, int(round(array.size * SAMPLE_RATE / float(source_rate))))
    source_positions = np.linspace(0.0, 1.0, array.size, endpoint=False, dtype=np.float64)
    target_positions = np.linspace(0.0, 1.0, target_size, endpoint=False, dtype=np.float64)
    return np.interp(target_positions, source_positions, array).astype(np.float32)


class MicrophoneRecorder:
    """One push-to-talk capture. The microphone is closed by ``stop``/``abort``."""

    def __init__(self, device: object = "", *, target_rate: int = SAMPLE_RATE) -> None:
        self.device = str(device or "").strip()
        self.target_rate = int(target_rate)
        self.samplerate = 0
        self._stream: Any | None = None
        self._frames: list[Any] = []
        self._lock = threading.Lock()
        self._np: Any | None = None
        self._drops = 0
        self._captured_frames = 0
        self._status_flags: set[str] = set()

    def start(self) -> None:
        try:
            import numpy as np
            import sounddevice as sd
        except Exception as error:  # pragma: no cover - depends on the host environment
            raise VoiceError("VOICE_AUDIO_DEPENDENCY", "还没有准备好麦克风依赖（sounddevice），请通过 Sakura 重新安装本插件。") from error
        self._np = np
        index = resolve_device_index(self.device)
        rates: list[int] = [self.target_rate]
        try:
            info = sd.query_devices(index, "input") if index is not None else sd.query_devices(kind="input")
            default_rate = int(round(float(info.get("default_samplerate", 0) or 0)))
            if default_rate > 0 and default_rate not in rates:
                rates.append(default_rate)
        except Exception:
            pass
        last_error: Exception | None = None
        for rate in rates:
            stream = None
            try:
                block = max(160, int(rate * 0.05))
                stream = sd.InputStream(
                    samplerate=rate,
                    channels=1,
                    dtype="float32",
                    device=index,
                    blocksize=block,
                    callback=self._callback,
                )
                stream.start()
                self._stream = stream
                self.samplerate = rate
                return
            except Exception as error:
                last_error = error
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        raise VoiceError(
            "VOICE_MIC_OPEN_FAILED",
            f"打不开麦克风：{last_error or '未知原因'}。请检查系统麦克风权限，或在插件设置里换一个输入设备。",
        )

    def _callback(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        try:
            with self._lock:
                self._frames.append(self._np.array(indata[:, 0], dtype="float32", copy=True))
                self._captured_frames += int(frames)
            if status and bool(getattr(status, "input_overflow", False)):
                with self._lock:
                    self._drops += 1
                    self._status_flags.add("input_overflow")
        except Exception:
            pass

    def stats(self) -> dict[str, Any]:
        """Capture health for diagnostics; contains no audio content."""
        with self._lock:
            return {
                "captured_seconds": round(self._captured_frames / self.samplerate, 3) if self.samplerate else 0.0,
                "samplerate": self.samplerate,
                "input_drops": self._drops,
                "status_flags": sorted(self._status_flags),
            }

    def _collect(self) -> Any:
        with self._lock:
            frames, self._frames = self._frames, []
        if not frames:
            return self._np.zeros(0, dtype="float32")
        samples = self._np.concatenate(frames).astype("float32", copy=False)
        if self.samplerate and self.samplerate != SAMPLE_RATE:
            samples = resample_to_16k(samples, self.samplerate)
        return self._np.ascontiguousarray(samples, dtype="float32")

    def stop(self) -> Any:
        """Stop capture, close the microphone and return 16 kHz mono float samples."""
        stream, self._stream = self._stream, None
        try:
            if stream is not None:
                try:
                    stream.stop()
                finally:
                    stream.close()
        finally:
            result = self._collect() if self._np is not None else []
        return result

    def abort(self) -> None:
        """Close the microphone and throw away whatever was captured."""
        try:
            self.stop()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Model discovery and local SenseVoice recognition


def model_dir_is_valid(directory: object) -> bool:
    root = Path(str(directory))
    try:
        return root.is_dir() and all((root / name).is_file() and (root / name).stat().st_size > 0 for name in SENSEVOICE_MODELS)
    except OSError:
        return False


def discover_model_dir(plugin_data_dir: object, configured: object = "") -> Path | None:
    """Find the already-downloaded SenseVoice model used by Sakura's ASR plugin.

    An explicit ``modelDir`` always wins.  Otherwise look in our own data directory
    and beside it (``data/plugins/<any sensevoice plugin>/models/<model>/``).  The
    model is never copied: the weights are large and Sakura's SenseVoice plugin
    already owns their lifecycle.
    """
    explicit = str(configured or "").strip()
    if explicit:
        candidate = Path(explicit)
        return candidate if model_dir_is_valid(candidate) else None
    own = Path(str(plugin_data_dir))
    roots: list[Path] = [own / "models", own]
    try:
        for sibling in sorted(own.parent.iterdir(), key=lambda item: item.name.casefold()):
            if sibling.is_dir() and "sensevoice" in sibling.name.casefold():
                roots.append(sibling / "models")
    except OSError:
        pass
    candidates: list[Path] = []
    for root in roots:
        candidates.append(root)
        try:
            candidates.extend(sorted((item for item in root.iterdir() if item.is_dir()), key=lambda item: item.name.casefold()))
        except OSError:
            continue
    for candidate in candidates:
        if model_dir_is_valid(candidate):
            return candidate
    return None


def _speech_spans(samples: Any, model_dir: Path, threshold: float) -> list[tuple[int, int]]:
    """Return bounded speech spans; [] means Silero found no speech."""
    import numpy as np
    import sherpa_onnx

    n = int(samples.size)
    if n == 0:
        return []
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(model_dir / "silero_vad.onnx")
    config.silero_vad.threshold = float(threshold)
    # Short natural pauses should not discard linguistic context; spans are
    # merged back together below, exactly like the bundled SenseVoice plugin.
    config.silero_vad.min_silence_duration = 0.25
    config.silero_vad.min_speech_duration = 0.15
    config.silero_vad.max_speech_duration = MAX_VAD_SEGMENT_SECONDS
    config.sample_rate = SAMPLE_RATE
    config.num_threads = 1
    buffer_seconds = max(10, min(120, int(n / SAMPLE_RATE) + 5))
    vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=buffer_seconds)
    window = config.silero_vad.window_size
    for offset in range(0, n, window):
        chunk = samples[offset:offset + window]
        if len(chunk) < window:
            chunk = np.pad(chunk, (0, window - len(chunk)))
        vad.accept_waveform(chunk)
    vad.flush()
    spans: list[list[int]] = []
    while not vad.empty():
        segment = vad.front
        # Keep 250 ms around the soft consonants Silero may miss at the boundary.
        start = max(0, int(segment.start) - 4000)
        end = min(n, int(segment.start) + len(segment.samples) + 4000)
        if spans and start - spans[-1][1] <= 16000 and end - spans[-1][0] <= MAX_VAD_SEGMENT_SECONDS * SAMPLE_RATE:
            spans[-1][1] = end
            vad.pop()
            continue
        if spans and start < spans[-1][1]:
            boundary = (start + spans[-1][1]) // 2
            spans[-1][1] = boundary
            start = boundary
        spans.append([start, end])
        vad.pop()
    return [(start, end) for start, end in spans if end > start]


def strip_sensevoice_tags(text: object) -> str:
    return " ".join(_SENSEVOICE_TAGS.sub("", str(text or "")).split())


class SenseVoiceTranscriber:
    """Lazy, in-memory SenseVoice recognizer. Only one worker thread uses it."""

    def __init__(self, model_dir: object, *, language: str = "auto", threshold: float = 0.5) -> None:
        self.model_dir = Path(str(model_dir))
        self.language = language
        self.threshold = threshold
        self._recognizer: Any | None = None
        self._engine_language: str | None = None
        self._np: Any | None = None
        self._sherpa: Any | None = None

    def _ensure_engine(self, language: str) -> tuple[Any, Any, Any]:
        import numpy as np
        import sherpa_onnx

        if self._recognizer is None or self._engine_language != language:
            self._recognizer = None
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(self.model_dir / "model.int8.onnx"),
                tokens=str(self.model_dir / "tokens.txt"),
                num_threads=2,
                use_itn=True,
                language="" if language == "auto" else language,
                provider="cpu",
            )
            self._engine_language = language
        self._np = np
        self._sherpa = sherpa_onnx
        return self._recognizer, np, sherpa_onnx

    def transcribe(self, samples: Any, *, language: str = "auto") -> str:
        import numpy as np

        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if audio.size < int(SAMPLE_RATE * 0.10):
            return ""
        if not self.model_dir_is_valid_safe():
            raise VoiceError("VOICE_MODEL_MISSING", "SenseVoice 模型文件不完整，请重新下载 SenseVoice 的语音识别模型。")
        recognizer, np, _ = self._ensure_engine(language)
        spans = _speech_spans(audio, self.model_dir, self.threshold)
        if not spans:
            return ""
        parts: list[str] = []
        for start, end in spans:
            stream = recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, audio[start:end])
            recognizer.decode_stream(stream)
            text = strip_sensevoice_tags(stream.result.text)
            if text:
                parts.append(text)
        return " ".join(parts).strip()

    def model_dir_is_valid_safe(self) -> bool:
        return model_dir_is_valid(self.model_dir)


def pcm16_wav_bytes(samples: Any) -> bytes:
    """Encode float samples as 16 kHz mono PCM16 WAV (used by tests and diagnostics)."""
    import io
    import numpy as np

    audio = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = (audio * 32767.0).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(SAMPLE_RATE)
        target.writeframes(pcm)
    return buffer.getvalue()
