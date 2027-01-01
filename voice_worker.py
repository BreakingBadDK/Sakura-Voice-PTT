"""Isolated microphone + SenseVoice worker for Sakura 语音按键.

The plugin Host runs this file in a fresh Python process.  It is deliberately a tiny
JSON-lines service: the plugin's hotkey logic never imports numpy or onnxruntime
itself.  Besides keeping the plugin process light, this isolates the native audio and
ONNX libraries from the Host's plugin RPC threads.

Protocol (one JSON object per line on the original stdout; diagnostics go to stderr):
  -> {"id": 1, "method": "configure", "params": {...}}
  <- {"id": 1, "ok": true, "result": {...}}
  <- {"event": "ready"}                         before any response
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_PROTOCOL_OUT = sys.stdout
# Third-party libraries must never write protocol bytes to the original stdout.
sys.stdout = sys.stderr


def _send(message: dict) -> None:
    _PROTOCOL_OUT.write(json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n")
    _PROTOCOL_OUT.flush()


def _error_payload(error: BaseException) -> tuple[str, str]:
    code = getattr(error, "code", None)
    if not isinstance(code, str) or not code:
        code = "VOICE_WORKER_FAILED"
    message = getattr(error, "message", None)
    if not isinstance(message, str) or not message:
        message = str(error).strip() or type(error).__name__
    return code[:80], message[:1000]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dependency-root", default="")
    args = parser.parse_args(argv)
    # The parent launches us with -I: add back only the two paths the plugin owns.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if args.dependency_root:
        sys.path.insert(0, args.dependency_root)

    try:
        import numpy as np
        import sounddevice  # noqa: F401  (fail early with a clear stderr message)
        import sherpa_onnx  # noqa: F401

        from voice_engine import (
            MIN_AUDIO_RMS,
            MIN_CAPTURE_SECONDS,
            SAMPLE_RATE,
            MicrophoneRecorder,
            SenseVoiceTranscriber,
            VoiceError,
        )
    except BaseException as error:  # pragma: no cover - host setup failure
        _send({"event": "fatal", "code": "VOICE_WORKER_IMPORT_FAILED", "message": f"{type(error).__name__}: {error}"})
        return 1

    _send({"event": "ready"})
    settings: dict = {}
    recorder: MicrophoneRecorder | None = None
    transcriber: SenseVoiceTranscriber | None = None
    transcriber_signature: tuple | None = None
    stopping = False

    def get_transcriber() -> SenseVoiceTranscriber:
        nonlocal transcriber, transcriber_signature
        model_dir = settings.get("model_dir") or ""
        signature = (str(model_dir), float(settings.get("vad_threshold", 0.5)))
        if transcriber is None or transcriber_signature != signature:
            transcriber = SenseVoiceTranscriber(model_dir, threshold=float(settings.get("vad_threshold", 0.5)))
            transcriber_signature = signature
        return transcriber

    for line in sys.stdin:
        if stopping:
            break
        line = line.strip()
        if not line:
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            method = request.get("method")
            params = request.get("params") or {}
            if method == "configure":
                settings = dict(params)
                transcriber = None
                transcriber_signature = None
                result: dict = {"configured": True}
            elif method == "start_recording":
                if recorder is not None:
                    raise VoiceError("VOICE_ALREADY_RECORDING", "上一段录音还没有结束。")
                if not settings.get("model_dir"):
                    raise VoiceError("VOICE_MODEL_MISSING", "没有配置 SenseVoice 模型目录。")
                recorder = MicrophoneRecorder(str(params.get("device") or ""))
                recorder.start()
                result = {"samplerate": recorder.samplerate}
            elif method == "stop_and_transcribe":
                if recorder is None:
                    raise VoiceError("VOICE_NOT_RECORDING", "当前没有正在进行的录音。")
                active, recorder = recorder, None
                samples = active.stop()
                stats = active.stats()
                audio = np.asarray(samples, dtype=np.float32).reshape(-1)
                if audio.size / float(SAMPLE_RATE) < MIN_CAPTURE_SECONDS:
                    result = {"text": "", "reason": "too_short", "stats": stats}
                else:
                    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
                    if rms < MIN_AUDIO_RMS:
                        result = {"text": "", "reason": "silent", "stats": stats}
                    else:
                        engine = get_transcriber()
                        text = " ".join(str(engine.transcribe(samples, language=str(settings.get("language") or "auto")) or "").split())[:4000]
                        result = {"text": text, "reason": "" if text else "no_speech", "stats": stats}
            elif method == "transcribe_file":
                # A small diagnostic hook used by the integration test: transcribe
                # an existing 16 kHz mono PCM16 WAV without touching the microphone.
                import wave

                path = Path(str(params.get("path") or ""))
                with wave.open(str(path), "rb") as source:
                    if (source.getframerate(), source.getnchannels(), source.getsampwidth(), source.getcomptype()) != (16000, 1, 2, "NONE"):
                        raise VoiceError("VOICE_AUDIO_INVALID", "诊断音频必须是 16 kHz 单声道 16 位 PCM WAV。")
                    raw = source.readframes(source.getnframes())
                samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                engine = get_transcriber()
                text = engine.transcribe(samples, language=str(params.get("language") or settings.get("language") or "auto"))
                result = {"text": " ".join(str(text or "").split())[:4000]}
            elif method == "ping":
                result = {"alive": True}
            elif method == "shutdown":
                if recorder is not None:
                    recorder.abort()
                    recorder = None
                _send({"id": request_id, "ok": True, "result": {"bye": True}})
                stopping = True
                continue
            else:
                raise VoiceError("VOICE_WORKER_UNKNOWN_METHOD", f"未知的语音工作进程指令：{method}")
            _send({"id": request_id, "ok": True, "result": result})
        except BaseException as error:
            code, message = _error_payload(error)
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            _send({"id": request_id, "ok": False, "code": code, "message": message})
            try:
                print(f"[voice_worker] {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            except Exception:
                pass
    if recorder is not None:
        try:
            recorder.abort()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
