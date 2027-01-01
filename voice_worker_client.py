"""Parent-side JSON-lines client for the isolated voice worker.

Only the standard library is imported here.  The worker is a fresh Python process
that loads numpy / sounddevice / sherpa-onnx and owns the microphone.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path
from typing import Any

from voice_engine import VoiceError


def find_dependency_root() -> str:
    """Locate the dependency directory the Sakura plugin runner put on sys.path."""
    for entry in sys.path:
        if not entry:
            continue
        try:
            candidate = Path(entry)
            if (candidate / "sounddevice.py").is_file() and (candidate / "sherpa_onnx").is_dir():
                return str(candidate)
        except OSError:
            continue
    return ""


class WorkerClient:
    def __init__(self, *, worker_script: str | Path, data_dir: str | Path) -> None:
        self._script = Path(worker_script)
        self._data_dir = Path(data_dir)
        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._pending: dict[str, dict[str, Any]] = {}
        self._next_id = 0
        self._ready = threading.Event()
        self._fatal = ""
        self._dead = True
        self._closed = False
        self._stderr: deque[str] = deque(maxlen=24)
        self._threads: list[threading.Thread] = []

    # -- lifecycle ---------------------------------------------------------

    def start(self, timeout: float = 45.0) -> None:
        dependency_root = find_dependency_root()
        if not dependency_root:
            raise VoiceError(
                "VOICE_WORKER_DEPS",
                "找不到语音依赖目录（sounddevice / sherpa-onnx / numpy）。请在 Sakura 的插件页重新安装本插件，让安装器准备依赖。",
            )
        command = [
            sys.executable,
            "-I", "-S", "-B", "-X", "utf8",
            str(self._script),
            "--dependency-root", dependency_root,
        ]
        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "utf-8"
        environment["PYTHONUNBUFFERED"] = "1"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(self._data_dir),
                env=environment,
                creationflags=creationflags,
            )
        except OSError as error:
            raise VoiceError("VOICE_WORKER_SPAWN_FAILED", f"无法启动语音工作进程：{type(error).__name__}") from error
        with self._lock:
            self._process = process
            self._dead = False
            self._ready.clear()
            self._fatal = ""
        stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(process,), name="sakura-voice-worker-stderr", daemon=True
        )
        reader_thread = threading.Thread(
            target=self._read_loop, args=(process,), name="sakura-voice-worker-reader", daemon=True
        )
        self._threads = [stderr_thread, reader_thread]
        stderr_thread.start()
        reader_thread.start()
        if not self._ready.wait(timeout):
            self._kill()
            raise VoiceError(
                "VOICE_WORKER_START_TIMEOUT",
                "语音工作进程没有在预期时间内就绪。请查看 Sakura 的插件日志，或重新安装插件准备依赖。",
            )
        if self._fatal:
            message = self._fatal
            self._kill()
            raise VoiceError("VOICE_WORKER_IMPORT_FAILED", f"语音工作进程无法加载识别依赖：{message}")
        if process.poll() is not None:
            self._kill()
            raise VoiceError("VOICE_WORKER_EXITED", "语音工作进程启动后立即退出了，请稍后重试或重新安装插件。")

    def _drain_stderr(self, process: subprocess.Popen[Any]) -> None:
        try:
            stream = process.stderr
            if stream is None:
                return
            for line in stream:
                text = str(line).strip()
                if not text:
                    continue
                with self._lock:
                    self._stderr.append(text[-500:])
        except Exception:
            pass

    def _read_loop(self, process: subprocess.Popen[Any]) -> None:
        try:
            stream = process.stdout
            if stream is None:
                return
            for line in stream:
                text = str(line).strip()
                if not text:
                    continue
                try:
                    message = json.loads(text)
                except json.JSONDecodeError:
                    with self._lock:
                        self._stderr.append("unparsable worker output: " + text[:200])
                    continue
                if not isinstance(message, dict):
                    continue
                if "event" in message:
                    event = message.get("event")
                    if event == "ready":
                        self._ready.set()
                    elif event == "fatal":
                        with self._lock:
                            self._fatal = str(message.get("message") or message.get("code") or "unknown error")[:800]
                        self._ready.set()
                    continue
                request_id = message.get("id")
                with self._lock:
                    pending = self._pending.pop(str(request_id), None)
                if pending is not None:
                    pending["response"] = message
                    pending["event"].set()
        except Exception as error:
            with self._lock:
                self._stderr.append(f"worker reader failed: {type(error).__name__}")
        finally:
            self._dead = True
            self._ready.set()
            with self._lock:
                pending_items = list(self._pending.values())
                self._pending.clear()
            for pending in pending_items:
                pending["error"] = VoiceError(
                    "VOICE_WORKER_EXITED",
                    "语音工作进程意外退出了。请打开插件设置点「刷新状态」，或保存并应用设置来重新启动它。",
                )
                pending["event"].set()

    def _kill(self) -> None:
        with self._lock:
            process = self._process
            self._process = None
            self._dead = True
        if process is not None:
            for stream in (process.stdin, process.stdout, process.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass
            try:
                process.terminate()
            except Exception:
                pass
            try:
                process.wait(timeout=3)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        process = self._process
        if process is None:
            return
        try:
            self.request("shutdown", timeout=1.0)
        except Exception:
            pass
        try:
            process.wait(timeout=2)
        except Exception:
            self._kill()
            return
        with self._lock:
            self._process = None
            self._dead = True

    # -- requests ----------------------------------------------------------

    def request(self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
        with self._lock:
            process = self._process
            if self._closed or process is None or self._dead or process.poll() is not None:
                raise VoiceError("VOICE_WORKER_EXITED", "语音工作进程没有在运行。请在插件设置里保存并应用设置来重新启动它。")
            self._next_id += 1
            request_id = str(self._next_id)
            box: dict[str, Any] = {"event": threading.Event(), "response": None, "error": None}
            self._pending[request_id] = box
        line = json.dumps({"id": request_id, "method": method, "params": params or {}}, ensure_ascii=False) + "\n"
        try:
            with self._write_lock:
                assert process.stdin is not None
                process.stdin.write(line)
                process.stdin.flush()
        except Exception as error:
            with self._lock:
                self._pending.pop(request_id, None)
            raise VoiceError("VOICE_WORKER_PIPE", "无法把指令交给语音工作进程，请重新应用插件设置。") from error
        if not box["event"].wait(timeout):
            with self._lock:
                self._pending.pop(request_id, None)
            raise VoiceError("VOICE_WORKER_TIMEOUT", "语音工作进程太长时间没有回应。请稍后再试或重新应用插件设置。")
        if box["error"] is not None:
            raise box["error"]
        response = box["response"]
        if not isinstance(response, dict):
            raise VoiceError("VOICE_WORKER_BAD_RESPONSE", "语音工作进程返回了无法识别的内容。")
        if not response.get("ok"):
            raise VoiceError(str(response.get("code") or "VOICE_WORKER_FAILED"), str(response.get("message") or "语音工作进程出错了。"))
        result = response.get("result")
        return result if isinstance(result, dict) else {}

    def configure(self, *, model_dir: str, language: str, vad_threshold: float) -> None:
        self.request("configure", {"model_dir": str(model_dir), "language": language, "vad_threshold": float(vad_threshold)})

    def start_recording(self, device: str) -> None:
        self.request("start_recording", {"device": device}, timeout=20.0)

    def stop_and_transcribe(self) -> dict[str, Any]:
        return self.request("stop_and_transcribe", timeout=240.0)

    def stderr_tail(self) -> str:
        with self._lock:
            return " | ".join(self._stderr)
