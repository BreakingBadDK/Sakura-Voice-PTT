"""State machine for Sakura 语音按键.

The runtime owns the global hotkey monitor and the conversation hand-off.  Microphone
capture and local recognition happen in a separate worker process (voice_worker.py)
so this process stays light and native audio / ONNX libraries never share the Host's
plugin RPC threads.  Hardware and worker creation are injected for tests.
"""
from __future__ import annotations

import queue
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from voice_engine import (
    MODE_LABELS,
    VoiceError,
    HotkeyMonitor,
    discover_model_dir,
    normalize_config,
    parse_hotkey,
)
from voice_worker_client import WorkerClient

_PHASE_STATE = {
    "disabled": ("neutral", "已停用"),
    "idle": ("ready", "就绪"),
    "listening": ("working", "正在听"),
    "transcribing": ("working", "正在识别"),
    "sending": ("working", "已发给 Sakura"),
    "error": ("error", "未就绪"),
}
_TRANSIENT_SEND_ERRORS = {
    "VOICE_CHAT_BUSY",
    "VOICE_CHAT_NOT_READY",
    "VOICE_SEND_FAILED",
}


def _error_text(error: BaseException) -> str:
    message = getattr(error, "message", None)
    if isinstance(message, str) and message.strip():
        return message.strip()
    raw = str(error).strip()
    return raw if raw else type(error).__name__


def _error_code(error: BaseException) -> str:
    code = getattr(error, "code", None)
    if isinstance(code, str) and code:
        return code
    return type(error).__name__


class VoiceRuntime:
    """Owns runtime state; created once for the lifetime of the plugin process."""

    def __init__(
        self,
        *,
        plugin_data_dir: object,
        send_text: Callable[[str], None],
        logger: Any = None,
        worker_factory: Callable[[], Any] | None = None,
        monitor_factory: Callable[..., Any] = HotkeyMonitor,
        model_finder: Callable[..., Any] = discover_model_dir,
        platform_name: str | None = None,
    ) -> None:
        self._data_dir = Path(str(plugin_data_dir))
        self._send_text = send_text
        self._logger = logger
        self._worker_factory = worker_factory
        self._monitor_factory = monitor_factory
        self._model_finder = model_finder
        self._platform = sys.platform if platform_name is None else platform_name

        self._lock = threading.RLock()
        self._generation = 0
        self._closed = True
        self._config = normalize_config({})
        self._monitor: Any | None = None
        self._worker: Any | None = None
        self._timer: threading.Timer | None = None
        self._capturing = False
        self._model_dir: Path | None = None
        self._phase = "disabled"
        self._detail = ""
        self._last_heard = ""
        self._last_error = ""

        self._jobs: queue.Queue[Any] = queue.Queue()
        self._worker_thread = threading.Thread(
            target=self._job_loop,
            name="sakura-voice-recognizer",
            daemon=True,
        )
        self._worker_thread.start()

    # -- lifecycle ---------------------------------------------------------

    def start(self, raw_config: object) -> str:
        with self._lock:
            self._closed = False
        return self.configure(raw_config)

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
            old_monitor, self._monitor = self._monitor, None
            old_worker, self._worker = self._worker, None
            old_timer, self._timer = self._timer, None
            self._capturing = False
            self._phase = "disabled"
            self._detail = ""
        if old_timer is not None:
            old_timer.cancel()
        if old_monitor is not None:
            try:
                old_monitor.stop()
            except Exception:
                pass
        if old_worker is not None:
            try:
                old_worker.shutdown()
            except Exception:
                pass
        try:
            self._jobs.put_nowait(None)
        except Exception:
            pass

    # -- configuration -----------------------------------------------------

    def _new_worker(self) -> Any:
        if self._worker_factory is not None:
            return self._worker_factory()
        return WorkerClient(
            worker_script=Path(__file__).with_name("voice_worker.py"),
            data_dir=self._data_dir,
        )

    def configure(self, raw_config: object) -> str:
        """Apply a complete configuration immediately.

        A bad hotkey, missing model or unavailable microphone is shown as an error
        status instead of being raised: the setting is saved and the user can fix it.
        """
        cfg = normalize_config(raw_config)
        with self._lock:
            self._generation += 1
            generation = self._generation
            old_monitor, self._monitor = self._monitor, None
            old_worker, self._worker = self._worker, None
            old_timer, self._timer = self._timer, None
            self._capturing = False
            self._config = cfg
            self._phase = "idle"
            self._detail = ""
        if old_timer is not None:
            old_timer.cancel()
        if old_monitor is not None:
            try:
                old_monitor.stop()
            except Exception:
                pass
        if old_worker is not None:
            try:
                old_worker.shutdown()
            except Exception:
                pass

        if self._closed:
            self._set_phase("disabled", "插件尚未启动。")
            return "applied"
        if not cfg["enabled"]:
            self._set_phase("disabled", "打开「启用全局语音键」并保存后开始监听。")
            return "applied"
        if self._platform != "win32":
            self._set_phase("error", "全局说话键目前仅支持 Windows。")
            return "applied"
        try:
            keys = parse_hotkey(cfg["hotkey"])
        except ValueError as error:
            self._set_phase("error", str(error))
            self._log("warning", "语音按键的说话键无效", reason_code="VOICE_HOTKEY_INVALID")
            return "applied"

        model_dir = self._model_finder(self._data_dir, cfg["modelDir"])
        if not model_dir:
            if cfg["modelDir"]:
                message = (
                    "填写的位置里没有完整的 SenseVoice 模型。请确认目录中包含 model.int8.onnx、"
                    "tokens.txt 和 silero_vad.onnx，或清空「SenseVoice 模型目录」自动查找。"
                )
            else:
                message = (
                    "没有找到 SenseVoice 模型。请先在 Sakura 的插件页启用并准备好「SenseVoice 语音识别」的"
                    "识别模型与 VAD，或在本插件设置的高级选项里填写模型目录。"
                )
            self._set_phase("error", message)
            self._log("warning", "语音按键找不到语音模型", reason_code="VOICE_MODEL_MISSING")
            return "applied"

        worker: Any | None = None
        try:
            worker = self._new_worker()
            worker.start()
            if generation != self._generation or self._closed:
                worker.shutdown()
                return "applied"
            worker.configure(
                model_dir=str(model_dir),
                language=cfg["language"],
                vad_threshold=cfg["vadThreshold"],
            )
        except Exception as error:
            if worker is not None:
                try:
                    worker.shutdown()
                except Exception:
                    pass
            detail = _error_text(error)
            self._set_phase("error", detail or "语音工作进程没有准备好，请稍后重试。")
            self._log("error", "语音按键启动工作进程失败", reason_code=_error_code(error))
            return "applied"

        with self._lock:
            if generation != self._generation or self._closed:
                worker_stale = True
            else:
                self._worker = worker
                self._model_dir = Path(model_dir)
                self._phase = "idle"
                self._detail = self._idle_detail(cfg)
                worker_stale = False
        if worker_stale:
            try:
                worker.shutdown()
            except Exception:
                pass
            return "applied"

        monitor = self._monitor_factory(keys, lambda active, token=generation: self._on_hotkey(token, active))
        with self._lock:
            current = generation == self._generation and not self._closed
            if current:
                self._monitor = monitor
        if current:
            try:
                monitor.start()
            except Exception as error:
                with self._lock:
                    if self._monitor is monitor:
                        self._monitor = None
                        self._phase = "error"
                        self._detail = f"无法启动全局说话键监听：{_error_text(error)}"
                self._log("error", "语音按键无法启动热键监听", reason_code=_error_code(error))
                return "applied"
        else:
            try:
                monitor.stop()
            except Exception:
                pass
        return "applied"

    # -- status ------------------------------------------------------------

    def _idle_detail(self, cfg: Mapping[str, Any]) -> str:
        key = cfg["hotkey"]
        if cfg["mode"] == "toggle":
            return f"点一下 {key} 开始录音，再点一下结束并发送给 Sakura。"
        return f"按住 {key} 说话，松开就会发送给 Sakura。"

    def _set_phase(self, phase: str, detail: str) -> None:
        with self._lock:
            self._phase = phase
            self._detail = detail

    def status(self) -> dict[str, str]:
        with self._lock:
            state, label = _PHASE_STATE.get(self._phase, ("neutral", self._phase))
            return {"state": state, "label": label, "message": self._detail}

    @property
    def phase(self) -> str:
        with self._lock:
            return self._phase

    @property
    def last_heard(self) -> str:
        with self._lock:
            return self._last_heard

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    @property
    def model_dir(self) -> Path | None:
        with self._lock:
            return self._model_dir

    def _log(self, level: str, message: str, **fields: Any) -> None:
        if self._logger is None:
            return
        try:
            getattr(self._logger, level)(message, fields=fields or None)
        except Exception:
            try:
                self._logger.warning("语音按键日志记录失败", fields={"reason_code": "VOICE_LOG_FAILED"})
            except Exception:
                pass

    # -- hotkey / recording -----------------------------------------------

    def _on_hotkey(self, generation: int, active: bool) -> None:
        with self._lock:
            if generation != self._generation or self._closed:
                return
            if self._config["mode"] == "hold":
                if active:
                    self._begin_capture_locked(generation)
                else:
                    self._finish_capture_locked(generation)
            elif active:
                if not self._capturing:
                    self._begin_capture_locked(generation)
                else:
                    self._finish_capture_locked(generation)

    def _begin_capture_locked(self, generation: int) -> None:
        if self._capturing or self._closed:
            return
        if self._phase in {"transcribing", "sending"}:
            # One turn at a time. This is also what makes the sequential worker
            # protocol well-defined: no start is sent until the previous turn is done.
            return
        cfg = self._config
        worker = self._worker
        if worker is None:
            self._phase = "error"
            self._detail = "语音工作进程还没有准备好，请在插件设置里保存并应用设置。"
            return
        self._beep("start", cfg)
        try:
            worker.start_recording(cfg["device"])
        except Exception as error:
            message = _error_text(error)
            self._phase = "error"
            self._detail = message if isinstance(error, VoiceError) else f"打不开麦克风：{message}"
            self._last_error = self._detail
            self._log("warning", "语音按键无法开始录音", reason_code=_error_code(error), error_type=type(error).__name__)
            self._beep("error", cfg)
            return
        self._capturing = True
        self._phase = "listening"
        key = cfg["hotkey"]
        self._detail = (
            f"正在听…松开 {key} 结束" if cfg["mode"] == "hold" else f"正在听…再点一下 {key} 结束"
        )
        timer = threading.Timer(cfg["maxSeconds"], self._on_capture_timeout, args=(generation,))
        timer.daemon = True
        self._timer = timer
        timer.start()

    def _on_capture_timeout(self, generation: int) -> None:
        with self._lock:
            if generation != self._generation or not self._capturing:
                return
            self._finish_capture_locked(generation)

    def _finish_capture_locked(self, generation: int) -> None:
        if not self._capturing:
            return
        self._capturing = False
        timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()
        if generation != self._generation or self._closed:
            return
        self._beep("end", self._config)
        self._phase = "transcribing"
        self._detail = "正在用本地 SenseVoice 识别…"
        self._jobs.put((generation, dict(self._config)))

    # -- recognition / send worker ---------------------------------------

    def _job_loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            generation, cfg = job
            try:
                self._finish_job(generation, cfg)
            except BaseException as error:  # never let the daemon die silently
                self._log(
                    "error",
                    "语音按键识别流程异常",
                    reason_code=_error_code(error),
                    error_type=type(error).__name__,
                )
                self._fail_job(
                    generation,
                    error.message
                    if isinstance(error, VoiceError) and error.message
                    else "语音按键处理这段话时出错了，请再试一次。",
                    error,
                )

    def _fail_job(self, generation: int, detail: str, error: BaseException) -> None:
        with self._lock:
            if generation != self._generation:
                return
            self._last_error = detail
            self._detail = detail
            self._phase = "idle" if _error_code(error) in _TRANSIENT_SEND_ERRORS else "error"

    def _finish_job(self, generation: int, cfg: Mapping[str, Any]) -> None:
        with self._lock:
            if generation != self._generation or self._closed:
                return
            worker = self._worker
        if worker is None:
            raise VoiceError("VOICE_WORKER_EXITED", "语音工作进程没有在运行。请在插件设置里保存并应用设置来重新启动它。")
        started = time.monotonic()
        try:
            result = worker.stop_and_transcribe()
        except Exception as error:
            detail = _error_text(error)
            with self._lock:
                if generation == self._generation:
                    self._last_error = detail
                    self._detail = detail
                    self._phase = "error"
            self._beep("error", cfg)
            self._log("warning", "语音按键识别或取音失败", reason_code=_error_code(error))
            return
        text = " ".join(str(result.get("text") or "").split())[:4000]
        reason = str(result.get("reason") or "")
        stats = result.get("stats") if isinstance(result.get("stats"), Mapping) else {}
        with self._lock:
            if generation != self._generation or self._closed:
                return
            if not text:
                self._phase = "idle"
                self._detail = {
                    "too_short": "说话时间太短了，请再按住说话键说一句完整的话。",
                    "silent": "没有听到声音。请确认麦克风没有静音，或在插件设置里换一个输入设备。",
                    "no_speech": "没有听清这句话，请再试一次。",
                }.get(reason, "没有听清这句话，请再试一次。")
                self._beep("error", cfg)
                return
            self._last_heard = text
            self._phase = "sending"
            self._detail = "已经认出这句话，正在发给 Sakura…"
        self._log(
            "info",
            "语音按键识别完成",
            characters=len(text),
            elapsed_ms=round((time.monotonic() - started) * 1000),
            recorded_seconds=stats.get("captured_seconds"),
            samplerate=stats.get("samplerate"),
            capture_drops=stats.get("input_drops"),
        )
        if stats.get("input_drops"):
            self._log("warning", "语音输入有丢帧", capture_drops=stats.get("input_drops"),
                      status_flags=stats.get("status_flags"))
        self._send_text(text)
        with self._lock:
            if generation == self._generation and not self._closed:
                self._phase = "idle"
                self._detail = "已发送给 Sakura。等她回答结束，再按一次说话键。"

    # -- audio cue ---------------------------------------------------------

    @staticmethod
    def _beep(kind: str, cfg: Mapping[str, Any]) -> None:
        if not cfg.get("beeps", True):
            return
        try:
            import winsound

            frequency, duration = {
                "start": (880, 45),
                "end": (660, 55),
                "error": (300, 120),
            }.get(kind, (600, 50))
            winsound.Beep(frequency, duration)
        except Exception:
            pass
