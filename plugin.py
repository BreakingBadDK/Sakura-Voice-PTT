"""Sakura 语音按键 — Plugin API v4 entry."""
from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from voice_engine import (
    LANGUAGES,
    LANGUAGE_LABELS,
    MODE_LABELS,
    MODES,
    VoiceError,
    describe_input_devices,
    normalize_config,
)
from voice_runtime import VoiceRuntime
from reply_phrasing import split_reply_segments

SETTINGS_SECTION_ID = "sakura.voice.ptt"
EDITABLE_FIELDS = (
    "enabled",
    "mode",
    "hotkey",
    "language",
    "beeps",
    "device",
    "maxSeconds",
    "vadThreshold",
    "modelDir",
)
USAGE_HINT = "按住说话键说话，松开后会自动识别并发送给 Sakura。请等 Sakura 这次回答结束后再按下一次。"


def _settings_descriptor() -> dict[str, Any]:
    return {
        "sectionId": SETTINGS_SECTION_ID,
        "title": "语音按键",
        "order": 60,
        "fields": [
            {
                "key": "status",
                "label": "运行状态",
                "type": "status",
                "default": {"state": "neutral", "label": "尚未启动", "message": ""},
            },
            {
                "key": "enabled",
                "label": "启用全局语音键",
                "type": "boolean",
                "default": True,
                "description": "打开后，在任何窗口按住说话键都能开始收音；松开就自动识别并发送给当前角色。",
            },
            {
                "key": "mode",
                "label": "收音方式",
                "type": "select",
                "default": "hold",
                "options": [
                    {"label": MODE_LABELS["hold"] + "（松开就发送）", "value": "hold"},
                    {"label": MODE_LABELS["toggle"] + "（再点一下结束）", "value": "toggle"},
                ],
            },
            {
                "key": "hotkey",
                "label": "说话键",
                "type": "string",
                "default": "F9",
                "maxLength": 80,
                "description": "例如 F9、F10、Ctrl+Shift+Space。热键是全局监听的，但不会拦截按键，请不要和别的软件抢同一个键。",
            },
            {
                "key": "language",
                "label": "识别语言",
                "type": "select",
                "default": "auto",
                "options": [{"label": LANGUAGE_LABELS[value], "value": value} for value in LANGUAGES],
            },
            {
                "key": "beeps",
                "label": "开始 / 结束提示音",
                "type": "boolean",
                "default": True,
                "description": "按下说话键时响一声，松开时再响一声，方便不看屏幕也知道有没有开始收音。",
            },
            {
                "key": "device",
                "label": "麦克风",
                "type": "string",
                "default": "",
                "maxLength": 256,
                "placeholder": "留空使用系统默认输入设备",
                "description": "可以填写设备名称的一部分（如 AT9933USB）或编号；当前可用输入设备见下方。",
            },
            {
                "key": "devices",
                "label": "可用输入设备",
                "type": "readonly",
                "default": "",
                "copyable": True,
            },
            {
                "key": "maxSeconds",
                "label": "最长录音秒数",
                "type": "integer",
                "default": 60,
                "minimum": 5,
                "maximum": 300,
                "unit": "秒",
                "description": "按住超过这个时间会自动结束并识别。",
            },
            {
                "key": "vadThreshold",
                "label": "说话门槛",
                "type": "number",
                "default": 0.5,
                "minimum": 0.1,
                "maximum": 0.95,
                "step": 0.05,
                "placement": "advanced",
                "description": "Silero VAD 判定为人声的门槛，越高越严格。听不清或把杂音当成人声时可以调整。",
            },
            {
                "key": "modelDir",
                "label": "SenseVoice 模型目录",
                "type": "string",
                "default": "",
                "maxLength": 1024,
                "placement": "advanced",
                "description": "留空会自动使用 Sakura 的 SenseVoice 插件已下载的模型，不会重复下载。也可以填一个包含 model.int8.onnx、tokens.txt、silero_vad.onnx 的目录。",
            },
            {
                "key": "modelInfo",
                "label": "模型",
                "type": "readonly",
                "default": "",
                "placement": "advanced",
                "copyable": True,
            },
            {
                "key": "lastHeard",
                "label": "最近一次识别",
                "type": "readonly",
                "default": "",
                "copyable": True,
            },
            {
                "key": "usageHint",
                "label": "怎么用",
                "type": "readonly",
                "default": USAGE_HINT,
            },
        ],
        "actions": [
            {"actionId": "refresh_status", "label": "刷新状态", "danger": False},
        ],
    }


def _error_code(error: BaseException) -> str:
    code = getattr(error, "code", None)
    if isinstance(code, str) and code:
        return code
    return type(error).__name__


def _chat_error(error: BaseException) -> VoiceError:
    """Turn service errors from the conversation lane into actionable text."""
    code = _error_code(error)
    if code in {"CHAT_EXECUTION_LIMIT_EXCEEDED", "CHAT_BUSY"}:
        return VoiceError("VOICE_CHAT_BUSY", "Sakura 正在处理另一条消息。请等她这次回答结束后，再按下说话键。")
    if code in {"CHAT_SESSION_STALE", "CHAT_CHARACTER_NOT_CURRENT"}:
        return VoiceError("VOICE_CHAT_NOT_READY", "Sakura 刚刚切换了角色或会话。等主界面显示好当前角色后再试。")
    if code in {"ASSISTANT_NOT_READY", "CHAT_START_FAILED"}:
        return VoiceError("VOICE_CHAT_NOT_READY", "Sakura 的聊天还没有准备好，请稍等片刻再试。")
    if code in {"SERVICE_BINDING_EXPIRED", "PLUGIN_PROCESS_UNAVAILABLE", "GENERATION_INVALIDATED"}:
        return VoiceError("VOICE_SEND_FAILED", "插件正在重启或重新加载，这段话没有发送。请稍等片刻再试。")
    return VoiceError("VOICE_SEND_FAILED", f"发送给 Sakura 失败（{code}）。请稍后重试。")


class VoicePttPlugin:
    """The plugin object.  All work happens on background daemon threads."""

    def __init__(self) -> None:
        self._context: Any = None
        self._logger: Any = None
        self._config: Any = None
        self._conversation: Any = None
        self._character: Any = None
        self._runtime: VoiceRuntime | None = None
        self._closing = threading.Event()
        self._hooks_cleanup: Any = None

    def setup(self, context: Any) -> None:
        self._context = context
        self._logger = context.get("sakura.host.logging")
        self._config = context.config
        self._conversation = context.get("sakura.host.conversation")
        self._character = context.get("sakura.host.character")
        data_dir = Path(context.data_path(".")).resolve()
        try:
            data_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        self._runtime = VoiceRuntime(
            plugin_data_dir=data_dir,
            send_text=self._send_text,
            logger=self._logger,
        )
        context.effect(self.close)
        context.get("sakura.host.settings").register(
            _settings_descriptor(),
            load=self.load_settings,
            save=self.save_settings,
            actions={"refresh_status": self.refresh_status},
        )
        context.config.on_change(self._apply_config)
        self._install_phrasing_hook(context)
        self._runtime.start(self._config.get())

    # -- sentence-sized reply segments --------------------------------------

    def _install_phrasing_hook(self, context: Any) -> None:
        """Expose every reply sentence to TTS as its own playback step.

        Sakura synthesises a whole segment before playing it.  Long paragraphs
        therefore leave a long silence, and their comma-level TTS fragments
        add pauses between clauses.  Splitting at sentence boundaries uses the
        host's existing per-segment pipeline so the first audio arrives early
        and the synthesis of the next sentence overlaps with this playback.
        """
        try:
            hooks = context.get("sakura.host.hooks")
            if hooks is None:
                return
            self._hooks_cleanup = hooks.register(
                {"hook": "chat.before_commit", "order": 50, "failurePolicy": "skip"},
                self._phrase_reply,
            )
            context.effect(self._dispose_phrasing_hook)
            self._log("info", "语音回复按句分段已启用")
        except Exception as error:  # an optional speed-up must not stop the plugin
            self._log("warning", "语音回复分段钩子注册失败", reason_code=_error_code(error))

    def _dispose_phrasing_hook(self) -> None:
        cleanup, self._hooks_cleanup = self._hooks_cleanup, None
        if cleanup is not None:
            try:
                cleanup()
            except Exception:
                pass

    def _phrase_reply(self, envelope: Any) -> dict[str, Any] | None:
        if not isinstance(envelope, Mapping):
            return None
        data = envelope.get("data")
        if not isinstance(data, Mapping):
            return None
        segments = data.get("segments")
        if not isinstance(segments, list):
            return None
        try:
            phrased = split_reply_segments(segments)
        except Exception as error:
            self._log("warning", "语音回复分段失败，保留原回复", reason_code=_error_code(error))
            return None
        if phrased == segments:
            return None
        return {"patch": {"segments": phrased}}

    # -- settings ----------------------------------------------------------

    def _model_info(self) -> str:
        runtime = self._runtime
        model_dir = runtime.model_dir if runtime is not None else None
        if model_dir is None:
            return "还没有找到 SenseVoice 模型。"
        return f"自动发现：{model_dir}"

    def load_settings(self) -> dict[str, Any]:
        config = normalize_config(self._config.get())
        runtime = self._runtime
        return {
            **config,
            "status": runtime.status() if runtime is not None else {"state": "neutral", "label": "尚未启动", "message": ""},
            "devices": describe_input_devices(),
            "modelInfo": self._model_info(),
            "lastHeard": runtime.last_heard if runtime is not None else "",
            "usageHint": USAGE_HINT,
        }

    def save_settings(self, values: Mapping[str, Any]) -> str:
        current = self._config.get()
        merged = normalize_config({**current, **{key: values[key] for key in EDITABLE_FIELDS if key in values}})
        updates = {key: merged[key] for key in EDITABLE_FIELDS if key in values}
        return self._config.update(updates)

    def refresh_status(self, _values: Mapping[str, Any] | None = None) -> dict[str, Any]:
        runtime = self._runtime
        if runtime is None:
            return {}
        return {
            "values": {
                "status": runtime.status(),
                "devices": describe_input_devices(),
                "modelInfo": self._model_info(),
                "lastHeard": runtime.last_heard,
            }
        }

    def _apply_config(self, values: Mapping[str, Any]) -> str:
        runtime = self._runtime
        if runtime is None or self._closing.is_set():
            return "applied"
        try:
            return runtime.configure(values)
        except Exception as error:  # the config layer turns this into honest failure state
            self._log("error", "语音按键应用设置失败", reason_code=_error_code(error))
            return "error"

    # -- conversation ------------------------------------------------------

    def _log(self, level: str, message: str, **fields: Any) -> None:
        if self._logger is None:
            return
        try:
            getattr(self._logger, level)(message, fields=fields or None)
        except Exception:
            pass

    def _send_text(self, text: str) -> None:
        """Send a recognized utterance through Sakura's ordinary desktop chat lane.

        This is the same ``sakura.host.conversation`` service the official Mobile
        plugin uses; the reply is therefore saved in the shared timeline, shown in
        the desktop subtitles and spoken with the character's configured TTS.
        """
        if self._closing.is_set():
            raise VoiceError("VOICE_SEND_FAILED", "插件正在停止，这段话没有发送。")
        try:
            presentation = self._character.presentation()
            character_id = presentation.get("characterId") if isinstance(presentation, Mapping) else None
        except Exception as error:
            raise _chat_error(error) from error
        if not isinstance(character_id, str) or not character_id:
            raise VoiceError("VOICE_CHAT_NOT_READY", "Sakura 还没有进入可聊天的状态。请等角色显示在主界面后再试。")
        try:
            started = self._conversation.begin(character_id, text)
        except Exception as error:
            raise _chat_error(error) from error
        job_id = started.get("jobId") if isinstance(started, Mapping) else None
        if not isinstance(job_id, str) or not job_id:
            raise VoiceError("VOICE_SEND_FAILED", "Sakura 没有受理这条语音消息，请稍后再试。")
        job_id = str(job_id)
        while True:
            if self._closing.is_set():
                try:
                    self._conversation.release(job_id)
                except Exception:
                    pass
                raise VoiceError("VOICE_SEND_FAILED", "插件正在停止，这段话没有发送。")
            try:
                state = self._conversation.poll(job_id)
            except Exception as error:
                raise _chat_error(error) from error
            status = state.get("status") if isinstance(state, Mapping) else None
            if status == "completed":
                return
            if status not in {None, "running"}:
                raise VoiceError("VOICE_SEND_FAILED", "Sakura 这次没有完成回答，请稍后再试。")
            time.sleep(0.15)

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        self._closing.set()
        runtime, self._runtime = self._runtime, None
        if runtime is not None:
            try:
                runtime.shutdown()
            except Exception:
                pass
