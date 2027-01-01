"""Unit tests for the pure helpers, global hotkey monitor and voice runtime.

Run with Sakura's Python (or any Python 3.12 that can import the plugin's
requirements) from the plugin directory:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

import voice_engine as ve
from voice_runtime import VoiceRuntime


def _temp_dir(case: unittest.TestCase) -> Path:
    """A temporary directory that tolerates locked files on Windows.

    The sandboxed test run may not be allowed to delete its own files even though it
    created them. Leaking a few tiny temp directories in that environment is fine;
    on a normal desktop the cleanup still removes everything.
    """
    import uuid

    path = Path(tempfile.gettempdir()) / ("sakura-voice-ptt-" + uuid.uuid4().hex[:12])
    path.mkdir(parents=True)
    case.addCleanup(shutil.rmtree, path, True)
    return path


class NormalizeConfigTests(unittest.TestCase):
    def test_defaults_are_complete(self) -> None:
        self.assertEqual(ve.normalize_config({}), ve.DEFAULT_CONFIG)

    def test_clamps_and_types(self) -> None:
        cfg = ve.normalize_config(
            {
                "enabled": "false",
                "mode": "nonsense",
                "hotkey": "  Ctrl+Shift+Space ",
                "language": "fr",
                "maxSeconds": 9999,
                "vadThreshold": -2,
                "beeps": "0",
                "device": "  AT9933USB ",
            }
        )
        self.assertFalse(cfg["enabled"])
        self.assertEqual(cfg["mode"], "hold")
        self.assertEqual(cfg["hotkey"], "Ctrl+Shift+Space")
        self.assertEqual(cfg["language"], "auto")
        self.assertEqual(cfg["maxSeconds"], 300)
        self.assertEqual(cfg["vadThreshold"], 0.10)
        self.assertFalse(cfg["beeps"])
        self.assertEqual(cfg["device"], "AT9933USB")

        low = ve.normalize_config({"maxSeconds": -10, "vadThreshold": 9, "mode": "toggle"})
        self.assertEqual(low["maxSeconds"], 5)
        self.assertEqual(low["vadThreshold"], 0.95)
        self.assertEqual(low["mode"], "toggle")


class HotkeyParsingTests(unittest.TestCase):
    def test_single_function_key(self) -> None:
        self.assertEqual(ve.parse_hotkey("F9"), (0x78,))
        self.assertEqual(ve.parse_hotkey("f1"), (0x70,))

    def test_modifier_combo(self) -> None:
        self.assertEqual(ve.parse_hotkey("Ctrl+Shift+Space"), (0x11, 0x10, 0x20))
        self.assertEqual(ve.parse_hotkey("alt + a"), (0x12, ord("A")))

    def test_invalid(self) -> None:
        for text in ("", "Ctrl+Shift", "Ctrl+Nope", "F25", "Ctrl++Space"):
            with self.assertRaises(ValueError, msg=text):
                ve.parse_hotkey(text)


class HotkeyMonitorTests(unittest.TestCase):
    def test_reports_edges_once(self) -> None:
        down = {"active": False}
        events: list[bool] = []
        monitor = ve.HotkeyMonitor(
            (0x78,),
            events.append,
            poll_interval=0.005,
            is_down=lambda _vk: down["active"],
        )
        monitor.start()
        try:
            time.sleep(0.05)
            self.assertEqual(events, [])
            deadline = time.monotonic() + 2
            down["active"] = True
            while events != [True] and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(events, [True])
            time.sleep(0.05)
            self.assertEqual(events, [True], "holding must not repeat key-down events")
            down["active"] = False
            while events != [True, False] and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(events, [True, False])
        finally:
            monitor.stop()
        self.assertFalse(monitor.is_alive())

    def test_requires_all_keys(self) -> None:
        state = {0x11: True, 0x20: False}
        events: list[bool] = []
        monitor = ve.HotkeyMonitor((0x11, 0x20), events.append, poll_interval=0.005, is_down=lambda key: state[key])
        monitor.start()
        try:
            time.sleep(0.04)
            self.assertEqual(events, [])
            state[0x20] = True
            time.sleep(0.04)
            self.assertEqual(events, [True])
            state[0x11] = False
            time.sleep(0.04)
            self.assertEqual(events, [True, False])
        finally:
            monitor.stop()


class ModelDiscoveryTests(unittest.TestCase):
    def _touch_model(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for name in ve.SENSEVOICE_MODELS:
            (directory / name).write_bytes(b"x")

    def test_discovers_the_sibling_sensevoice_model(self) -> None:
        raw = _temp_dir(self)
        data = raw / "plugins"
        own = data / "sakura.voice.ptt"
        own.mkdir(parents=True)
        model = data / "sakura.asr.sensevoice" / "models" / "sensevoice-test"
        self._touch_model(model)
        self.assertEqual(ve.discover_model_dir(own), model)

    def test_explicit_path_wins_and_is_validated(self) -> None:
        raw = _temp_dir(self)
        own = raw / "sakura.voice.ptt"
        own.mkdir()
        model = raw / "custom-model"
        self._touch_model(model)
        self.assertEqual(ve.discover_model_dir(own, str(model)), model)
        self.assertIsNone(ve.discover_model_dir(own, str(raw / "missing")))
        self.assertIsNone(ve.discover_model_dir(own))

    def test_own_models_directory_is_searched(self) -> None:
        raw = _temp_dir(self)
        own = raw / "sakura.voice.ptt"
        own.mkdir()
        model = own / "models" / "sensevoice"
        self._touch_model(model)
        self.assertEqual(ve.discover_model_dir(own), model)


def _read_wav_as_float(path: Path):
    import numpy as np

    with wave.open(str(path), "rb") as source:
        assert source.getframerate() == 16000
        assert source.getnchannels() == 1
        assert source.getsampwidth() == 2
        data = source.readframes(source.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def _wait_for(predicate, timeout: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


class FakeMonitor:
    instances: list["FakeMonitor"] = []

    def __init__(self, keys, on_change) -> None:
        self.keys = tuple(keys)
        self.on_change = on_change
        self.started = False
        self.stopped = False
        FakeMonitor.instances.append(self)

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def emit(self, active: bool) -> None:
        self.on_change(active)


class FakeWorker:
    """Stands in for the isolated microphone / SenseVoice worker subprocess."""

    def __init__(
        self,
        result: dict | None = None,
        *,
        start_error: Exception | None = None,
        stop_error: Exception | None = None,
    ) -> None:
        self.result = {"text": "测试文本", "reason": ""} if result is None else result
        self.start_error = start_error
        self.stop_error = stop_error
        self.started = False
        self.configured: dict | None = None
        self.device: str | None = None
        self.start_calls = 0
        self.stop_calls = 0
        self.shutdown_called = False

    def start(self) -> None:
        self.started = True
        if self.start_error is not None:
            raise self.start_error

    def configure(self, *, model_dir: str, language: str, vad_threshold: float) -> None:
        self.configured = {
            "model_dir": model_dir,
            "language": language,
            "vad_threshold": vad_threshold,
        }

    def start_recording(self, device: str) -> None:
        self.start_calls += 1
        if self.start_error is not None:
            raise self.start_error
        self.device = device

    def stop_and_transcribe(self) -> dict:
        self.stop_calls += 1
        if self.stop_error is not None:
            raise self.stop_error
        return dict(self.result)

    def shutdown(self) -> None:
        self.shutdown_called = True


class RuntimeTests(unittest.TestCase):
    def _build(self, *, result: dict | None = None, send=None, mode: str = "hold"):
        FakeMonitor.instances = []
        self.workers: list[FakeWorker] = []
        self.sent: list[str] = []
        self.sent_event = threading.Event()

        def default_send(value: str) -> None:
            self.sent.append(value)
            self.sent_event.set()

        temp_dir = _temp_dir(self)

        def make_worker() -> FakeWorker:
            worker = FakeWorker(result=result)
            self.workers.append(worker)
            return worker

        self.runtime = VoiceRuntime(
            plugin_data_dir=temp_dir,
            send_text=send or default_send,
            worker_factory=make_worker,
            monitor_factory=FakeMonitor,
            model_finder=lambda _data, _configured: Path("fake-model"),
            platform_name="win32",
        )
        self.addCleanup(self.runtime.shutdown)
        cfg = ve.normalize_config({"enabled": True, "mode": mode, "hotkey": "F9", "beeps": False})
        self.assertEqual(self.runtime.start(cfg), "applied")
        self.monitor = FakeMonitor.instances[-1]
        self.assertTrue(self.monitor.started)

    def test_hold_to_talk_transcribes_and_sends(self) -> None:
        self._build()
        worker = self.workers[-1]
        self.assertTrue(worker.started)
        self.assertEqual(
            worker.configured,
            {"model_dir": "fake-model", "language": "auto", "vad_threshold": 0.5},
        )
        self.monitor.emit(True)
        self.assertEqual(self.runtime.phase, "listening")
        self.assertEqual(worker.start_calls, 1)
        self.assertEqual(worker.device, "")
        self.monitor.emit(False)
        self.assertTrue(self.sent_event.wait(3), "the worker did not send a transcript")
        self.assertEqual(self.sent, ["测试文本"])
        self.assertEqual(self.runtime.last_heard, "测试文本")
        self.assertEqual(worker.stop_calls, 1)
        self.assertTrue(_wait_for(lambda: self.runtime.phase == "idle"))

    def test_toggle_mode_needs_two_presses(self) -> None:
        self._build(mode="toggle")
        self.monitor.emit(True)
        self.assertEqual(self.runtime.phase, "listening")
        self.monitor.emit(False)
        self.assertEqual(self.sent, [], "release must not finish a toggle-mode capture")
        self.monitor.emit(True)
        self.assertTrue(self.sent_event.wait(3))
        self.assertEqual(self.sent, ["测试文本"])

    def test_short_audio_is_not_sent(self) -> None:
        self._build(result={"text": "", "reason": "too_short"})
        self.monitor.emit(True)
        self.monitor.emit(False)
        self.assertTrue(_wait_for(lambda: "太短" in self.runtime.status()["message"]))
        self.assertEqual(self.sent, [])

    def test_silent_audio_is_not_sent(self) -> None:
        self._build(result={"text": "", "reason": "silent"})
        self.monitor.emit(True)
        self.monitor.emit(False)
        self.assertTrue(_wait_for(lambda: "没有听到声音" in self.runtime.status()["message"]))
        self.assertEqual(self.sent, [])

    def test_empty_transcript_reports_nolisten(self) -> None:
        self._build(result={"text": "", "reason": "no_speech"})
        self.monitor.emit(True)
        self.monitor.emit(False)
        self.assertTrue(_wait_for(lambda: "没有听清" in self.runtime.status()["message"]))
        self.assertEqual(self.sent, [])

    def test_busy_chat_recovers_to_ready(self) -> None:
        def busy(_text: str) -> None:
            raise ve.VoiceError("VOICE_CHAT_BUSY", "Sakura 正在处理另一条消息。")

        self._build(send=busy)
        self.monitor.emit(True)
        self.monitor.emit(False)
        self.assertTrue(_wait_for(lambda: "正在处理另一条消息" in self.runtime.status()["message"]))
        self.assertEqual(self.runtime.phase, "idle")
        self.assertEqual(self.runtime.last_heard, "测试文本")

    def test_disabling_config_stops_monitor_and_allows_reenable(self) -> None:
        self._build()
        first_worker = self.workers[-1]
        cfg = ve.normalize_config({"enabled": False, "hotkey": "F9"})
        self.runtime.configure(cfg)
        self.assertTrue(self.monitor.stopped)
        self.assertTrue(first_worker.shutdown_called)
        self.assertEqual(self.runtime.phase, "disabled")
        self.runtime.configure(ve.normalize_config({"enabled": True, "hotkey": "Ctrl+Shift+Space", "beeps": False}))
        self.assertEqual(self.runtime.phase, "idle")
        self.assertEqual(len(self.workers), 2)
        self.assertTrue(self.workers[-1].started)
        self.assertEqual(FakeMonitor.instances[-1].keys, (0x11, 0x10, 0x20))

    def test_invalid_hotkey_reports_error_without_monitor(self) -> None:
        self._build()
        before = len(FakeMonitor.instances)
        workers_before = len(self.workers)
        self.runtime.configure(ve.normalize_config({"enabled": True, "hotkey": "Ctrl+Shift", "beeps": False}))
        self.assertEqual(self.runtime.phase, "error")
        self.assertEqual(len(FakeMonitor.instances), before)
        self.assertEqual(len(self.workers), workers_before)
        self.assertIn("普通按键", self.runtime.status()["message"])

    def test_worker_start_failure_is_reported(self) -> None:
        FakeMonitor.instances = []
        temp_dir = _temp_dir(self)
        failed: list[FakeWorker] = []

        def make_failed_worker() -> FakeWorker:
            worker = FakeWorker(start_error=ve.VoiceError("VOICE_WORKER_IMPORT_FAILED", "依赖加载失败"))
            failed.append(worker)
            return worker

        runtime = VoiceRuntime(
            plugin_data_dir=temp_dir,
            send_text=lambda _text: None,
            worker_factory=make_failed_worker,
            monitor_factory=FakeMonitor,
            model_finder=lambda _data, _configured: Path("fake-model"),
            platform_name="win32",
        )
        self.addCleanup(runtime.shutdown)
        runtime.start(ve.normalize_config({"enabled": True, "beeps": False}))
        self.assertEqual(runtime.phase, "error")
        self.assertIn("依赖加载失败", runtime.status()["message"])
        self.assertEqual(FakeMonitor.instances, [])
        self.assertTrue(failed[0].shutdown_called)

    def test_new_press_is_ignored_while_previous_turn_is_sending(self) -> None:
        release_send = threading.Event()
        entered_send = threading.Event()

        def slow_send(text: str) -> None:
            self.sent.append(text)
            entered_send.set()
            release_send.wait(3)

        self._build(send=slow_send)
        worker = self.workers[-1]
        self.monitor.emit(True)
        self.monitor.emit(False)
        self.assertTrue(entered_send.wait(3))
        self.assertEqual(self.runtime.phase, "sending")
        self.monitor.emit(True)
        self.monitor.emit(False)
        self.assertEqual(worker.start_calls, 1, "a new capture must wait for the previous turn")
        self.assertEqual(worker.stop_calls, 1)
        release_send.set()
        self.assertTrue(_wait_for(lambda: self.runtime.phase == "idle"))


@unittest.skipUnless(os.environ.get("SAKURA_PTT_TEST_MODEL_DIR"), "set SAKURA_PTT_TEST_MODEL_DIR to run local ASR tests")
class RealSenseVoiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import numpy  # noqa: F401
            import sherpa_onnx  # noqa: F401
            import sounddevice  # noqa: F401
        except Exception as error:  # pragma: no cover
            raise unittest.SkipTest(f"ASR dependencies unavailable: {error}")

    def _transcriber(self):
        model_dir = Path(os.environ["SAKURA_PTT_TEST_MODEL_DIR"])
        if not ve.model_dir_is_valid(model_dir):
            self.skipTest(f"model is incomplete: {model_dir}")
        return ve.SenseVoiceTranscriber(model_dir)

    def test_fixture_transcribes_chinese_speech(self) -> None:
        samples = _read_wav_as_float(PLUGIN_ROOT / "tests" / "fixtures" / "tts-test-16k.wav")
        transcriber = self._transcriber()
        text = transcriber.transcribe(samples, language="zh")
        self.assertIn("语音按键", text)
        self.assertIn("天气", text)
        # Calling again with the same language reuses the loaded engine.
        self.assertTrue(transcriber.model_dir_is_valid_safe())
        self.assertEqual(text, transcriber.transcribe(samples, language="zh"))

    def test_silence_returns_empty(self) -> None:
        samples = _read_wav_as_float(PLUGIN_ROOT / "tests" / "fixtures" / "silence-16k.wav")
        self.assertEqual(self._transcriber().transcribe(samples, language="zh"), "")

    def test_isolated_worker_subprocess_transcribes_fixture(self) -> None:
        """Exercise the same JSON-lines worker process the installed plugin uses."""
        from voice_worker_client import WorkerClient

        temp_dir = _temp_dir(self)
        client = WorkerClient(worker_script=PLUGIN_ROOT / "voice_worker.py", data_dir=temp_dir)
        self.addCleanup(client.shutdown)
        client.start()
        client.configure(model_dir=os.environ["SAKURA_PTT_TEST_MODEL_DIR"], language="zh", vad_threshold=0.5)
        result = client.request(
            "transcribe_file",
            {"path": str(PLUGIN_ROOT / "tests" / "fixtures" / "tts-test-16k.wav"), "language": "zh"},
        )
        self.assertIn("语音按键", result["text"])
        self.assertIn("天气", result["text"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
