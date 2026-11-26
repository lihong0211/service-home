"""MOSS 模型的懒加载、空闲释放和在途推理保护；不加载真实模型。"""
import asyncio
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy  # 先导入，避免 patch.dict(sys.modules) 后重复加载 NumPy。

from service.ai.media import moss_tts


class MossMemoryTests(unittest.TestCase):
    def setUp(self):
        self.runtime = patch.object(moss_tts, "_runtime", None)
        self.error = patch.object(moss_tts, "_runtime_error", None)
        self.runtime.start()
        self.error.start()
        self.addCleanup(self.runtime.stop)
        self.addCleanup(self.error.stop)

    def test_status_does_not_initialize_a_model(self):
        factory = Mock()
        package = types.SimpleNamespace(OnnxTtsRuntime=factory)
        with patch.dict(sys.modules, {"onnx_tts_runtime": package}):
            status = asyncio.run(moss_tts.moss_tts_status_api(None))
        self.assertTrue(status["online"])
        self.assertFalse(status["loaded"])
        factory.assert_not_called()

    def test_uninstalled_runtime_is_offline_without_loading(self):
        with patch("importlib.util.find_spec", return_value=None):
            status = asyncio.run(moss_tts.moss_tts_status_api(None))
        self.assertFalse(status["online"])
        self.assertFalse(status["loaded"])

    def test_transient_initialization_failure_can_retry(self):
        runtime = Mock()
        factory = Mock(side_effect=[RuntimeError("temporary failure"), runtime])
        package = types.SimpleNamespace(OnnxTtsRuntime=factory)
        with patch.dict(sys.modules, {"onnx_tts_runtime": package}):
            with self.assertRaisesRegex(RuntimeError, "temporary failure"):
                moss_tts._get_runtime()
            self.assertIs(moss_tts._get_runtime(), runtime)
        self.assertIsNone(moss_tts._runtime_error)
        self.assertEqual(factory.call_count, 2)

    def test_idle_unloads_and_a_later_request_reloads(self):
        first, second = Mock(), Mock()
        factory = Mock(side_effect=[first, second])
        package = types.SimpleNamespace(OnnxTtsRuntime=factory)
        with patch.dict(sys.modules, {"onnx_tts_runtime": package}):
            with moss_tts._idle.use():
                self.assertIs(moss_tts._get_runtime(), first)
            self.assertTrue(moss_tts._idle.unload())
            self.assertIsNone(moss_tts._runtime)
            with moss_tts._idle.use():
                self.assertIs(moss_tts._get_runtime(), second)
            self.assertTrue(moss_tts._idle.unload())

    def test_running_synthesis_is_protected_until_worker_finishes(self):
        started = threading.Event()
        finish = threading.Event()
        result, errors = [], []

        def synthesize(**kwargs):
            started.set()
            if not finish.wait(2):
                raise TimeoutError("test synthesis was not released")
            path = Path(kwargs["output_audio_path"])
            path.write_bytes(b"RIFF-test-wave")
            return {"audio_path": path}

        runtime = Mock(synthesize=synthesize)
        package = types.SimpleNamespace(OnnxTtsRuntime=Mock(return_value=runtime))

        def worker():
            try:
                result.append(moss_tts._do_synthesize("测试", None))
            except BaseException as exc:
                errors.append(exc)

        with patch.dict(sys.modules, {"onnx_tts_runtime": package}):
            thread = threading.Thread(target=worker)
            thread.start()
            try:
                self.assertTrue(started.wait(2))
                self.assertFalse(moss_tts._idle.unload())
                self.assertIs(moss_tts._runtime, runtime)
            finally:
                finish.set()
                thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(result, [b"RIFF-test-wave"])
            self.assertTrue(moss_tts._idle.unload())
            self.assertIsNone(moss_tts._runtime)

    def test_synthesis_failure_releases_usage(self):
        runtime = Mock()
        runtime.synthesize.side_effect = RuntimeError("inference failed")
        package = types.SimpleNamespace(OnnxTtsRuntime=Mock(return_value=runtime))
        with patch.dict(sys.modules, {"onnx_tts_runtime": package}):
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                moss_tts._do_synthesize("测试", None)
            self.assertTrue(moss_tts._idle.unload())
        self.assertIsNone(moss_tts._runtime)


class MossLifespanTests(unittest.IsolatedAsyncioTestCase):
    async def test_startup_does_not_preload_and_shutdown_releases_models(self):
        from app import factory

        executor = Mock()
        executor.submit.side_effect = lambda callback: callback()
        with (
            patch.object(factory, "db"),
            patch.object(factory, "Base"),
            patch.object(factory.Path, "exists", return_value=False),
            patch("concurrent.futures.ThreadPoolExecutor", return_value=executor),
            patch.object(moss_tts, "preload") as preload,
            patch.object(moss_tts._idle, "unload", return_value=True) as unload,
        ):
            async with factory.lifespan(None):
                preload.assert_not_called()
                unload.assert_not_called()
            preload.assert_not_called()
            unload.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
