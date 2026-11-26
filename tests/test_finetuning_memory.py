"""Model expiry, cancellation and opt-in comparison without loading weights."""
import asyncio
from contextlib import nullcontext
import json
from queue import Queue
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from starlette.requests import Request

from service.ai.finetuning import finetuning as ft


def request(compare=False):
    payload = json.dumps({"messages": [{"role": "user", "content": "hello"}],
                          "compare": compare}).encode()

    async def receive():
        return {"type": "http.request", "body": payload, "more_body": False}

    return Request({"type": "http", "method": "POST", "path": "/",
                    "headers": [(b"content-type", b"application/json")]}, receive)


class Streamer:
    def __init__(self, *args, **kwargs):
        self.queue = Queue()

    def __iter__(self):
        while True:
            chunk = self.queue.get(timeout=2)
            if chunk is None:
                return
            yield chunk

    def end(self):
        self.queue.put(None)


class Model:
    device = "cpu"

    def __init__(self):
        self.started = threading.Event()
        self.finish = threading.Event()

    def generate(self, streamer, **kwargs):
        self.started.set()
        streamer.queue.put("first")
        if not self.finish.wait(2):
            raise TimeoutError("test generation was not released")
        streamer.end()


class FinetuningMemoryTests(unittest.TestCase):
    def setUp(self):
        self.torch = SimpleNamespace(no_grad=nullcontext,
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
            mps=SimpleNamespace(synchronize=Mock(), empty_cache=Mock()))
        self.modules = patch.dict(sys.modules, {"torch": self.torch,
            "transformers": SimpleNamespace(TextIteratorStreamer=Streamer)})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.addCleanup(ft._model_tokenizer.clear)
        self.addCleanup(ft._base_model_tokenizer.clear)
        if hasattr(ft, "_idle"):
            self.addCleanup(ft._idle.unload)

    def test_unload_clears_both_model_caches_and_mps_allocator(self):
        ft._model_tokenizer["medical"] = (object(), object())
        ft._base_model_tokenizer["medical"] = (object(), object())
        self.assertTrue(ft._idle.unload())
        self.assertEqual(ft._model_tokenizer, {})
        self.assertEqual(ft._base_model_tokenizer, {})
        self.torch.mps.empty_cache.assert_called_once()

    def test_stream_close_waits_for_worker_before_allowing_unload(self):
        model = Model()
        tokenizer = Mock(return_value={})
        with patch.object(ft, "get_model", return_value=(model, tokenizer)), \
             patch.object(ft, "_gen_kwargs", return_value={}):
            stream = ft.chat_stream([{"role": "user", "content": "hello"}])
            self.assertEqual(next(stream), "first")
            self.assertFalse(ft._idle.unload())
            closed = threading.Event()

            def close():
                stream.close()
                closed.set()

            closer = threading.Thread(target=close)
            closer.start()
            self.assertFalse(closed.wait(0.02))
            self.assertFalse(ft._idle.unload())
            model.finish.set()
            closer.join(1)
            self.assertTrue(closed.is_set())
            self.assertTrue(ft._idle.unload())

    def test_generation_error_finishes_stream_and_releases_usage(self):
        model = Mock(device="cpu")
        model.generate.side_effect = ValueError("generation failed")
        with patch.object(ft, "get_model", return_value=(model, Mock(return_value={}))), \
             patch.object(ft, "_gen_kwargs", return_value={}):
            with self.assertRaisesRegex(ValueError, "generation failed"):
                list(ft.chat_stream([{"role": "user", "content": "hello"}]))
        self.assertTrue(ft._idle.unload())

    def test_comparison_error_finishes_both_streams_and_releases_usage(self):
        good, bad = Model(), Mock(device="cpu")
        good.finish.set()
        bad.generate.side_effect = ValueError("comparison failed")
        tokenizer = Mock(return_value={})
        with patch.object(ft, "get_model", return_value=(bad, tokenizer)), \
             patch.object(ft, "get_base_model", return_value=(good, tokenizer)), \
             patch.object(ft, "_gen_kwargs", return_value={}):
            with self.assertRaisesRegex(ValueError, "comparison failed"):
                list(ft.chat_stream_compare([{"role": "user", "content": "hello"}]))
        self.assertTrue(ft._idle.unload())

    def test_comparison_close_keeps_both_workers_protected(self):
        base, lora = Model(), Model()
        tokenizer = Mock(return_value={})
        with patch.object(ft, "get_model", return_value=(lora, tokenizer)), \
             patch.object(ft, "get_base_model", return_value=(base, tokenizer)), \
             patch.object(ft, "_gen_kwargs", return_value={}):
            stream = ft.chat_stream_compare([{"role": "user", "content": "hello"}])
            self.assertEqual(next(stream)[1], "first")
            closer = threading.Thread(target=stream.close)
            closer.start()
            base.finish.set()
            self.assertFalse(ft._idle.unload())
            lora.finish.set()
            closer.join(1)
            self.assertFalse(closer.is_alive())
            self.assertTrue(ft._idle.unload())

    def test_partial_thread_start_failure_waits_for_running_model(self):
        base, lora = Model(), Model()
        tokenizer = Mock(return_value={})
        failed = threading.Event()
        unload_allowed = []

        def finish_running_model():
            if failed.wait(2):
                unload_allowed.append(ft._idle.unload())
            base.finish.set()

        finisher = threading.Thread(target=finish_running_model)
        finisher.start()
        real_start = threading.Thread.start
        starts = 0

        def start(thread):
            nonlocal starts
            starts += 1
            if starts == 2:
                failed.set()
                raise RuntimeError("cannot start thread")
            return real_start(thread)

        try:
            with patch.object(ft, "get_model", return_value=(lora, tokenizer)), \
                 patch.object(ft, "get_base_model", return_value=(base, tokenizer)), \
                 patch.object(ft, "_gen_kwargs", return_value={}), \
                 patch.object(threading.Thread, "start", start):
                with self.assertRaisesRegex(RuntimeError, "cannot start thread"):
                    next(ft.chat_stream_compare([{"role": "user", "content": "hello"}]))
            finisher.join(1)
            self.assertEqual(unload_allowed, [False])
        finally:
            failed.set()
            base.finish.set()
            lora.finish.set()
            finisher.join(2)

    def test_plain_nonstream_request_does_not_load_base_model(self):
        with patch.object(ft, "chat_sync", return_value="answer") as single, \
             patch.object(ft, "chat_sync_compare", return_value={"base": "base", "lora": "answer"}) as compare, \
             patch.object(ft, "_get_paths", return_value=("base", "lora")):
            result = asyncio.run(ft.finetuning_chat_api(request()))
        single.assert_called_once()
        compare.assert_not_called()
        self.assertEqual(result["message"]["content"], "answer")
        self.assertEqual(result["base"], "")

    def test_explicit_comparison_keeps_both_answers(self):
        with patch.object(ft, "chat_sync_compare", return_value={"base": "base", "lora": "answer"}), \
             patch.object(ft, "_get_paths", return_value=("base", "lora")):
            result = asyncio.run(ft.finetuning_chat_api(request(compare=True)))
        self.assertEqual((result["base"], result["lora"]), ("base", "answer"))

    def test_sync_call_closes_generator_so_idle_expiry_can_start(self):
        with patch.object(ft, "get_model", return_value=(Mock(), Mock(return_value={}))), \
             patch.object(ft, "_gen_kwargs", return_value={}), \
             patch.object(ft, "_run_one_model", return_value="answer"):
            self.assertEqual(ft.chat_sync([{"role": "user", "content": "hello"}]), "answer")
        self.assertTrue(ft._idle.unload())


if __name__ == "__main__":
    unittest.main()
