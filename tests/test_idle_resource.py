"""Idle expiry must never release resources still used by a request."""
import unittest
from unittest.mock import patch


class Timer:
    def __init__(self, interval, function, args=()):
        self.interval, self.function, self.args = interval, function, args
        self.cancelled = False
        self.daemon = False

    def start(self):
        pass

    def cancel(self):
        self.cancelled = True

    def fire(self):
        self.function(*self.args)


class IdleResourceTests(unittest.TestCase):
    def setUp(self):
        from utils.idle_resource import IdleResource
        self.released = []
        self.resource = IdleResource(lambda: self.released.append(True), timeout=300)
        self.patch = patch("utils.idle_resource.threading.Timer", Timer)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.addCleanup(self.resource.unload)

    def test_expiry_starts_after_last_concurrent_user_finishes(self):
        self.resource.acquire()
        self.resource.acquire()
        self.resource.release()
        self.assertIsNone(self.resource._timer)
        self.assertFalse(self.resource.unload())
        self.assertEqual(self.released, [])
        self.resource.release()
        timer = self.resource._timer
        self.assertEqual(timer.interval, 300)
        self.assertTrue(timer.daemon)
        timer.fire()
        self.assertEqual(self.released, [True])

    def test_cancelled_callback_cannot_unload_a_new_request(self):
        with self.resource.use():
            pass
        previous = self.resource._timer
        with self.resource.use():
            self.assertTrue(previous.cancelled)
            previous.fire()
            self.assertEqual(self.released, [])
        previous.fire()
        self.assertEqual(self.released, [])
        self.resource._timer.fire()
        self.assertEqual(self.released, [True])

    def test_exception_releases_usage_and_allows_reload(self):
        with self.assertRaises(ValueError):
            with self.resource.use():
                raise ValueError("inference failed")
        self.resource._timer.fire()
        with self.resource.use():
            self.assertFalse(self.resource.unload())
        self.assertTrue(self.resource.unload())


if __name__ == "__main__":
    unittest.main()
