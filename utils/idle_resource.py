"""Release a cached resource after its last user has been idle for a while."""
from contextlib import contextmanager
import threading


class IdleResource:
    def __init__(self, on_idle, timeout=300, lock=None):
        self.on_idle = on_idle
        self.timeout = max(0, float(timeout))
        self.lock = lock if lock is not None else threading.RLock()
        self._active = 0
        self._timer = None
        self._generation = 0

    def _cancel(self):
        self._generation += 1
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def acquire(self):
        with self.lock:
            self._cancel()
            self._active += 1

    def release(self):
        with self.lock:
            if self._active <= 0:
                raise RuntimeError("resource released without an active user")
            self._active -= 1
            if self._active == 0:
                self._cancel()
                self._timer = threading.Timer(
                    self.timeout, self._expire, args=(self._generation,)
                )
                self._timer.daemon = True
                self._timer.start()

    @contextmanager
    def use(self):
        self.acquire()
        try:
            yield
        finally:
            self.release()

    def _expire(self, generation):
        with self.lock:
            if self._active or generation != self._generation:
                return
            self._cancel()
            self.on_idle()

    def unload(self):
        """Explicit cleanup, including shutdown; busy resources stay alive."""
        with self.lock:
            if self._active:
                return False
            self._cancel()
            self.on_idle()
            return True
