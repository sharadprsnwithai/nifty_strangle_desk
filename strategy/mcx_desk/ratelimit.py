"""Process-wide token-bucket rate limiters matching Kite API limits (D9)."""
from __future__ import annotations

import threading
import time
from typing import Callable


class TokenBucket:
    def __init__(
        self,
        rate_per_sec: float,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval = 1.0 / max(rate_per_sec, 1e-6)
        self._clock = clock
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._last_call: float | None = None

    def acquire(self) -> None:
        with self._lock:
            now = self._clock()
            if self._last_call is not None:
                wait = self.interval - (now - self._last_call)
                if wait > 0:
                    self._sleep(wait)
                    now = self._clock()
            self._last_call = now


LIMITERS = {
    "quote": TokenBucket(1.0),       # Kite quote: 1 req/s
    "historical": TokenBucket(3.0),  # Kite historical: 3 req/s
    "orders": TokenBucket(5.0),      # Conservative order cap (below 10/s)
}
