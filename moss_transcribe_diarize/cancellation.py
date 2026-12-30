from __future__ import annotations

import threading


class TaskCancelled(RuntimeError):
    """Raised when cooperative cancellation stops an in-progress task."""


class CancellationToken:
    """A thread-safe cancellation signal shared by a task and its workers."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled():
            raise TaskCancelled()

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)
