"""Connect optional image views when both packages have finished defining them."""

from collections.abc import Callable
from threading import Lock


class _ImageViews:
    def __init__(self) -> None:
        self._lock = Lock()
        self._pending: list[Callable[[], None]] | None = []

    def on_import(self, install: Callable[[], None]) -> None:
        """Delay registration without importing plotting dependencies."""
        with self._lock:
            if self._pending is not None:
                self._pending.append(install)
                return
        install()

    def ready(self) -> None:
        """Run installers outside the lock once ImageData and its registry exist."""
        with self._lock:
            pending, self._pending = self._pending, None
        for install in pending or ():
            install()


image_views = _ImageViews()
