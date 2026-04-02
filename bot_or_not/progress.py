from __future__ import annotations

import os
import sys
from datetime import datetime
from typing import TextIO


def verbose_enabled() -> bool:
    raw_value = os.environ.get("BOT_OR_NOT_VERBOSE", "1").strip().lower()
    return raw_value not in {"0", "false", "no", "off"}


def log_status(message: str) -> None:
    if not verbose_enabled():
        return
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", file=sys.stderr, flush=True)


class ProgressBar:
    def __init__(
        self,
        label: str,
        total: int,
        *,
        stream: TextIO | None = None,
        width: int = 28,
    ) -> None:
        self.label = label
        self.total = max(int(total), 0)
        self.stream = stream or sys.stderr
        self.width = width
        self.current = 0
        self._enabled = verbose_enabled()
        self._interactive = self._enabled and hasattr(self.stream, "isatty") and self.stream.isatty()

    def update(self, step: int = 1, detail: str | None = None) -> None:
        if not self._enabled:
            return
        self.current = min(self.total, self.current + step)
        self._render(detail or "", finished=False)

    def close(self, detail: str | None = None) -> None:
        if not self._enabled:
            return
        self.current = self.total
        self._render(detail or "", finished=True)

    def _render(self, detail: str, *, finished: bool) -> None:
        total = max(self.total, 1)
        ratio = min(max(self.current / total, 0.0), 1.0)
        detail_suffix = f" | {detail}" if detail else ""

        if self._interactive:
            filled = int(self.width * ratio)
            bar = "#" * filled + "-" * (self.width - filled)
            line = f"\r[{bar}] {self.label} {self.current}/{self.total}{detail_suffix}"
            if finished:
                line += "\n"
            self.stream.write(line)
            self.stream.flush()
            return

        print(
            f"[progress] {self.label}: {self.current}/{self.total}{detail_suffix}",
            file=self.stream,
            flush=True,
        )
