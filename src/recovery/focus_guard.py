"""L0/L1 human intent detection, Windows GetLastInputInfo idle tracking, and focus guard."""
from __future__ import annotations

from collections import deque
import ctypes
from enum import Enum
import math
import sys
import threading
import time
from typing import Any, Callable


class InterruptionKind(str, Enum):
    """Classification of task interruption source for layered recovery."""

    MANUAL_STOP = "manual_stop"
    MANUAL_FOCUS_SWITCH = "manual_focus_switch"
    SYSTEM_FOCUS_LOSS = "system_focus_loss"
    GAME_OBSTRUCTION = "game_obstruction"


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint),
        ("dwTime", ctypes.c_uint32),
    ]


def get_windows_idle_seconds() -> float:
    """Return elapsed seconds since last OS keyboard/mouse input via Windows GetLastInputInfo."""
    if sys.platform != "win32":
        return float("inf")
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        info = _LASTINPUTINFO()
        info.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if not user32.GetLastInputInfo(ctypes.byref(info)):
            return float("inf")
        now_tick = int(kernel32.GetTickCount64()) & 0xFFFFFFFF
        elapsed_ms = (now_tick - int(info.dwTime)) & 0xFFFFFFFF
        # Guard against rare race where dwTime slightly leads now_tick by a few ms.
        if elapsed_ms > 0x80000000:
            return 0.0
        return elapsed_ms / 1000.0
    except Exception:
        return float("inf")


def _is_cancelled(check_cancelled: Callable[[], Any] | None) -> bool:
    if check_cancelled is None:
        return False
    return bool(check_cancelled())


class FocusGuard:
    """Distinguish script-simulated input from physical human input and manage L0 idle waiting."""

    def __init__(
        self,
        *,
        idle_provider: Callable[[], float] | None = None,
        clock: Callable[[], float] = time.monotonic,
        auto_input_grace_sec: float = 0.15,
        max_auto_history: int = 32,
    ):
        self._idle_provider = idle_provider or get_windows_idle_seconds
        self._clock = clock
        self._auto_grace_sec = max(0.0, float(auto_input_grace_sec))
        self._lock = threading.Lock()
        self._auto_timestamps: deque[float] = deque(maxlen=max(1, int(max_auto_history)))

    def record_automation_input(self) -> None:
        """Record a script-initiated input timestamp to avoid mistaking it for human input."""
        now = float(self._clock())
        with self._lock:
            self._auto_timestamps.append(now)

    def idle_seconds(self) -> float:
        """Return seconds elapsed since the last OS-level input event."""
        try:
            idle = float(self._idle_provider())
        except Exception:
            return float("inf")
        if not math.isfinite(idle):
            return float("inf")
        if idle < 0.0:
            return 0.0
        return idle

    def is_recent_human_input(self, window_sec: float = 3.0) -> bool:
        """Return True if physical human input occurred within window_sec, excluding script input."""
        window = float(window_sec)
        if window <= 0.0:
            return False
        idle = self.idle_seconds()
        if idle > window:
            return False

        now = float(self._clock())
        last_input_at = now - idle
        with self._lock:
            auto_times = tuple(self._auto_timestamps)

        if not auto_times:
            return True

        grace = self._auto_grace_sec
        for auto_ts in reversed(auto_times):
            if (auto_ts - grace) <= last_input_at <= (auto_ts + grace):
                return False
            if last_input_at > (auto_ts + grace):
                # Input happened strictly after the most recent matching automation mark.
                return True
        return True

    def wait_for_human_idle(
        self,
        idle_target_sec: float,
        check_cancelled: Callable[[], Any],
        wait_fn: Callable[[float], Any],
        is_game_focused: Callable[[], bool] | None = None,
        *,
        poll_interval: float = 0.25,
        max_wait_sec: float | None = None,
    ) -> bool:
        """Wait until human has been continuously idle for idle_target_sec, or game regains focus.

        If idle_target_sec <= 0, never auto-steal focus on idle; wait until the user switches back
        to the game window manually, cancels/stops the task, or max_wait_sec expires.
        Returns True when safe to resume, False if cancelled or timed out.
        """
        target = float(idle_target_sec)
        step = max(0.05, float(poll_interval))
        start_time = float(self._clock())

        while True:
            if _is_cancelled(check_cancelled):
                return False
            if is_game_focused is not None and bool(is_game_focused()):
                return True
            if target > 0.0 and self.idle_seconds() >= target:
                return True
            if max_wait_sec is not None and (float(self._clock()) - start_time) >= float(max_wait_sec):
                return False

            sleep_sec = step
            if max_wait_sec is not None:
                remaining_total = float(max_wait_sec) - (float(self._clock()) - start_time)
                if remaining_total <= 0.0:
                    return False
                sleep_sec = min(sleep_sec, remaining_total)
            if target > 0.0:
                remaining_idle = target - self.idle_seconds()
                if remaining_idle > 0.0:
                    sleep_sec = min(sleep_sec, max(0.05, remaining_idle))

            wait_fn(sleep_sec)

    def classify_interruption(
        self,
        is_manual_stop: bool,
        is_focused: bool,
        recent_human_window: float = 3.0,
    ) -> InterruptionKind:
        """Classify whether an interruption is manual stop, manual switch, focus loss, or obstruction."""
        if is_manual_stop:
            return InterruptionKind.MANUAL_STOP
        if not is_focused:
            if self.is_recent_human_input(recent_human_window):
                return InterruptionKind.MANUAL_FOCUS_SWITCH
            return InterruptionKind.SYSTEM_FOCUS_LOSS
        return InterruptionKind.GAME_OBSTRUCTION
