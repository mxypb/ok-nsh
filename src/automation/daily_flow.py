"""Bounded Qingya Book selection, independent of capture and input libraries.

Target titles use canonical names; other readable titles retain their text.
Unreadable titles are ``None``. Locks are local decisions to stop refreshing
a slot, not UI actions.
The backend must use a monotonic clock and make each operation cancellable.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Protocol


DAILY_TARGETS = ("扮演派对", "朋友圈", "好感度", "拍照", "小镇")


@dataclass(frozen=True, slots=True)
class DailyObservation:
    page: Literal["main", "daily", "unknown"]
    titles: tuple[str | None, ...] = (None,) * 5
    completed_slots: frozenset[int] = frozenset()
    claimable_slots: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        if self.page not in ("main", "daily", "unknown"):
            raise ValueError("page must be main, daily or unknown")
        if not isinstance(self.titles, tuple) or len(self.titles) != 5:
            raise ValueError("titles must contain exactly five slots")
        if any(title is not None and (not isinstance(title, str) or not title.strip())
               for title in self.titles):
            raise ValueError("titles must contain nonempty strings or None")
        for slots in (self.completed_slots, self.claimable_slots):
            if not isinstance(slots, frozenset) or any(type(slot) is not int or not 0 <= slot < 5 for slot in slots):
                raise ValueError("card states must contain physical slot indexes from 0 to 4")
        if not self.claimable_slots <= self.completed_slots:
            raise ValueError("claimable slots must be completed")


@dataclass(frozen=True, slots=True)
class DailySettings:
    total_timeout: float | None = None
    entry_timeout: float = 15.0
    entry_fallback_delay: float = 2.0
    title_timeout: float = 8.0
    refresh_timeout: float = 3.0
    poll_interval: float = 0.25
    settle_seconds: float = 0.1
    max_refreshes_per_slot: int | None = None
    max_total_refreshes: int | None = None
    max_unchanged_refreshes: int = 3
    max_observations: int | None = None
    refresh_interval: float = 0.5
    claim_timeout: float = 8.0

    def __post_init__(self) -> None:
        for name in ("total_timeout", "entry_timeout", "entry_fallback_delay", "title_timeout",
                     "refresh_timeout", "poll_interval", "settle_seconds", "refresh_interval", "claim_timeout"):
            value = getattr(self, name)
            if name == "total_timeout" and value is None:
                continue
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("max_refreshes_per_slot", "max_total_refreshes",
                     "max_unchanged_refreshes", "max_observations"):
            value = getattr(self, name)
            if name != "max_unchanged_refreshes" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


class DailyBackend(Protocol):
    def observe(self) -> DailyObservation: ...
    def press_f1(self) -> None: ...
    def click_daily_icon(self) -> None: ...
    def refresh(self, slot: int) -> bool | None: ...
    def claim_slot(self, slot: int) -> bool | None: ...
    def clear_obstruction(self) -> bool: ...
    def sleep(self, seconds: float) -> None: ...
    def now(self) -> float: ...
    def stopped(self) -> bool: ...
    def status(self, label: str, completed: int) -> None: ...


class DailyError(RuntimeError):
    def __init__(self, state: str, description: str) -> None:
        self.state = state
        self.description = description
        super().__init__(f"{state}: {description}")


class _Stopped(Exception):
    pass


class DailyFlow:
    def __init__(self, backend: DailyBackend, settings: DailySettings | None = None) -> None:
        self.backend = backend
        self.settings = settings if settings is not None else DailySettings()
        self.locked_slots: dict[int, str] = {}
        self.completed_slots: dict[int, str | None] = {}
        self._claim_attempted: set[int] = set()
        self.refresh_counts = [0] * 5
        self.total_refreshes = 0
        self._observations = 0
        self._deadline = 0.0

    def run(self) -> bool:
        """Return True on verified completion, False on stop; raise on failure."""
        self.locked_slots.clear()
        self.completed_slots.clear()
        self._claim_attempted.clear()
        self.refresh_counts = [0] * 5
        self.total_refreshes = 0
        self._observations = 0
        self._deadline = (float("inf") if self.settings.total_timeout is None
                          else self.backend.now() + self.settings.total_timeout)
        unchanged = [0] * 5
        cursor = 0
        last_refresh_at = None
        try:
            current = self._enter_daily()
            while True:
                current = self._read_titles(current)
                self._lock_targets(current)
                if current.claimable_slots:
                    current = self._claim_slot(min(current.claimable_slots))
                    continue
                if len(self.locked_slots) + len(self.completed_slots) == 5:
                    # A second independent observation confirms the final board.
                    self._sleep(max(self.settings.poll_interval, .5))
                    current = self._read_titles(self._observe(full=True))
                    self._lock_targets(current)
                    if current.claimable_slots:
                        continue
                    if len(self.locked_slots) + len(self.completed_slots) != 5:
                        continue
                    self._check()
                    self.backend.status("daily_complete", 5)
                    self._check()
                    return True
                slot = next((cursor + offset) % 5 for offset in range(5)
                            if (cursor + offset) % 5 not in self.locked_slots
                            and (cursor + offset) % 5 not in self.completed_slots)
                if (self.settings.max_total_refreshes is not None
                        and self.total_refreshes >= self.settings.max_total_refreshes):
                    raise DailyError("refresh_limit", "已达到青崖书总刷新次数上限")
                if (self.settings.max_refreshes_per_slot is not None
                        and self.refresh_counts[slot] >= self.settings.max_refreshes_per_slot):
                    raise DailyError("refresh_limit", f"第 {slot + 1} 个卡位已达到刷新次数上限")
                self.backend.status("daily_refresh", len(self.locked_slots) + len(self.completed_slots))
                self._check()
                if last_refresh_at is not None:
                    # Schedule from the actual previous start, never from a
                    # fixed grid: slow OCR delays the next click, without bursts.
                    self._sleep(max(0, last_refresh_at + self.settings.refresh_interval
                                    - self.backend.now()))
                previous = current.titles[slot]
                started_at = self.backend.now()
                if self.backend.refresh(slot) is False:
                    # An obstruction was dismissed, but no refresh was sent.
                    # Read the revealed board again before choosing a slot.
                    current = self._observe()
                    continue
                last_refresh_at = getattr(self.backend, "last_refresh_started", None)
                if last_refresh_at is None:
                    last_refresh_at = started_at
                self.refresh_counts[slot] += 1
                self.total_refreshes += 1
                current = self._wait_refresh(slot, previous)
                if current.titles[slot] == previous:
                    unchanged[slot] += 1
                    if unchanged[slot] == max(1, self.settings.max_unchanged_refreshes - 1):
                        clear = getattr(self.backend, "clear_obstruction", None)
                        if callable(clear) and clear():
                            self._sleep(.35)
                            current = self._observe()
                            unchanged[slot] = max(0, unchanged[slot] - 1)
                            continue
                    if unchanged[slot] >= self.settings.max_unchanged_refreshes:
                        raise DailyError("refresh_unchanged", f"第 {slot + 1} 个卡位连续刷新后标题未变化")
                else:
                    unchanged[slot] = 0
                cursor = (slot + 1) % 5
        except _Stopped:
            self.backend.status("daily_stopped", len(self.locked_slots) + len(self.completed_slots))
            return False

    def _enter_daily(self) -> DailyObservation:
        self.backend.status("daily_entry", 0)
        deadline = self.backend.now() + self.settings.entry_timeout
        pressed = False
        pressed_at = None
        clicked_icon = False
        while True:
            current = self._observe()
            if current.page == "daily":
                return current
            if self.backend.now() >= deadline:
                raise DailyError("entry_timeout", "等待青崖书页面超时")
            if current.page == "main" and not pressed:
                self._check()
                self.backend.press_f1()
                pressed = True
                pressed_at = self.backend.now()
            elif (current.page == "main" and pressed and not clicked_icon
                  and self.backend.now() - pressed_at >= self.settings.entry_fallback_delay):
                fallback = getattr(self.backend, "click_daily_icon", None)
                if callable(fallback):
                    self._check()
                    fallback()
                    clicked_icon = True
            self._sleep(min(self.settings.poll_interval, deadline - self.backend.now()))

    def _read_titles(self, current: DailyObservation) -> DailyObservation:
        deadline = self.backend.now() + self.settings.title_timeout
        clear_attempts = 0
        next_clear = self.backend.now() + .5
        while True:
            self._check()
            unreadable = current.page == "unknown" or (
                current.page == "daily" and any(title is None and slot not in current.completed_slots
                                                for slot, title in enumerate(current.titles)))
            if (unreadable and clear_attempts < 3
                    and next_clear <= self.backend.now() < deadline):
                clear = getattr(self.backend, "clear_obstruction", None)
                if callable(clear):
                    clear_attempts += 1
                    clear()
                    self._sleep(.35)
                    current = self._observe()
                    next_clear = self.backend.now() + 1
                    continue
            if current.page != "daily":
                if current.page != "unknown" or self.backend.now() >= deadline:
                    raise DailyError("page_lost", "青崖书页面已丢失，停止刷新")
                # Animated particles can briefly obscure an anchor. Observe
                # without sending input until the same page is confirmed again.
                self._sleep(min(self.settings.poll_interval, deadline - self.backend.now()))
                current = self._observe()
                continue
            for slot, title in self.locked_slots.items():
                if current.titles[slot] is not None and current.titles[slot] != title:
                    raise DailyError("locked_changed", f"第 {slot + 1} 个已保留卡位发生变化")
            missing = set(self.completed_slots) - current.completed_slots
            if missing:
                if self.backend.now() >= deadline:
                    raise DailyError("completed_changed", "已完成卡位的状态无法再次确认，停止刷新")
                self._sleep(min(self.settings.poll_interval, deadline - self.backend.now()))
                current = self._observe()
                continue
            for slot, title in self.completed_slots.items():
                if title is not None and current.titles[slot] is not None and current.titles[slot] != title:
                    raise DailyError("completed_changed", f"第 {slot + 1} 个已完成卡位发生变化")
            if all(title is not None or slot in current.completed_slots for slot, title in enumerate(current.titles)):
                return current
            if self.backend.now() >= deadline:
                raise DailyError("title_timeout", "无法确认全部五个卡位标题，停止刷新")
            self._sleep(min(self.settings.poll_interval, deadline - self.backend.now()))
            current = self._observe()

    def _lock_targets(self, current: DailyObservation) -> None:
        for slot in current.completed_slots:
            new = slot not in self.completed_slots
            self.completed_slots[slot] = current.titles[slot] or self.completed_slots.get(slot)
            self.locked_slots.pop(slot, None)
            if new:
                self.backend.status("daily_existing_complete", len(self.locked_slots) + len(self.completed_slots))
                self._check()
        completed_titles = set(self.completed_slots.values())
        # A completed title can become readable only after a provisional lock.
        # Release a conflicting unfinished card so it can select another target.
        for slot, title in list(self.locked_slots.items()):
            if title in completed_titles:
                self.locked_slots.pop(slot)
        used = set(self.locked_slots.values()) | completed_titles
        for slot, title in enumerate(current.titles):
            if (slot not in self.locked_slots and slot not in self.completed_slots
                    and title in DAILY_TARGETS and title not in used):
                self.locked_slots[slot] = title
                used.add(title)
                self.backend.status("daily_locked", len(self.locked_slots) + len(self.completed_slots))
                self._check()

    def _claim_slot(self, slot: int) -> DailyObservation:
        claim = getattr(self.backend, "claim_slot", None)
        if slot in self._claim_attempted:
            raise DailyError("claim_unverified", f"第 {slot + 1} 张卡片领奖结果不确定，停止且不重试")
        if not callable(claim):
            raise DailyError("claim_unavailable", "当前后端不支持已完成卡片领奖")
        self.backend.status("daily_claim", len(self.locked_slots) + len(self.completed_slots))
        self._check()
        self._claim_attempted.add(slot)
        claim(slot)
        deadline = self.backend.now() + self.settings.claim_timeout
        popup_dismissed = False
        unknown_clears = 0
        while True:
            current = self._observe(full=True)
            if current.page == "daily":
                current = self._read_titles(current)
                if slot in current.completed_slots and slot not in current.claimable_slots:
                    self._lock_targets(current)
                    return current
            elif current.page == "unknown":
                dismiss = getattr(self.backend, "dismiss_claim_reward", None)
                if not popup_dismissed and callable(dismiss):
                    popup_dismissed = bool(dismiss())
                if not popup_dismissed and unknown_clears < 2 and self.backend.now() < deadline:
                    clear = getattr(self.backend, "clear_obstruction", None)
                    if callable(clear):
                        unknown_clears += 1
                        if clear():
                            self._sleep(.35)
                            continue
            else:
                raise DailyError("page_lost", "领奖后离开青崖书，停止操作")
            if self.backend.now() >= deadline:
                raise DailyError("claim_unverified", f"第 {slot + 1} 张卡片领奖后未确认已领取，停止且不重试")
            self._sleep(min(self.settings.poll_interval, deadline - self.backend.now()))

    def _wait_refresh(self, slot: int, previous: str) -> DailyObservation:
        self._sleep(self.settings.settle_seconds)
        deadline = self.backend.now() + self.settings.refresh_timeout
        while True:
            current = self._read_titles(self._observe())
            if current.titles[slot] != previous or self.backend.now() >= deadline:
                return current
            self._sleep(min(.5, deadline - self.backend.now()))

    def _observe(self, *, full: bool = False) -> DailyObservation:
        self._check()
        if (self.settings.max_observations is not None
                and self._observations >= self.settings.max_observations):
            raise DailyError("observation_limit", "已达到画面确认次数上限")
        self._observations += 1
        # Adapters with OCR caching must independently read all five final cards.
        observe_full = getattr(self.backend, "observe_full", None)
        current = observe_full() if full and callable(observe_full) else self.backend.observe()
        self._check()
        return current

    def _sleep(self, seconds: float) -> None:
        # Small pieces make stop checks effective even with a simple backend.
        remaining = seconds
        while remaining > 0:
            self._check()
            chunk = min(remaining, self.settings.poll_interval,
                        self._deadline - self.backend.now())
            if chunk <= 0:
                self._check()
                raise DailyError("timeout", "青崖书自动刷新总用时超限")
            started_at = self.backend.now()
            self.backend.sleep(chunk)
            remaining -= max(chunk, self.backend.now() - started_at)
        self._check()

    def _check(self) -> None:
        if self.backend.stopped():
            raise _Stopped
        if self.backend.now() >= self._deadline:
            raise DailyError("timeout", "青崖书自动刷新总用时超限")


__all__ = ["DAILY_TARGETS", "DailyObservation", "DailySettings", "DailyBackend",
           "DailyError", "DailyFlow"]
