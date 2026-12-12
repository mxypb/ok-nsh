"""Tab search and target retention driven by fresh observations."""
from dataclasses import dataclass
import math
from typing import Protocol

from .cart_vision import CART_NAME, CartView


@dataclass(frozen=True, slots=True)
class CartResult:
    reason: str
    points: int | None
    tabs: int
    attacks: int


class CartBackend(Protocol):
    def observe(self) -> CartView: ...
    def tab(self) -> None: ...
    def start_combo(self) -> None: ...
    def refresh_combo_hold(self) -> bool: ...
    def release_attack(self) -> None: ...
    def now(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...
    def report(self, state: str, points: int | None) -> None: ...


SEARCH_SECONDS = 300
TAB_INTERVAL = .7
POLL_INTERVAL = .16
READ_TIMEOUT = 3.
TARGET_LOSS_SECONDS = .8


def run_cart_attack(backend: CartBackend, goal: int, *, max_seconds: float | None = None) -> CartResult:
    if type(goal) is not int or goal <= 0:
        raise ValueError("目标金戈点须为正整数")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("测试时限须为正数")
    deadline = backend.now() + max_seconds if max_seconds is not None else math.inf
    next_tab = backend.now()
    searching_since = unreadable_since = None
    last_cart_seen = target_absent_since = None
    cart_frames = tabs = attacks = 0
    points = None
    goal_candidate = None
    try:
        while True:
            view = backend.observe()
            now = backend.now()
            if view.respawning:
                return CartResult("respawn", points, tabs, attacks)
            if now >= deadline:
                return CartResult("test_limit", points, tabs, attacks)

            if view.in_battle and view.points is not None and view.points >= goal:
                if view.points == goal_candidate:
                    return CartResult("goal", view.points, tabs, attacks)
                goal_candidate = view.points
                backend.report("正在核对目标金戈点", points)
                backend.sleep(min(POLL_INTERVAL, max(0., deadline - backend.now())))
                continue
            goal_candidate = None

            if view.in_battle and view.points is not None:
                unreadable_since = None
                points = view.points
                if view.target == CART_NAME:
                    target_absent_since = None
                    cart_frames += 1
                    if last_cart_seen is not None or cart_frames >= 2:
                        if last_cart_seen is None:
                            backend.start_combo()
                            attacks += 1
                        last_cart_seen = now
                        searching_since = None
                        holding = backend.refresh_combo_hold()
                        backend.report("正在长按 E 启动连招" if holding else "等待辎重车血条消失", points)
                    else:
                        # Hold Tab across one slow/missed frame while confirming the first cart detection.
                        next_tab = max(next_tab, now + max(TAB_INTERVAL, 1.2))
                        backend.report("正在确认辎重车", points)
                else:
                    cart_frames = 0
                    if last_cart_seen is not None:
                        if view.selection_uncertain:
                            target_absent_since = None
                        elif target_absent_since is None:
                            target_absent_since = now
                        elif now - target_absent_since >= TARGET_LOSS_SECONDS:
                            last_cart_seen = None

                    if last_cart_seen is not None:
                        # Keep the selection across a brief unreadable frame.
                        # A different named target stops the key immediately.
                        if view.target or now - last_cart_seen >= TARGET_LOSS_SECONDS:
                            backend.release_attack()
                        if now - last_cart_seen >= SEARCH_SECONDS:
                            return CartResult("no_cart", points, tabs, attacks)
                        backend.report("正在复查已选辎重车", points)
                    else:
                        backend.release_attack()
                        if searching_since is not None and now - searching_since >= SEARCH_SECONDS:
                            return CartResult("no_cart", points, tabs, attacks)
                        if now >= next_tab:
                            backend.tab()
                            tabs += 1
                            if searching_since is None:
                                searching_since = now
                            next_tab = backend.now() + TAB_INTERVAL
                        backend.report("正在用 Tab 搜索辎重车", points)
            else:
                cart_frames = 0
                target_absent_since = None
                backend.release_attack()
                if unreadable_since is None:
                    unreadable_since = now
                if now - unreadable_since >= READ_TIMEOUT:
                    reason = "unreadable" if view.in_battle else "outside"
                    return CartResult(reason, points, tabs, attacks)
                backend.report("正在确认战场金戈点", points)
            backend.sleep(min(POLL_INTERVAL, max(0., deadline - backend.now())))
    finally:
        backend.release_attack()
