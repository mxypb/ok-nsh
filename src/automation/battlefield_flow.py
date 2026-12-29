"""State-machine core for automated Passion Battlefield (自动激情战场) farming."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Protocol

from .battlefield_vision import BattlefieldObservation, MinimapNavState


CAMERA_DRAG_SIGN = 1
CAMERA_PX_PER_DEG_AT_2560 = 1.55

_NAV_ARRIVE_RADIUS = 0.14
_NAV_DEADZONE_DEG = 18.0
_NAV_MAX_TURN_DEG = 50.0
_NAV_TURN_GAIN = 0.72
_NAV_MOVE_SAMPLE_DIST = 0.018
_NAV_STUCK_SECONDS = 1.8
_NAV_STUCK_DIST = 0.014
_NAV_BLIND_STRAIGHT_SECONDS = 5.8
_BARRIER_CENTER_DEADZONE = 0.22


def _wrap_angle_deg(angle: float) -> float:
    wrapped = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


def _deg_to_drag_dx(turn_deg: float, max_deg: float = _NAV_MAX_TURN_DEG) -> int:
    clamped = max(-max_deg, min(max_deg, float(turn_deg)))
    return round(CAMERA_DRAG_SIGN * clamped * CAMERA_PX_PER_DEG_AT_2560)


_WANDER_SEQUENCE: tuple[tuple[str, float], ...] = (
    ("w", 2.0),
    ("a", 1.1),
    ("w", 1.6),
    ("d", 1.1),
    ("w", 1.6),
    ("s", 0.9),
)


@dataclass(frozen=True, slots=True)
class BattlefieldSettings:
    target_matches: int = 0
    attack_key: str = "e"
    tab_interval: float = 0.5
    initial_charge_seconds: float = 8.0
    target_loss_confirm_seconds: float = 0.6
    poll_interval: float = 0.2
    state_timeout: float = 30.0
    match_timeout: float = 300.0
    battle_timeout: float = 1200.0
    countdown_timeout: float = 120.0
    post_match_timeout: float = 60.0
    revive_settle_seconds: float = 2.0

    def __post_init__(self) -> None:
        if type(self.target_matches) is not int or self.target_matches < 0:
            raise ValueError("目标场数必须为非负整数（0 表示持续挂机）")
        if not isinstance(self.attack_key, str) or not re.fullmatch(
            r"[a-z0-9]|space|ctrl|shift|alt|f(?:[1-9]|1[0-2])",
            self.attack_key,
        ):
            raise ValueError("自动攻击按键必须为有效键位，例如 e、space、f1")
        for name in (
            "tab_interval",
            "initial_charge_seconds",
            "target_loss_confirm_seconds",
            "poll_interval",
            "state_timeout",
            "match_timeout",
            "battle_timeout",
            "countdown_timeout",
            "post_match_timeout",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive")
        if isinstance(self.revive_settle_seconds, bool) or not math.isfinite(self.revive_settle_seconds) or self.revive_settle_seconds < 0:
            raise ValueError("revive_settle_seconds must not be negative")


class BattlefieldError(RuntimeError):
    def __init__(self, state: str, description: str) -> None:
        self.state = state
        self.description = description
        super().__init__(f"{state}: {description}")


class _Stopped(Exception):
    pass


class BattlefieldBackend(Protocol):
    def observe(self) -> BattlefieldObservation: ...
    def click(self, target: Any) -> None: ...
    def press(self, key: str) -> None: ...
    def hold_attack_start(self) -> None: ...
    def hold_attack_refresh(self) -> None: ...
    def release_attack(self) -> None: ...
    def set_move_key(self, key: str | None) -> None: ...
    def release_all(self) -> None: ...
    def drag_camera(self, dx: int, dy: int = 0) -> None: ...
    def try_ai_recover(self, expected_state: str, reason: str) -> bool: ...
    def sleep(self, seconds: float) -> None: ...
    def now(self) -> float: ...
    def stopped(self) -> bool: ...
    def status(self, label: str, completed: int) -> None: ...


class BattlefieldFlow:
    """Coordinate navigation, queue accept, combat search/lock/hold-E, and auto-requeue."""

    def __init__(self, backend: BattlefieldBackend, settings: BattlefieldSettings | None = None) -> None:
        self.backend = backend
        self.settings = settings or BattlefieldSettings()
        self.completed_matches = 0
        self._in_match = False
        self._match_started_at: float | None = None
        self._next_tab_at = 0.0
        self._wander_index = 0
        self._wander_switch_at = 0.0
        self._attacking = False
        self._unlock_since: float | None = None
        self._last_action_at: float | None = None
        self._last_action_page: str | None = None
        self._unknown_since: float | None = None
        self._queue_since: float | None = None
        self._countdown_since: float | None = None
        self._post_match_since: float | None = None
        self._was_lobby_matching = False
        self._requeue_lobby_confirm_since: float | None = None
        self._requeue_lobby_count = 0
        self._nav_anchor_pos: tuple[float, float] | None = None
        self._nav_anchor_at: float | None = None
        self._nav_blind_since: float | None = None
        self._nav_turn_ready_at = 0.0
        self._nav_escape_until = 0.0
        self._nav_escape_key = "a"
        self._nav_escape_dir = 1
        self._countdown_aligned = False
        self._countdown_turn_ready_at = 0.0
        self._entered_battle = False
        self._last_status: tuple[str, int] | None = None
        self._ai_attempts = 0

    def _check(self) -> None:
        if self.backend.stopped():
            raise _Stopped

    def _report(self, label: str) -> None:
        key = (label, self.completed_matches)
        if key != self._last_status:
            self._last_status = key
            self.backend.status(label, self.completed_matches)

    def _reset_combat_controls(self) -> None:
        self._attacking = False
        self._unlock_since = None
        self.backend.release_all()

    def _reset_navigation_state(self) -> None:
        self._nav_anchor_pos = None
        self._nav_anchor_at = None
        self._nav_blind_since = None
        self._nav_turn_ready_at = 0.0
        self._nav_escape_until = 0.0

    def _reset_search_timers(self, now: float) -> None:
        self._match_started_at = now
        self._next_tab_at = now
        self._reset_navigation_state()
        self._wander_index = 0
        self._wander_switch_at = now + _WANDER_SEQUENCE[0][1]

    def _throttle_action(self, page: str, now: float, cooldown: float = 1.0) -> bool:
        if self._last_action_at is None or self._last_action_page != page:
            return True
        return (now - self._last_action_at) >= cooldown

    def _mark_action(self, page: str) -> None:
        self._last_action_page = page
        self._last_action_at = self.backend.now()

    def _handle_combat(self, obs: BattlefieldObservation, now: float) -> None:
        self._unknown_since = None
        self._post_match_since = None
        self._countdown_since = None
        if not self._in_match:
            self._in_match = True
            self._reset_search_timers(now)

        if obs.enemy_locked:
            # Target locked (图9/图10): stop movement, stop Tab, hold E continuously.
            self._unlock_since = None
            self._nav_anchor_pos = None
            self._nav_anchor_at = None
            self._nav_escape_until = 0.0
            self.backend.set_move_key(None)
            if not self._attacking:
                self.backend.hold_attack_start()
                self._attacking = True
            else:
                self.backend.hold_attack_refresh()
            self._report("combat_attack")
            return

        if self._attacking:
            if self._unlock_since is None:
                self._unlock_since = now
            if (now - self._unlock_since) < self.settings.target_loss_confirm_seconds:
                self.backend.hold_attack_refresh()
                return
            self.backend.release_attack()
            self._attacking = False
            self._unlock_since = None
            # Switch to local search after losing a locked target.
            self._match_started_at = now - self.settings.initial_charge_seconds
            self._reset_navigation_state()
            self._wander_index = 0
            self._wander_switch_at = now + _WANDER_SEQUENCE[0][1]

        if now < self._nav_escape_until:
            self.backend.set_move_key(self._nav_escape_key)
            self._report("combat_search")
            if now >= self._next_tab_at:
                self.backend.press("tab")
                self._next_tab_at = self.backend.now() + self.settings.tab_interval
            return

        drag_fn = getattr(self.backend, "drag_camera", None)
        minimap: MinimapNavState | None = getattr(obs, "minimap", None)
        player_pos = minimap.player_pos if minimap is not None else None

        if player_pos is None:
            # Phase A: blind spawn exit before player white arrow enters minimap; walk straight W.
            self._nav_anchor_pos = None
            self._nav_anchor_at = None
            if self._nav_blind_since is None:
                self._nav_blind_since = now
            if (
                (now - self._nav_blind_since) >= _NAV_BLIND_STRAIGHT_SECONDS
                and callable(drag_fn)
                and now >= self._nav_turn_ready_at
            ):
                self.backend.set_move_key(None)
                drag_fn(_deg_to_drag_dx(50.0, 50.0), 0)
                self._nav_turn_ready_at = self.backend.now() + 2.0
            self.backend.set_move_key("w")
            self._report("combat_charge")
        elif minimap is not None and minimap.distance is not None and minimap.distance > _NAV_ARRIVE_RADIUS:
            # Phase B: closed-loop minimap navigation toward central arena / red enemy cluster.
            self._nav_blind_since = None
            if self._nav_anchor_pos is None or self._nav_anchor_at is None:
                self._nav_anchor_pos = player_pos
                self._nav_anchor_at = now
                self.backend.set_move_key("w")
                self._report("combat_charge")
            else:
                ax, ay = self._nav_anchor_pos
                moved = math.hypot(player_pos[0] - ax, player_pos[1] - ay)
                elapsed = now - self._nav_anchor_at
                if moved >= _NAV_MOVE_SAMPLE_DIST:
                    move_deg = math.degrees(math.atan2(player_pos[1] - ay, player_pos[0] - ax))
                    target_deg = minimap.target_deg
                    if target_deg is None:
                        tx, ty = minimap.target_pos
                        target_deg = math.degrees(math.atan2(ty - player_pos[1], tx - player_pos[0]))
                    turn_deg = _wrap_angle_deg(target_deg - move_deg)
                    self._nav_anchor_pos = player_pos
                    self._nav_anchor_at = now
                    if abs(turn_deg) > _NAV_DEADZONE_DEG and callable(drag_fn) and now >= self._nav_turn_ready_at:
                        self.backend.set_move_key(None)
                        drag_fn(_deg_to_drag_dx(turn_deg * _NAV_TURN_GAIN), 0)
                        self._nav_turn_ready_at = self.backend.now() + 0.9
                        self._nav_anchor_pos = None
                        self._nav_anchor_at = None
                    self.backend.set_move_key("w")
                    self._report("combat_charge")
                elif elapsed >= _NAV_STUCK_SECONDS and moved < _NAV_STUCK_DIST:
                    # Stuck on tree/wall obstacle: jump, turn toward center, and sidestep briefly.
                    self.backend.set_move_key(None)
                    self.backend.press("space")
                    if callable(drag_fn):
                        if minimap.turn_deg is not None and abs(minimap.turn_deg) > 20.0:
                            drag_fn(_deg_to_drag_dx(minimap.turn_deg * 0.75), 0)
                        else:
                            drag_fn(_deg_to_drag_dx(self._nav_escape_dir * 50.0, 50.0), 0)
                    self._nav_escape_key = "a" if self._nav_escape_dir > 0 else "d"
                    self._nav_escape_dir *= -1
                    cur_now = self.backend.now()
                    self._nav_escape_until = cur_now + 0.65
                    self._nav_turn_ready_at = cur_now + 1.5
                    self._nav_anchor_pos = None
                    self._nav_anchor_at = None
                    self.backend.set_move_key(self._nav_escape_key)
                    self._report("combat_search")
                else:
                    if (
                        minimap.turn_deg is not None
                        and abs(minimap.turn_deg) > 35.0
                        and callable(drag_fn)
                        and now >= self._nav_turn_ready_at
                    ):
                        self.backend.set_move_key(None)
                        drag_fn(_deg_to_drag_dx(minimap.turn_deg * 0.65, 45.0), 0)
                        self._nav_turn_ready_at = self.backend.now() + 1.2
                        self._nav_anchor_pos = None
                        self._nav_anchor_at = None
                    self.backend.set_move_key("w")
                    self._report("combat_charge")
        else:
            # Phase C: arrived at central fighting zone; fine-tune toward enemy cluster and search.
            self._nav_blind_since = None
            self._nav_anchor_pos = None
            self._nav_anchor_at = None
            if (
                minimap is not None
                and minimap.turn_deg is not None
                and abs(minimap.turn_deg) > 35.0
                and callable(drag_fn)
                and now >= self._nav_turn_ready_at
            ):
                self.backend.set_move_key(None)
                drag_fn(_deg_to_drag_dx(minimap.turn_deg * 0.6, 40.0), 0)
                self._nav_turn_ready_at = self.backend.now() + 1.8
            if now >= self._wander_switch_at:
                self._wander_index = (self._wander_index + 1) % len(_WANDER_SEQUENCE)
                self._wander_switch_at = now + _WANDER_SEQUENCE[self._wander_index][1]
            self.backend.set_move_key(_WANDER_SEQUENCE[self._wander_index][0])
            self._report("combat_search")

        if now >= self._next_tab_at:
            self.backend.press("tab")
            self._next_tab_at = self.backend.now() + self.settings.tab_interval

    def run(self) -> bool:
        """Run the Passion Battlefield state machine until target_matches or stop."""
        self.completed_matches = 0
        self._in_match = False
        self._entered_battle = False
        self._was_lobby_matching = False
        self._requeue_lobby_confirm_since = None
        self._requeue_lobby_count = 0
        self._last_status = None
        self._ai_attempts = 0
        try:
            while True:
                self._check()
                obs = self.backend.observe()
                self._check()
                now = self.backend.now()

                if obs.page == "battle_active":
                    self._entered_battle = True
                    if self._match_started_at is not None and (now - self._match_started_at) >= self.settings.battle_timeout:
                        raise BattlefieldError("battle_timeout", "单场战斗等待超时")
                    self._handle_combat(obs, now)
                    self.backend.sleep(self.settings.poll_interval)
                    continue

                # Any non-combat page immediately releases movement & held attack keys.
                self._reset_combat_controls()
                if obs.page != "battle_active":
                    self._reset_navigation_state()

                if obs.page in {"match_finish", "post_match_summary", "post_match_matching"}:
                    self._unknown_since = None
                    self._countdown_since = None
                    self._entered_battle = False
                    if self._in_match:
                        self.completed_matches += 1
                        self._in_match = False
                        self._match_started_at = None
                        self._ai_attempts = 0
                        self._post_match_since = now
                        self._report("match_completed")
                        if self.settings.target_matches > 0 and self.completed_matches >= self.settings.target_matches:
                            return True
                    elif self._post_match_since is None:
                        self._post_match_since = now

                    if obs.page == "post_match_matching":
                        self._report("post_match_matching")
                        if self._queue_since is None:
                            self._queue_since = now
                        elif (now - self._queue_since) >= self.settings.match_timeout:
                            raise BattlefieldError("match_timeout", "结算后排队等待超时")
                    elif obs.page == "match_finish":
                        self._report("match_finish")
                        if (now - self._post_match_since) >= self.settings.post_match_timeout:
                            raise BattlefieldError("post_match_timeout", "结算页长时间未跳转")
                    else:
                        self._report("post_match_summary")
                        if (now - self._post_match_since) >= self.settings.post_match_timeout:
                            raise BattlefieldError("post_match_timeout", "战绩页未出现匹配中状态")
                    self.backend.sleep(self.settings.poll_interval)
                    continue

                self._post_match_since = None

                if obs.page == "revive_invite":
                    self._unknown_since = None
                    self._entered_battle = True
                    self._report("revive_invite")
                    accept = obs.targets.get("accept")
                    if accept is not None and self._throttle_action("revive_invite", now, 0.8):
                        self.backend.click(accept)
                        self._mark_action("revive_invite")
                    self.backend.sleep(self.settings.poll_interval)
                    continue

                if obs.page == "downed":
                    self._unknown_since = None
                    self._entered_battle = True
                    self._report("downed")
                    ground = obs.targets.get("revive_ground")
                    if ground is not None and self._throttle_action("downed", now, 1.0):
                        self.backend.click(ground)
                        self._mark_action("downed")
                    self.backend.sleep(self.settings.poll_interval)
                    continue

                if obs.page == "reviving":
                    self._unknown_since = None
                    self._entered_battle = True
                    self._report("reviving")
                    if self.settings.revive_settle_seconds > 0:
                        self.backend.sleep(min(self.settings.poll_interval, self.settings.revive_settle_seconds))
                    else:
                        self.backend.sleep(self.settings.poll_interval)
                    continue

                if obs.page == "battle_countdown":
                    self._unknown_since = None
                    self._queue_since = None
                    self._entered_battle = True
                    self._was_lobby_matching = False
                    self._requeue_lobby_confirm_since = None
                    self._requeue_lobby_count = 0
                    if self._countdown_since is None:
                        self._countdown_since = now
                        self._countdown_aligned = False
                        self._countdown_turn_ready_at = now + 0.4
                    elif (now - self._countdown_since) >= self.settings.countdown_timeout:
                        raise BattlefieldError("countdown_timeout", "开战倒计时等待超时")
                    drag_fn = getattr(self.backend, "drag_camera", None)
                    if not self._countdown_aligned and callable(drag_fn) and now >= self._countdown_turn_ready_at:
                        barrier_offset = getattr(obs, "barrier_offset", None)
                        if barrier_offset is not None:
                            if abs(barrier_offset) <= _BARRIER_CENTER_DEADZONE:
                                self._countdown_aligned = True
                            else:
                                turn_deg = max(-45.0, min(45.0, barrier_offset * 48.0))
                                drag_fn(_deg_to_drag_dx(turn_deg, 45.0), 0)
                                self._countdown_turn_ready_at = self.backend.now() + 0.85
                        else:
                            # Keep rotating in countdown until the fiery barrier wall is found.
                            drag_fn(_deg_to_drag_dx(45.0, 45.0), 0)
                            self._countdown_turn_ready_at = self.backend.now() + 1.0
                    self._report("battle_countdown")
                    self.backend.sleep(self.settings.poll_interval)
                    continue

                self._countdown_since = None

                if obs.page == "match_ready":
                    self._unknown_since = None
                    self._queue_since = None
                    self._was_lobby_matching = False
                    self._requeue_lobby_confirm_since = None
                    self._requeue_lobby_count = 0
                    self._report("match_ready")
                    if self._throttle_action("match_ready", now, 1.0):
                        self.backend.press("space")
                        self._mark_action("match_ready")
                    self.backend.sleep(self.settings.poll_interval)
                    continue

                if obs.page == "ready_accepted":
                    self._unknown_since = None
                    self._was_lobby_matching = False
                    self._requeue_lobby_confirm_since = None
                    self._requeue_lobby_count = 0
                    self._report("ready_accepted")
                    self.backend.sleep(self.settings.poll_interval)
                    continue

                if obs.page == "lobby_matching":
                    self._unknown_since = None
                    self._was_lobby_matching = True
                    self._requeue_lobby_confirm_since = None
                    self._requeue_lobby_count = 0
                    if self._queue_since is None:
                        self._queue_since = now
                    elif (now - self._queue_since) >= self.settings.match_timeout:
                        raise BattlefieldError("match_timeout", "激情战场匹配超时")
                    self._report("lobby_matching")
                    self.backend.sleep(self.settings.poll_interval)
                    continue

                self._queue_since = None

                if obs.page in {"main", "main_menu", "arena_select", "match_lobby"}:
                    self._unknown_since = None
                    if self._entered_battle:
                        # Already inside a match: never reopen menus or re-queue match.
                        if obs.page in {"main_menu", "arena_select", "match_lobby"} and self._throttle_action("battle_menu_close", now, 1.2):
                            self.backend.press("esc")
                            self._mark_action("battle_menu_close")
                        self.backend.sleep(self.settings.poll_interval)
                        continue
                    if obs.page != "match_lobby":
                        self._was_lobby_matching = False
                        self._requeue_lobby_confirm_since = None
                        self._requeue_lobby_count = 0
                    self._report(obs.page)
                    cooldown = 2.5 if obs.page == "match_lobby" else 1.0
                    can_click_lobby = True
                    if obs.page == "match_lobby" and self._was_lobby_matching:
                        # Require 3 consecutive unqueued frames AND >=2.0s before clicking Match again,
                        # preventing transient glow frames from cancelling an active queue.
                        self._requeue_lobby_count += 1
                        if self._requeue_lobby_confirm_since is None:
                            self._requeue_lobby_confirm_since = now
                        can_click_lobby = (
                            self._requeue_lobby_count >= 3
                            and (now - self._requeue_lobby_confirm_since) >= 2.0
                        )
                    if can_click_lobby and self._throttle_action(obs.page, now, cooldown):
                        if obs.page == "main":
                            self.backend.press("esc")
                            self._mark_action("main")
                        elif obs.page == "main_menu" and "arena" in obs.targets:
                            self.backend.click(obs.targets["arena"])
                            self._mark_action("main_menu")
                        elif obs.page == "arena_select" and "passion" in obs.targets:
                            self.backend.click(obs.targets["passion"])
                            self._mark_action("arena_select")
                        elif obs.page == "match_lobby" and "match" in obs.targets:
                            self._was_lobby_matching = False
                            self._requeue_lobby_confirm_since = None
                            self._requeue_lobby_count = 0
                            self.backend.click(obs.targets["match"])
                            self._mark_action("match_lobby")
                    self.backend.sleep(self.settings.poll_interval)
                    continue

                # Unknown or transient loading/obstruction screen.
                if self._unknown_since is None:
                    self._unknown_since = now
                self._report("unknown")
                if (now - self._unknown_since) >= min(6.0, self.settings.state_timeout * 0.4):
                    if self._ai_attempts < 3 and self.backend.try_ai_recover(
                        "逆水寒主界面、竞技匹配界面或激情战场战斗/结算界面，无突发弹窗或无关页面遮挡",
                        "激情战场流程停留在未识别画面",
                    ):
                        self._ai_attempts += 1
                        self._unknown_since = self.backend.now()
                        continue
                if (now - self._unknown_since) >= self.settings.state_timeout:
                    raise BattlefieldError("state_timeout", "激情战场状态识别超时，未能回到可继续画面")
                self.backend.sleep(self.settings.poll_interval)
        except _Stopped:
            return False
        finally:
            self._reset_combat_controls()


__all__ = [
    "BattlefieldBackend",
    "BattlefieldError",
    "BattlefieldFlow",
    "BattlefieldSettings",
]
