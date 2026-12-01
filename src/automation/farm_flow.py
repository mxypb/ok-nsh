"""State-machine core for the repeatable dungeon farming flow.

The module deliberately knows nothing about screenshots, OCR, OpenCV, or the
input implementation.  An adapter translates those concerns into signals and
targets exposed through :class:`Backend`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Protocol

from .auto_attack import (
    AutoAttackNotStarted,
    AutoAttackSettings,
    execute_auto_attack,
    hold_auto_attack,
)


@dataclass(frozen=True, slots=True)
class Target:
    x: int
    y: int
    width: int
    height: int
    confidence: float = 1.0
    text: str = ""


@dataclass(frozen=True, slots=True)
class Observation:
    signals: frozenset[str]
    targets: dict[str, Target]
    boss_health: float | None = None


@dataclass(frozen=True, slots=True)
class FarmSettings:
    repeat_count: int = 2
    state_timeout: float = 60.0
    entry_timeout: float = 180.0
    boss_timeout: float = 1800.0
    settle_min: float = 4.5
    settle_max: float = 5.5
    move_min: float = 3.0
    move_max: float = 5.0
    poll_interval: float = 0.25
    revive_timeout: float = 30.0
    revive_limit: int = 10
    revive_settle_seconds: float = 5.5
    return_to_main_attempts: int = 10
    return_after_complete: bool = False
    attack_key: str = "e"
    attack_seconds: float = 5.0
    combat_check_seconds: float = 10.0

    def __post_init__(self) -> None:
        if type(self.return_after_complete) is not bool:
            raise ValueError("return_after_complete must be boolean")
        import re
        if not isinstance(self.attack_key, str) or not re.fullmatch(r"[a-z0-9]|space|ctrl|shift|alt|f(?:[1-9]|1[0-2])", self.attack_key):
            raise ValueError("自动攻击按键设置必须为有效的单个键位，例如 e、space、f1")
        if not math.isfinite(self.attack_seconds) or self.attack_seconds <= 0:
            raise ValueError("自动攻击长按秒数必须大于 0")
        if type(self.repeat_count) is not int or self.repeat_count < 1:
            raise ValueError("repeat_count must be at least 1")
        if type(self.revive_limit) is not int or self.revive_limit < 1:
            raise ValueError("revive_limit must be at least 1")
        if not math.isfinite(self.revive_settle_seconds) or self.revive_settle_seconds < 0:
            raise ValueError("revive_settle_seconds must not be negative")
        if type(self.return_to_main_attempts) is not int or self.return_to_main_attempts < 1:
            raise ValueError("return_to_main_attempts must be at least 1")
        for name in (
            "state_timeout",
            "entry_timeout",
            "boss_timeout",
            "poll_interval",
            "revive_timeout", "settle_min", "settle_max", "move_min", "move_max",
            "combat_check_seconds",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.settle_min <= 3 or self.settle_max <= 3:
            raise ValueError("settle delay must be greater than 3 seconds")
        if self.settle_min > self.settle_max:
            raise ValueError("settle_min must not exceed settle_max")
        if not (3 <= self.move_min <= self.move_max <= 5):
            raise ValueError("move duration must stay within 3 to 5 seconds")


class Backend(Protocol):
    def observe(self) -> Observation: ...
    def click(self, target: Target) -> None: ...
    def press(self, key: str) -> None: ...
    def hold(self, key: str, seconds: float, *, restart_on_interrupt: bool = False) -> None: ...
    def retry_pending_action(self, attempt: int, delay: float, reason: str) -> None: ...
    def advance_until_damage(self, seconds: float) -> Observation: ...
    def lock_target(self, timeout: float | None) -> Observation: ...
    def sleep(self, seconds: float) -> None: ...
    def now(self) -> float: ...
    def stopped(self) -> bool: ...
    def status(self, label: str, completed: int) -> None: ...


class FarmError(RuntimeError):
    def __init__(self, state: str, description: str) -> None:
        self.state = state
        self.description = description
        super().__init__(f"{state}: {description}")


class _Stopped(Exception):
    pass


class FarmInterrupted(FarmError):
    """Transient capture/focus failure; the current operation can recover."""


class TargetNotVisible(FarmError):
    """A fresh frame temporarily lost a target on the same restart scene."""


class RecoveryExhausted(FarmError):
    pass


class _NavigationRequired(Exception):
    def __init__(self, observation: Observation) -> None:
        self.observation = observation


class FarmFlow:
    def __init__(
        self,
        backend: Backend,
        settings: FarmSettings,
        rng: random.Random | None = None,
    ) -> None:
        self.backend = backend
        self.settings = settings
        self.rng = rng if rng is not None else random.Random()
        self.completed_runs = 0
        self._revives = 0
        self._redirect_seen: frozenset[str] | None = None
        self._redirect_count = 0
        self._redirect_started = 0.0
        self._unknown_started = None
        self._attack_epoch = 0
        self._revival_attacked = False

    def run(self, *, start_in_instance: bool = False) -> bool:
        self.completed_runs = 0
        self._revives = 0
        self._revival_attacked = False
        try:
            self._ensure_running()
            first = self.backend.observe()
            outcome = self._navigate_with_recovery(first)
            while True:
                if outcome == "instance":
                    self._run_instance_with_recovery()
                self._ensure_running()
                self.completed_runs += 1
                self.backend.status("completed", self.completed_runs)
                if self.completed_runs >= self.settings.repeat_count:
                    if self.settings.return_after_complete:
                        self._leave_instance()
                    return True
                outcome = self._restart_entry_with_recovery()
        except _Stopped:
            return False

    def _navigate_with_recovery(self, observation: Observation) -> str:
        current = observation
        for attempt in range(4):
            try:
                return self._navigate_to_instance(current)
            except _NavigationRequired as interruption:
                if attempt >= 3:
                    raise FarmError("page_recovery", "页面恢复超过 3 次，自动化已停止运行")
                current = interruption.observation
        raise AssertionError("unreachable")

    def _navigate_to_instance(self, observation: Observation) -> str:
        """Continue from any recognized workflow page without stray clicks."""
        obs = observation
        if not (obs.signals & self._workflow_signals()):
            self._return_to_main(initial=obs)
            obs = Observation(frozenset({"main"}), {})
        while True:
            if obs.signals & {"revive", "downed", "reviving"}:
                obs = self._revive_observation(obs, "resume_revive")
                continue
            if self._is_finish(obs):
                self.backend.sleep(self.settings.poll_interval)
                verified = self.backend.observe()
                self._ensure_running()
                if self._is_finish(verified):
                    return "finished"
                obs = verified
                continue
            if "instance" in obs.signals:
                self._revives = 0
                self.backend.status("instance", self.completed_runs)
                return "instance"
            if "main" in obs.signals:
                self.backend.press("esc")
                obs = self._wait("menu", self.settings.state_timeout, lambda o: "menu" in o.signals)
                continue
            step = next(((signal, target) for signal, target in (
                ("menu", "dungeon"), ("dungeons", "qiangu"),
                ("detail", "wuling"), ("start_popup", "start"),
                ("restart_confirm", "restart_confirm"), ("ready", "ready"),
            ) if signal in obs.signals and target in obs.targets), None)
            if step is not None:
                signal, target = step
                self.backend.status(signal, self.completed_runs)
                self._click(obs.targets[target])
                next_signals = {
                    "menu": {"dungeons"}, "dungeons": {"detail"},
                    "detail": {"start_popup"}, "start_popup": {"ready"},
                    "restart_confirm": {"ready"},
                    "ready": {"ready_done", "instance"},
                }[signal]
                obs = self._wait(signal, self.settings.entry_timeout,
                                 lambda o: bool(o.signals & next_signals))
                continue
            if "ready_done" in obs.signals:
                obs = self._wait("entering_instance", self.settings.entry_timeout,
                                 lambda o: "instance" in o.signals)
                continue
            # A recognized but incomplete screen is allowed to settle before
            # falling back to the bounded main-screen recovery.
            self._return_to_main(initial=obs)
            obs = Observation(frozenset({"main"}), {})

    @staticmethod
    def _workflow_signals() -> frozenset[str]:
        return frozenset({"main", "menu", "dungeons", "detail", "start_popup",
                          "ready", "ready_done", "instance", "finished",
                          "restart_confirm", "revive", "downed", "reviving"})

    def _return_to_main(self, initial: Observation | None = None) -> None:
        self.backend.status("main", self.completed_runs)
        deadline = self.backend.now() + self.settings.state_timeout
        attempts = 0
        observation = initial
        while True:
            self._ensure_running()
            if self.backend.now() > deadline:
                raise FarmError("main", "timed out while returning to main screen")
            if observation is None:
                observation = self.backend.observe()
            self._ensure_running()
            if "main" in observation.signals:
                return
            if observation.signals & self._workflow_signals():
                raise _NavigationRequired(observation)
            if attempts >= self.settings.return_to_main_attempts:
                raise FarmError("main", "could not return to main screen within Esc attempt limit")
            self.backend.press("esc")
            attempts += 1
            self.backend.sleep(min(0.7, max(0, deadline - self.backend.now())))
            observation = None

    def _run_instance_with_recovery(self) -> None:
        recoveries = 0
        while True:
            try:
                self._run_instance()
                return
            except _NavigationRequired as interruption:
                recoveries += 1
                if recoveries > 3:
                    raise FarmError("page_recovery", "页面恢复超过 3 次，自动化已停止运行")
                outcome = self._navigate_with_recovery(interruption.observation)
                if outcome == "finished":
                    return

    def _restart_entry_with_recovery(self) -> str:
        recoveries = 0
        while True:
            try:
                self._restart_entry()
                return "instance"
            except _NavigationRequired as interruption:
                recoveries += 1
                if recoveries > 3:
                    raise FarmError("page_recovery", "页面恢复超过 3 次，自动化已停止运行")
                outcome = self._navigate_with_recovery(interruption.observation)
                if outcome == "instance":
                    return outcome
                # This may still be the clear already counted by run().  A
                # second count requires an actual instance in between.

    def _restart_entry(self) -> None:
        state = "restart"
        attempts = 0
        retry_at = self.backend.now()
        deadline = retry_at + self.settings.state_timeout
        instance_since = None
        self.backend.status(state, self.completed_runs)
        while True:
            # Expected pages must reach this verifier even if they remain on
            # screen for two seconds; other pages retain stable-page recovery.
            current = self._observe_with_revive(
                state, deadline, expected_redirects=frozenset({"restart_confirm", "ready"}),
            )
            if (current.signals & {"ready", "ready_done"}
                    and not current.signals & {"finished", "restart_confirm"}):
                self._ready_and_enter(current)
                return
            # The already-cleared scene can lose its restart template and look
            # like an instance. Only a verified confirmation step can authorize
            # this shortcut, and a single noisy frame must never count a run.
            if (state == "restart_confirm" and attempts
                    and "instance" in current.signals
                    and not current.signals & {"finished", "restart_confirm"}):
                if instance_since is None:
                    instance_since = self.backend.now()
                elif self.backend.now() - instance_since >= 2.0:
                    self._ready_and_enter(current)
                    return
            else:
                instance_since = None
            if "restart_confirm" in current.signals and state == "restart":
                state = "restart_confirm"
                attempts = 0
                retry_at = self.backend.now()
                deadline = retry_at + self.settings.state_timeout
                self.backend.status(state, self.completed_runs)
            target = "restart" if state == "restart" else "restart_confirm"
            visible = self._is_finish(current) if state == "restart" else "restart_confirm" in current.signals
            if visible and target in current.targets and self.backend.now() >= retry_at:
                if attempts >= 3:
                    raise RecoveryExhausted(state, "已停止运行：重新挑战点击 3 次仍未生效")
                if attempts:
                    self.backend.status(f"重新挑战{'确认' if state == 'restart_confirm' else ''}点击未生效，重试 {attempts + 1}/3", self.completed_runs)
                try:
                    self._click(current.targets[target])
                except TargetNotVisible:
                    # No input was sent. Let the transition loop reacquire the
                    # target within its original timeout without spending a click.
                    retry_at = self.backend.now() + self.settings.poll_interval
                    self._sleep_poll(deadline, state)
                    continue
                attempts += 1
                retry_at = self.backend.now() + 2.0
            # Once confirmation has appeared, ignore transient old finish
            # frames rather than reopening the restart dialog.
            self._sleep_poll(deadline, state)

    def _leave_instance(self) -> None:
        self._wait_and_click("leave", "finished", "leave")
        self._wait_and_click("leave_confirm", "leave_confirm", "leave_confirm")
        self._wait("return_main", self.settings.entry_timeout, lambda o: "main" in o.signals)

    def _ready_and_enter(self, observation: Observation | None = None) -> None:
        obs = observation
        if obs is None or not obs.signals & {"ready_done", "instance"}:
            ready = obs if obs is not None and "ready" in obs.targets else self._wait(
                "ready",
                self.settings.entry_timeout,
                lambda o: "ready" in o.signals and "ready" in o.targets,
            )
            self._click(ready.targets["ready"])
            # A fast transition may skip ready_done completely.
            obs = self._wait(
                "ready_transition",
                self.settings.entry_timeout,
                lambda o: "ready_done" in o.signals or "instance" in o.signals,
            )
        if "instance" not in obs.signals:
            self._wait(
                "entering_instance",
                self.settings.entry_timeout,
                lambda o: "instance" in o.signals,
            )
        # An instance observation is mandatory between two finish counts.
        self._revives = 0
        self._revival_attacked = False
        self.backend.status("instance", self.completed_runs)

    def _run_instance(self) -> None:
        resumed_attack = self._revival_attacked
        self._revival_attacked = False
        self.backend.status("settle", self.completed_runs)
        settle = self.rng.uniform(self.settings.settle_min, self.settings.settle_max)
        deadline = self.backend.now() + settle
        obs = self._monitor_until(
            "settle",
            deadline,
            lambda o: "finished" in o.signals,
        )
        if "finished" not in obs.signals and not (resumed_attack or self._revival_attacked):
            obs = self._start_combat()
        self._revival_attacked = False

        finish_deadline = self.backend.now() + self.settings.boss_timeout
        self.backend.status("boss", self.completed_runs)
        consecutive = 1 if self._is_finish(obs) else 0
        while consecutive < 2:
            current = self._observe_with_revive("boss", finish_deadline)
            consecutive = consecutive + 1 if self._is_finish(current) else 0
            if consecutive < 2:
                self._sleep_poll(finish_deadline, "boss")

    def _start_combat(self) -> Observation:
        while True:
            self._ensure_running()
            self.backend.status("target_lock", self.completed_runs)
            locked = self.backend.lock_target(None)
            if self._is_finish(locked):
                return locked
            if locked.signals & {"revive", "downed", "reviving"}:
                return self._revive_observation(locked, "target_lock")
            if "instance" not in locked.signals:
                raise _NavigationRequired(locked)
            self.backend.status("approach", self.completed_runs)
            reached = self.backend.advance_until_damage(3.0)
            if self._is_finish(reached):
                return reached
            if reached.signals & {"revive", "downed", "reviving"}:
                return self._revive_observation(reached, "approach")
            try:
                return execute_auto_attack(
                    self.backend,
                    self._attack_settings(),
                    observe=lambda deadline: self._observe_with_revive("combat_check", deadline),
                    health=lambda current: current.boss_health,
                    finished=self._is_finish,
                    status=lambda label: self.backend.status(label, self.completed_runs),
                    observation_epoch=lambda: self._attack_epoch,
                )
            except AutoAttackNotStarted as error:
                raise FarmError("combat", "自动攻击后仍未识别到目标血量下降，已停止运行。请检查锁定目标和自动攻击按键设置。") from error
            except FarmError as error:
                if error.state == "combat_check" and error.description == "timed out":
                    raise FarmError("combat", "自动攻击后仍未识别到目标血量下降，已停止运行。请检查锁定目标和自动攻击按键设置。") from error
                raise

    def _attack_settings(self) -> AutoAttackSettings:
        return AutoAttackSettings(
            key=self.settings.attack_key,
            hold_seconds=self.settings.attack_seconds,
            observe_seconds=self.settings.combat_check_seconds,
            poll_interval=self.settings.poll_interval,
        )

    @staticmethod
    def _is_finish(obs: Observation) -> bool:
        return "finished" in obs.signals and "restart" in obs.targets

    def _wait_and_click(self, state: str, signal: str, target: str) -> None:
        obs = self._wait(
            state,
            self.settings.state_timeout,
            lambda o: signal in o.signals and target in o.targets,
        )
        self._click(obs.targets[target])

    def _wait(
        self,
        state: str,
        timeout: float,
        predicate: Callable[[Observation], bool],
    ) -> Observation:
        deadline = self.backend.now() + timeout
        self.backend.status(state, self.completed_runs)
        obs = Observation(frozenset(), {})
        while True:
            try:
                obs = self._observe_with_revive(state, deadline)
            except FarmError as error:
                if error.description == "timed out" and not obs.signals and state not in {"combat_check", "boss", "leave", "leave_confirm", "return_main"}:
                    raise _NavigationRequired(obs) from error
                raise
            if predicate(obs):
                return obs
            if self.backend.now() >= deadline and not obs.signals and state not in {"leave", "leave_confirm", "return_main"}:
                raise _NavigationRequired(obs)
            self._sleep_poll(deadline, state)

    def _monitor_until(
        self,
        state: str,
        deadline: float,
        done: Callable[[Observation], bool],
    ) -> Observation:
        """Observe throughout a fixed delay, returning early for ``done``."""
        last = Observation(frozenset(), {})
        while self.backend.now() < deadline:
            last = self._observe_with_revive(state, deadline + self.settings.state_timeout)
            if done(last):
                return last
            if self.backend.now() < deadline:
                self._sleep_poll(deadline, state)
        # One final observation confirms that movement is still appropriate.
        last = self._observe_with_revive(state, deadline + self.settings.state_timeout)
        if done(last) or "instance" in last.signals:
            return last
        raise _NavigationRequired(last)

    def _observe_with_revive(
        self, state: str, deadline: float, *, expected_redirects: frozenset[str] = frozenset(),
    ) -> Observation:
        self._ensure_running()
        if self.backend.now() > deadline:
            raise FarmError(state, "timed out")
        obs = self.backend.observe()
        self._ensure_running()
        if self.backend.now() > deadline:
            if state not in {"combat_check", "boss", "leave", "leave_confirm", "return_main"} and not obs.signals:
                raise _NavigationRequired(obs)
            raise FarmError(state, "timed out")
        if not obs.signals and state == "boss":
            if self._unknown_started is None:
                self._unknown_started = self.backend.now()
            elif self.backend.now() - self._unknown_started >= self.settings.state_timeout:
                self._unknown_started = None
                raise _NavigationRequired(obs)
        else:
            self._unknown_started = None
        redirect = (obs.signals & {"main", "menu", "dungeons", "detail", "start_popup", "ready", "restart_confirm"}) - expected_redirects
        # Predicates consume the expected state before this point.  Any other
        # recognized workflow page must remain stable for about two seconds;
        # this filters animation frames and transient toolbar misclassification.
        if state not in {"main", "return_main", "leave", "leave_confirm"} and redirect:
            if redirect == self._redirect_seen:
                self._redirect_count += 1
            else:
                self._redirect_seen = redirect
                self._redirect_count = 1
                self._redirect_started = self.backend.now()
            if self._redirect_count >= 2 and self.backend.now() - self._redirect_started >= 2.0:
                self._redirect_seen = None
                self._redirect_count = 0
                raise _NavigationRequired(obs)
        else:
            self._redirect_seen = None
            self._redirect_count = 0
        if not obs.signals & {"revive", "downed", "reviving"}:
            return obs
        return self._revive_observation(obs, state)

    def _revive_observation(self, obs: Observation, state: str) -> Observation:
        while obs.signals & {"revive", "downed", "reviving"}:
            if self._revives >= self.settings.revive_limit:
                raise FarmError(state, "revive limit exceeded")
            self._revives += 1
            self.backend.status("revive_wait", self.completed_runs)
            revive_deadline = self.backend.now() + self.settings.revive_timeout
            clicked_key = None
            retry_delay = self.rng.uniform(2.0, 3.0)
            retries = 0
            alive_started = None
            resume_not_before = self.backend.now() + self.settings.revive_settle_seconds if "reviving" in obs.signals else None
            while True:
                self._ensure_running()
                if self.backend.now() > revive_deadline:
                    raise FarmError("revive", "等待角色复活及再起保护结束超时，已停止运行")
                if self._is_finish(obs):
                    return obs
                if obs.signals & {"revive", "downed", "reviving"}:
                    alive_started = None
                    key = "revive" if "revive" in obs.signals else "revive_ground" if "downed" in obs.signals else None
                    target = obs.targets.get(key)
                    if target is not None:
                        if clicked_key != key:
                            self._click(target)
                            clicked_key = key
                            if key == "revive":
                                resume_not_before = self.backend.now() + self.settings.revive_settle_seconds
                        else:
                            if retries >= 3:
                                raise RecoveryExhausted("revive", "已停止运行：复活点击重试 3 次仍未生效")
                            retries += 1
                            self.backend.retry_pending_action(retries, retry_delay, "复活按钮仍存在，重新确认游戏前台和按钮")
                            # Observe again after waiting/focusing; never click
                            # stale coordinates after a successful transition.
                            fresh = self.backend.observe()
                            if key in fresh.targets and key in {"revive", "revive_ground"}:
                                self._click(fresh.targets[key])
                                if key == "revive":
                                    resume_not_before = self.backend.now() + self.settings.revive_settle_seconds
                                obs = self.backend.observe()
                            else:
                                obs = fresh
                            retry_delay = self.rng.uniform(2.0, 3.0)
                            continue
                elif "instance" in obs.signals:
                    if alive_started is None:
                        alive_started = self.backend.now()
                        if resume_not_before is None:
                            resume_not_before = alive_started + self.settings.revive_settle_seconds
                    if self.backend.now() - alive_started < 1.0 or self.backend.now() < resume_not_before:
                        self._sleep_poll(revive_deadline, state)
                        obs = self.backend.observe()
                        continue
                    self.backend.status("revive_ready", self.completed_runs)
                    hold_auto_attack(self.backend, self._attack_settings(),
                                     status=lambda label: self.backend.status(label, self.completed_runs))
                    self._attack_epoch += 1
                    self._revival_attacked = True
                    self._ensure_running()
                    # A new death during this hold is handled by the bounded
                    # outer loop, never lost or processed recursively.
                    obs = self.backend.observe()
                    self.backend.status("boss", self.completed_runs)
                    break
                elif obs.signals:
                    raise _NavigationRequired(obs)
                else:
                    alive_started = None
                self._sleep_poll(revive_deadline, state)
                obs = self.backend.observe()
        return obs

    def _click(self, target: Target) -> None:
        self._ensure_running()
        self.backend.click(target)

    def _sleep_poll(self, deadline: float, state: str) -> None:
        self._ensure_running()
        remaining = deadline - self.backend.now()
        if remaining <= 0:
            raise FarmError(state, "timed out")
        self.backend.sleep(min(self.settings.poll_interval, remaining))

    def _ensure_running(self) -> None:
        if self.backend.stopped():
            raise _Stopped


__all__ = [
    "Backend",
    "FarmError",
    "FarmFlow",
    "FarmSettings",
    "Observation",
    "Target",
]
