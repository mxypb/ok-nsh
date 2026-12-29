"""Unified L0/L1/L2 smart fault recovery manager."""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
import threading
from typing import Any, Callable

from ok.util.logger import Logger
from src.security import unprotect_secret

from .ai_healer import AiFaultHealer, AiRecoveryResult
from .focus_guard import FocusGuard, InterruptionKind
from .options import (
    DEFAULT_AI_RECOVERY_CONFIG,
    KEY_AI_API_KEY,
    KEY_AI_API_URL,
    KEY_AI_ENABLED,
    KEY_AI_MAX_INTERVENTIONS,
    KEY_AI_MAX_STEPS,
    KEY_AI_MODEL,
    KEY_AI_PROTOCOL,
    KEY_AI_TIMEOUT_SEC,
    KEY_AUTO_REFOCUS,
    KEY_HUMAN_IDLE_RESUME_SEC,
    KEY_HUMAN_WINDOW_SEC,
    PROTOCOL_AUTO,
    get_ai_recovery_config,
)

logger = Logger.get_logger(__name__)


def _safe_float(value: Any, default: float, *, minimum: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, parsed)


def _safe_int(value: Any, default: int, *, minimum: int = 0) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, parsed)


def _is_cancelled(check_cancelled: Callable[[], Any] | None) -> bool:
    if check_cancelled is None:
        return False
    return bool(check_cancelled())


@dataclass
class RecoveryOutcome:
    """Result returned by SmartRecoveryManager for both focus and obstruction recovery."""

    recovered: bool
    kind: InterruptionKind
    tier: str
    reason: str = ""
    manual: bool = False
    ai_result: AiRecoveryResult | None = None


class SmartRecoveryManager:
    """Coordinate L0 human-intent wait, L1 non-human refocus, and L2 multimodal AI healing."""

    def __init__(
        self,
        *,
        config_getter: Callable[[], dict[str, Any] | None] = get_ai_recovery_config,
        focus_guard: FocusGuard | None = None,
        healer_factory: Callable[[dict[str, Any]], AiFaultHealer] | None = None,
        event_logger: Callable[[str, dict[str, Any]], Any] | None = None,
    ):
        self._config_getter = config_getter
        self.focus_guard = focus_guard or FocusGuard()
        self._healer_factory = healer_factory
        self._event_logger = event_logger
        self._lock = threading.Lock()
        self._ai_interventions = 0

    @property
    def ai_interventions(self) -> int:
        with self._lock:
            return self._ai_interventions

    def reset_intervention_count(self) -> None:
        with self._lock:
            self._ai_interventions = 0

    def record_automation_input(self) -> None:
        """Forward script input mark to FocusGuard."""
        self.focus_guard.record_automation_input()

    def _emit_event(self, event_name: str, **details: Any) -> None:
        if self._event_logger is not None:
            try:
                self._event_logger(event_name, details)
            except Exception:
                pass

    def _current_config(self) -> dict[str, Any]:
        merged = dict(DEFAULT_AI_RECOVERY_CONFIG)
        try:
            raw = self._config_getter()
            if isinstance(raw, dict):
                merged.update(raw)
        except Exception:
            pass
        return merged

    def _build_healer(self, cfg: dict[str, Any]) -> AiFaultHealer:
        decrypted_key = unprotect_secret(cfg.get(KEY_AI_API_KEY, ""))
        if self._healer_factory is not None:
            resolved_cfg = dict(cfg)
            resolved_cfg[KEY_AI_API_KEY] = decrypted_key
            return self._healer_factory(resolved_cfg)
        return AiFaultHealer(
            api_url=str(cfg.get(KEY_AI_API_URL, "") or ""),
            api_key=decrypted_key,
            model=str(cfg.get(KEY_AI_MODEL, "") or ""),
            protocol=str(cfg.get(KEY_AI_PROTOCOL, PROTOCOL_AUTO) or PROTOCOL_AUTO),
            max_steps=_safe_int(cfg.get(KEY_AI_MAX_STEPS), 5, minimum=1),
            timeout_sec=_safe_float(cfg.get(KEY_AI_TIMEOUT_SEC), 20.0, minimum=1.0),
        )

    def _attempt_refocus(
        self,
        *,
        is_focused: Callable[[], bool],
        refocus_game: Callable[[], Any],
        check_cancelled: Callable[[], Any],
        wait_fn: Callable[[float], Any],
        retries: int,
        settle_sec: float,
        human_window: float,
        respect_human_preempt: bool,
    ) -> tuple[bool, bool]:
        """Try to refocus the game window. Returns (focused, preempted_by_human)."""
        attempts = max(1, int(retries))
        for attempt in range(attempts):
            if _is_cancelled(check_cancelled):
                return False, False
            if respect_human_preempt and self.focus_guard.is_recent_human_input(human_window):
                return False, True
            if bool(is_focused()):
                return True, False
            refocus_game()
            if bool(is_focused()):
                return True, False
            if settle_sec > 0.0:
                wait_fn(settle_sec)
            if _is_cancelled(check_cancelled):
                return False, False
            if bool(is_focused()):
                return True, False
        return bool(is_focused()), False

    def recover_focus(
        self,
        *,
        task_name: str,
        is_focused: Callable[[], bool],
        refocus_game: Callable[[], Any],
        check_cancelled: Callable[[], Any],
        wait_fn: Callable[[float], Any],
        is_manual_stop: bool = False,
        release_inputs: Callable[[], Any] | None = None,
        expected_state: str = "",
        capture_frame: Callable[[], Any] | None = None,
        execute_click: Callable[[float, float], Any] | None = None,
        execute_key: Callable[[str], Any] | None = None,
        verify_resumable: Callable[[Any], bool] | None = None,
        recent_events: list[str] | None = None,
        run_dir: str | Path | None = None,
        allow_ai_fallback: bool = False,
        refocus_retries: int = 3,
        refocus_settle_sec: float = 0.5,
        max_human_wait_sec: float | None = None,
    ) -> RecoveryOutcome:
        """Handle game focus loss across L0 (human idle wait), L1 (auto refocus), and optional L2 AI."""
        if is_manual_stop or _is_cancelled(check_cancelled):
            if release_inputs is not None:
                release_inputs()
            return RecoveryOutcome(
                recovered=False,
                kind=InterruptionKind.MANUAL_STOP,
                tier="L0_manual_stop",
                reason="检测到人工手动停止",
                manual=True,
            )

        if bool(is_focused()):
            return RecoveryOutcome(
                recovered=True,
                kind=InterruptionKind.GAME_OBSTRUCTION,
                tier="none",
                reason="游戏窗口已在前台",
            )

        if release_inputs is not None:
            release_inputs()

        cfg = self._current_config()
        auto_refocus = bool(cfg.get(KEY_AUTO_REFOCUS, True))
        human_window = _safe_float(cfg.get(KEY_HUMAN_WINDOW_SEC), 3.0, minimum=0.0)
        human_idle_resume = _safe_float(cfg.get(KEY_HUMAN_IDLE_RESUME_SEC), 15.0, minimum=0.0)

        kind = self.focus_guard.classify_interruption(
            is_manual_stop=False,
            is_focused=False,
            recent_human_window=human_window,
        )

        if kind == InterruptionKind.MANUAL_FOCUS_SWITCH:
            self._emit_event(
                "l0_manual_focus_switch",
                task_name=task_name,
                idle_target_sec=human_idle_resume,
            )
            if not auto_refocus:
                return RecoveryOutcome(
                    recovered=False,
                    kind=kind,
                    tier="L0_manual_switch",
                    reason="检测到人工主动切窗，且未启用自动切回",
                    manual=True,
                )

            resumed = self.focus_guard.wait_for_human_idle(
                idle_target_sec=human_idle_resume,
                check_cancelled=check_cancelled,
                wait_fn=wait_fn,
                is_game_focused=is_focused,
                max_wait_sec=max_human_wait_sec,
            )
            if not resumed:
                return RecoveryOutcome(
                    recovered=False,
                    kind=kind,
                    tier="L0_cancelled",
                    reason="人工切窗等待空闲期间任务已停止或超时",
                    manual=True,
                )

            if bool(is_focused()):
                self._emit_event("l0_human_refocused", task_name=task_name)
                return RecoveryOutcome(
                    recovered=True,
                    kind=kind,
                    tier="L0_human_refocused",
                    reason="用户已手动切回游戏窗口",
                    manual=False,
                )

            focused, preempted = self._attempt_refocus(
                is_focused=is_focused,
                refocus_game=refocus_game,
                check_cancelled=check_cancelled,
                wait_fn=wait_fn,
                retries=refocus_retries,
                settle_sec=refocus_settle_sec,
                human_window=human_window,
                respect_human_preempt=True,
            )
            if preempted:
                return RecoveryOutcome(
                    recovered=False,
                    kind=InterruptionKind.MANUAL_FOCUS_SWITCH,
                    tier="L0_human_preempt",
                    reason="切回游戏瞬间检测到人工新操作，已放弃抢焦",
                    manual=True,
                )
            if focused:
                self._emit_event(
                    "l0_human_idle_resumed",
                    task_name=task_name,
                    idle_target_sec=human_idle_resume,
                )
                return RecoveryOutcome(
                    recovered=True,
                    kind=kind,
                    tier="L0_human_idle_resume",
                    reason=f"用户连续空闲 {human_idle_resume:g} 秒后已自动切回游戏",
                    manual=False,
                )

            if (
                allow_ai_fallback
                and capture_frame is not None
                and execute_click is not None
                and execute_key is not None
                and verify_resumable is not None
            ):
                return self.recover_obstruction(
                    task_name=task_name,
                    expected_state=expected_state or "游戏窗口回到前台且可继续原任务",
                    capture_frame=capture_frame,
                    execute_click=execute_click,
                    execute_key=execute_key,
                    refocus_game=refocus_game,
                    verify_resumable=verify_resumable,
                    check_cancelled=check_cancelled,
                    wait_fn=wait_fn,
                    release_inputs=None,
                    recent_events=recent_events,
                    run_dir=run_dir,
                    force_consult_first=True,
                )

            return RecoveryOutcome(
                recovered=False,
                kind=kind,
                tier="L0_refocus_failed",
                reason="用户空闲后尝试切回游戏窗口失败",
                manual=False,
            )

        # L1: Non-human system focus loss
        if not auto_refocus:
            return RecoveryOutcome(
                recovered=False,
                kind=InterruptionKind.SYSTEM_FOCUS_LOSS,
                tier="L1_disabled",
                reason="检测到非人工失焦，但已关闭自动切回",
                manual=False,
            )

        self._emit_event("l1_refocus_start", task_name=task_name)
        focused, preempted = self._attempt_refocus(
            is_focused=is_focused,
            refocus_game=refocus_game,
            check_cancelled=check_cancelled,
            wait_fn=wait_fn,
            retries=refocus_retries,
            settle_sec=refocus_settle_sec,
            human_window=human_window,
            respect_human_preempt=True,
        )
        if preempted:
            return RecoveryOutcome(
                recovered=False,
                kind=InterruptionKind.MANUAL_FOCUS_SWITCH,
                tier="L0_human_preempt",
                reason="L1 切回期间检测到人工键鼠操作，已让出焦点",
                manual=True,
            )
        if focused:
            self._emit_event("l1_refocus_recovered", task_name=task_name)
            return RecoveryOutcome(
                recovered=True,
                kind=InterruptionKind.SYSTEM_FOCUS_LOSS,
                tier="L1_refocus",
                reason="非人工失焦已自动切回游戏窗口",
                manual=False,
            )

        if (
            allow_ai_fallback
            and capture_frame is not None
            and execute_click is not None
            and execute_key is not None
            and verify_resumable is not None
        ):
            return self.recover_obstruction(
                task_name=task_name,
                expected_state=expected_state or "游戏窗口回到前台且可继续原任务",
                capture_frame=capture_frame,
                execute_click=execute_click,
                execute_key=execute_key,
                refocus_game=refocus_game,
                verify_resumable=verify_resumable,
                check_cancelled=check_cancelled,
                wait_fn=wait_fn,
                release_inputs=None,
                recent_events=recent_events,
                run_dir=run_dir,
            )

        return RecoveryOutcome(
            recovered=False,
            kind=InterruptionKind.SYSTEM_FOCUS_LOSS,
            tier="L1_failed",
            reason="非人工失焦重试切回游戏失败",
            manual=False,
        )

    def recover_obstruction(
        self,
        *,
        task_name: str,
        expected_state: str,
        capture_frame: Callable[[], Any],
        execute_click: Callable[[float, float], Any],
        execute_key: Callable[[str], Any],
        refocus_game: Callable[[], Any],
        verify_resumable: Callable[[Any], bool],
        check_cancelled: Callable[[], Any],
        wait_fn: Callable[[float], Any] | None = None,
        release_inputs: Callable[[], Any] | None = None,
        recent_events: list[str] | None = None,
        run_dir: str | Path | None = None,
        is_manual_stop: bool = False,
        force_consult_first: bool = False,
    ) -> RecoveryOutcome:
        """Handle unknown in-game popups or screen obstructions via bounded L2 multimodal AI."""
        if release_inputs is not None:
            release_inputs()

        if is_manual_stop or _is_cancelled(check_cancelled):
            return RecoveryOutcome(
                recovered=False,
                kind=InterruptionKind.MANUAL_STOP,
                tier="L0_manual_stop",
                reason="检测到人工手动停止",
                manual=True,
            )

        cfg = self._current_config()
        if not bool(cfg.get(KEY_AI_ENABLED, False)):
            return RecoveryOutcome(
                recovered=False,
                kind=InterruptionKind.GAME_OBSTRUCTION,
                tier="L2_disabled",
                reason="未启用 AI 视觉故障接管",
                manual=False,
            )

        human_window = _safe_float(cfg.get(KEY_HUMAN_WINDOW_SEC), 3.0, minimum=0.0)
        if self.focus_guard.is_recent_human_input(human_window):
            return RecoveryOutcome(
                recovered=False,
                kind=InterruptionKind.MANUAL_FOCUS_SWITCH,
                tier="L0_human_preempt",
                reason="检测到人工键鼠输入，取消 AI 接管",
                manual=True,
            )

        max_interventions = _safe_int(cfg.get(KEY_AI_MAX_INTERVENTIONS), 3, minimum=1)
        api_url = str(cfg.get(KEY_AI_API_URL, "") or "").strip()
        model = str(cfg.get(KEY_AI_MODEL, "") or "").strip()
        if self._healer_factory is None and (not api_url or not model):
            return RecoveryOutcome(
                recovered=False,
                kind=InterruptionKind.GAME_OBSTRUCTION,
                tier="L2_misconfigured",
                reason="已启用 AI 视觉接管，但 API 地址或模型名称为空",
                manual=False,
            )

        with self._lock:
            if self._ai_interventions >= max_interventions:
                return RecoveryOutcome(
                    recovered=False,
                    kind=InterruptionKind.GAME_OBSTRUCTION,
                    tier="L2_limit_reached",
                    reason=f"单次任务 AI 介入次数已达上限（{max_interventions} 次）",
                    manual=False,
                )

        ai_started = False
        intervention_index = 0

        def _mark_ai_started() -> None:
            nonlocal ai_started, intervention_index
            if ai_started:
                return
            with self._lock:
                self._ai_interventions += 1
                intervention_index = self._ai_interventions
            ai_started = True
            self._emit_event(
                "l2_ai_start",
                task_name=task_name,
                intervention=intervention_index,
                limit=max_interventions,
            )

        healer = self._build_healer(cfg)
        heal_kwargs: dict[str, Any] = {
            "task_name": task_name,
            "expected_state": expected_state,
            "capture_frame": capture_frame,
            "execute_click": execute_click,
            "execute_key": execute_key,
            "refocus_game": refocus_game,
            "verify_resumable": verify_resumable,
            "check_cancelled": check_cancelled,
            "recent_events": recent_events,
            "run_dir": run_dir,
            "wait_fn": wait_fn,
            "is_human_intervening": lambda: self.focus_guard.is_recent_human_input(human_window),
            "on_automation_input": self.focus_guard.record_automation_input,
        }
        try:
            sig = inspect.signature(healer.heal)
            accepts_on_ai_start = "on_ai_start" in sig.parameters or any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_on_ai_start = False
        if accepts_on_ai_start:
            heal_kwargs["on_ai_start"] = _mark_ai_started
        try:
            sig = inspect.signature(healer.heal)
            accepts_force_consult = "force_consult_first" in sig.parameters or any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_force_consult = False
        if accepts_force_consult:
            heal_kwargs["force_consult_first"] = bool(force_consult_first)

        ai_result = healer.heal(**heal_kwargs)

        actually_invoked = (
            ai_started
            or int(getattr(ai_result, "model_calls", 0) or 0) > 0
            or int(getattr(ai_result, "steps_taken", 0) or 0) > 0
            or bool(getattr(ai_result, "actions", None))
        )
        if not actually_invoked:
            if ai_result.recovered:
                return RecoveryOutcome(
                    recovered=True,
                    kind=InterruptionKind.GAME_OBSTRUCTION,
                    tier="L2_already_resumable",
                    reason=ai_result.reason or "当前画面已满足原任务恢复条件，无需 AI 介入",
                    manual=False,
                    ai_result=ai_result,
                )
            if ai_result.aborted_reason == "cancelled":
                return RecoveryOutcome(
                    recovered=False,
                    kind=InterruptionKind.MANUAL_STOP,
                    tier="L0_manual_stop",
                    reason=ai_result.reason or "任务已取消，终止 AI 故障恢复",
                    manual=True,
                    ai_result=ai_result,
                )
            if ai_result.aborted_reason == "human_input_detected":
                return RecoveryOutcome(
                    recovered=False,
                    kind=InterruptionKind.MANUAL_FOCUS_SWITCH,
                    tier="L0_human_preempt",
                    reason=ai_result.reason or "检测到人工键鼠介入，终止 AI 故障恢复",
                    manual=True,
                    ai_result=ai_result,
                )
            if ai_result.aborted_reason == "misconfigured":
                return RecoveryOutcome(
                    recovered=False,
                    kind=InterruptionKind.GAME_OBSTRUCTION,
                    tier="L2_misconfigured",
                    reason=ai_result.reason or "AI API 地址或模型名称未配置",
                    manual=False,
                    ai_result=ai_result,
                )
            return RecoveryOutcome(
                recovered=False,
                kind=InterruptionKind.GAME_OBSTRUCTION,
                tier="L2_skipped",
                reason=ai_result.reason or "未触发 AI 模型调用",
                manual=False,
                ai_result=ai_result,
            )

        if not ai_started:
            _mark_ai_started()

        self._emit_event(
            "l2_ai_finish",
            task_name=task_name,
            intervention=intervention_index,
            recovered=ai_result.recovered,
            steps_taken=ai_result.steps_taken,
            aborted_reason=ai_result.aborted_reason,
            protocol=ai_result.protocol_used,
        )

        is_manual_abort = ai_result.aborted_reason in ("cancelled", "human_input_detected")
        outcome_kind = (
            InterruptionKind.MANUAL_STOP
            if ai_result.aborted_reason == "cancelled"
            else (
                InterruptionKind.MANUAL_FOCUS_SWITCH
                if ai_result.aborted_reason == "human_input_detected"
                else InterruptionKind.GAME_OBSTRUCTION
            )
        )
        return RecoveryOutcome(
            recovered=ai_result.recovered,
            kind=outcome_kind,
            tier="L2_ai",
            reason=ai_result.reason,
            manual=is_manual_abort,
            ai_result=ai_result,
        )
