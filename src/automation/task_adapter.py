"""OK-Script adapter for the independent dungeon workflow."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import inspect
import json
from pathlib import Path
import re
import time
import threading
from uuid import uuid4

from ok import BaseTask, Logger
from ok.task.exceptions import TaskDisabledException
from src.notifications import notify_task_event
from src.recovery import SmartRecoveryManager, get_ai_recovery_config
from .farm_flow import FarmError, FarmInterrupted, TargetNotVisible, RecoveryExhausted, FarmFlow, FarmSettings, Observation, Target
from .farm_vision import FarmVision
from .game_focus import activate_game
from .recovery import Recovery
from .native_runtime import save_frame, verify_game_target
from .native_safety import FrameUnavailable, read_native_frame, release_key, release_left_button

logger = Logger.get_logger(__name__)

TEAM_OPTIONS = ("团队1", "团队2")

_FARM_AI_FORBIDDEN_STATES = frozenset({
    "combat",
    "combat_check",
    "input",
    "input_uncertain",
    "recovery",
})

_FARM_STEP_REQUIRED_TARGETS = {
    "menu": "dungeon",
    "dungeons": "qiangu",
    "detail": "wuling",
    "start_popup": "start",
    "ready": "ready",
    "restart": "restart",
    "restart_confirm": "restart_confirm",
    "leave": "leave",
    "leave_confirm": "leave_confirm",
}


def _is_farm_ai_recoverable(error: FarmError) -> bool:
    state = getattr(error, "state", "") or ""
    if not state or state in _FARM_AI_FORBIDDEN_STATES:
        return False
    desc = getattr(error, "description", "") or ""
    if "revive limit exceeded" in desc:
        return False
    return True


def _call_farm_ai_recover(ai_helper, *, expected_state: str, reason: str, error_state: str = ""):
    kwargs = {"expected_state": expected_state, "reason": reason}
    if error_state:
        try:
            sig = inspect.signature(ai_helper)
            if "error_state" in sig.parameters or any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
            ):
                kwargs["error_state"] = error_state
        except (TypeError, ValueError):
            pass
    return ai_helper(**kwargs)


def resolve_team_index(choice) -> int:
    if choice in TEAM_OPTIONS:
        return TEAM_OPTIONS.index(choice)
    raise ValueError(f"团队选择必须为 {' 或 '.join(TEAM_OPTIONS)}")


class NshmFarmTask(BaseTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "千蛊迷阵自动刷副本"
        self.description = "可选团队1或团队2：就位、W 前进并每 0.5 秒 Tab 寻敌、接近、自动攻击、复活和循环，可选完成后返回主界面"
        self.enable_after_start = False
        self.default_config.update({
            "Game Executable Path": "",
            "团队选择": "团队1",
            "Repeat Count": 2,
            "完成后返回主界面": False,
            "自动攻击按键设置": "e",
            "自动攻击长按秒数": 5.0,
            "攻击后判定秒数": 10.0,
            "State Timeout": 60.0,
            "Entry Timeout": 180.0,
            "End Screen Timeout": 1800.0,
            "Entry Settle Min": 4.5,
            "Entry Settle Max": 5.5,
            "Revive Timeout": 30.0,
            "Revive Limit": 10,
            "复活后最短等待秒数": 5.5,
            "Poll Interval": 0.25,
            "OCR Fallback": True,
            "Return To Main Attempts": 10,
            "Auto Focus Game": True,
        })
        self.config_description.update({
            "Game Executable Path": "逆水寒手游桌面版启动器路径",
            "团队选择": "在千蛊迷阵快速定位栏选择目标团队：团队1（左起第1个团队）或团队2（左起第2个团队）",
            "Repeat Count": "总通关场数，2 表示通关两场，只重新开始一次",
            "State Timeout": "菜单和按钮状态等待上限（秒）",
            "Entry Timeout": "等待就位和实际进入副本的上限（秒）",
            "End Screen Timeout": "每场等待通关的上限（秒）",
            "Entry Settle Min": "确认进本后等待下限，必须大于 3 秒",
            "Entry Settle Max": "确认进本后等待上限，默认 5.5 秒",
            "Revive Timeout": "点击复活后等待弹窗消失的上限（秒）",
            "Revive Limit": "每场最多复活次数，超过后停止",
            "复活后最短等待秒数": "确认复活后至少等待此时间，并确认再起保护消失，再恢复自动攻击",
            "Poll Interval": "两次画面识别间隔（秒）",
            "OCR Fallback": "模板匹配失败时在对应区域尝试 OCR",
            "Return To Main Attempts": "识别到流程外页面时按 Esc 返回的最大次数；流程页面直接继续",
            "Auto Focus Game": "自动切回游戏；中断后等待 2–3 秒重试，最多 3 次",
            "完成后返回主界面": "达到总通关场数后，点击退出并确认，验证回到主界面",
            "自动攻击按键设置": "自动攻击按键设置，默认 E；请与游戏内自动攻击快捷键一致",
            "自动攻击长按秒数": "血量下降或 W 按满 3 秒后长按自动攻击键，默认 5 秒",
            "攻击后判定秒数": "松开自动攻击键后连续观察血量，默认 10 秒；仍不下降则停止提示",
        })
        self.config_type.update({
            "Game Executable Path": {
                "type": "file_selector", "selector_type": "file",
                "filter": "Executable Files (*.exe)", "dialog_title": "选择逆水寒启动器",
            },
            "团队选择": {"type": "drop_down", "options": list(TEAM_OPTIONS)},
        })
        # Retain old saved values for compatibility, but hide unused options.
        for key in ("Restart Delay", "Long Wait Replace Threshold", "Template Threshold",
                    "Screen Template Threshold", "Reference Template Height",
                    "Move To Center Duration", "Camera Sweep Count", "Camera Sweep Duration",
                    "Death Retry Count", "Move Duration Min", "Move Duration Max"):
            self.config_type[key] = {"hidden": True}
        self._vision = None
        self._run_dir = None
        self._last_state = None
        self._last_frame = None
        self._held = False
        self._held_key = "w"
        self._held_interaction = None
        self._last_observation = None
        self._health_probe_pending = False
        self._last_interruption_manual = False
        self._recent_events = []

    @property
    def project_root(self):
        return Path(__file__).resolve().parents[2]

    def _farm_vision_config(self):
        bundled = self.project_root / "assets" / "nshm_features" / "farm_vision.json"
        return bundled if bundled.is_file() else self.project_root / "configs" / "farm_vision.json"

    def _event(self, kind, **details):
        logger.info(f"farm {kind}: {details}")
        recent = getattr(self, "_recent_events", None)
        if isinstance(recent, list):
            recent.append(f"{kind}: {details}"[:160])
            if len(recent) > 20:
                del recent[:-20]
        if self._run_dir is not None:
            with (self._run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"time": datetime.now().isoformat(), "event": kind, **details}, ensure_ascii=False) + "\n")

    def _is_manual_stop(self, error=None) -> bool:
        if getattr(self, "_last_interruption_manual", False):
            return True
        if isinstance(error, TaskDisabledException):
            return True
        exit_fn = getattr(self, "exit_is_set", None)
        if callable(exit_fn) and exit_fn():
            return True
        if not getattr(self, "enabled", True) or getattr(self, "paused", False):
            return True
        executor = getattr(self, "executor", None)
        if executor is not None and getattr(executor, "paused", False):
            return True
        if isinstance(error, FarmError) and error.state == "input":
            desc = getattr(error, "description", "") or ""
            if any(token in desc for token in ("任务已停止", "任务已暂停", "人工")):
                return True
        return False

    def _save_frame(self, label):
        save_frame(self, label)

    def run(self, resume_instance=False):
        self._run_dir = self.project_root / "runs" / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
        self._run_dir.mkdir(parents=True, exist_ok=False)
        self._last_state = None
        self._last_frame = None
        self._last_interruption_manual = False
        self._recent_events = []
        self._event("start", version="0.2.0", config=dict(self.config))
        total_completed = 0
        target_runs = self.config.get("Repeat Count", 2)
        try:
            self._release_w()
            backend = OkFarmBackend(self)
            backend.recovery.execute(self._activate_game)
            settings = FarmSettings(
                repeat_count=target_runs,
                state_timeout=float(self.config.get("State Timeout", 60)),
                entry_timeout=float(self.config.get("Entry Timeout", 180)),
                boss_timeout=float(self.config.get("End Screen Timeout", 1800)),
                settle_min=float(self.config.get("Entry Settle Min", 4.5)),
                settle_max=float(self.config.get("Entry Settle Max", 5.5)),
                revive_timeout=float(self.config.get("Revive Timeout", 30)),
                revive_limit=self.config.get("Revive Limit", 10),
                revive_settle_seconds=float(self.config.get("复活后最短等待秒数", 5.5)),
                poll_interval=float(self.config.get("Poll Interval", 0.25)),
                return_to_main_attempts=self.config.get("Return To Main Attempts", 10),
                return_after_complete=self.config.get("完成后返回主界面", False),
                attack_key=str(self.config.get("自动攻击按键设置", "e")).strip().lower(),
                attack_seconds=float(self.config.get("自动攻击长按秒数", 5)),
                combat_check_seconds=float(self.config.get("攻击后判定秒数", 10)),
            )
            team_index = resolve_team_index(self.config.get("团队选择", "团队1"))
            self._vision = FarmVision(
                self.project_root / "assets" / "nshm_features",
                self._farm_vision_config(),
                team_index=team_index,
            )
            current_settings = settings
            current_resume = resume_instance
            consecutive_passive_resumes = 0
            while True:
                backend._completed_offset = total_completed
                flow = FarmFlow(backend, current_settings)
                try:
                    success = flow.run(start_in_instance=current_resume)
                except FarmError as error:
                    total_completed += flow.completed_runs
                    if flow.completed_runs > 0:
                        consecutive_passive_resumes = 0
                    self._release_w()
                    ai_helper = getattr(backend, "try_ai_recover_obstruction", None)
                    if (
                        not self._is_manual_stop(error)
                        and _is_farm_ai_recoverable(error)
                        and callable(ai_helper)
                        and backend._smart_recovery_active()
                    ):
                        expected = (
                            "逆水寒游戏主界面或副本退出确认界面，无未知弹窗遮挡"
                            if error.state in {"leave", "leave_confirm", "return_main"}
                            else "逆水寒千蛊迷阵副本或主界面，无未知弹窗遮挡"
                        )
                        outcome = _call_farm_ai_recover(
                            ai_helper,
                            expected_state=expected,
                            reason=str(error),
                            error_state=error.state,
                        )
                        if outcome is not None and outcome.recovered:
                            if outcome.tier == "L2_ai":
                                consecutive_passive_resumes = 0
                                notify_task_event(
                                    self,
                                    status="AI 自愈恢复",
                                    detail=outcome.reason or "AI 视觉接管已恢复画面，继续当前刷本进度",
                                    title="刷副本 AI 自愈恢复",
                                    progress=f"已完成 {total_completed}/{target_runs} 场",
                                    error=False,
                                    manual_stop=False,
                                )
                            else:
                                consecutive_passive_resumes += 1
                                if consecutive_passive_resumes > 1:
                                    raise
                            remaining = target_runs - total_completed
                            if remaining <= 0:
                                success = True
                                break
                            current_settings = replace(settings, repeat_count=remaining)
                            current_resume = False
                            continue
                        if outcome is not None and outcome.manual:
                            self._last_interruption_manual = True
                    raise
                total_completed += flow.completed_runs
                break
            self._event("complete" if success else "stopped", completed=total_completed)
            if success:
                self._save_frame("complete")
                self.info_set("current state", "已完成")
                notify_task_event(
                    self,
                    status="已完成",
                    detail=f"已通关 {total_completed} 场",
                    title="刷副本完成",
                    progress=f"{total_completed}/{target_runs} 场",
                    error=False,
                    manual_stop=False,
                )
            else:
                notify_task_event(
                    self,
                    status="已手动停止",
                    detail="任务已手动停止",
                    title="刷副本已停止",
                    progress=f"已完成 {total_completed}/{target_runs} 场",
                    error=False,
                    manual_stop=True,
                )
            return success
        except TaskDisabledException:
            self._event("stopped", reason="manual_disabled", completed=total_completed)
            notify_task_event(
                self,
                status="已手动停止",
                detail="任务已手动停止",
                title="刷副本已停止",
                progress=f"已完成 {total_completed}/{target_runs} 场",
                error=False,
                manual_stop=True,
            )
            raise
        except (FarmError, ValueError, OSError) as error:
            manual_stop = self._is_manual_stop(error)
            self._event("error", message=str(error), manual_stop=manual_stop, completed=total_completed)
            self._save_frame("error")
            notify_task_event(
                self,
                status="已手动停止" if manual_stop else "异常中断",
                detail=str(error),
                title="刷副本已停止",
                progress=f"已完成 {total_completed}/{target_runs} 场",
                frame=None if manual_stop else self._last_frame,
                error=not manual_stop,
                manual_stop=manual_stop,
            )
            self.disable()
            self._release_w()
            if not manual_stop and (
                isinstance(error, RecoveryExhausted)
                or (isinstance(error, FarmError) and error.state in {"combat", "page_recovery", "revive"})
            ):
                self._stopped_popup(str(error))
            return False
        finally:
            self._release_w()

    def _activate_game(self):
        verify_game_target(self)
        interaction = self.executor.interaction
        activate = getattr(interaction, "on_run", None)
        if callable(activate):
            self._event("activate_game")
            activate_game(interaction)
        if hasattr(interaction, "clickable"):
            deadline = time.monotonic() + 2.0
            while not interaction.clickable():
                if self.exit_is_set() or time.monotonic() >= deadline:
                    raise FarmInterrupted("input", "未能自动切换到逆水寒手游桌面版")
                time.sleep(0.05)

    def _stopped_popup(self, message):
        import ctypes
        self.info_set("current state", "已停止运行")
        self._event("stopped_popup", message=message)
        # Runs on the task worker; the application UI remains responsive.
        ctypes.windll.user32.MessageBoxW(None, message, "自动化已停止运行", 0x10 | 0x10000)

    def _release_w(self):
        if self._held:
            interaction = getattr(self, "_held_interaction", None) or self.executor.interaction
            key = getattr(self, "_held_key", "w")
            release_key(interaction, key)
            rec = getattr(self, "_smart_recovery", None)
            if rec is not None:
                rec.record_automation_input()
            self._held = False
            self._held_interaction = None
            self._event("release", key=key)


_FARM_RESUMABLE_SIGNALS = frozenset({
    "main", "menu", "dungeons", "detail", "start_popup",
    "ready", "ready_done", "instance", "finished",
    "restart_confirm", "leave_confirm", "revive", "downed", "reviving",
})


class OkFarmBackend:
    def __init__(self, task, *, smart_recovery=None):
        self.task = task
        self._ocr_timings_logged = set()
        self._custom_smart_recovery = smart_recovery is not None
        self.smart_recovery = smart_recovery or SmartRecoveryManager(event_logger=self._smart_recovery_event)
        setattr(self.task, "_smart_recovery", self.smart_recovery)
        self.recovery = Recovery(
            self._recovery_wait,
            self._check_cancelled,
            self._recovery_event,
            self.task._release_w,
            self._restore,
            ai_fallback=self._ai_fallback,
        )
        self._state_before_retry = None
        self._pointer_parked = False
        self._instance_context = False
        self._target_searching = False
        self._frame_ocr_cache = None
        self._completed_offset = 0

    def _smart_recovery_active(self) -> bool:
        return self._custom_smart_recovery or (get_ai_recovery_config() is not None)

    def _smart_recovery_event(self, event_name, details):
        if event_name == "l0_manual_focus_switch":
            idle_sec = details.get("idle_target_sec", 0)
            if idle_sec:
                self.task.info_set("current state", f"检测到人工切窗，空闲 {idle_sec:g} 秒后自动切回")
            else:
                self.task.info_set("current state", "检测到人工切窗，等待手动切回游戏")
        elif event_name == "l2_ai_start":
            self.task.info_set("current state", f"AI 视觉接管恢复中（第 {details.get('intervention', 1)} 次）")
        self.task._event(event_name, **details)

    def _is_cancelled_bool(self) -> bool:
        return self.stopped() or bool(self.task.executor.paused or self.task.paused)

    def _try_activate_game(self):
        try:
            verify_game_target(self.task)
        except Exception:
            return
        interaction = self.task.executor.interaction
        activate_game(interaction)

    def _capture_frame_for_ai(self):
        self._check_cancelled()
        interaction = self.task.executor.interaction
        if callable(getattr(interaction, "clickable", None)) and not interaction.clickable():
            self._try_activate_game()
        try:
            frame = read_native_frame(
                self.task,
                self._check_cancelled,
                self._recovery_wait,
                lambda **details: self.task._event("capture_retry", **details),
                attempts=2,
            )
        except FrameUnavailable:
            return None
        self.task._last_frame = frame.copy()
        return self.task._last_frame

    def _ai_execute_click(self, nx: float, ny: float):
        self._check_cancelled()
        frame = getattr(self.task, "_last_frame", None)
        if frame is None:
            frame = self._capture_frame_for_ai()
        if frame is None:
            raise FarmInterrupted("capture", "AI 点击前无法获取游戏画面")
        height, width = frame.shape[:2]
        x = int(round(nx * width))
        y = int(round(ny * height))
        if not (0 <= x < width and 0 <= y < height):
            raise FarmError("input", "AI 点击坐标超出游戏客户区")
        self.smart_recovery.record_automation_input()
        self.task._event("ai_click", x=x, y=y, nx=round(nx, 4), ny=round(ny, 4))
        interaction = self.task.executor.interaction
        if any(cls.__name__ == "PyDirectInteraction" for cls in type(interaction).__mro__):
            import pydirectinput
            try:
                interaction.mouse_down(x, y, key="left")
                time.sleep(0.12)
            finally:
                pydirectinput.mouseUp(button="left")
                self.smart_recovery.record_automation_input()
        else:
            try:
                self.task.click(x, y)
            finally:
                release_left_button(interaction)
                self.smart_recovery.record_automation_input()

    def _ai_execute_key(self, key: str):
        self._check_cancelled()
        interaction = self.task.executor.interaction
        self.smart_recovery.record_automation_input()
        self.task._event("ai_press", key=key)
        try:
            self.task.send_key(key, down_time=0.12)
        finally:
            release_key(interaction, key)
            self.smart_recovery.record_automation_input()

    def _verify_farm_resumable(self, frame, *, error_state: str = "") -> bool:
        vision = getattr(self.task, "_vision", None)
        if vision is None or frame is None:
            return False
        self.task._last_frame = frame.copy()
        use_ocr = self.task.config.get("OCR Fallback", True) if isinstance(getattr(self.task, "config", None), dict) else False
        obs = vision.observe(self.task._last_frame, self._ocr if use_ocr else None)
        if error_state == "return_main":
            return "main" in obs.signals
        if error_state == "entering_instance" and obs.signals == frozenset({"ready_done"}):
            return False
        required_target = _FARM_STEP_REQUIRED_TARGETS.get(error_state)
        if required_target is not None:
            page_signal = "finished" if error_state == "restart" or error_state == "leave" else error_state
            if obs.signals == frozenset({page_signal}) and required_target not in obs.targets:
                return False
        if error_state == "target_lock" and obs.signals == frozenset({"instance"}) and obs.boss_health is None:
            if use_ocr and callable(getattr(vision, "read_boss_health", None)):
                if vision.read_boss_health(self.task._last_frame, self._ocr) is not None:
                    return True
            return False
        if obs.signals & _FARM_RESUMABLE_SIGNALS:
            return True
        if (self._instance_context or self._target_searching) and use_ocr:
            health = vision.read_boss_health(self.task._last_frame, self._ocr)
            if health is not None:
                return True
        return False

    def try_ai_recover_obstruction(self, *, expected_state: str, reason: str = "", error_state: str = ""):
        if not self._smart_recovery_active():
            return None
        recent = list(getattr(self.task, "_recent_events", ()))
        if reason:
            recent.append(f"trigger: {reason}"[:160])
        verify_fn = (
            (lambda frame: self._verify_farm_resumable(frame, error_state=error_state))
            if error_state
            else self._verify_farm_resumable
        )
        return self.smart_recovery.recover_obstruction(
            task_name=str(getattr(self.task, "name", "千蛊迷阵自动刷副本")),
            expected_state=expected_state,
            capture_frame=self._capture_frame_for_ai,
            execute_click=self._ai_execute_click,
            execute_key=self._ai_execute_key,
            refocus_game=self._try_activate_game,
            verify_resumable=verify_fn,
            check_cancelled=self._is_cancelled_bool,
            wait_fn=self._recovery_wait,
            release_inputs=self.task._release_w,
            recent_events=recent,
            run_dir=getattr(self.task, "_run_dir", None),
            force_consult_first=True,
        )

    def _ai_fallback(self, error):
        if not self._smart_recovery_active():
            return None
        outcome = self.try_ai_recover_obstruction(
            expected_state="逆水寒千蛊迷阵副本或游戏主界面，无未知弹窗遮挡",
            reason=str(error),
        )
        if outcome is None:
            return None
        if outcome.manual:
            setattr(self.task, "_last_interruption_manual", True)
        elif outcome.recovered and outcome.tier == "L2_ai":
            notify_task_event(
                self.task,
                status="AI 自愈恢复",
                detail=outcome.reason or "AI 视觉接管已恢复画面并继续执行",
                title="刷副本 AI 自愈恢复",
                error=False,
                manual_stop=False,
            )
        return outcome

    def stopped(self):
        return self.task.exit_is_set() or not self.task.enabled

    def _check_cancelled(self):
        if self.stopped():
            raise FarmError("input", "任务已停止")
        if self.task.executor.paused or self.task.paused:
            raise FarmError("input", "任务已暂停，已停止发送输入")

    def _recovery_wait(self, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self._check_cancelled()
            time.sleep(min(.05, max(0, deadline - time.monotonic())))

    def _recovery_event(self, kind, **details):
        if kind == "retry":
            if details["attempt"] == 1:
                self._state_before_retry = self.task.info.get("current state", "运行中")
            self.task.info_set("current state", f"中断，等待后重试 {details['attempt']}/3")
        elif kind == "recovered" and self._state_before_retry is not None:
            self.task.info_set("current state", self._state_before_retry)
        self.task._event(kind, **details)

    def _restore(self):
        self._check_cancelled()
        interaction = self.task.executor.interaction
        if callable(getattr(interaction, "clickable", None)) and not interaction.clickable():
            if not self.task.config.get("Auto Focus Game", True):
                return
            if not self._smart_recovery_active():
                self.task._activate_game()
                return
            outcome = self.smart_recovery.recover_focus(
                task_name=str(getattr(self.task, "name", "千蛊迷阵自动刷副本")),
                is_focused=interaction.clickable,
                refocus_game=self._try_activate_game,
                check_cancelled=self._is_cancelled_bool,
                wait_fn=self._recovery_wait,
                release_inputs=self.task._release_w,
                allow_ai_fallback=False,
            )
            if outcome.recovered:
                return
            if outcome.manual:
                setattr(self.task, "_last_interruption_manual", True)
                raise FarmError("input", outcome.reason or "检测到人工操作，任务已停止")
            raise FarmInterrupted("input", outcome.reason or "未能自动切换到逆水寒手游桌面版")

    def _check_input(self, recover_focus=False):
        self._check_cancelled()
        verify_game_target(self.task)
        interaction = self.task.executor.interaction
        held_interaction = getattr(self.task, "_held_interaction", None)
        if self.task._held and held_interaction is not None and held_interaction is not interaction:
            raise FarmError("input", "输入方式已变化，已停止并释放原按键")
        if hasattr(interaction, "clickable") and not interaction.clickable():
            raise FarmInterrupted("input", "游戏窗口失去前台焦点")

    def _team_index(self) -> int:
        config = getattr(self.task, "config", None)
        choice = config.get("团队选择", "团队1") if isinstance(config, dict) else "团队1"
        return resolve_team_index(choice)

    def _ocr(self, pattern, roi):
        start = time.monotonic()
        try:
            key = (pattern, tuple(roi))
            cache = self._frame_ocr_cache
            if cache is not None and key in cache:
                boxes = cache[key]
            else:
                boxes = self.task.ocr(x=roi[0], y=roi[1], to_x=roi[2], to_y=roi[3],
                                      match=re.compile(pattern), threshold=0.75,
                                      frame=self.task._last_frame)
                if cache is not None:
                    cache[key] = boxes
            # Share identical queries only. Let native OCR filter BEFORE sorting:
            # sorting unrelated boxes first can change equal-confidence winners
            # when the host's overlapping-row comparator is non-transitive.
        except Exception as error:
            logger.warning(f"farm OCR failed: {error}")
            return None
        if pattern not in self._ocr_timings_logged:
            self.task._event("ocr_timing", pattern=pattern, milliseconds=round((time.monotonic() - start) * 1000, 1))
            self._ocr_timings_logged.add(pattern)
        if not boxes:
            return None
        if pattern == "^团队$":
            distinct = []
            for cand in sorted(boxes, key=lambda value: value.confidence, reverse=True):
                cx = cand.x + cand.width / 2
                if any(abs(cx - (kept.x + kept.width / 2)) < max(cand.width, kept.width, 1) for kept in distinct):
                    continue
                distinct.append(cand)
            ordered = sorted(distinct, key=lambda value: value.x + value.width / 2)
            idx = self._team_index()
            if idx >= len(ordered):
                return None
            box = ordered[idx]
        else:
            box = max(boxes, key=lambda value: value.confidence)
        self.task._event("ocr", pattern=pattern, text=box.name, confidence=float(box.confidence))
        return Target(box.x, box.y, box.width, box.height, float(box.confidence), text=box.name)

    def observe(self):
        return self.recovery.execute(self._observe_once)

    def _observe_once(self):
        try:
            frame = read_native_frame(self.task, self._check_input, self._recovery_wait,
                lambda **details:self.task._event("capture_retry", **details), attempts=1)
        except FrameUnavailable as error:
            raise FarmInterrupted("capture", str(error)) from error
        self.task._last_frame = frame.copy()
        # Cache only during this single captured frame, including health fallback.
        # Neither a later poll nor click preflight can inherit these OCR boxes.
        self._frame_ocr_cache = {}
        try:
            observation = self._observe_frame()
        finally:
            self._frame_ocr_cache = None
        return observation

    def _observe_frame(self):
        observation = self.task._vision.observe(self.task._last_frame, self._ocr if self.task.config.get("OCR Fallback", True) else None)
        if observation.signals:
            self._instance_context = "instance" in observation.signals
        if ("instance" not in observation.signals
                and not observation.signals & {"finished", "revive", "downed", "reviving"}
                and (self._instance_context or self._target_searching)
                and self.task.config.get("OCR Fallback", True)):
            # Movement can hide the objective/clock used to classify the scene.
            # In a confirmed instance, still check both target-bar endpoints and
            # its percentage; an unknown frame alone never confirms a scene.
            health = self.task._vision.read_boss_health(self.task._last_frame, self._ocr)
            if health is not None:
                observation = Observation(frozenset({"instance"}), observation.targets, health)
                self._instance_context = True
                self.task._event("instance_health_fallback", percentage=health)
        signals = sorted(observation.signals)
        if signals != self.task._last_state:
            self.task._event("observation", signals=signals, scores=self.task._vision.last_scores)
            self.task._save_frame("state_" + ("_".join(signals) or "unknown"))
            self.task._last_state = signals
        if "revive" in observation.signals:
            self.task.info_set("current state", "倒地：等待复活")
        elif observation.signals & {"downed", "reviving"}:
            self.task.info_set("current state", "等待再起保护及复活过渡结束")
        self.task._last_observation = observation
        if self.task._health_probe_pending:
            self.task._save_frame("health_probe")
            self.task._health_probe_pending = False
        if observation.boss_health is not None:
            self.task._event("boss_health", percentage=observation.boss_health)
        return observation

    def click(self, target):
        previous = getattr(self.task, "_last_observation", None)
        key = next((name for name, value in previous.targets.items() if value == target), None) if previous else None
        following = {"dungeon": {"dungeons"}, "qiangu": {"detail"}, "wuling": {"start_popup"},
                     "start": {"ready"}, "ready": {"ready_done", "instance"},
                     "restart": {"restart_confirm", "ready", "ready_done"}, "restart_confirm": {"ready", "ready_done", "instance"},
                     "revive": {"instance", "reviving"}, "revive_ground": {"revive", "reviving", "instance"}}
        following.update({"leave": {"leave_confirm"}, "leave_confirm": {"main"}})
        # End-screen templates can briefly drop below threshold while the HUD
        # remains visible. Recheck only this transition, with fresh coordinates
        # on every attempt; other actions retain their existing preflight.
        restart_scenes = {"restart": {"finished", "instance", "instance_ready", "skill_tooltip"},
                          "restart_confirm": {"restart_confirm", "finished", "instance", "instance_ready", "skill_tooltip"}}
        def operation():
            deadline = None
            for attempt in range(4):
                self._check_input()
                current = self._observe_once()
                if key in restart_scenes and current.signals & following[key]:
                    return  # Never repeat an action that reached its next page.
                incompatible = key in restart_scenes and bool(current.signals - restart_scenes[key])
                if key in current.targets and not incompatible:
                    fresh = current.targets[key]
                    break
                if key in following and current.signals & following[key]:
                    return  # A previous click landed before focus was interrupted.
                # Start the jitter budget after the initial preflight, so a
                # slow first capture still gets one fresh re-observation.
                if deadline is None:
                    deadline = time.monotonic() + .75
                remaining = deadline - time.monotonic()
                if key not in restart_scenes or incompatible or attempt == 3 or remaining <= 0:
                    self.task._event("click_target_lost", target=key, signals=sorted(current.signals),
                                     observations=attempt + 1, incompatible=incompatible)
                    if key in restart_scenes and not incompatible:
                        raise TargetNotVisible("input", "恢复后页面发生变化，原点击目标已失效")
                    raise FarmError("input", "恢复后页面发生变化，原点击目标已失效")
                delay = min(.2, remaining)
                self.task._event("click_revalidate_retry", target=key, attempt=attempt + 1,
                                 signals=sorted(current.signals), delay=delay)
                self._recovery_wait(delay)
            try:
                self._click_target(fresh)
            except OSError as error:
                raise FarmError("input_uncertain", "点击已尝试但结果不确定，停止且不重复点击") from error
        self.recovery.execute(operation)

    def _click_target(self, target):
        self._check_input()
        height, width = self.task._last_frame.shape[:2]
        if target.width <= 0 or target.height <= 0 or not (0 <= target.x < target.x + target.width <= width and 0 <= target.y < target.y + target.height <= height):
            raise FarmError("input", "识别目标超出游戏客户区")
        x, y = target.x + target.width // 2, target.y + target.height // 2
        self._pointer_parked = False
        self.task._event("click", x=x, y=y, confidence=target.confidence)
        try:
            self._emit_click(x, y)
            self._check_input()
        except (OSError, FarmInterrupted) as error:
            raise FarmError("input_uncertain", "点击已尝试但结果不确定，停止且不重复点击") from error

    def _emit_click(self, x, y):
        self.smart_recovery.record_automation_input()
        interaction = self.task.executor.interaction
        if any(cls.__name__ == "PyDirectInteraction" for cls in type(interaction).__mro__):
            # The upstream mouse.click presses/releases immediately; Unity
            # may miss both events between frames. Hold for several frames.
            import pydirectinput
            try:
                interaction.mouse_down(x, y, key="left")
                time.sleep(0.12)
            finally:
                pydirectinput.mouseUp(button="left")
                self.smart_recovery.record_automation_input()
                self.task._event("mouse_release", button="left")
            self._check_input()
        else:
            try:
                self.task.click(x, y)
            finally:
                release_left_button(interaction)
                self.smart_recovery.record_automation_input()

    def press(self, key):
        def operation():
            self._check_input()
            interaction = self.task.executor.interaction
            self.smart_recovery.record_automation_input()
            self.task._event("press", key=key)
            if key == "tab":
                self.task._health_probe_pending = True
            try:
                self.task.send_key(key, down_time=0.12)
                self._check_input()
            except (OSError, FarmInterrupted) as error:
                raise FarmError("input_uncertain", "按键已尝试但结果不确定，停止且不重复按键") from error
            finally:
                release_key(interaction, key)
                self.smart_recovery.record_automation_input()
        self.recovery.execute(operation)

    def retry_pending_action(self, attempt, delay, reason):
        self.task._release_w()
        self._recovery_event("retry", attempt=attempt, limit=3, delay=delay, message=reason)
        self._recovery_wait(delay)
        self.recovery.execute(self._restore)

    def hold(self, key, seconds, *, restart_on_interrupt=False):
        remaining = seconds
        attempted = False
        def segment():
            nonlocal remaining, attempted
            must_observe = attempted
            attempted = True
            if must_observe and restart_on_interrupt:
                remaining = seconds
            self._check_input(recover_focus=True)
            if remaining <= 0:
                return
            # Re-observe after recovery so a popup/finished scene never moves.
            if must_observe:
                current = self._observe_once()
                if "instance" not in current.signals or current.signals & {"revive", "downed", "reviving"}:
                    return
            self.task._held = True
            self.task._held_key = key
            self.task._held_interaction = self.task.executor.interaction
            self.smart_recovery.record_automation_input()
            self.task._event("hold", key=key, seconds=remaining)
            started = None
            try:
                self.task.send_key_down(key)
                started = time.monotonic()
                deadline = started + remaining
                while time.monotonic() < deadline:
                    self.task.executor.check_enabled(check_pause=False)
                    self._check_input()
                    time.sleep(min(0.05, max(0, deadline - time.monotonic())))
            except OSError as error:
                raise FarmInterrupted("movement", str(error)) from error
            finally:
                self.task._release_w()
                if started is not None:
                    remaining = max(0, remaining - (time.monotonic() - started))
        self.recovery.execute(segment)

    def lock_target(self, timeout=None):
        deadline = float("inf") if timeout is None else time.monotonic() + timeout
        terminal = {"finished", "revive", "downed", "reviving"}
        instance_seen = self._instance_context
        page_confirmation_pending = False
        page_confirmation_deadline = None

        def check_deadline():
            if time.monotonic() >= deadline:
                raise FarmError("target_lock", "持续前进并按 Tab 后仍未识别到目标血量，搜索超时，已停止运行")
            if page_confirmation_deadline is not None and time.monotonic() >= page_confirmation_deadline:
                raise FarmError("target_lock", "页面变化后未能稳定确认，已释放输入并停止寻敌")

        def operation():
            release_timer = None
            tap_worker = None
            tap_worker_started = False
            stop_tapping = threading.Event()
            tap_errors = []

            def observe_search():
                nonlocal instance_seen, tap_worker, tap_worker_started
                nonlocal page_confirmation_pending, page_confirmation_deadline
                capture_misses = 0
                while True:
                    if tap_errors:
                        raise tap_errors[0]
                    self._check_input()
                    check_deadline()
                    try:
                        current = self._observe_once()
                    except FarmInterrupted as error:
                        if error.state != "capture" or capture_misses >= 2:
                            raise
                        capture_misses += 1
                        self.task._event("capture_retry", attempt=capture_misses, limit=2, reason=error.description)
                        self._recovery_wait(min(.15, max(0, deadline - time.monotonic())))
                        continue
                    capture_misses = 0
                    if current.signals & terminal:
                        return current
                    if "instance" in current.signals:
                        instance_seen = True
                        page_confirmation_pending = False
                        page_confirmation_deadline = None
                        return current
                    if current.signals:
                        if not instance_seen and not page_confirmation_pending:
                            return current
                        # One HUD frame can be misclassified while turning.
                        # Release movement/taps first, then confirm another page
                        # on a second frame; never keep moving during this check.
                        resume_inputs = tap_worker_started
                        stop_tapping.set()
                        self.task._release_w()
                        if tap_worker_started:
                            tap_worker.join()
                            tap_worker_started = False
                        instance_seen = self._instance_context = False
                        page_confirmation_pending = True
                        if page_confirmation_deadline is None:
                            page_confirmation_deadline = time.monotonic()+15
                        candidate = current
                        for _ in range(3):
                            self._check_input()
                            check_deadline()
                            confirmed = self._observe_once()
                            if confirmed.signals & terminal:
                                return confirmed
                            if "instance" in confirmed.signals:
                                instance_seen = self._instance_context = True
                                page_confirmation_pending = False
                                page_confirmation_deadline = None
                                if resume_inputs and confirmed.boss_health is None:
                                    self._check_input()
                                    check_deadline()
                                    self.task._held = True
                                    self.task._held_key = "w"
                                    self.task._held_interaction = self.task.executor.interaction
                                    self.smart_recovery.record_automation_input()
                                    self.task.send_key_down("w")
                                    stop_tapping.clear()
                                    tap_worker = threading.Thread(target=self._target_tap_loop,
                                        args=(deadline, stop_tapping, tap_errors),
                                        name="farm-target-tabs", daemon=True)
                                    tap_worker.start()
                                    tap_worker_started = True
                                return confirmed
                            if confirmed.signals and confirmed.signals == candidate.signals:
                                page_confirmation_pending = False
                                page_confirmation_deadline = None
                                return confirmed
                            candidate = confirmed
                        raise FarmInterrupted("target_lock", "寻敌页面发生变化，已释放输入并等待重新确认")
                    if instance_seen:
                        # Once entry is confirmed, keep searching until health
                        # appears; HUD classification never triggers Esc/reentry.
                        return Observation(frozenset({"instance"}), current.targets, current.boss_health)
                    self._recovery_wait(min(.05, max(0, deadline - time.monotonic())))

            try:
                self._check_input()
                check_deadline()
                current = observe_search()
                if current.signals & terminal or "instance" not in current.signals:
                    return current
                if not self._pointer_parked and "pointer_rest" in current.targets:
                    self._park_pointer(current.targets["pointer_rest"])
                    self._recovery_wait(.2)
                    current = observe_search()
                if "skill_tooltip" in current.signals:
                    self._dismiss_skill_tooltip(current)
                    self._recovery_wait(.2)
                    current = observe_search()
                self._check_input()
                check_deadline()
                if current.signals & terminal or "instance" not in current.signals or current.boss_health is not None:
                    return current
                self.task._held = True
                self.task._held_key = "w"
                self.task._held_interaction = self.task.executor.interaction
                self._target_searching = True
                self.smart_recovery.record_automation_input()
                self.task._event("hold", key="w", seconds=None if timeout is None else deadline - time.monotonic(), until="boss_health_detected")
                self.task.send_key_down("w")
                if timeout is not None:
                    # Explicitly bounded callers still release during blocked OCR.
                    release_timer = threading.Timer(max(0, deadline - time.monotonic()), self.task._release_w)
                    release_timer.daemon = True
                    release_timer.start()
                # OCR runs synchronously and can exceed .5 seconds. Keep the
                # input cadence independent, bounded by the same deadline.
                tap_worker = threading.Thread(target=self._target_tap_loop,
                                              args=(deadline, stop_tapping, tap_errors),
                                              name="farm-target-tabs", daemon=True)
                tap_worker.start()
                tap_worker_started = True
                while True:
                    if tap_errors:
                        raise tap_errors[0]
                    self.task.executor.check_enabled(check_pause=False)
                    self._check_input()
                    check_deadline()
                    if current.signals & terminal or "instance" not in current.signals or current.boss_health is not None:
                        return current
                    self._recovery_wait(min(.05, max(0, deadline - time.monotonic())))
                    current = observe_search()
            except OSError as error:
                raise FarmInterrupted("target_lock", str(error)) from error
            finally:
                stop_tapping.set()
                self._target_searching = False
                try:
                    self.task._release_w()
                finally:
                    if tap_worker_started:
                        tap_worker.join()
                    if release_timer is not None:
                        release_timer.cancel()
                        release_timer.join()
        return self.recovery.execute(operation)

    def _target_tap_loop(self, deadline, stop_tapping, errors):
        """Send short Tabs independently of capture, with no catch-up bursts."""
        next_tab = time.monotonic()
        try:
            while not stop_tapping.is_set():
                self.task.executor.check_enabled(check_pause=False)
                self._check_input()
                now = time.monotonic()
                if now >= deadline:
                    raise FarmError("target_lock", "持续前进并按 Tab 后仍未识别到目标血量，搜索超时，已停止运行")
                if now >= next_tab:
                    if stop_tapping.is_set():
                        return
                    self.smart_recovery.record_automation_input()
                    self.task._event("press", key="tab")
                    self.task._health_probe_pending = True
                    interaction = self.task.executor.interaction
                    try:
                        self.task.send_key("tab", down_time=.12)
                        self.smart_recovery.record_automation_input()
                    except Exception as error:
                        try:
                            release_key(interaction, "tab")
                        finally:
                            raise FarmError("input_uncertain", f"Tab 已尝试但结果不确定，停止且不重复按键：{error}") from error
                    next_tab = now + .5
                    # A slow input call skips missed ticks instead of bursting.
                    if time.monotonic() > next_tab:
                        next_tab = time.monotonic() + .5
                if stop_tapping.wait(min(.05, max(0, next_tab - time.monotonic()),
                                         max(0, deadline - time.monotonic()))):
                    return
        except Exception as error:
            errors.append(error)
            stop_tapping.set()
            # The main thread may still be inside OCR: release without waiting.
            self.task._release_w()

    def _park_pointer(self, target):
        self._check_input()
        x, y = target.x + target.width // 2, target.y + target.height // 2
        self.smart_recovery.record_automation_input()
        self.task.executor.interaction.move(x, y)
        self._check_input()
        self._pointer_parked = True
        self.task._event("pointer_park", x=x, y=y)

    def _dismiss_skill_tooltip(self, current):
        target = current.targets.get("pointer_rest")
        if target is None:
            raise FarmInterrupted("target_lock", "技能说明遮挡画面，未识别到退出图标旁的空白位置")
        self.task._event("dismiss_skill_tooltip")
        self._click_target(target)
        self._pointer_parked = True

    def advance_until_damage(self, seconds):
        remaining = seconds
        def segment():
            nonlocal remaining
            self._check_input()
            current = self._observe_once()
            if current.signals & {"finished", "revive", "downed", "reviving"}:
                return current
            if current.boss_health is None:
                raise FarmInterrupted("target_lock", "未读到锁定目标血量")
            if current.boss_health < 99.95 or remaining <= 0:
                return current
            started = None
            release_timer = None
            self.task._held = True
            self.task._held_key = "w"
            self.task._held_interaction = self.task.executor.interaction
            self.smart_recovery.record_automation_input()
            self.task._event("hold", key="w", seconds=remaining, until="boss_health_decreases")
            try:
                self.task.send_key_down("w")
                started = time.monotonic()
                deadline = started + remaining
                # OCR can occupy the caller past the deadline. A separate
                # release keeps W limited to three seconds of actual input.
                release_timer = threading.Timer(remaining, self.task._release_w)
                release_timer.daemon = True
                release_timer.start()
                while time.monotonic() < deadline:
                    self._check_cancelled()
                    current = self._observe_once()
                    if current.signals & {"finished", "revive", "downed", "reviving"} or (current.boss_health is not None and current.boss_health < 99.95):
                        return current
                    time.sleep(min(.05, max(0, deadline - time.monotonic())))
                return current
            except OSError as error:
                raise FarmInterrupted("movement", str(error)) from error
            finally:
                if release_timer is not None:
                    release_timer.cancel()
                    release_timer.join()
                self.task._release_w()
                if started is not None:
                    remaining = max(0, remaining - (time.monotonic() - started))
        return self.recovery.execute(segment)

    def sleep(self, seconds):
        # The framework sleep waits indefinitely while the window is hidden.
        # Keep workflow deadlines effective when foreground focus is lost.
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.task.executor.check_enabled(check_pause=False)
            self.recovery.execute(lambda: self._check_input(recover_focus=True))
            if self.task.executor.paused or self.task.paused:
                raise FarmError("input", "任务已暂停，请重新启动任务")
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))

    def now(self):
        return time.monotonic()

    def status(self, label, completed):
        config = getattr(self.task, "config", None)
        team_choice = config.get("团队选择", "团队1") if isinstance(config, dict) else "团队1"
        labels = {"main": "等待主界面", "menu": "打开菜单", "dungeons": "选择千蛊迷阵", "detail": f"选择{team_choice}", "start_popup": "开始副本", "ready": "等待就位", "ready_transition": "确认已就位", "entering_instance": "等待实际进本", "instance": "已进入副本", "settle": "入场后等待", "boss": "等待通关", "restart": "重新开始", "restart_confirm": "确认重新挑战", "completed": "已通关"}
        labels.update({"target_lock": "持续 W 前进，每 0.5 秒 Tab 寻找血条", "approach": "向前移动并观察血量", "auto_attack": "长按自动攻击键", "combat_check": "确认战斗开始", "leave": "离开副本", "leave_confirm": "确认返回主界面", "return_main": "等待返回主界面"})
        labels.update({"revive_wait": "等待角色复活和再起保护结束", "revive_ready": "复活完成，恢复自动攻击"})
        total = completed + self._completed_offset
        self.task.info_set("current state", labels.get(label, label))
        self.task.info_set("completed runs", total)
        self.task._event("workflow", state=label, completed=total)
        if label == "boss":
            self.task._save_frame("combat_started")
        elif label == "revive_ready":
            self.task._save_frame("revive_ready")
