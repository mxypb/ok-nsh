"""OK-Script adapter for the bounded Qingya Book daily-card workflow."""
from __future__ import annotations

from datetime import datetime
import inspect
import json
import math
from pathlib import Path
import re
import time
from uuid import uuid4

import numpy as np

from ok import BaseTask, Logger
from ok.task.exceptions import TaskDisabledException

from src.notifications import notify_task_event
from src.recovery import SmartRecoveryManager, get_ai_recovery_config

from .daily_flow import DailyError, DailyFlow, DailyObservation, DailySettings
from .daily_activities import (
    ACTIVITY_ORDER, WEEKLY_MILESTONES, ActivityTargetChanged, DailyActivitiesFlow, DailyActivityError,
)
from .daily_vision import DailyVision
from .farm_flow import Target
from .farm_vision import FarmVision
from .game_focus import activate_game
from .native_runtime import save_frame, verify_game_target
from .native_safety import FrameUnavailable, read_native_frame, release_key, release_left_button


logger = Logger.get_logger(__name__)

_DAILY_AI_FORBIDDEN_STATES = frozenset({
    "stopped",
    "claim_unverified",
    "claim_unavailable",
    "refresh_limit",
    "refresh_unchanged",
    "observation_limit",
    "timeout",
    "focus_lost",
    "capture",
    "input",
    "activity_key",
})

_DAILY_BOARD_VERIFY_STATES = frozenset({
    "title_timeout",
    "refresh_target",
    "locked_changed",
    "completed_changed",
    "claim_target",
})


def _is_daily_ai_recoverable(error) -> bool:
    if not isinstance(error, (DailyError, DailyActivityError)):
        return False
    state = getattr(error, "state", "") or ""
    return bool(state) and state not in _DAILY_AI_FORBIDDEN_STATES


def _call_ai_recover(ai_helper, *, expected_state: str, reason: str, error_state: str = ""):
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


def _is_daily_manual_stop(task, error=None) -> bool:
    if getattr(task, "_last_interruption_manual", False):
        return True
    if isinstance(error, TaskDisabledException):
        return True
    if isinstance(error, (DailyError, DailyActivityError)) and getattr(error, "state", "") == "stopped":
        return True
    exit_fn = getattr(task, "exit_is_set", None)
    if callable(exit_fn) and exit_fn():
        return True
    if not getattr(task, "enabled", True) or getattr(task, "paused", False):
        return True
    executor = getattr(task, "executor", None)
    if executor is not None and getattr(executor, "paused", False):
        return True
    return False


class NshmDailyTask(BaseTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "青崖书自动每日任务"
        self.description = "识别当前画面接续日课，已完成卡片自动领奖并跳过"
        self.enable_after_start = False
        self.default_config.update({"仅筛选任务": False, "好感度角色": "自动"})
        self.config_description.update({
            "仅筛选任务": "保留已完成卡片并领奖，只筛选其余卡位；关闭后继续执行",
            "好感度角色": "选择每日赠礼角色；自动选择首位叶问舟",
        })
        self.config_type["好感度角色"] = {"type": "drop_down", "options": [
            "自动", "叶问舟", "叶雪青", "姬蜜儿", "无情", "阿初", "方承意", "燕无归"]}
        # Saved limits from earlier versions no longer restrict this task.
        for key in ("总用时上限（秒）", "总刷新次数上限", "单卡刷新次数上限"):
            self.config_type[key] = {"hidden": True}
        self._vision = None
        self._main_vision = None
        self._last_frame = None
        self._run_dir = None
        self._last_titles = None
        self._activity_vision = None
        self._last_interruption_manual = False
        self._recent_events = []

    @property
    def project_root(self):
        return Path(__file__).resolve().parents[2]

    def _event(self, event, **details):
        logger.info(f"daily {event}: {details}")
        recent = getattr(self, "_recent_events", None)
        if isinstance(recent, list):
            recent.append(f"{event}: {details}"[:160])
            if len(recent) > 20:
                del recent[:-20]
        if self._run_dir is not None:
            with (self._run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"time": datetime.now().isoformat(), "event": event,
                                         **details}, ensure_ascii=False) + "\n")

    def _save_frame(self, label):
        save_frame(self, label)

    def run(self, *, settings=None, activity_settings=None):
        self._run_dir = self.project_root / "runs" / (datetime.now().strftime("%Y%m%d_%H%M%S")
                                                       + "_daily_" + uuid4().hex[:8])
        self._run_dir.mkdir(parents=True, exist_ok=False)
        self._last_frame = None
        self._last_titles = None
        self._last_interruption_manual = False
        self._recent_events = []
        self._event("start", config=dict(self.config))
        flow = None
        activities = None
        try:
            self._vision = DailyVision(self.project_root / "assets" / "nshm_features")
            farm_cfg = self.project_root / "assets" / "nshm_features" / "farm_vision.json"
            if not farm_cfg.is_file():
                farm_cfg = self.project_root / "configs" / "farm_vision.json"
            self._main_vision = FarmVision(self.project_root / "assets" / "nshm_features", farm_cfg)
            from .daily_activity_vision import DailyActivityVision
            character = str(self.config.get("好感度角色", "自动")).strip() or "自动"
            self._activity_vision = DailyActivityVision(
                self.project_root / "assets" / "daily_steps", character=character)
            backend = OkDailyActivityBackend(self)
            backend.activate_game()
            selection_only = self.config.get("仅筛选任务", False)
            consecutive_passive_resumes = 0
            while True:
                try:
                    resume = DailyActivitiesFlow(backend, activity_settings)
                    if not resume.resume_from_current(selection_only=selection_only):
                        self._event("stopped", stage="resume")
                        notify_task_event(
                            self,
                            status="已手动停止",
                            detail="任务已手动停止",
                            title="青崖书每日任务已停止",
                            error=False,
                            manual_stop=True,
                        )
                        return False
                    flow = DailyFlow(backend, settings or DailySettings())
                    success = flow.run()
                    self._event("selection_complete" if success else "stopped", locked=flow.locked_slots,
                                completed_slots=flow.completed_slots, refresh_counts=flow.refresh_counts)
                    if not success:
                        notify_task_event(
                            self,
                            status="已手动停止",
                            detail="任务已手动停止",
                            title="青崖书每日任务已停止",
                            error=False,
                            manual_stop=True,
                        )
                        return False
                    if selection_only:
                        self._save_frame("complete")
                        self.info_set("current state", "已完成卡片已保留，其余卡位已匹配")
                        notify_task_event(
                            self,
                            status="已完成",
                            detail="已完成卡片已保留并领奖，其余卡位已匹配目标任务",
                            title="青崖书筛选完成",
                            error=False,
                            manual_stop=False,
                        )
                        return True
                    planned = tuple(task for task in ACTIVITY_ORDER if task in flow.locked_slots.values())
                    activities = DailyActivitiesFlow(backend, activity_settings,
                                                     already_completed=len(flow.completed_slots))
                    success = activities.run(tasks=planned)
                    self._event("complete" if success else "stopped",
                                completed=sorted(activities.completed_tasks))
                    if success:
                        self._save_frame("complete")
                        self.info_set("current state", "今日剩余日课已完成")
                        notify_task_event(
                            self,
                            status="已完成",
                            detail="已完成卡片已跳过，今日剩余可用卡位的日课已完成",
                            title="青崖书每日任务完成",
                            progress=f"已完成 {len(activities.completed_tasks)} 项",
                            error=False,
                            manual_stop=False,
                        )
                    else:
                        self.info_set("current state", "已停止")
                        self._save_frame("stopped")
                        notify_task_event(
                            self,
                            status="已手动停止",
                            detail="任务已手动停止",
                            title="青崖书每日任务已停止",
                            progress=f"已完成 {len(activities.completed_tasks)} 项",
                            error=False,
                            manual_stop=True,
                        )
                    return success
                except (DailyError, DailyActivityError) as error:
                    ai_helper = getattr(backend, "try_ai_recover_obstruction", None)
                    ai_active = getattr(backend, "_smart_recovery_active", None)
                    if (
                        not _is_daily_manual_stop(self, error)
                        and _is_daily_ai_recoverable(error)
                        and callable(ai_helper)
                        and callable(ai_active)
                        and ai_active()
                    ):
                        outcome = _call_ai_recover(
                            ai_helper,
                            expected_state="逆水寒青崖书界面、日课活动界面或主界面，无未知弹窗遮挡",
                            reason=str(error),
                            error_state=getattr(error, "state", ""),
                        )
                        if outcome is not None and outcome.recovered:
                            if outcome.tier == "L2_ai":
                                consecutive_passive_resumes = 0
                                notify_task_event(
                                    self,
                                    status="AI 自愈恢复",
                                    detail=outcome.reason or "AI 视觉接管已恢复画面，继续青崖书日课",
                                    title="青崖书 AI 自愈恢复",
                                    error=False,
                                    manual_stop=False,
                                )
                            else:
                                consecutive_passive_resumes += 1
                                if consecutive_passive_resumes > 1:
                                    raise
                            continue
                        if outcome is not None and outcome.manual:
                            self._last_interruption_manual = True
                    raise
        except TaskDisabledException:
            self._event("stopped", reason="manual_disabled")
            notify_task_event(
                self,
                status="已手动停止",
                detail="任务已手动停止",
                title="青崖书每日任务已停止",
                error=False,
                manual_stop=True,
            )
            raise
        except (DailyError, DailyActivityError, ValueError, OSError) as error:
            manual_stop = _is_daily_manual_stop(self, error)
            self._event("error", message=str(error), locked=flow.locked_slots if flow else {}, manual_stop=manual_stop)
            self._save_frame("error")
            reason = _display_error(error)
            self.info_set("current state", "已停止：" + reason)
            notify_task_event(
                self,
                status="已手动停止" if manual_stop else "异常中断",
                detail=reason,
                title="青崖书每日任务已停止",
                frame=None if manual_stop else getattr(self, "_last_frame", None),
                error=not manual_stop,
                manual_stop=manual_stop,
            )
            self.disable()
            return False


class OkDailyBackend:
    def __init__(self, task: NshmDailyTask, *, smart_recovery=None):
        self.task = task
        self._icon_clear_attempts = 0
        self._title_cache = {}
        self._force_ocr_slots = set()
        self.last_refresh_started = None
        self._last_completed_slots = frozenset()
        self._status_ocr_cache = {}
        self._custom_smart_recovery = smart_recovery is not None
        self.smart_recovery = smart_recovery or SmartRecoveryManager(event_logger=self._smart_recovery_event)
        self._recovering_focus = False

    def _smart_recovery_active(self) -> bool:
        return self._custom_smart_recovery or (get_ai_recovery_config() is not None)

    def _smart_recovery_event(self, event_name, details):
        info_set = getattr(self.task, "info_set", None)
        if callable(info_set):
            if event_name == "l0_manual_focus_switch":
                idle_sec = details.get("idle_target_sec", 0)
                if idle_sec:
                    info_set("current state", f"检测到人工切窗，空闲 {idle_sec:g} 秒后自动切回")
                else:
                    info_set("current state", "检测到人工切窗，等待手动切回游戏")
            elif event_name == "l2_ai_start":
                info_set("current state", f"AI 视觉接管恢复中（第 {details.get('intervention', 1)} 次）")
        event_fn = getattr(self.task, "_event", None)
        if callable(event_fn):
            event_fn(event_name, **details)

    def _try_activate_game(self):
        try:
            verify_game_target(self.task)
        except Exception:
            return
        interaction = self.task.executor.interaction
        activate_game(interaction)

    def _capture_frame_for_ai(self):
        if self.stopped():
            return None
        interaction = self.task.executor.interaction
        if callable(getattr(interaction, "clickable", None)) and not interaction.clickable():
            self._try_activate_game()
        try:
            frame = read_native_frame(
                self.task,
                lambda: None if not self.stopped() else (_ for _ in ()).throw(DailyError("stopped", "任务已停止或暂停")),
                self.sleep,
                lambda **details: self._smart_recovery_event("capture_retry", details),
                attempts=2,
            )
        except FrameUnavailable:
            return None
        self.task._last_frame = frame.copy()
        return self.task._last_frame

    def _ai_execute_click(self, nx: float, ny: float):
        if self.stopped():
            raise DailyError("stopped", "任务已停止或暂停")
        frame = getattr(self.task, "_last_frame", None)
        if frame is None:
            frame = self._capture_frame_for_ai()
        if frame is None:
            raise DailyError("capture", "AI 点击前无法获取游戏画面")
        height, width = frame.shape[:2]
        x = int(round(nx * width))
        y = int(round(ny * height))
        if not (0 <= x < width and 0 <= y < height):
            raise DailyError("input", "AI 点击坐标超出游戏客户区")
        self._smart_recovery_event("ai_click", {"x": x, "y": y, "nx": round(nx, 4), "ny": round(ny, 4)})
        self._emit_click_point(x, y)

    def _ai_execute_key(self, key: str):
        if self.stopped():
            raise DailyError("stopped", "任务已停止或暂停")
        interaction = self.task.executor.interaction
        self.smart_recovery.record_automation_input()
        self._smart_recovery_event("ai_press", {"key": key})
        try:
            self.task.send_key(key, down_time=0.12)
        finally:
            release_key(interaction, key)
            self.smart_recovery.record_automation_input()

    def _verify_ocr(self, pattern_regex, roi):
        if self.stopped():
            raise DailyError("stopped", "任务已停止或暂停")
        frame = self.task._last_frame
        if frame is None:
            return None
        boxes = self.task.ocr(
            x=roi[0], y=roi[1], to_x=roi[2], to_y=roi[3],
            match=re.compile(pattern_regex), threshold=.65, frame=frame,
        )
        if not boxes:
            return None
        box = max(boxes, key=lambda item: item.confidence)
        return Target(box.x, box.y, box.width, box.height, float(box.confidence), text=box.name)

    def _daily_titles_readable(self, frame) -> bool:
        daily_vision = getattr(self.task, "_vision", None)
        if daily_vision is None or not callable(getattr(daily_vision, "read_titles", None)):
            return True
        if not callable(getattr(self.task, "ocr", None)):
            return True
        titles = daily_vision.read_titles(frame, lambda roi: self._ocr_text(frame, roi))
        completed_slots = frozenset()
        activity_vision = getattr(self.task, "_activity_vision", None)
        if activity_vision is not None and callable(getattr(activity_vision, "read_card_statuses", None)):
            states = activity_vision.read_card_statuses(frame, ocr=self._verify_ocr)
            if states is not None:
                completed_slots = frozenset(i for i, state in enumerate(states) if state.completed)
        return all(
            title is not None or slot in completed_slots
            for slot, title in enumerate(titles)
        )

    def _verify_daily_resumable(self, frame, *, error_state: str = "") -> bool:
        if frame is None:
            return False
        self.task._last_frame = frame.copy()
        daily_vision = getattr(self.task, "_vision", None)
        if daily_vision is not None:
            if daily_vision.is_daily(frame):
                if error_state in _DAILY_BOARD_VERIFY_STATES:
                    return self._daily_titles_readable(frame)
                return True
            if daily_vision.is_main(frame, lambda roi: self._ocr_text(frame, roi)):
                return True
        main_vision = getattr(self.task, "_main_vision", None)
        if main_vision is not None and "main" in main_vision.observe(frame).signals:
            return True
        activity_vision = getattr(self.task, "_activity_vision", None)
        if activity_vision is not None:
            obs = activity_vision.observe(frame, ocr=self._verify_ocr, native_find=self._native_feature)
            if obs.page == "unknown":
                return False
            if obs.page == "main":
                return True
            if obs.page == "daily":
                if error_state in _DAILY_BOARD_VERIFY_STATES:
                    return self._daily_titles_readable(frame)
                return True
            if error_state in {"resume_loading", "party_arrival"} and obs.page == "flying":
                return False
            if error_state == "affection_return" and obs.page in {"affection", "meeting", "gift_grid", "gift_confirm"}:
                return False
            if error_state == "obstruction" and obs.page == "daily":
                return self._daily_titles_readable(frame)
            expected_page = OkDailyActivityBackend.CLICK_PAGES.get(error_state)
            if expected_page is not None and obs.page == expected_page and error_state not in obs.targets:
                return False
            return True
        return False

    def try_ai_recover_obstruction(
        self,
        *,
        expected_state: str,
        reason: str = "",
        error_state: str = "",
        force_consult_first: bool = True,
    ):
        if not self._smart_recovery_active():
            return None
        recent = list(getattr(self.task, "_recent_events", ()))
        if reason:
            recent.append(f"trigger: {reason}"[:160])
        verify_fn = (
            (lambda frame: self._verify_daily_resumable(frame, error_state=error_state))
            if error_state
            else self._verify_daily_resumable
        )
        outcome = self.smart_recovery.recover_obstruction(
            task_name=str(getattr(self.task, "name", "青崖书自动每日任务")),
            expected_state=expected_state,
            capture_frame=self._capture_frame_for_ai,
            execute_click=self._ai_execute_click,
            execute_key=self._ai_execute_key,
            refocus_game=self._try_activate_game,
            verify_resumable=verify_fn,
            check_cancelled=self.stopped,
            wait_fn=self.sleep,
            recent_events=recent,
            run_dir=getattr(self.task, "_run_dir", None),
            force_consult_first=force_consult_first,
        )
        if outcome is not None and outcome.recovered:
            self._title_cache.clear()
            self._status_ocr_cache.clear()
            if hasattr(self, "_activity_observation"):
                self._activity_observation = None
        return outcome

    def stopped(self):
        return (self.task.exit_is_set() or not self.task.enabled
                or self.task.executor.paused or self.task.paused)

    def _check_input(self):
        if self.stopped():
            raise DailyError("stopped", "任务已停止或暂停")
        verify_game_target(self.task)
        interaction = self.task.executor.interaction
        if callable(getattr(interaction, "clickable", None)) and not interaction.clickable():
            if not self._smart_recovery_active() or self._recovering_focus:
                raise DailyError("focus_lost", "游戏窗口失去前台焦点，任务已停止")
            self._recovering_focus = True
            try:
                outcome = self.smart_recovery.recover_focus(
                    task_name=str(getattr(self.task, "name", "青崖书自动每日任务")),
                    is_focused=interaction.clickable,
                    refocus_game=self._try_activate_game,
                    check_cancelled=self.stopped,
                    wait_fn=self.sleep,
                    expected_state="逆水寒青崖书界面、日课活动界面或主界面",
                    capture_frame=self._capture_frame_for_ai,
                    execute_click=self._ai_execute_click,
                    execute_key=self._ai_execute_key,
                    verify_resumable=self._verify_daily_resumable,
                    recent_events=list(getattr(self.task, "_recent_events", ())),
                    run_dir=getattr(self.task, "_run_dir", None),
                    allow_ai_fallback=True,
                )
            finally:
                self._recovering_focus = False
            if outcome.recovered:
                if outcome.tier == "L2_ai":
                    notify_task_event(
                        self.task,
                        status="AI 自愈恢复",
                        detail=outcome.reason or "AI 视觉接管已恢复画面，继续青崖书日课",
                        title="青崖书 AI 自愈恢复",
                        error=False,
                        manual_stop=False,
                    )
                return
            if outcome.manual:
                setattr(self.task, "_last_interruption_manual", True)
                raise DailyError("stopped", outcome.reason or "检测到人工操作，任务已停止")
            raise DailyError("focus_lost", outcome.reason or "游戏窗口失去前台焦点，任务已停止")

    def activate_game(self):
        verify_game_target(self.task)
        interaction = self.task.executor.interaction
        on_run = getattr(interaction, "on_run", None)
        if callable(on_run):
            on_run()
        activate_game(interaction)
        self._check_input()

    def _capture(self):
        try:
            frame = read_native_frame(self.task, self._check_input, self.sleep,
                lambda **details:self.task._event("capture_retry", **details))
        except FrameUnavailable as error:
            raise DailyError("capture", str(error)) from error
        self.task._last_frame = frame.copy()
        return self.task._last_frame

    def _ocr_text(self, frame, roi):
        boxes = self.task.ocr(x=roi[0], y=roi[1], to_x=roi[2], to_y=roi[3],
                              threshold=0.65, frame=frame)
        if not boxes:
            return None
        # A title sometimes appears as multiple OCR boxes. Keep their order.
        text = "".join(box.name for box in sorted(boxes, key=lambda box: box.x))
        return text or None

    def _read_titles(self, frame):
        slot = 0
        def read(roi):
            nonlocal slot
            index = slot
            slot += 1
            height, width = frame.shape[:2]
            # Compare every title, including retained cards, without tolerance:
            # any changed pixel requires OCR. Include crop rounding boundaries.
            x1, y1 = max(0, math.floor(roi[0] * width)), max(0, math.floor(roi[1] * height))
            x2, y2 = min(width, math.ceil(roi[2] * width) + 1), min(height, math.ceil(roi[3] * height) + 1)
            crop = frame[y1:y2, x1:x2]
            key = (frame.shape, tuple(roi))
            cached = self._title_cache.get(index)
            if (index not in self._force_ocr_slots and cached is not None
                    and cached[0] == key and cached[2] is not None
                    and np.array_equal(crop, cached[1])):
                return cached[2]
            self._check_input()
            text = self._ocr_text(frame, roi)
            self._check_input()
            self._title_cache[index] = (key, crop.copy(), text)
            self._force_ocr_slots.discard(index)
            return text
        return self.task._vision.read_titles(frame, read)

    def _status_ocr(self, pattern_regex, roi):
        self._check_input()
        frame = self.task._last_frame
        height, width = frame.shape[:2]
        x1, y1 = max(0, math.floor(roi[0]*width)), max(0, math.floor(roi[1]*height))
        x2, y2 = min(width, math.ceil(roi[2]*width)+1), min(height, math.ceil(roi[3]*height)+1)
        crop = frame[y1:y2, x1:x2]
        key = (pattern_regex, tuple(roi), frame.shape, frame.dtype.str)
        cached = self._status_ocr_cache.get(key)
        # Reuse only a high-confidence result whose complete native OCR region
        # is byte-for-byte unchanged in the newly captured frame. A changed
        # pixel, resolution, region or pattern always invokes native OCR again.
        if cached is not None and crop.size and np.array_equal(crop, cached[0]):
            self._check_input()
            return cached[1]
        boxes = self.task.ocr(x=roi[0], y=roi[1], to_x=roi[2], to_y=roi[3],
                              match=re.compile(pattern_regex), threshold=.65,
                              frame=frame)
        self._check_input()
        if not boxes:
            self._status_ocr_cache.pop(key, None)
            return None
        box = max(boxes, key=lambda item: item.confidence)
        target = Target(box.x, box.y, box.width, box.height, float(box.confidence), text=box.name)
        if crop.size and target.confidence >= .85:
            if key not in self._status_ocr_cache and len(self._status_ocr_cache) >= 32:
                self._status_ocr_cache.pop(next(iter(self._status_ocr_cache)))
            self._status_ocr_cache[key] = (crop.copy(), target)
        else:
            self._status_ocr_cache.pop(key, None)
        return target

    def _card_states(self, frame):
        vision = getattr(self.task, "_activity_vision", None)
        return vision.read_card_statuses(frame, ocr=self._status_ocr) if vision is not None else None

    def _native_feature(self, name, frame):
        feature_exists = getattr(self.task, "feature_exists", None)
        namespace = getattr(self.task, "import_namespace", None)
        full_name = f"{namespace}/{name}" if namespace else name
        if not callable(feature_exists) or not feature_exists(full_name):
            return None
        return self.task.find_one(full_name, frame=frame, threshold=.86,
                                  horizontal_variance=.01, vertical_variance=.01)

    def observe_full(self):
        self._title_cache.clear()
        self._status_ocr_cache.clear()
        return self.observe()

    def observe(self):
        frame = self._capture()
        if self.task._vision.is_daily(frame):
            titles = self._read_titles(frame)
            states = self._card_states(frame)
            completed = frozenset(i for i, state in enumerate(states or ()) if state.completed)
            claimable = frozenset(i for i, state in enumerate(states or ()) if state.claim_target is not None)
            observation = DailyObservation("daily", titles, completed, claimable)
            self._last_completed_slots = completed
        elif ("main" in self.task._main_vision.observe(frame).signals
              or self.task._vision.is_main(frame, lambda roi: self._ocr_text(frame, roi))):
            observation = DailyObservation("main")
        else:
            observation = DailyObservation("unknown")
        if observation.page != "daily":
            self._title_cache.clear()
        if observation.titles != self.task._last_titles:
            self.task._event("board", page=observation.page, titles=observation.titles)
            self.task._last_titles = observation.titles
        return observation

    def press_f1(self):
        self._check_input()
        self.smart_recovery.record_automation_input()
        self.task._event("press", key="f1")
        interaction = self.task.executor.interaction
        try:
            self.task.send_key("f1", down_time=0.12)
        finally:
            release_key(interaction, "f1")
            self.smart_recovery.record_automation_input()

    def click_daily_icon(self):
        frame = self._capture()
        target = self.task._vision.main_daily_target(
            frame, lambda roi: self._ocr_text(frame, roi))
        if target is None:
            raise DailyError("daily_icon", "F1 未打开青崖书，且日课图标未确认")
        self.task._event("click_daily_icon", x=target[0], y=target[1])
        self._click_point(*target)

    def refresh(self, slot: int):
        # Never click a coordinate from a previous frame or an unconfirmed page.
        frame = self._capture()
        states = self._card_states(frame)
        if states is not None and not self._last_completed_slots <= frozenset(
                i for i, state in enumerate(states) if state.completed):
            self.task._event("refresh_skipped_changed_completed")
            return False
        if states is not None and states[slot].completed:
            self.task._event("refresh_skipped_completed", slot=slot + 1)
            return False
        target = self.task._vision.refresh_target(frame, slot)
        if target is None:
            if self._icon_clear_attempts < 3:
                self._icon_clear_attempts += 1
                if self.clear_obstruction():
                    self.sleep(.35)
                    return False
            raise DailyError("refresh_target", f"第 {slot + 1} 张卡片刷新图标未确认")
        self._icon_clear_attempts = 0
        # The cadence wait may have revealed a new target or changed a retained
        # card. Re-read changed regions on this fresh, verified daily frame.
        if self._read_titles(frame) != self.task._last_titles:
            return False
        x, y = target
        self._check_input()
        self.task._event("refresh", slot=slot + 1, x=x, y=y)
        self.last_refresh_started = self.now()
        self._click_point(x, y)
        self._force_ocr_slots.add(slot)

    def claim_slot(self, slot: int):
        if type(slot) is not int or not 0 <= slot < 5:
            raise ValueError("Invalid daily card slot")
        frame = self._capture()
        if not self.task._vision.is_daily(frame):
            raise DailyError("page_lost", "领奖前未确认青崖书")
        states = self._card_states(frame)
        if states is None or not states[slot].completed:
            raise DailyError("claim_target", f"第 {slot + 1} 张卡片的完成状态已变化")
        if not self._last_completed_slots <= frozenset(i for i, state in enumerate(states) if state.completed):
            raise DailyError("completed_changed", "领奖前其他已完成卡位的状态发生变化")
        expected = self.task._last_titles
        fresh_titles = self._read_titles(frame)
        if expected is not None and any(old is not None and new is not None and old != new
                                        for old, new in zip(expected, fresh_titles)):
            raise DailyError("completed_changed", "领奖前卡片标题发生变化，停止点击")
        target = states[slot].claim_target
        if target is None:
            return False
        height, width = frame.shape[:2]
        if (target.width <= 0 or target.height <= 0 or target.x < 0 or target.y < 0
                or target.x + target.width > width or target.y + target.height > height):
            raise DailyError("claim_target", "领奖位置超出游戏客户区，停止点击")
        self._check_input()
        self.task._event("existing_card_claim", slot=slot + 1, confidence=target.confidence)
        self._click_point(target.x + target.width // 2, target.y + target.height // 2)
        return True

    def dismiss_claim_reward(self):
        frame = self._capture()
        observed = self.task._activity_vision.observe(
            frame,
            ocr=self._status_ocr,
            native_find=self._native_feature,
            ocr_text=lambda roi: self._ocr_text(frame, roi),
        )
        target = observed.targets.get("reward_popup_dismiss") if observed.page == "unknown" else None
        if target is None:
            return False
        self._check_input()
        self.task._event("claim_reward_popup_dismiss")
        self._click_point(target.x + target.width // 2, target.y + target.height // 2)
        return True

    def clear_obstruction(self):
        frame = self._capture()
        target = self.task._vision.obstruction_clear_target(frame)
        if target is None:
            self.task._event("obstruction_clear_unavailable")
            if self._smart_recovery_active():
                outcome = self.try_ai_recover_obstruction(
                    expected_state="逆水寒青崖书界面或主界面，无任何弹窗或奖励浮层遮挡",
                    reason="确定性弹窗清理未找到关闭目标",
                    error_state="obstruction",
                    force_consult_first=True,
                )
                if outcome is not None and outcome.recovered:
                    if outcome.tier == "L2_ai":
                        notify_task_event(
                            self.task,
                            status="AI 自愈恢复",
                            detail=outcome.reason or "AI 视觉接管已清理未知遮挡弹窗",
                            title="青崖书 AI 自愈恢复",
                            error=False,
                            manual_stop=False,
                        )
                    return True
                if outcome is not None and outcome.manual:
                    setattr(self.task, "_last_interruption_manual", True)
                    raise DailyError("stopped", outcome.reason or "检测到人工操作，任务已停止")
            return False
        self.task._event("clear_obstruction", x=target[0], y=target[1])
        self._click_point(*target)
        return True

    def _click_point(self, x: int, y: int):
        self._check_input()
        self._emit_click_point(x, y)

    def _emit_click_point(self, x: int, y: int):
        self.smart_recovery.record_automation_input()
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

    def sleep(self, seconds: float):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self.stopped():
                raise DailyError("stopped", "任务已停止或暂停")
            time.sleep(min(0.05, deadline - time.monotonic()))

    def now(self):
        return time.monotonic()

    def status(self, label: str, completed: int):
        labels = {"daily_entry": "进入青崖书", "daily_refresh": "刷新未匹配卡片",
                  "daily_locked": "已保留目标卡片", "daily_complete": "已完成卡片和剩余卡位已确认",
                  "daily_existing_complete": "已完成卡片已保留", "daily_claim": "领取已完成卡片奖励",
                  "daily_stopped": "已停止"}
        self.task.info_set("current state", labels.get(label, label))
        self.task.info_set("matched cards", completed)
        self.task._event("workflow", state=label, matched=completed)


_ACTIVITY_PAGES_ZH = {
    "daily": "青崖书", "main": "主界面", "moments": "朋友圈", "affection": "好感度",
    "meeting": "会面", "gift_grid": "礼物列表", "gift_confirm": "赠礼确认",
    "party_list": "派对列表", "party_join": "派对加入", "party_intro": "派对说明",
    "party_scene": "派对场景", "party_exit_confirm": "退出派对确认", "flying": "加载画面",
    "camera": "相机", "photo_preview": "照片预览", "town_intro": "小镇说明",
    "town_scene": "小镇场景", "unknown": "未识别页面",
}


def _display_error(error):
    message = getattr(error, "description", str(error))
    for page, label in _ACTIVITY_PAGES_ZH.items():
        message = re.sub(r"\b" + re.escape(page) + r"\b", label, message)
    return message


class OkDailyActivityBackend(OkDailyBackend):
    """Fresh-frame activity adapter sharing capture and input protection."""

    CLICK_PAGES = {
        **{f"task_{task}": "daily" for task in ACTIVITY_ORDER},
        **{f"claim_{task}": "daily" for task in ACTIVITY_ORDER},
        "daily_progress_reward": "daily", "weekly_progress_reward": "daily",
        **{f"weekly_progress_reward_{tier}": "daily" for tier in WEEKLY_MILESTONES},
        "reward_popup_dismiss": "unknown",
        "close_main_menu": "unknown",
        "moments_like": "moments", "affection_character": "affection",
        "meet": "affection", "gift": "meeting", "first_gift": "gift_grid",
        "send_gift": "gift_grid", "confirm_gift": "gift_confirm",
        "party_first": "party_list", "party_join": "party_join",
        "party_intro_dismiss": "party_intro", "party_exit": "party_scene",
        "confirm_exit": "party_exit_confirm", "photo_close": "photo_preview",
        "town_intro_dismiss": "town_intro", "town_claim": "town_scene",
    }

    def __init__(self, task, *, smart_recovery=None):
        super().__init__(task, smart_recovery=smart_recovery)
        self._activity_observation = None

    def _activity_ocr(self, pattern_regex, roi):
        return self._status_ocr(pattern_regex, roi)

    def observe_activity(self):
        frame = self._capture()
        observation = self.task._activity_vision.observe(
            frame,
            ocr=self._activity_ocr,
            native_find=self._native_feature,
            ocr_text=lambda roi: self._ocr_text(frame, roi),
        )
        self._check_input()
        previous = self._activity_observation
        if previous is None or (previous.page, previous.completed, previous.progress) != (
                observation.page, observation.completed, observation.progress):
            self.task._event("activity_page", page=observation.page,
                             completed=sorted(observation.completed), progress=observation.progress)
        self._activity_observation = observation
        return observation

    def click_activity(self, key):
        previous = self._activity_observation
        expected = self.CLICK_PAGES.get(key)
        if previous is None or expected is None or previous.page != expected or key not in previous.targets:
            raise DailyActivityError("activity_target", "尚未确认当前页面的操作目标")
        fresh = self.observe_activity()
        if fresh.page != expected or key not in fresh.targets:
            raise ActivityTargetChanged()
        if key == "moments_like" and fresh.liked is not previous.liked:
            raise ActivityTargetChanged()
        target = fresh.targets[key]
        height, width = self.task._last_frame.shape[:2]
        if (target.width <= 0 or target.height <= 0
                or not (0 <= target.x < target.x + target.width <= width
                        and 0 <= target.y < target.y + target.height <= height)):
            raise DailyActivityError("activity_target", "识别目标超出游戏客户区")
        self._check_input()
        self.task._event("activity_click", key=key, page=fresh.page,
                         x=target.x, y=target.y, confidence=target.confidence)
        self._click_point(target.x + target.width // 2, target.y + target.height // 2)
        self._check_input()

    def clear_activity_obstruction(self, state: str, obs) -> bool:
        """Dismiss known overlays first, then fall back to AI when stalled in an activity wait."""
        if obs.page == "unknown":
            for key in ("reward_popup_dismiss", "close_main_menu"):
                target = obs.targets.get(key)
                if target is not None:
                    self._check_input()
                    self.task._event("activity_obstruction_dismiss", state=state, key=key)
                    self._click_point(target.x + target.width // 2, target.y + target.height // 2)
                    self._check_input()
                    return True
        if self.task._vision.obstruction_clear_target(self.task._last_frame) is not None:
            if self.clear_obstruction():
                return True
        if not self._smart_recovery_active():
            return False
        expected_page = self.CLICK_PAGES.get(state)
        page_desc = _ACTIVITY_PAGES_ZH.get(expected_page, "当前日课活动界面") if expected_page else "青崖书、日课活动或主界面"
        outcome = self.try_ai_recover_obstruction(
            expected_state=f"逆水寒{page_desc}，已关闭所有突发弹窗/广告/邀请/奖励浮层且目标控件清晰可见",
            reason=f"日课等待 {state} 时画面滞留于 {obs.page}",
            error_state=state,
            force_consult_first=True,
        )
        if outcome is not None and outcome.recovered:
            if outcome.tier == "L2_ai":
                notify_task_event(
                    self.task,
                    status="AI 自愈恢复",
                    detail=outcome.reason or "AI 视觉接管已清理活动途中弹窗，继续执行日课",
                    title="青崖书 AI 自愈恢复",
                    error=False,
                    manual_stop=False,
                )
            return True
        if outcome is not None and outcome.manual:
            setattr(self.task, "_last_interruption_manual", True)
            raise DailyActivityError("stopped", outcome.reason or "检测到人工操作，任务已停止")
        return False

    def press_key(self, key):
        if key not in {"f1", "f2", "esc", "enter"}:
            raise DailyActivityError("activity_key", "不支持的每日任务按键")
        self._check_input()
        self.smart_recovery.record_automation_input()
        self.task._event("activity_press", key=key)
        interaction = self.task.executor.interaction
        try:
            self.task.send_key_down(key)
            self.sleep(.12)
        finally:
            # Key-up must survive pause/focus loss after key-down.
            release_key(interaction, key)
            self.smart_recovery.record_automation_input()
        self._check_input()

    def status(self, label, completed):
        prefix, _, task = label.partition(":")
        labels = {"daily_activity": f"正在完成：{task}",
                  "daily_resume": f"正在接续：{_ACTIVITY_PAGES_ZH.get(task, '关闭弹窗')}",
                  "daily_activity_completed": f"已完成：{task}",
                  "daily_activity_skipped": f"已完成，跳过：{task}",
                  "daily_activities_complete": "今日剩余日课已完成",
                  "daily_activities_stopped": "已停止"}
        if prefix not in labels:
            super().status(label, completed)
            return
        self.task.info_set("current state", labels[prefix])
        self.task.info_set("已完成日课", completed)
        self.task._event("activity_workflow", state=label, completed=completed)
        self.task._save_frame(prefix + ("_" + task if task else ""))


__all__ = ["NshmDailyTask", "OkDailyBackend", "OkDailyActivityBackend"]
