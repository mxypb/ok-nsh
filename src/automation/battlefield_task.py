"""OK-Script native task adapter for automated Passion Battlefield (自动激情战场)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from threading import Event, Lock, Thread
import time
from uuid import uuid4

from ok import BaseTask, Logger
from ok.task.exceptions import TaskDisabledException

from src.notifications import notify_task_event
from src.recovery import SmartRecoveryManager, get_ai_recovery_config

from .battlefield_flow import BattlefieldError, BattlefieldFlow, BattlefieldSettings
from .battlefield_vision import BattlefieldVision
from .farm_flow import Target
from .game_focus import activate_game
from .native_runtime import save_frame, verify_game_target
from .native_safety import FrameUnavailable, normalize_frame, release_key, release_left_button


logger = Logger.get_logger(__name__)

KEY_TARGET_MATCHES = "目标场数"
KEY_ATTACK_KEY = "自动攻击按键"
KEY_TAB_INTERVAL = "Tab 寻敌间隔（秒）"
KEY_MATCH_TIMEOUT = "匹配等待上限（秒）"
KEY_BATTLE_TIMEOUT = "单场战斗上限（秒）"

_RESUMABLE_PAGES = frozenset({
    "revive_invite",
    "downed",
    "reviving",
    "match_ready",
    "ready_accepted",
    "post_match_matching",
    "post_match_summary",
    "match_finish",
    "battle_countdown",
    "battle_active",
    "lobby_matching",
    "match_lobby",
    "arena_select",
    "main_menu",
    "main",
})


def _is_battlefield_manual_stop(task, error=None) -> bool:
    if getattr(task, "_last_interruption_manual", False):
        return True
    if isinstance(error, TaskDisabledException):
        return True
    exit_fn = getattr(task, "exit_is_set", None)
    if callable(exit_fn) and exit_fn():
        return True
    if not getattr(task, "enabled", True) or getattr(task, "paused", False):
        return True
    executor = getattr(task, "executor", None)
    if executor is not None:
        if getattr(executor, "paused", False):
            return True
        job = getattr(executor, "current_job", None)
        if job is not None and getattr(job, "cancel_requested", False):
            return True
    return False


class NshmBattlefieldTask(BaseTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "自动激情战场"
        self.description = (
            "主界面按 Esc 进入竞技激情战场匹配并空格就位；"
            "倒计时结束后 W+Tab 寻敌，锁定后松开移动并持续按住 E，失锁后 WASD+Tab 搜敌，自动接受再起与续排下一场"
        )
        self.enable_after_start = False
        self.default_config.update({
            KEY_TARGET_MATCHES: 0,
            KEY_ATTACK_KEY: "e",
            KEY_TAB_INTERVAL: 0.5,
            KEY_MATCH_TIMEOUT: 300.0,
            KEY_BATTLE_TIMEOUT: 1200.0,
        })
        self.config_description.update({
            KEY_TARGET_MATCHES: "完成指定场数后自动停止；设为 0 表示持续挂机直到手动停止",
            KEY_ATTACK_KEY: "锁定敌人后持续按住的自动攻击键位，默认 e（请与游戏内一键连招快捷键一致）",
            KEY_TAB_INTERVAL: "未锁定目标时点按 Tab 切目标的时间间隔（秒），默认 0.5",
            KEY_MATCH_TIMEOUT: "单次排队匹配或等待下一场匹配的最长等待秒数",
            KEY_BATTLE_TIMEOUT: "单场激情战场最长战斗时间上限（秒）",
        })
        self.config_type.update({
            KEY_TARGET_MATCHES: {"min": 0, "max": 999},
            KEY_TAB_INTERVAL: {"min": 0.2, "max": 5.0},
            KEY_MATCH_TIMEOUT: {"min": 30, "max": 3600},
            KEY_BATTLE_TIMEOUT: {"min": 120, "max": 3600},
        })
        self._vision: BattlefieldVision | None = None
        self._last_frame = None
        self._run_dir = None
        self._last_interruption_manual = False
        self._recent_events: list[str] = []

    @property
    def project_root(self):
        return Path(__file__).resolve().parents[2]

    def _event(self, event: str, **details) -> None:
        logger.info(f"battlefield {event}: {details}")
        recent = getattr(self, "_recent_events", None)
        if isinstance(recent, list):
            recent.append(f"{event}: {details}"[:160])
            if len(recent) > 20:
                del recent[:-20]
        if self._run_dir is not None:
            with (self._run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(
                    json_dumps({"time": datetime.now().isoformat(), "event": event, **details}) + "\n"
                )

    def _save_frame(self, label: str) -> None:
        save_frame(self, label)

    def run(self) -> bool:
        self._last_frame = None
        self._last_interruption_manual = False
        self._recent_events = []
        self._run_dir = self.project_root / "runs" / (
            datetime.now().strftime("%Y%m%d_%H%M%S") + "_battlefield_" + uuid4().hex[:8]
        )
        self._run_dir.mkdir(parents=True, exist_ok=False)
        target_matches = self.config.get(KEY_TARGET_MATCHES, 0)
        attack_key = str(self.config.get(KEY_ATTACK_KEY, "e")).strip().lower()
        tab_interval = float(self.config.get(KEY_TAB_INTERVAL, 0.5))
        match_timeout = float(self.config.get(KEY_MATCH_TIMEOUT, 300.0))
        battle_timeout = float(self.config.get(KEY_BATTLE_TIMEOUT, 1200.0))
        completed = 0
        try:
            settings = BattlefieldSettings(
                target_matches=target_matches,
                attack_key=attack_key,
                tab_interval=tab_interval,
                match_timeout=match_timeout,
                battle_timeout=battle_timeout,
            )
            self._vision = BattlefieldVision(
                self.project_root / "assets" / "battlefield",
                self.project_root / "assets" / "nshm_features",
            )
            verify_game_target(self)
            activate_game(self.executor.interaction)
            backend = OkBattlefieldBackend(self, attack_key=settings.attack_key)
            with backend:
                flow = BattlefieldFlow(backend, settings)
                success = flow.run()
                completed = flow.completed_matches
            self._event("complete" if success else "stopped", completed=completed)
            progress = (
                f"已完成 {completed}/{target_matches} 场"
                if target_matches > 0
                else f"已完成 {completed} 场"
            )
            if success:
                self._save_frame("complete")
                self.info_set("状态", f"已完成（{progress}）")
                notify_task_event(
                    self,
                    status="已完成",
                    detail=f"自动激情战场已完成目标场数：{progress}",
                    title=self.name,
                    progress=progress,
                    error=False,
                    manual_stop=False,
                )
            else:
                self.info_set("状态", "已手动停止")
                notify_task_event(
                    self,
                    status="已手动停止",
                    detail="任务已手动停止",
                    title=self.name,
                    progress=progress,
                    error=False,
                    manual_stop=True,
                )
            return success
        except TaskDisabledException:
            self.info_set("状态", "已停止")
            notify_task_event(
                self,
                status="已手动停止",
                detail="任务已手动停止",
                title=self.name,
                error=False,
                manual_stop=True,
            )
            raise
        except (BattlefieldError, FrameUnavailable, OSError, RuntimeError, ValueError) as error:
            manual_stop = _is_battlefield_manual_stop(self, error)
            self._event("error", message=str(error), manual_stop=manual_stop)
            self._save_frame("error")
            self.info_set("状态", f"已停止：{error}")
            notify_task_event(
                self,
                status="已手动停止" if manual_stop else "异常中断",
                detail=str(error),
                title=self.name,
                frame=None if manual_stop else getattr(self, "_last_frame", None),
                error=not manual_stop,
                manual_stop=manual_stop,
            )
            self.disable()
            return False


def json_dumps(data: dict) -> str:
    import json
    return json.dumps(data, ensure_ascii=False)


class OkBattlefieldBackend:
    """Native Windows capture/input backend with watchdog key-release and L0/L1/L2 recovery."""

    def __init__(self, task: NshmBattlefieldTask, *, attack_key: str = "e", smart_recovery=None):
        self.task = task
        self.attack_key = str(attack_key or "e").strip().lower()
        self.executor = task.executor
        self.interaction = self.executor.interaction
        self.window = self.interaction.hwnd_window
        self.hwnd = self.window.hwnd
        self.job = getattr(self.executor, "current_job", None)
        self.last_frame = None
        self._lock = Lock()
        self._done = Event()
        self._attack_held = False
        self._move_key: str | None = None
        self._confirmed_at = 0.0
        self._failure: str | None = None
        self._focus_lost_during_hold = False
        self._last_report: tuple[str, int] | None = None
        self._frame_ocr_cache: dict | None = None
        self._custom_smart_recovery = smart_recovery is not None
        self.smart_recovery = smart_recovery or SmartRecoveryManager(event_logger=self._smart_recovery_event)
        self._recovering_focus = False
        self._watch = Thread(target=self._watch_hold, name="nshm-battlefield-key-release", daemon=True)

    def _smart_recovery_active(self) -> bool:
        return self._custom_smart_recovery or (get_ai_recovery_config() is not None)

    def _smart_recovery_event(self, event_name: str, details: dict) -> None:
        info_set = getattr(self.task, "info_set", None)
        if callable(info_set):
            if event_name == "l0_manual_focus_switch":
                idle_sec = details.get("idle_target_sec", 0)
                if idle_sec:
                    info_set("状态", f"检测到人工切窗，空闲 {idle_sec:g} 秒后自动切回")
                else:
                    info_set("状态", "检测到人工切窗，等待手动切回游戏")
            elif event_name == "l2_ai_start":
                info_set("状态", f"AI 视觉接管恢复中（第 {details.get('intervention', 1)} 次）")
        event_fn = getattr(self.task, "_event", None)
        if callable(event_fn):
            event_fn(event_name, **details)

    def __enter__(self):
        self._watch.start()
        return self

    def __exit__(self, *exc):
        try:
            self.release_all()
        finally:
            self._done.set()
            self._watch.join()

    def stopped(self) -> bool:
        return bool(
            self.task.exit_is_set()
            or not self.task.enabled
            or self.task.paused
            or self.executor.paused
            or (self.job is not None and getattr(self.job, "cancel_requested", False))
        )

    def _focused(self) -> bool:
        return bool(
            self.executor.interaction is self.interaction
            and self.window.hwnd == self.hwnd
            and self.window.is_foreground()
        )

    def _try_activate_game(self) -> None:
        try:
            verify_game_target(self.task)
        except Exception:
            return
        activate_game(self.interaction)

    def _recovery_wait(self, seconds: float) -> None:
        deadline = self.now() + max(0.0, float(seconds))
        while self.now() < deadline:
            if self.stopped():
                raise TaskDisabledException()
            remaining = deadline - self.now()
            if remaining <= 0.0:
                break
            self._done.wait(min(0.05, remaining))

    def _check(self) -> None:
        if self.stopped():
            raise TaskDisabledException()
        self.executor.check_enabled(check_pause=False)
        with self._lock:
            failure = self._failure
            focus_lost_flag = self._focus_lost_during_hold
            self._focus_lost_during_hold = False
        if failure:
            raise RuntimeError(failure)
        if focus_lost_flag or not self._focused():
            self.release_all()
            if not self._smart_recovery_active() or self._recovering_focus:
                raise RuntimeError("逆水寒失去前台焦点")
            self._recovering_focus = True
            try:
                outcome = self.smart_recovery.recover_focus(
                    task_name=str(getattr(self.task, "name", "自动激情战场")),
                    is_focused=self._focused,
                    refocus_game=self._try_activate_game,
                    check_cancelled=self.stopped,
                    wait_fn=self._recovery_wait,
                    release_inputs=self.release_all,
                    expected_state="逆水寒主界面、竞技匹配界面或激情战场界面，无弹窗遮挡",
                    capture_frame=self._capture_frame_for_ai,
                    execute_click=self._ai_execute_click,
                    execute_key=self._ai_execute_key,
                    verify_resumable=self._verify_battlefield_resumable,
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
                        detail=outcome.reason or "AI 视觉接管已恢复画面，继续激情战场",
                        title=str(getattr(self.task, "name", "自动激情战场")),
                        error=False,
                        manual_stop=False,
                    )
                return
            if outcome.manual:
                setattr(self.task, "_last_interruption_manual", True)
                raise RuntimeError(outcome.reason or "检测到人工操作，任务已停止")
            raise RuntimeError(outcome.reason or "逆水寒失去前台焦点")

    def _ocr(self, pattern: str, roi: tuple[float, float, float, float]) -> Target | None:
        frame = self.last_frame
        if frame is None:
            return None
        key = (pattern, tuple(roi))
        cache = self._frame_ocr_cache
        if cache is not None and key in cache:
            boxes = cache[key]
        else:
            try:
                boxes = self.task.ocr(
                    x=roi[0],
                    y=roi[1],
                    to_x=roi[2],
                    to_y=roi[3],
                    match=re.compile(pattern),
                    threshold=0.65,
                    frame=frame,
                )
            except Exception as error:
                logger.warning(f"battlefield OCR failed: {error}")
                return None
            if cache is not None:
                cache[key] = boxes
        if not boxes:
            return None
        box = max(boxes, key=lambda item: item.confidence)
        return Target(box.x, box.y, box.width, box.height, float(box.confidence), text=box.name)

    def observe(self):
        self._check()
        frame = normalize_frame(self.executor.next_frame(time_out=0.8))
        self._check()
        if not 1.65 <= frame.shape[1] / frame.shape[0] <= 1.95:
            raise FrameUnavailable("无法识别当前游戏画面，建议使用 16:9 游戏窗口")
        self.last_frame = frame
        setattr(self.task, "_last_frame", frame)
        with self._lock:
            self._confirmed_at = self.now()
        self._frame_ocr_cache = {}
        try:
            obs = self.task._vision.observe(frame, self._ocr)
        finally:
            self._frame_ocr_cache = None
        with self._lock:
            self._confirmed_at = self.now()
        self._check()
        return obs

    def _emit_click(self, x: int, y: int) -> None:
        self.smart_recovery.record_automation_input()
        if any(cls.__name__ == "PyDirectInteraction" for cls in type(self.interaction).__mro__):
            import pydirectinput
            try:
                self.interaction.mouse_down(x, y, key="left")
                time.sleep(0.12)
            finally:
                pydirectinput.mouseUp(button="left")
                self.smart_recovery.record_automation_input()
        else:
            try:
                self.task.click(x, y)
            finally:
                release_left_button(self.interaction)
                self.smart_recovery.record_automation_input()

    def click(self, target: Target) -> None:
        self._check()
        frame = self.last_frame
        if frame is None:
            raise FrameUnavailable("点击前未获取到画面")
        height, width = frame.shape[:2]
        if (
            target.width <= 0
            or target.height <= 0
            or not (0 <= target.x < target.x + target.width <= width and 0 <= target.y < target.y + target.height <= height)
        ):
            raise RuntimeError("点击目标超出游戏客户区")
        x = target.x + target.width // 2
        y = target.y + target.height // 2
        self.task._event("click", x=x, y=y, confidence=round(float(target.confidence), 3))
        self._emit_click(x, y)

    def press(self, key: str) -> None:
        self._check()
        self.smart_recovery.record_automation_input()
        self.task._event("press", key=key)
        try:
            self.task.send_key(key, down_time=0.10)
        finally:
            self._release_key_safe(key)
            self.smart_recovery.record_automation_input()

    def _release_key_safe(self, key: str) -> None:
        post = getattr(self.interaction, "post_interaction", None)
        if post is None:
            release_key(self.interaction, key)
        else:
            try:
                release_key(post, key)
            finally:
                self.interaction.send_key_up(key)

    def set_move_key(self, key: str | None) -> None:
        target_key = key.strip().lower() if isinstance(key, str) and key.strip() else None
        if target_key == self._move_key:
            return
        self._check()
        with self._lock:
            prev = self._move_key
            if prev is not None:
                self._release_key_safe(prev)
                self._move_key = None
                self.smart_recovery.record_automation_input()
            if target_key is not None:
                if self.stopped() or not self._focused():
                    return
                self._confirmed_at = self.now()
                self.smart_recovery.record_automation_input()
                self.task.send_key_down(target_key)
                self._move_key = target_key
                self.task._event("move_down", key=target_key)

    def hold_attack_start(self) -> None:
        self._check()
        with self._lock:
            if self._attack_held:
                self._confirmed_at = self.now()
                return
            if self.stopped() or not self._focused():
                raise RuntimeError("逆水寒失去前台焦点")
            self._confirmed_at = self.now()
            self._attack_held = True
            self.smart_recovery.record_automation_input()
            self.task.send_key_down(self.attack_key)
            self.task._event("attack_down", key=self.attack_key)

    def hold_attack_refresh(self) -> None:
        with self._lock:
            if self._attack_held:
                self._confirmed_at = self.now()

    def release_attack(self) -> None:
        with self._lock:
            if not self._attack_held:
                return
            try:
                self._release_key_safe(self.attack_key)
            finally:
                self._attack_held = False
                self.smart_recovery.record_automation_input()
                self.task._event("attack_up", key=self.attack_key)

    def release_all(self) -> None:
        with self._lock:
            self._release_all_locked()

    def drag_camera(self, dx: int, dy: int = 0) -> None:
        """Hold left mouse button on a safe screen zone and drag smoothly to rotate camera."""
        self._check()
        frame = self.last_frame
        if frame is None:
            return
        height, width = frame.shape[:2]
        scaled_dx = round(int(dx) * (width / 2560.0))
        scaled_dy = round(int(dy) * (height / 1440.0))
        if dx != 0 and scaled_dx == 0:
            scaled_dx = 1 if dx > 0 else -1
        start_x = round(width * 0.50)
        start_y = round(height * 0.42)
        end_x = max(round(width * 0.14), min(round(width * 0.86), start_x + scaled_dx))
        end_y = max(round(height * 0.22), min(round(height * 0.65), start_y + scaled_dy))
        if end_x == start_x and end_y == start_y:
            return

        use_pydirect = any(cls.__name__ == "PyDirectInteraction" for cls in type(self.interaction).__mro__)
        steps = 8
        self.task._event("drag_camera", start=(start_x, start_y), end=(end_x, end_y), dx=dx, dy=dy)
        self.smart_recovery.record_automation_input()
        try:
            self.interaction.move(start_x, start_y)
            self.interaction.mouse_down(start_x, start_y, key="left")
            time.sleep(0.03)
            for step in range(1, steps + 1):
                if self.stopped() or not self._focused():
                    break
                with self._lock:
                    self._confirmed_at = self.now()
                cur_x = round(start_x + (end_x - start_x) * step / steps)
                cur_y = round(start_y + (end_y - start_y) * step / steps)
                self.interaction.move(cur_x, cur_y)
                time.sleep(0.02)
        finally:
            if use_pydirect:
                import pydirectinput
                try:
                    pydirectinput.mouseUp(button="left")
                except Exception:
                    release_left_button(self.interaction)
            else:
                release_left_button(self.interaction)
            self.smart_recovery.record_automation_input()

    def _release_all_locked(self) -> None:
        if self._attack_held:
            try:
                self._release_key_safe(self.attack_key)
            finally:
                self._attack_held = False
                self.smart_recovery.record_automation_input()
        if self._move_key is not None:
            moved = self._move_key
            try:
                self._release_key_safe(moved)
            finally:
                self._move_key = None
                self.smart_recovery.record_automation_input()

    def _watch_hold(self) -> None:
        while not self._done.wait(0.08):
            with self._lock:
                if not self._attack_held and self._move_key is None:
                    continue
                now = self.now()
                if self.stopped() or (now - self._confirmed_at) > 5.0:
                    self._failure = "长按操作期间未能持续确认游戏画面或任务状态"
                elif not self._focused():
                    if self._smart_recovery_active():
                        self._focus_lost_during_hold = True
                    else:
                        self._failure = "长按操作期间游戏失去前台焦点"
                if self._failure or self._focus_lost_during_hold:
                    try:
                        self._release_all_locked()
                    except OSError:
                        logger.warning("battlefield input: retrying key release")

    def _capture_frame_for_ai(self):
        if self.stopped():
            return None
        if not self._focused():
            self._try_activate_game()
        try:
            raw = self.executor.next_frame(time_out=0.8)
            frame = normalize_frame(raw)
        except Exception:
            return None
        self.last_frame = frame
        setattr(self.task, "_last_frame", frame)
        return frame

    def _ai_execute_click(self, nx: float, ny: float) -> None:
        if self.stopped():
            raise TaskDisabledException()
        frame = self.last_frame or self._capture_frame_for_ai()
        if frame is None:
            raise FrameUnavailable("AI 点击前无法获取游戏画面")
        height, width = frame.shape[:2]
        x = int(round(nx * width))
        y = int(round(ny * height))
        if not (0 <= x < width and 0 <= y < height):
            raise RuntimeError("AI 点击坐标超出游戏客户区")
        self._emit_click(x, y)

    def _ai_execute_key(self, key: str) -> None:
        if self.stopped():
            raise TaskDisabledException()
        self.smart_recovery.record_automation_input()
        try:
            self.task.send_key(key, down_time=0.10)
        finally:
            self._release_key_safe(key)
            self.smart_recovery.record_automation_input()

    def _verify_battlefield_resumable(self, frame) -> bool:
        if frame is None or not 1.65 <= frame.shape[1] / frame.shape[0] <= 1.95:
            return False
        self.last_frame = frame
        setattr(self.task, "_last_frame", frame)
        self._frame_ocr_cache = {}
        try:
            obs = self.task._vision.observe(frame, self._ocr)
        finally:
            self._frame_ocr_cache = None
        return obs.page in _RESUMABLE_PAGES

    def try_ai_recover(self, expected_state: str, reason: str) -> bool:
        if not self._smart_recovery_active():
            return False
        self.release_all()
        recent = list(getattr(self.task, "_recent_events", ()))
        if reason:
            recent.append(f"trigger: {reason}"[:160])
        outcome = self.smart_recovery.recover_obstruction(
            task_name=str(getattr(self.task, "name", "自动激情战场")),
            expected_state=expected_state,
            capture_frame=self._capture_frame_for_ai,
            execute_click=self._ai_execute_click,
            execute_key=self._ai_execute_key,
            refocus_game=self._try_activate_game,
            verify_resumable=self._verify_battlefield_resumable,
            check_cancelled=self.stopped,
            wait_fn=self._recovery_wait,
            release_inputs=self.release_all,
            recent_events=recent,
            run_dir=getattr(self.task, "_run_dir", None),
            force_consult_first=True,
        )
        if outcome is not None and outcome.recovered:
            if outcome.tier == "L2_ai":
                notify_task_event(
                    self.task,
                    status="AI 自愈恢复",
                    detail=outcome.reason or "AI 视觉接管已清除遮挡弹窗，继续自动激情战场",
                    title=str(getattr(self.task, "name", "自动激情战场")),
                    error=False,
                    manual_stop=False,
                )
            return True
        if outcome is not None and outcome.manual:
            setattr(self.task, "_last_interruption_manual", True)
            raise RuntimeError(outcome.reason or "检测到人工操作，任务已停止")
        return False

    def status(self, label: str, completed: int) -> None:
        labels = {
            "main": "主界面：按 Esc 打开菜单",
            "main_menu": "菜单界面：点击竞技",
            "arena_select": "竞技界面：选择激情战场",
            "match_lobby": "匹配界面：点击匹配",
            "lobby_matching": "正在匹配中",
            "match_ready": "匹配成功：按空格就位",
            "ready_accepted": "已就位：等待进入战场",
            "battle_countdown": "等待开战倒计时归零",
            "combat_charge": "开战冲锋：按住 W + Tab 寻敌",
            "combat_attack": "已锁定目标：停 Tab 并持续按住 E",
            "combat_search": "未锁定目标：WASD 移动 + Tab 寻敌",
            "revive_invite": "检测到再起提示：点击接受",
            "downed": "角色倒地：处理复活",
            "reviving": "复活过渡中",
            "match_finish": "本场已结束，停止搜索等待结算",
            "post_match_summary": "结算页：等待右下角进入匹配中",
            "post_match_matching": "右下角匹配中：等待下一场",
            "match_completed": "本场完成",
            "unknown": "识别画面中",
        }
        key = (label, completed)
        if self._last_report != key:
            self.task.info_set("状态", labels.get(label, label))
            self.task.info_set("已完成场数", completed)
            self._last_report = key

    @staticmethod
    def now() -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        self._check()
        self._done.wait(max(0.0, float(seconds)))


__all__ = ["NshmBattlefieldTask", "OkBattlefieldBackend"]
