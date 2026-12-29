"""OK-Script task for the selected supply cart in the battlefield."""
from datetime import datetime
from pathlib import Path
from threading import Event, Lock, Thread
import time
from uuid import uuid4

import cv2

from ok import BaseTask, Logger
from ok.task.exceptions import TaskDisabledException

from src.notifications import notify_task_event
from src.recovery import SmartRecoveryManager, get_ai_recovery_config

from .cart_flow import run_cart_attack
from .cart_vision import CartVision
from .game_focus import activate_game
from .native_runtime import verify_game_target
from .native_safety import FrameUnavailable, normalize_frame, release_key, release_left_button


logger = Logger.get_logger(__name__)
GOAL_SETTING = "目标金戈点"
DEFAULT_GOAL = 20000
ATTACK_HOLD_SECONDS = 5.0


def _is_cart_manual_stop(task) -> bool:
    if getattr(task, "_last_interruption_manual", False):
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


class NshmCartTask(BaseTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "八荒会战自动攻击辎重车"
        self.description = "Tab 搜索辎重车，选中后长按 E 5 秒启动连招，顶部血条消失后继续搜索"
        self.enable_after_start = False
        self.default_config[GOAL_SETTING] = DEFAULT_GOAL
        self.config_description[GOAL_SETTING] = "达到此金戈点数后自动停止，默认 20000"
        self._last_frame = None
        self._last_interruption_manual = False
        self._recent_events = []
        self._run_dir = None

    @property
    def project_root(self):
        return Path(__file__).resolve().parents[2]

    def run(self):
        self._last_frame = None
        self._last_interruption_manual = False
        self._recent_events = []
        self._run_dir = self.project_root / "runs" / (
            datetime.now().strftime("%Y%m%d_%H%M%S") + "_cart_" + uuid4().hex[:8]
        )
        goal = self.config.get(GOAL_SETTING, DEFAULT_GOAL)
        try:
            if type(goal) is not int or goal <= 0:
                raise ValueError("目标金戈点须为正整数")
            verify_game_target(self)
            activate_game(self.executor.interaction)
            backend = OkCartBackend(self)
            with backend:
                consecutive_passive_resumes = 0
                while True:
                    try:
                        result = run_cart_attack(backend, goal)
                    except FrameUnavailable as error:
                        self._last_frame = backend.last_frame
                        backend.release_attack()
                        if backend._smart_recovery_active() and not _is_cart_manual_stop(self):
                            outcome = backend.try_ai_recover_obstruction(
                                expected_state="八荒会战战场界面，能清晰识别战场金戈点与目标血条，无未知弹窗遮挡",
                                reason=f"frame_unavailable: {error}",
                            )
                            if outcome is not None and outcome.recovered:
                                if outcome.tier == "L2_ai":
                                    consecutive_passive_resumes = 0
                                    notify_task_event(
                                        self,
                                        status="AI 自愈恢复",
                                        detail=outcome.reason or "AI 视觉接管已恢复战场画面，继续当前金戈点目标",
                                        title=self.name,
                                        progress=f"目标金戈点 {goal}",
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
                    self._last_frame = backend.last_frame
                    if (
                        result.reason in {"outside", "unreadable"}
                        and backend._smart_recovery_active()
                        and not _is_cart_manual_stop(self)
                    ):
                        backend.release_attack()
                        outcome = backend.try_ai_recover_obstruction(
                            expected_state="八荒会战战场界面，能清晰识别战场金戈点与目标血条，无未知弹窗遮挡",
                            reason=f"cart_result={result.reason}",
                        )
                        if outcome is not None and outcome.recovered:
                            if outcome.tier == "L2_ai":
                                consecutive_passive_resumes = 0
                                notify_task_event(
                                    self,
                                    status="AI 自愈恢复",
                                    detail=outcome.reason or "AI 视觉接管已恢复战场画面，继续当前金戈点目标",
                                    title=self.name,
                                    progress=f"目标金戈点 {goal}",
                                    error=False,
                                    manual_stop=False,
                                )
                            else:
                                consecutive_passive_resumes += 1
                                if consecutive_passive_resumes > 1:
                                    break
                            continue
                        if outcome is not None and outcome.manual:
                            self._last_interruption_manual = True
                            reason = outcome.reason or "检测到人工操作，任务已停止"
                            self.info_set("状态", f"已停止：{reason}")
                            notify_task_event(
                                self,
                                status="已手动停止",
                                detail=reason,
                                title=self.name,
                                progress=f"当前金戈点 {result.points if result.points is not None else '-'}/{goal}",
                                error=False,
                                manual_stop=True,
                            )
                            return False
                    break
            self._finished(result, goal)
            return result.reason == "goal"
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
        except (FrameUnavailable, OSError, RuntimeError, ValueError) as error:
            manual_stop = _is_cart_manual_stop(self)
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
            return False

    def _finished(self, result, goal):
        messages = {
            "goal": f"已达到目标金戈点 {goal}（当前 {result.points}）",
            "respawn": "检测到复活界面，任务已停止",
            "no_cart": "连续 5 分钟未确认辎重车，任务已停止",
            "outside": "没有识别到战场金戈点，任务已停止",
            "unreadable": "无法读出金戈点数值，任务已停止",
        }
        message = messages[result.reason]
        self.info_set("状态", message)
        logger.info(f"cart stopped: {result}")
        is_goal = result.reason == "goal"
        points_label = "-" if result.points is None else result.points
        notify_task_event(
            self,
            status="已完成" if is_goal else "异常中断",
            detail=message,
            title=self.name,
            progress=f"金戈点 {points_label}/{goal}",
            frame=None if is_goal else getattr(self, "_last_frame", None),
            error=not is_goal,
            manual_stop=False,
        )
        if result.reason == "no_cart":
            Thread(target=_timeout_popup, args=(message, self.name), daemon=True).start()


def _timeout_popup(message, title):
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, message, title, 0x30 | 0x10000)


class OkCartBackend:
    """Use the configured Windows interaction and its native game capture."""
    def __init__(self, task, *, smart_recovery=None):
        self.task = task
        self.executor = task.executor
        self.interaction = self.executor.interaction
        self.window = self.interaction.hwnd_window
        self.hwnd = self.window.hwnd
        self.job = self.executor.current_job
        self.vision = CartVision(self._find, self._ocr)
        self.last_frame = None
        self.last_view = None
        self._last_report = None
        self._lock = Lock()
        self._done = Event()
        self._holding = False
        self._confirmed_at = 0.
        self._attack_ends_at = 0.
        self._failure = None
        self._focus_lost_during_hold = False
        self._custom_smart_recovery = smart_recovery is not None
        self.smart_recovery = smart_recovery or SmartRecoveryManager(event_logger=self._smart_recovery_event)
        self._recovering_focus = False
        self._watch = Thread(target=self._watch_hold, name="nshm-cart-key-release", daemon=True)

    def _smart_recovery_active(self) -> bool:
        return self._custom_smart_recovery or (get_ai_recovery_config() is not None)

    def _smart_recovery_event(self, event_name, details):
        recent = getattr(self.task, "_recent_events", None)
        if isinstance(recent, list):
            recent.append(f"{event_name}: {details}"[:160])
            if len(recent) > 20:
                del recent[:-20]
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
        logger.info(f"cart recovery {event_name}: {details}")

    def __enter__(self):
        self._watch.start()
        return self

    def __exit__(self, *exc):
        try:
            self.release_attack()
        finally:
            self._done.set()
            self._watch.join()

    def _cancelled(self):
        return (self.task.exit_is_set() or not self.task.enabled or self.task.paused
                or self.executor.paused or (self.job is not None and self.job.cancel_requested))

    def _focused(self):
        return (self.executor.interaction is self.interaction and self.window.hwnd == self.hwnd
                and self.window.is_foreground())

    def _recovery_wait(self, seconds):
        deadline = self.now() + max(0.0, float(seconds))
        while self.now() < deadline:
            if self._cancelled():
                raise TaskDisabledException()
            remaining = deadline - self.now()
            if remaining <= 0.0:
                break
            self._done.wait(min(0.05, remaining))

    def _try_activate_game(self):
        try:
            verify_game_target(self.task)
        except Exception:
            return
        activate_game(self.interaction)

    def _capture_frame_for_ai(self):
        if self._cancelled():
            return None
        if not self._focused():
            self._try_activate_game()
        try:
            raw = self.executor.next_frame(time_out=.8)
            frame = normalize_frame(raw)
        except Exception:
            return None
        self.last_frame = frame
        setattr(self.task, "_last_frame", frame)
        return frame

    def _ai_execute_click(self, nx: float, ny: float):
        if self._cancelled():
            raise TaskDisabledException()
        frame = self.last_frame
        if frame is None:
            frame = self._capture_frame_for_ai()
        if frame is None:
            raise FrameUnavailable("AI 点击前无法获取游戏画面")
        height, width = frame.shape[:2]
        x = int(round(nx * width))
        y = int(round(ny * height))
        if not (0 <= x < width and 0 <= y < height):
            raise RuntimeError("AI 点击坐标超出游戏客户区")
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

    def _ai_execute_key(self, key: str):
        if self._cancelled():
            raise TaskDisabledException()
        self.smart_recovery.record_automation_input()
        try:
            self.task.send_key(key, down_time=.10)
        finally:
            release_key(self.interaction, key)
            self.smart_recovery.record_automation_input()

    def _verify_cart_resumable(self, frame) -> bool:
        if frame is None:
            return False
        if not 1.65 <= frame.shape[1] / frame.shape[0] <= 1.95:
            return False
        self.last_frame = frame
        setattr(self.task, "_last_frame", frame)
        view = self.vision.observe(frame)
        self.last_view = view
        return bool((view.in_battle and view.points is not None) or view.respawning)

    def try_ai_recover_obstruction(self, *, expected_state: str, reason: str = ""):
        if not self._smart_recovery_active():
            return None
        self.release_attack()
        recent = list(getattr(self.task, "_recent_events", ()))
        if reason:
            recent.append(f"trigger: {reason}"[:160])
        return self.smart_recovery.recover_obstruction(
            task_name=str(getattr(self.task, "name", "八荒会战自动攻击辎重车")),
            expected_state=expected_state,
            capture_frame=self._capture_frame_for_ai,
            execute_click=self._ai_execute_click,
            execute_key=self._ai_execute_key,
            refocus_game=self._try_activate_game,
            verify_resumable=self._verify_cart_resumable,
            check_cancelled=self._cancelled,
            wait_fn=self._recovery_wait,
            release_inputs=self.release_attack,
            recent_events=recent,
            run_dir=getattr(self.task, "_run_dir", None),
            force_consult_first=True,
        )

    def _check(self):
        if self._cancelled():
            raise TaskDisabledException()
        self.executor.check_enabled(check_pause=False)
        with self._lock:
            failure = self._failure
            focus_lost_flag = self._focus_lost_during_hold
            self._focus_lost_during_hold = False
        if failure:
            raise RuntimeError(failure)
        if focus_lost_flag or not self._focused():
            self.release_attack()
            if not self._smart_recovery_active() or self._recovering_focus:
                raise RuntimeError("逆水寒失去前台焦点")
            self._recovering_focus = True
            try:
                outcome = self.smart_recovery.recover_focus(
                    task_name=str(getattr(self.task, "name", "八荒会战自动攻击辎重车")),
                    is_focused=self._focused,
                    refocus_game=self._try_activate_game,
                    check_cancelled=self._cancelled,
                    wait_fn=self._recovery_wait,
                    release_inputs=self.release_attack,
                    expected_state="八荒会战战场界面，能清晰看到战场金戈点与目标血条",
                    capture_frame=self._capture_frame_for_ai,
                    execute_click=self._ai_execute_click,
                    execute_key=self._ai_execute_key,
                    verify_resumable=self._verify_cart_resumable,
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
                        detail=outcome.reason or "AI 视觉接管已恢复战场画面，继续执行",
                        title=str(getattr(self.task, "name", "八荒会战自动攻击辎重车")),
                        error=False,
                        manual_stop=False,
                    )
                return
            if outcome.manual:
                setattr(self.task, "_last_interruption_manual", True)
                raise RuntimeError(outcome.reason or "检测到人工操作，任务已停止")
            raise RuntimeError(outcome.reason or "逆水寒失去前台焦点")

    def observe(self):
        self._check()
        frame = normalize_frame(self.executor.next_frame(time_out=.8))
        self._check()
        if not 1.65 <= frame.shape[1] / frame.shape[0] <= 1.95:
            raise FrameUnavailable("无法识别当前游戏画面，建议使用 16:9 游戏窗口")
        self.last_frame = frame
        setattr(self.task, "_last_frame", frame)
        self.last_view = self.vision.observe(frame)
        self._check()
        return self.last_view

    def _find(self, frame, feature, threshold, vertical_variance, *, horizontal=.018):
        namespace = getattr(self.task, "import_namespace", None)
        name = f"{namespace}/{feature}" if namespace else feature
        return self.task.find_one(name, frame=frame, threshold=threshold,
                                  horizontal_variance=horizontal, vertical_variance=vertical_variance,
                                  use_gray_scale=True)

    def _ocr(self, frame, roi, target_height):
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (round(coordinate * size)
                          for coordinate, size in zip(roi, (width, height, width, height)))
        crop = frame[max(0, y1):y2, max(0, x1):x2]
        if not crop.size:
            return []
        if height < target_height:
            scale = target_height / height
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        return self.task.ocr(frame=crop, threshold=.55)

    def tab(self):
        self._check()
        self.smart_recovery.record_automation_input()
        try:
            self.task.send_key("tab", down_time=.10)
        except Exception:
            release_key(self.interaction, "tab")
            raise
        finally:
            self.smart_recovery.record_automation_input()
        logger.info("cart input: tab")

    def start_combo(self):
        self._check()
        with self._lock:
            if self._cancelled():
                raise TaskDisabledException()
            self.executor.check_enabled(check_pause=False)
            if self._failure:
                raise RuntimeError(self._failure)
            if not self._focused():
                raise RuntimeError("逆水寒失去前台焦点")
            if self._holding:
                raise RuntimeError("前一次连招按键尚未松开")
            now = self.now()
            self._holding = True
            self._confirmed_at = now
            self._attack_ends_at = now + ATTACK_HOLD_SECONDS
            self.smart_recovery.record_automation_input()
            self.task.send_key_down("e")
            logger.info("cart input: E down")

    def refresh_combo_hold(self):
        needs_check = False
        with self._lock:
            if self._cancelled():
                self._release_locked()
                raise TaskDisabledException()
            if self._failure:
                self._release_locked()
                raise RuntimeError(self._failure)
            if self._focus_lost_during_hold or not self._focused():
                self._release_locked()
                needs_check = True
            elif not self._holding:
                return False
            else:
                now = self.now()
                if now >= self._attack_ends_at:
                    self._release_locked()
                    return False
                self._confirmed_at = now
                return True
        if needs_check:
            self._check()
        return False

    def release_attack(self):
        with self._lock:
            self._release_locked()

    def _release_locked(self):
        if not self._holding:
            return
        post = getattr(self.interaction, "post_interaction", None)
        if post is None:
            release_key(self.interaction, "e")
        else:
            # Genshin/ForegroundPostMessage key-down delegates to PostMessage.
            # Its outer key-up deactivates the backend without releasing the key.
            try:
                release_key(post, "e")
            finally:
                self.interaction.send_key_up("e")
        self.smart_recovery.record_automation_input()
        self._holding = False
        logger.info("cart input: E up")

    def _watch_hold(self):
        # Native capture/OCR can block independently of the task loop.
        while not self._done.wait(.08):
            with self._lock:
                if not self._holding:
                    continue
                now = self.now()
                if self._cancelled() or now - self._confirmed_at > 1.6:
                    self._failure = "攻击期间未能持续确认游戏画面或前台焦点"
                elif not self._focused():
                    if self._smart_recovery_active():
                        self._focus_lost_during_hold = True
                    else:
                        self._failure = "攻击期间未能持续确认游戏画面或前台焦点"
                if self._failure or self._focus_lost_during_hold or now >= self._attack_ends_at:
                    try:
                        self._release_locked()
                    except OSError:
                        logger.warning("cart input: retrying E release")

    def report(self, state, points):
        if self._last_report != (state, points):
            self.task.info_set("状态", state)
            self.task.info_set("当前金戈点", "-" if points is None else points)
            self._last_report = state, points

    @staticmethod
    def now():
        return time.monotonic()

    def sleep(self, seconds):
        self._check()
        self._done.wait(seconds)
