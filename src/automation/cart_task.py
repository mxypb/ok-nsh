"""OK-Script task for the selected supply cart in the battlefield."""
from threading import Event, Lock, Thread
import time

import cv2

from ok import BaseTask, Logger
from ok.task.exceptions import TaskDisabledException

from .cart_flow import run_cart_attack
from .cart_vision import CartVision
from .game_focus import activate_game
from .native_runtime import verify_game_target
from .native_safety import FrameUnavailable, normalize_frame, release_key


logger = Logger.get_logger(__name__)
GOAL_SETTING = "目标金戈点"
DEFAULT_GOAL = 20000
ATTACK_HOLD_SECONDS = 5.0


class NshmCartTask(BaseTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "八荒会战自动攻击辎重车"
        self.description = "Tab 搜索辎重车，选中后长按 E 5 秒启动连招，顶部血条消失后继续搜索"
        self.enable_after_start = False
        self.default_config[GOAL_SETTING] = DEFAULT_GOAL
        self.config_description[GOAL_SETTING] = "达到此金戈点数后自动停止，默认 20000"

    def run(self):
        try:
            goal = self.config.get(GOAL_SETTING, DEFAULT_GOAL)
            if type(goal) is not int or goal <= 0:
                raise ValueError("目标金戈点须为正整数")
            verify_game_target(self)
            activate_game(self.executor.interaction)
            backend = OkCartBackend(self)
            with backend:
                result = run_cart_attack(backend, goal)
            self._finished(result, goal)
            return result.reason == "goal"
        except TaskDisabledException:
            self.info_set("状态", "已停止")
            raise
        except (FrameUnavailable, OSError, RuntimeError, ValueError) as error:
            self.info_set("状态", f"已停止：{error}")
            self.notification(str(error), title=self.name, error=True, tray=True)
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
        self.notification(message, title=self.name, error=result.reason != "goal", tray=True)
        if result.reason == "no_cart":
            Thread(target=_timeout_popup, args=(message, self.name), daemon=True).start()


def _timeout_popup(message, title):
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, message, title, 0x30 | 0x10000)


class OkCartBackend:
    """Use the configured Windows interaction and its native game capture."""
    def __init__(self, task):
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
        self._watch = Thread(target=self._watch_hold, name="nshm-cart-key-release", daemon=True)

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

    def _check(self):
        if self._cancelled():
            raise TaskDisabledException()
        self.executor.check_enabled(check_pause=False)
        if self._failure:
            raise RuntimeError(self._failure)
        if not self._focused():
            raise RuntimeError("逆水寒失去前台焦点")

    def observe(self):
        self._check()
        frame = normalize_frame(self.executor.next_frame(time_out=.8))
        self._check()
        if not 1.65 <= frame.shape[1] / frame.shape[0] <= 1.95:
            raise FrameUnavailable("无法识别当前游戏画面，建议使用 16:9 游戏窗口")
        self.last_frame = frame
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
        return self.task.ocr(frame=crop, threshold=.73)

    def tab(self):
        self._check()
        self.task.send_key("tab", down_time=.10)
        logger.info("cart input: tab")

    def start_combo(self):
        with self._lock:
            self._check()
            if self._holding:
                raise RuntimeError("前一次连招按键尚未松开")
            now = self.now()
            self._holding = True
            self._confirmed_at = now
            self._attack_ends_at = now + ATTACK_HOLD_SECONDS
            self.task.send_key_down("e")
            logger.info("cart input: E down")

    def refresh_combo_hold(self):
        with self._lock:
            self._check()
            if not self._holding:
                return False
            now = self.now()
            if now >= self._attack_ends_at:
                self._release_locked()
                return False
            self._confirmed_at = now
            return True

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
        self._holding = False
        logger.info("cart input: E up")

    def _watch_hold(self):
        # Native capture/OCR can block independently of the task loop.
        while not self._done.wait(.08):
            with self._lock:
                if not self._holding:
                    continue
                now = self.now()
                if self._cancelled() or not self._focused() or now - self._confirmed_at > 1.6:
                    self._failure = "攻击期间未能持续确认游戏画面或前台焦点"
                if self._failure or now >= self._attack_ends_at:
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
