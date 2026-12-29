"""Native ok-script task: configurable world messages, stop on leaving chat."""
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import threading
import time
from types import MethodType
from uuid import uuid4

import cv2
import numpy as np
from ok import BaseTask
from ok.task.exceptions import TaskDisabledException

from src.notifications import notify_task_event
from src.recovery import SmartRecoveryManager, get_ai_recovery_config

from .clipboard_bridge import preserved_clipboard, read_clipboard, set_clipboard_text
from .world_chat_flow import ChatError, ChatSettings, ChatStopped, WorldChatFlow
from .game_focus import activate_game
from .native_safety import FrameUnavailable, normalize_frame, read_native_frame, release_key, release_left_button


_MAX_PASTE_ATTEMPTS = 3
_WORLD_CHAT_AI_EXPECTED_STATE = (
    "逆水寒游戏主界面（可见顶部菜单与日常图标）或已打开的世界聊天界面，无突发弹窗遮挡。"
    "安全红线：仅允许关闭遮挡弹窗或回到主界面/世界聊天界面，严禁点击发送按钮、严禁发送任何聊天消息、严禁操作聊天输入框。"
)
_PASTE_FAILURE_MARKERS = (
    "输入框仍为空",
    "无法复制核对输入框",
    "输入框文字与设置不一致",
    "发送按钮或输入内容未确认",
)
_AI_RECOVERABLE_ERROR_MARKERS = (
    "已离开世界聊天发送界面",
    "当前不在主界面或聊天界面",
    "聊天面板已关闭",
    "未能打开或确认世界聊天界面",
) + _PASTE_FAILURE_MARKERS
_PM_ALERT_ENABLED_KEY = "私聊未读提醒"
_PM_ALERT_INTERVAL_KEY = "未读重复提醒间隔（分钟）"
_PM_ALERT_DEFAULT_INTERVAL_MIN = 60.0
_PM_ALERT_MIN_INTERVAL_MIN = 1.0
_PM_ALERT_MAX_INTERVAL_MIN = 1440.0
_PM_BADGE_CONFIRM_FRAMES = 2
_PM_BADGE_CLEAR_FRAMES = 2
_PM_BADGE_MIN_RATIO = 0.04
_PM_BADGE_MIN_PIXELS = 12


def _is_manual_world_chat_stop(task, error) -> bool:
    """L0 manual-stop classifier for WorldChatTask (manual stop/pause/exit vs focus loss/errors)."""
    stop_flag = getattr(task, "_stop_is_manual", None)
    if stop_flag is not None:
        return bool(stop_flag)
    if isinstance(error, TaskDisabledException):
        return True
    if isinstance(error, ChatStopped):
        if getattr(task, "paused", False):
            return True
        executor = getattr(task, "executor", None)
        if executor is not None and getattr(executor, "paused", False):
            return True
        if not getattr(task, "enabled", True):
            return True
        exit_fn = getattr(task, "exit_is_set", None)
        if callable(exit_fn) and exit_fn():
            return True
    return False


def _is_focus_loss_error(task, error) -> bool:
    if _is_manual_world_chat_stop(task, error):
        return False
    if getattr(task, "_submission_pending", False):
        return False
    if getattr(task, "_focus_recovery_exhausted", False):
        return False
    return isinstance(error, ChatStopped) and "失去前台焦点" in str(error)


def _is_ai_recoverable_world_chat_error(task, error) -> bool:
    if _is_manual_world_chat_stop(task, error):
        return False
    if getattr(task, "_submission_pending", False):
        return False
    if not isinstance(error, (ChatStopped, ChatError)):
        return False
    message = str(error)
    return any(marker in message for marker in _AI_RECOVERABLE_ERROR_MARKERS)


def _invoke_task_method(task, name, *args, **kwargs):
    method = getattr(task, name, None)
    if callable(method):
        return method(*args, **kwargs)
    return MethodType(getattr(WorldChatTask, name), task)(*args, **kwargs)


@dataclass
class ChatView:
    opened: bool
    world: bool
    empty: bool
    send: object = None


class WorldChatTask(BaseTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "世界频道自动发言"
        self.description = "回车打开聊天，选择世界并粘贴发言；按间隔发送，支持无哨兵重试与可选智能恢复"
        self.enable_after_start = False
        self.default_config.update({"发言文字": "", "发送间隔（秒）": 30.0,
                                    "持续发送": False, "发送次数": 1,
                                    "粘贴后复制核对": False,
                                    _PM_ALERT_ENABLED_KEY: True,
                                    _PM_ALERT_INTERVAL_KEY: _PM_ALERT_DEFAULT_INTERVAL_MIN})
        self.config_description.update({
            "发言文字": "每次发送的单行文字",
            "发送间隔（秒）": "两次发送之间的等待秒数",
            "持续发送": "开启后持续发送，忽略次数",
            "发送次数": "关闭持续发送时生效",
            "粘贴后复制核对": "默认关闭：每次发送前重写剪贴板并粘贴，确认输入框非空即可；开启后额外用 Ctrl+A/C 读回比对内容，不一致时自动重写剪贴板重试",
            _PM_ALERT_ENABLED_KEY: "世界发言期间检测到左侧私聊图标出现未读橙红圆圈时发送通知，不中断发言",
            _PM_ALERT_INTERVAL_KEY: "未读红圈持续未处理时的重复提醒间隔（分钟）",
        })
        self.config_type.update({"发言文字": {"type": "line_edit"},
                                 "发送间隔（秒）": {"min": .1, "max": 86400},
                                 "发送次数": {"min": 1, "max": 1000000},
                                 _PM_ALERT_INTERVAL_KEY: {"min": 1, "max": 1440}})
        self._last_frame = None
        self._run_dir = None
        self._stop_reason = None
        self._stop_is_manual = None
        self._ctrl_down = False
        self._ctrl_lock = threading.Lock()
        self._ctrl_interaction = None
        self._run_interaction = None
        self._recent_events = []
        self._focus_lost_flag = False
        self._recovering_focus = False
        self._focus_recovery_exhausted = False
        self._submission_pending = False
        self._sent_base = 0
        self._last_submitted_at = None
        self._custom_smart_recovery = False
        self._smart_recovery_auto = False
        self.smart_recovery = None
        self._pm_badge_hit_streak = 0
        self._pm_badge_miss_streak = 0
        self._pm_badge_active = False
        self._pm_last_notified_at = None

    def _feature_name(self, name):
        namespace = getattr(self, "import_namespace", None)
        return f"{namespace}/{name}" if namespace else name

    def activate_target(self):
        """Called before queuing/capture as well as from the executor-owned run."""
        try:
            self._select_game_target()
            if not activate_game(self.executor.interaction):
                raise ChatStopped("无法切换到逆水寒窗口，请确认游戏已启动")
            return True
        except (ChatStopped, OSError) as error:
            self.info_set("状态", "已停止：" + str(error))
            return False

    def _select_game_target(self):
        """Use the host's device selection API if another window was selected."""
        try:
            self._verify_target()
            return
        except ChatStopped:
            pass
        # Native device enumeration drops minimized windows with zero bounds.
        # Restore the unique process-verified game window before asking it to scan.
        import win32con
        import win32gui
        from ok.util.window import find_all_visible_windows
        windows = [window for window in find_all_visible_windows() if window[2].lower() == "nshm.exe"]
        if len(windows) != 1:
            raise ChatStopped("未找到唯一的逆水寒窗口，请先启动游戏或在应用中选择目标")
        if win32gui.IsIconic(windows[0][0]):
            win32gui.ShowWindow(windows[0][0], win32con.SW_RESTORE)
        manager = self.executor.device_manager
        manager.update_pc_device()
        games = [device for device in manager.get_devices()
                 if str(device.get("exe", "")).lower() == "nshm.exe"]
        if len(games) != 1:
            raise ChatStopped("未找到唯一的逆水寒窗口，请先启动游戏或在应用中选择目标")
        manager.set_preferred_device(games[0]["imei"])
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                self._verify_target()
                return
            except ChatStopped:
                if self.exit_is_set():
                    break
                time.sleep(.05)
        raise ChatStopped("逆水寒运行目标切换超时")

    def validate_config(self, key, value):
        if key == "发言文字" and (not isinstance(value, str) or "\n" in value or "\r" in value):
            return "发言文字需为单行文本"
        if key == "发送间隔（秒）":
            try:
                ChatSettings("测试", interval=value)
            except ValueError as error:
                return str(error)
        if key == "发送次数" and (type(value) is not int or value < 1):
            return "发送次数必须是大于零的整数"
        if key == _PM_ALERT_INTERVAL_KEY:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < _PM_ALERT_MIN_INTERVAL_MIN
                or value > _PM_ALERT_MAX_INTERVAL_MIN
            ):
                return "未读重复提醒间隔必须是 1 到 1440 之间的数字（分钟）"

    def _event(self, event, **details):
        recent = getattr(self, "_recent_events", None)
        if isinstance(recent, list):
            recent.append(f"{event}: {details}"[:160])
            if len(recent) > 20:
                del recent[:-20]
        if self._run_dir is not None:
            with (self._run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"time": datetime.now().isoformat(), "event": event,
                                         **details}, ensure_ascii=False) + "\n")

    def _smart_recovery_active(self) -> bool:
        if getattr(self, "_custom_smart_recovery", False):
            return True
        existing = getattr(self, "smart_recovery", None)
        if existing is not None and not getattr(self, "_smart_recovery_auto", False):
            return True
        return get_ai_recovery_config() is not None

    def _get_smart_recovery(self) -> SmartRecoveryManager:
        existing = getattr(self, "smart_recovery", None)
        if existing is not None:
            return existing
        manager = SmartRecoveryManager(
            event_logger=lambda event_name, details: _invoke_task_method(
                self, "_smart_recovery_event", event_name, details
            )
        )
        self.smart_recovery = manager
        self._smart_recovery_auto = True
        return manager

    def _record_automation_input(self) -> None:
        manager = getattr(self, "smart_recovery", None)
        if manager is not None:
            record = getattr(manager, "record_automation_input", None)
            if callable(record):
                record()

    def _smart_recovery_event(self, event_name, details) -> None:
        event_fn = getattr(self, "_event", None)
        if callable(event_fn):
            event_fn(f"recovery_{event_name}", **details)
        else:
            recent = getattr(self, "_recent_events", None)
            if isinstance(recent, list):
                recent.append(f"recovery_{event_name}: {details}"[:160])
                if len(recent) > 20:
                    del recent[:-20]
        info_set = getattr(self, "info_set", None)
        if callable(info_set):
            if event_name == "l0_manual_focus_switch":
                idle_sec = details.get("idle_target_sec", 0)
                if idle_sec:
                    info_set("状态", f"检测到人工切窗，空闲 {idle_sec:g} 秒后自动切回")
                else:
                    info_set("状态", "检测到人工切窗，等待手动切回游戏")
            elif event_name == "l2_ai_start":
                info_set("状态", f"AI 视觉接管恢复中（第 {details.get('intervention', 1)} 次）")

    def _is_cancelled_for_recovery(self) -> bool:
        if getattr(self, "_stop_is_manual", None) is True:
            return True
        exit_fn = getattr(self, "exit_is_set", None)
        if callable(exit_fn) and exit_fn():
            return True
        if not getattr(self, "enabled", True) or getattr(self, "paused", False):
            return True
        executor = getattr(self, "executor", None)
        if executor is not None and getattr(executor, "paused", False):
            return True
        return False

    def _recovery_wait(self, seconds):
        now_fn = getattr(self, "now", None) or time.monotonic
        deadline = now_fn() + max(0.0, float(seconds))
        while now_fn() < deadline:
            if _invoke_task_method(self, "_is_cancelled_for_recovery"):
                raise TaskDisabledException()
            remaining = deadline - now_fn()
            if remaining <= 0.0:
                break
            time.sleep(min(.05, remaining))

    def _is_game_focused(self) -> bool:
        executor = getattr(self, "executor", None)
        interaction = getattr(executor, "interaction", None)
        if interaction is None:
            return False
        original = getattr(self, "_run_interaction", None)
        if original is not None and interaction is not original:
            return False
        return bool(interaction.clickable())

    def _try_refocus_game(self) -> bool:
        try:
            self._verify_target()
            return bool(activate_game(self.executor.interaction))
        except (ChatStopped, OSError):
            return False

    def _capture_frame_for_ai(self):
        if _invoke_task_method(self, "_is_cancelled_for_recovery"):
            return None
        if not _invoke_task_method(self, "_is_game_focused"):
            _invoke_task_method(self, "_try_refocus_game")
        try:
            raw = self.next_frame()
            frame = normalize_frame(raw)
        except Exception:
            return None
        self._last_frame = frame.copy()
        return self._last_frame

    def _ai_execute_click(self, nx: float, ny: float):
        if _invoke_task_method(self, "_is_cancelled_for_recovery"):
            raise TaskDisabledException()
        frame = getattr(self, "_last_frame", None)
        if frame is None:
            frame = _invoke_task_method(self, "_capture_frame_for_ai")
        if frame is None:
            raise FrameUnavailable("AI 点击前无法获取游戏画面")
        height, width = frame.shape[:2]
        x = int(round(nx * width))
        y = int(round(ny * height))
        if not (0 <= x < width and 0 <= y < height):
            raise RuntimeError("AI 点击坐标超出游戏客户区")
        # Hard guardrail: never allow AI to click the world-chat send button.
        find_fn = getattr(self, "_find", None)
        if callable(find_fn):
            try:
                send_box = find_fn("send_button", frame, .85)
            except Exception:
                send_box = None
            if send_box is not None and all(hasattr(send_box, attr) for attr in ("x", "y", "width", "height")):
                margin = 12
                if (
                    send_box.x - margin <= x <= send_box.x + send_box.width + margin
                    and send_box.y - margin <= y <= send_box.y + send_box.height + margin
                ):
                    raise RuntimeError("安全拦截：禁止 AI 点击聊天发送按钮")
        _invoke_task_method(self, "_record_automation_input")
        interaction = self.executor.interaction
        try:
            self.click(x, y)
        finally:
            release_left_button(interaction)
            _invoke_task_method(self, "_record_automation_input")

    def _ai_execute_key(self, key: str):
        if _invoke_task_method(self, "_is_cancelled_for_recovery"):
            raise TaskDisabledException()
        normalized_key = str(key or "").strip().lower()
        frame = getattr(self, "_last_frame", None)
        if normalized_key in {"enter", "return"} and frame is not None:
            detect_fn = getattr(self, "_detect", None)
            if callable(detect_fn):
                try:
                    view = detect_fn(frame, input_state=False, send_target=False)
                except Exception:
                    view = None
                if view is not None and getattr(view, "opened", False):
                    raise RuntimeError("安全拦截：聊天界面打开时禁止 AI 按回车键")
        _invoke_task_method(self, "_record_automation_input")
        interaction = self.executor.interaction
        try:
            self.send_key(key, down_time=.10)
        finally:
            release_key(interaction, key)
            _invoke_task_method(self, "_record_automation_input")

    def _verify_world_chat_resumable(self, frame, *, require_full_world: bool = False) -> bool:
        if frame is None:
            return False
        self._last_frame = frame
        view = self._detect(frame, input_state=False, send_target=require_full_world)
        if require_full_world:
            if view.opened and view.world and view.send is not None:
                return True
        elif view.opened:
            return True
        is_main = getattr(self, "_is_main", None)
        if callable(is_main):
            return bool(is_main(frame))
        return False

    def _recover_focus_or_raise(self) -> bool:
        self._release_ctrl()
        self._recovering_focus = True
        try:
            manager = _invoke_task_method(self, "_get_smart_recovery")
            outcome = manager.recover_focus(
                task_name=str(getattr(self, "name", "世界频道自动发言")),
                is_focused=lambda: _invoke_task_method(self, "_is_game_focused"),
                refocus_game=lambda: _invoke_task_method(self, "_try_refocus_game"),
                check_cancelled=lambda: _invoke_task_method(self, "_is_cancelled_for_recovery"),
                wait_fn=lambda sec: _invoke_task_method(self, "_recovery_wait", sec),
                release_inputs=self._release_ctrl,
                expected_state=_WORLD_CHAT_AI_EXPECTED_STATE,
                capture_frame=lambda: _invoke_task_method(self, "_capture_frame_for_ai"),
                execute_click=lambda nx, ny: _invoke_task_method(self, "_ai_execute_click", nx, ny),
                execute_key=lambda key: _invoke_task_method(self, "_ai_execute_key", key),
                verify_resumable=lambda frame: _invoke_task_method(self, "_verify_world_chat_resumable", frame),
                recent_events=list(getattr(self, "_recent_events", ())),
                run_dir=getattr(self, "_run_dir", None),
                allow_ai_fallback=not bool(getattr(self, "_submission_pending", False)),
            )
        finally:
            self._recovering_focus = False
        if outcome.recovered:
            self._focus_recovery_exhausted = False
            if outcome.tier == "L2_ai":
                notify_task_event(
                    self,
                    status="AI 自愈恢复",
                    detail=outcome.reason or "AI 视觉接管已恢复游戏画面，继续世界频道发言",
                    error=False,
                    manual_stop=False,
                )
            return True
        self._focus_recovery_exhausted = True
        if outcome.manual:
            self._stop_is_manual = True
            self._stop_reason = outcome.reason or "检测到人工操作，停止发言"
        else:
            self._stop_is_manual = False
            self._stop_reason = outcome.reason or "游戏失去前台焦点，停止发言"
        raise ChatStopped(self._stop_reason)

    def try_ai_recover_obstruction(self, *, reason: str = "", from_paste_failure: bool = False):
        if not _invoke_task_method(self, "_smart_recovery_active"):
            return None
        if _invoke_task_method(self, "_is_cancelled_for_recovery"):
            return None
        self._release_ctrl()
        recent = list(getattr(self, "_recent_events", ()))
        if reason:
            recent.append(f"trigger: {reason}"[:160])
        verify_calls = [0]

        def verify_resumable(frame):
            call_index = verify_calls[0]
            verify_calls[0] += 1
            if from_paste_failure and call_index == 0:
                # Paste just failed 3 times consecutively: let AI inspect the frame once
                # for partial popups covering the chat input rather than short-circuiting.
                return False
            return _invoke_task_method(
                self,
                "_verify_world_chat_resumable",
                frame,
                require_full_world=from_paste_failure,
            )

        manager = _invoke_task_method(self, "_get_smart_recovery")
        return manager.recover_obstruction(
            task_name=str(getattr(self, "name", "世界频道自动发言")),
            expected_state=_WORLD_CHAT_AI_EXPECTED_STATE,
            capture_frame=lambda: _invoke_task_method(self, "_capture_frame_for_ai"),
            execute_click=lambda nx, ny: _invoke_task_method(self, "_ai_execute_click", nx, ny),
            execute_key=lambda key: _invoke_task_method(self, "_ai_execute_key", key),
            refocus_game=lambda: _invoke_task_method(self, "_try_refocus_game"),
            verify_resumable=verify_resumable,
            check_cancelled=lambda: _invoke_task_method(self, "_is_cancelled_for_recovery"),
            wait_fn=lambda sec: _invoke_task_method(self, "_recovery_wait", sec),
            release_inputs=self._release_ctrl,
            recent_events=recent,
            run_dir=getattr(self, "_run_dir", None),
            force_consult_first=True,
        )

    def _wait_remaining_interval_before_resume(self, settings):
        last_submitted = getattr(self, "_last_submitted_at", None)
        if last_submitted is None:
            return
        now_fn = getattr(self, "now", None) or time.monotonic
        wait_fn = getattr(self, "wait", None)
        remaining = (last_submitted + settings.interval) - now_fn()
        if remaining > 0 and callable(wait_fn):
            wait_fn(remaining)

    def _evidence(self, label):
        if self._last_frame is not None and self._run_dir is not None:
            self.screenshot(f"world_chat/{self._run_dir.name}/{label}", frame=self._last_frame)

    def _verify_target(self):
        import psutil
        import win32process
        interaction = self.executor.interaction
        window = getattr(interaction, "hwnd_window", None)
        hwnd = getattr(window, "hwnd", 0)
        if not hwnd:
            raise ChatStopped("请先选择逆水寒手游桌面版运行目标")
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            name = psutil.Process(pid).name()
        except (OSError, psutil.Error) as error:
            raise ChatStopped("游戏目标窗口已失效") from error
        if name.lower() != "nshm.exe":
            raise ChatStopped("当前目标不是逆水寒手游桌面版")

    def _check_active(self, *, allow_recovery=True):
        self.executor.check_enabled(check_pause=False)
        if not self.enabled or self.exit_is_set() or self.paused or self.executor.paused:
            raise ChatStopped(self._stop_reason or "任务已停止或暂停")
        self._verify_target()
        original = getattr(self, "_run_interaction", None)
        if original is not None and self.executor.interaction is not original:
            raise ChatStopped("输入方式已变化，停止发言")
        focus_lost = bool(getattr(self, "_focus_lost_flag", False)) or not self.executor.interaction.clickable()
        if focus_lost:
            self._focus_lost_flag = False
            if (
                not allow_recovery
                or not _invoke_task_method(self, "_smart_recovery_active")
                or getattr(self, "_recovering_focus", False)
            ):
                raise ChatStopped("游戏失去前台焦点，停止发言")
            return _invoke_task_method(self, "_recover_focus_or_raise")
        return False

    def _frame(self):
        try:
            frame = read_native_frame(self, self._check_active, self.wait,
                lambda **details:self._event("capture_retry", **details))
        except FrameUnavailable as error:
            raise ChatStopped(str(error)) from error
        self._last_frame = frame.copy()
        return self._last_frame

    def _find(self, name, frame, threshold=.88):
        return self.find_one(self._feature_name(name), threshold=threshold,
                             horizontal_variance=.015, vertical_variance=.015, frame=frame,
                             use_gray_scale=name == "main_menu")

    def _region(self, name, frame):
        return self.executor.feature_set.get_box_by_name(frame, self._feature_name(name))

    def _click_control(self, target, **kwargs):
        self._check_active()
        interaction = self.executor.interaction
        _invoke_task_method(self, "_record_automation_input")
        try:
            self.click(target, **kwargs)
        finally:
            release_left_button(interaction)
            _invoke_task_method(self, "_record_automation_input")
        if self.executor.interaction is not interaction:
            raise ChatStopped("输入方式已变化，停止发言")
        self._check_active()

    def _detect(self, frame, *, input_state=True, send_target=True):
        # At 720p the native resampler scores the small navigation glyph at .87.
        opened = bool(self._find("chat_navigation", frame, .85) and self._find("chat_microphone", frame))
        selected = self._find("world_selected", frame, .88) if opened else None
        world = False
        if selected:
            box = self._region("box_world_label", frame)
            crop = frame[box.y:box.y + box.height, box.x:box.x + box.width, :3]
            # Selected text is white; the same unselected word is blue.
            if crop.size:
                # Idle HUD dimming keeps the selected text neutral, but below 205.
                white = (np.min(crop, axis=2) > 140) & (np.max(crop, axis=2) - np.min(crop, axis=2) < 40)
                world = float(white.mean()) > .07
        return ChatView(opened, world,
                        bool(self._find("input_hint", frame, .85)) if opened and input_state else False,
                        self._find("send_button", frame, .87) if opened and send_target else None)

    def _reset_private_message_alert_state(self):
        self._pm_badge_hit_streak = 0
        self._pm_badge_miss_streak = 0
        self._pm_badge_active = False
        self._pm_last_notified_at = None

    def _detect_private_message_badge(self, frame) -> bool:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
            return False
        frame_h, frame_w = frame.shape[:2]
        if frame_h <= 0 or frame_w <= 0:
            return False
        region_fn = getattr(self, "_region", None)
        if not callable(region_fn):
            return False
        try:
            tab = region_fn("box_world_tab", frame)
        except Exception:
            return False
        if tab is None:
            return False
        raw_vals = tuple(getattr(tab, attr, None) for attr in ("x", "y", "width", "height"))
        if any(
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
            for val in raw_vals
        ):
            return False
        tab_x, tab_y, tab_w, tab_h = (int(round(val)) for val in raw_vals)
        if tab_w <= 0 or tab_h <= 0:
            return False
        x1 = max(0, tab_x - round(tab_w * 0.24))
        x2 = min(frame_w, max(x1 + 1, tab_x - round(tab_w * 0.01)))
        y1 = max(0, tab_y + round(tab_h * 0.08))
        y2 = min(frame_h, tab_y + round(tab_h * 0.92))
        if x2 <= x1 or y2 <= y1:
            return False
        roi = frame[y1:y2, x1:x2, :3]
        if roi.size == 0:
            return False
        bgr = np.ascontiguousarray(roi, dtype=np.uint8)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        b = bgr[:, :, 0].astype(np.int16)
        r = bgr[:, :, 2].astype(np.int16)
        warm_mask = ((h <= 28) | (h >= 160)) & (s >= 80) & (v >= 90) & ((r - b) >= 25)
        warm_pixels = int(np.count_nonzero(warm_mask))
        roi_area = int(bgr.shape[0] * bgr.shape[1])
        if roi_area <= 0:
            return False
        warm_ratio = warm_pixels / roi_area
        return warm_ratio >= _PM_BADGE_MIN_RATIO and warm_pixels >= max(
            _PM_BADGE_MIN_PIXELS, round(roi_area * _PM_BADGE_MIN_RATIO)
        )

    def _check_private_message_alert(self, frame) -> bool:
        cfg = getattr(self, "config", None)
        enabled = bool(cfg.get(_PM_ALERT_ENABLED_KEY, True)) if isinstance(cfg, dict) else True
        if not enabled:
            _invoke_task_method(self, "_reset_private_message_alert_state")
            return False
        raw_interval = (
            cfg.get(_PM_ALERT_INTERVAL_KEY, _PM_ALERT_DEFAULT_INTERVAL_MIN)
            if isinstance(cfg, dict)
            else _PM_ALERT_DEFAULT_INTERVAL_MIN
        )
        if (
            isinstance(raw_interval, bool)
            or not isinstance(raw_interval, (int, float))
            or not math.isfinite(raw_interval)
        ):
            interval_minutes = _PM_ALERT_DEFAULT_INTERVAL_MIN
        else:
            interval_minutes = min(
                _PM_ALERT_MAX_INTERVAL_MIN,
                max(_PM_ALERT_MIN_INTERVAL_MIN, float(raw_interval)),
            )
        interval_seconds = interval_minutes * 60.0

        try:
            detected = bool(_invoke_task_method(self, "_detect_private_message_badge", frame))
        except Exception:
            return False

        now_fn = getattr(self, "now", None)
        now_ts = float(now_fn()) if callable(now_fn) else time.monotonic()
        hit_streak = int(getattr(self, "_pm_badge_hit_streak", 0))
        miss_streak = int(getattr(self, "_pm_badge_miss_streak", 0))
        active = bool(getattr(self, "_pm_badge_active", False))
        last_notified_at = getattr(self, "_pm_last_notified_at", None)

        if not detected:
            self._pm_badge_hit_streak = 0
            miss_streak += 1
            self._pm_badge_miss_streak = miss_streak
            if active and miss_streak >= _PM_BADGE_CLEAR_FRAMES:
                self._pm_badge_active = False
                self._pm_last_notified_at = None
                event_fn = getattr(self, "_event", None)
                if callable(event_fn):
                    try:
                        event_fn("private_message_badge_cleared")
                    except Exception:
                        pass
            return False

        hit_streak += 1
        self._pm_badge_hit_streak = hit_streak
        self._pm_badge_miss_streak = 0
        if not active:
            if hit_streak < _PM_BADGE_CONFIRM_FRAMES:
                return False
            self._pm_badge_active = True
            self._pm_last_notified_at = now_ts
            is_repeat = False
        else:
            if last_notified_at is not None and (now_ts - last_notified_at) < interval_seconds:
                return False
            self._pm_last_notified_at = now_ts
            is_repeat = True

        detail = (
            f"左侧私聊未读红圈持续超过 {interval_minutes:g} 分钟仍未处理，请及时查看回复"
            if is_repeat
            else "世界发言期间检测到左侧私聊图标出现未读红圈，请及时查看回复"
        )
        event_fn = getattr(self, "_event", None)
        if callable(event_fn):
            try:
                event_fn("private_message_alert", repeat=is_repeat, interval_minutes=interval_minutes)
            except Exception:
                pass
        try:
            notify_task_event(
                self,
                status="有人私聊询问",
                detail=detail,
                frame=frame,
                error=False,
                manual_stop=False,
            )
        except Exception:
            return False
        return True

    def require_world(self, *, input_state=True, send_target=True):
        frame = self._frame()
        view = self._detect(frame, input_state=input_state, send_target=send_target)
        if not view.opened or not view.world:
            raise ChatStopped("已离开世界聊天发送界面，停止发言")
        try:
            _invoke_task_method(self, "_check_private_message_alert", frame)
        except Exception:
            pass
        return view

    def monitor_world(self):
        # Monitoring cannot authorize a send; only check the current panel and
        # selected channel. submit_once() still requires input and send targets.
        self.require_world(input_state=False, send_target=False)

    def _wait_open(self, require_world=False):
        deadline = self.now() + 8
        while self.now() < deadline:
            view = self._detect(self._frame(), input_state=False, send_target=False)
            if view.opened and (view.world or not require_world):
                return view
            self.wait(.15)
        raise ChatError("未能打开或确认世界聊天界面")

    def _is_main(self, frame):
        # The daily HUD's progress badge/background changes after the daily reset.
        # Match the fixed glyph instead, retaining both independent HUD anchors.
        menu_threshold = .78 if frame.shape[1] <= 1280 else .83
        return bool(self._find("main_menu", frame, menu_threshold) and self._find("main_daily_mark", frame, .85))

    def prepare_chat(self):
        view = self._detect(self._frame(), input_state=False, send_target=False)
        if not view.opened:
            frame = self._last_frame
            if not self._is_main(frame):
                raise ChatStopped("当前不在主界面或聊天界面，未发送任何文字")
            self._event("open_chat")
            _invoke_task_method(self, "_record_automation_input")
            self.send_key("enter", down_time=.1)
            _invoke_task_method(self, "_record_automation_input")
            self._wait_open()
        # Startup only: always choose the visible world tab once.
        self._check_active()
        frame = self._frame()
        if not self._detect(frame, input_state=False, send_target=False).opened:
            raise ChatStopped("聊天面板已关闭")
        self._check_active()
        self._click_control(self._region("box_world_tab", frame), down_time=.08)
        self._wait_open(require_world=True)
        self._event("world_ready")
        self._evidence("world_ready")

    def _release_ctrl(self):
        with self._ctrl_lock:
            if not self._ctrl_down:
                return
            interaction = getattr(self, "_ctrl_interaction", None) or self.executor.interaction
            release_key(interaction, "ctrl")
            self._ctrl_down = False
            self._ctrl_interaction = None

    def _chord(self, key):
        self._check_active()
        interaction = self.executor.interaction
        self._ctrl_down = True
        self._ctrl_interaction = interaction
        _invoke_task_method(self, "_record_automation_input")
        try:
            self.send_key_down("ctrl")
            try:
                self._check_active(allow_recovery=False)
                self.send_key(key, down_time=.07)
            except Exception:
                release_key(interaction, key)
                raise
        finally:
            # Key-up must not depend on the task staying enabled or focused.
            self._release_ctrl()
            _invoke_task_method(self, "_record_automation_input")

    def paste_verified(self, text):
        self.require_world(send_target=False)
        frame = self._last_frame
        self._check_active()
        self._click_control(self._region("box_chat_input", frame), down_time=.08)
        cfg = getattr(self, "config", None)
        verify_copy = bool(cfg.get("粘贴后复制核对", False)) if isinstance(cfg, dict) else False
        last_error = "输入框仍为空，未点击发送"
        last_reason = "input_empty"
        with preserved_clipboard(self) as clip:
            owned_texts = clip.setdefault("owned_texts", set())
            owned_texts.add(text)
            for paste_attempt in range(_MAX_PASTE_ATTEMPTS):
                if paste_attempt > 0:
                    self._event("paste_retry", attempt=paste_attempt, reason=last_reason)
                    self.require_world(send_target=False)
                    self._check_active()
                    self._click_control(self._region("box_chat_input", self._last_frame), down_time=.08)
                clip["owned_sequence"] = set_clipboard_text(self, text)
                self._chord("a")
                self._chord("v")
                self.wait(.15)
                non_empty = False
                deadline = self.now() + 1.2
                for _ in range(15):
                    if not self.require_world(send_target=False).empty:
                        non_empty = True
                        break
                    if self.now() >= deadline:
                        break
                    self.wait(.1)
                if not non_empty:
                    last_error = "输入框仍为空，未点击发送"
                    last_reason = "input_empty"
                    continue
                if not verify_copy:
                    self._event("paste_verified", characters=len(text), attempt=paste_attempt, verify_copy=False)
                    return
                # Manual copy readback enabled: never write any sentinel string.
                actual = None
                read_failed = False
                for copy_attempt in range(2):
                    if copy_attempt > 0:
                        self._event("copy_probe_retry", attempt=copy_attempt)
                    self._chord("a")
                    self.wait(.06)
                    self._chord("c")
                    self.wait(.08)
                    self.require_world(input_state=False, send_target=False)
                    try:
                        actual, sequence = read_clipboard(self)
                        read_failed = False
                    except OSError:
                        read_failed = True
                        actual = None
                        continue
                    if actual == text:
                        clip["owned_sequence"] = sequence
                        self._event("paste_verified", characters=len(text), attempt=paste_attempt, verify_copy=True)
                        return
                if read_failed:
                    last_error = "无法复制核对输入框，未点击发送"
                    last_reason = "copy_read_failed"
                else:
                    last_error = "输入框文字与设置不一致，未点击发送"
                    last_reason = "copy_mismatch"
        raise ChatError(last_error)

    def submit_once(self):
        view = self.require_world()
        if view.empty or view.send is None:
            raise ChatError("发送按钮或输入内容未确认，未点击发送")
        if self._check_active():
            view = self.require_world()
            if view.empty or view.send is None:
                raise ChatError("发送按钮或输入内容未确认，未点击发送")
        self._submission_pending = True
        self._event("send_click")
        self._click_control(view.send, down_time=.08)

    def verify_submission(self):
        deadline = self.now() + 5
        while self.now() < deadline:
            if self.require_world(send_target=False).empty:
                self._submission_pending = False
                self._last_submitted_at = self.now()
                self._event("input_cleared")
                return
            self.wait(.15)
        raise ChatError("点击后输入框未清空；发送结果不确定，停止且不重试")

    def sent_status(self, count):
        total = getattr(self, "_sent_base", 0) + count
        self.info_set("已发送次数", total)
        self.info_set("状态", "等待下一条")
        self._event("submitted", count=total)
        if total == 1:
            self._evidence("first_message_submitted")

    def now(self):
        return time.monotonic()

    def wait(self, seconds):
        deadline = self.now() + max(0, seconds)
        while self.now() < deadline:
            self._check_active()
            time.sleep(min(.05, max(0, deadline - self.now())))

    def run(self):
        flow = None
        stop_watchdog = threading.Event()
        watcher = None
        total_sent = 0
        round_sent_counted = True
        self._stop_reason = None
        self._stop_is_manual = None
        self._last_frame = None
        self._recent_events = []
        self._focus_lost_flag = False
        self._recovering_focus = False
        self._focus_recovery_exhausted = False
        self._submission_pending = False
        self._sent_base = 0
        self._last_submitted_at = None
        _invoke_task_method(self, "_reset_private_message_alert_state")
        existing_recovery = getattr(self, "smart_recovery", None)
        if existing_recovery is not None:
            reset_fn = getattr(existing_recovery, "reset_intervention_count", None)
            if callable(reset_fn):
                reset_fn()
        self._run_dir = Path(__file__).resolve().parents[2] / "runs" / (
            datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
        self._run_dir.mkdir(parents=True, exist_ok=False)
        self.info_set("已发送次数", 0)
        try:
            self._release_ctrl()
            settings = ChatSettings(self.config.get("发言文字", ""),
                                    self.config.get("发送间隔（秒）", 30),
                                    self.config.get("持续发送", False),
                                    self.config.get("发送次数", 1))
            self._verify_target()
            interaction = self.executor.interaction
            self._run_interaction = interaction
            if not any(cls.__name__ in {"PynputInteraction", "PyDirectInteraction"}
                       for cls in type(interaction).__mro__):
                raise ChatError("请使用应用原生 Pynput 或 PyDirect 输入方式以支持剪贴板粘贴")
            from .clipboard_bridge import on_ui
            on_ui(self, lambda: None)
            if not self.activate_target():
                raise ChatStopped("无法切换到逆水寒窗口，未发送任何文字")
            self.executor.feature_set.process_data()
            def watch_focus():
                while not stop_watchdog.wait(.1):
                    exit_fn = getattr(self, "exit_is_set", None)
                    if not getattr(self, "enabled", True) or (callable(exit_fn) and exit_fn()):
                        self._stop_is_manual = True
                        return
                    if self.paused or self.executor.paused:
                        self._stop_reason = "任务已暂停，停止发言"
                        self._stop_is_manual = True
                        disable = getattr(self, "disable", None)
                        if callable(disable):
                            disable()
                        return
                    if self.executor.interaction is not interaction:
                        self._stop_reason = "输入方式已变化，停止发言"
                        self._stop_is_manual = False
                        disable = getattr(self, "disable", None)
                        if callable(disable):
                            disable()
                        return
                    if not interaction.clickable():
                        if _invoke_task_method(self, "_smart_recovery_active"):
                            try:
                                self._release_ctrl()
                            except OSError:
                                pass
                            self._focus_lost_flag = True
                            continue
                        self._stop_reason = "游戏失去前台焦点，停止发言"
                        self._stop_is_manual = False
                        disable = getattr(self, "disable", None)
                        if callable(disable):
                            disable()
                        return
            watcher = threading.Thread(target=watch_focus, name="world-chat-focus", daemon=True)
            watcher.start()
            self._event("start", interval=settings.interval, continuous=settings.continuous, count=settings.count)
            consecutive_no_ai_recoveries = 0
            while True:
                if settings.continuous:
                    round_settings = settings
                else:
                    remaining = settings.count - total_sent
                    if remaining <= 0:
                        break
                    round_settings = (
                        settings
                        if total_sent == 0
                        else ChatSettings(settings.text, settings.interval, False, remaining)
                    )
                self._sent_base = total_sent
                self._submission_pending = False
                flow = WorldChatFlow(self, round_settings)
                round_sent_counted = False
                try:
                    round_sent = flow.run()
                    round_sent_counted = True
                    if self._sent_base == 0:
                        total_sent = round_sent
                    else:
                        total_sent += round_sent if isinstance(round_sent, int) else 0
                    break
                except (ChatError, ChatStopped) as error:
                    round_sent = getattr(flow, "sent", 0)
                    if isinstance(round_sent, int) and round_sent > 0:
                        total_sent += round_sent
                        consecutive_no_ai_recoveries = 0
                    round_sent_counted = True
                    if (
                        not _invoke_task_method(self, "_smart_recovery_active")
                        or _is_manual_world_chat_stop(self, error)
                        or getattr(self, "_submission_pending", False)
                    ):
                        raise
                    if _is_focus_loss_error(self, error):
                        _invoke_task_method(self, "_recover_focus_or_raise")
                        _invoke_task_method(self, "_wait_remaining_interval_before_resume", settings)
                        continue
                    if _is_ai_recoverable_world_chat_error(self, error):
                        from_paste = any(marker in str(error) for marker in _PASTE_FAILURE_MARKERS)
                        outcome = _invoke_task_method(
                            self,
                            "try_ai_recover_obstruction",
                            reason=str(error),
                            from_paste_failure=from_paste,
                        )
                        if outcome is not None and outcome.recovered:
                            if outcome.tier == "L2_ai":
                                consecutive_no_ai_recoveries = 0
                                progress = (
                                    f"已发送 {total_sent} 条"
                                    if settings.continuous
                                    else f"已发送 {total_sent}/{settings.count} 条"
                                )
                                notify_task_event(
                                    self,
                                    status="AI 自愈恢复",
                                    detail=outcome.reason or "AI 视觉接管已清除遮挡弹窗，正在重新进入世界频道续发",
                                    progress=progress,
                                    error=False,
                                    manual_stop=False,
                                )
                            else:
                                consecutive_no_ai_recoveries += 1
                                if consecutive_no_ai_recoveries > 2:
                                    raise
                            self._event("ai_recovered_resume", sent=total_sent, tier=outcome.tier)
                            _invoke_task_method(self, "_wait_remaining_interval_before_resume", settings)
                            continue
                        if outcome is not None and outcome.manual:
                            self._stop_is_manual = True
                            self._stop_reason = outcome.reason or "检测到人工操作，停止发言"
                            raise ChatStopped(self._stop_reason) from error
                    raise
            count = total_sent
            self.info_set("状态", "已完成")
            self._event("complete", sent=count)
            self._evidence("complete")
            progress = f"已发送 {count} 条" if settings.continuous else f"已发送 {count}/{settings.count} 条"
            notify_task_event(
                self,
                status="已完成",
                detail=f"世界频道发言已完成，共发送 {count} 条",
                progress=progress,
                error=False,
                manual_stop=False,
            )
            return True
        except (ChatError, ChatStopped, ValueError, TaskDisabledException, OSError) as error:
            reason = self._stop_reason or str(error) or "手动停止"
            if not round_sent_counted and flow is not None:
                extra = getattr(flow, "sent", 0)
                if isinstance(extra, int) and extra > 0:
                    total_sent += extra
            sent = total_sent
            manual_stop = _is_manual_world_chat_stop(self, error)
            self.info_set("状态", "已停止：" + reason)
            self._event("stopped", reason=reason, sent=sent, manual_stop=manual_stop)
            self._evidence("stopped")
            notify_task_event(
                self,
                status="已手动停止" if manual_stop else "异常中断",
                detail=reason,
                progress=f"已发送 {sent} 条",
                frame=None if manual_stop else getattr(self, "_last_frame", None),
                error=not manual_stop,
                manual_stop=manual_stop,
            )
            return False
        finally:
            stop_watchdog.set()
            if watcher is not None:
                watcher.join(timeout=1)
            self._release_ctrl()
            self._run_interaction = None
            self._submission_pending = False
