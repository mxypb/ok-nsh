"""Native ok-script task: configurable world messages, stop on leaving chat."""
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import threading
import time
from uuid import uuid4

import numpy as np
from ok import BaseTask
from ok.task.exceptions import TaskDisabledException

from src.notifications import notify_task_event

from .clipboard_bridge import preserved_clipboard, read_clipboard, set_clipboard_text, replace_owned_text
from .world_chat_flow import ChatError, ChatSettings, ChatStopped, WorldChatFlow
from .game_focus import activate_game
from .native_safety import FrameUnavailable, read_native_frame, release_key, release_left_button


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
        self.description = "回车打开聊天，选择世界并粘贴发言；按间隔发送，离开聊天或失焦立即停止"
        self.enable_after_start = False
        self.default_config.update({"发言文字": "", "发送间隔（秒）": 30.0,
                                    "持续发送": False, "发送次数": 1,
                                    "粘贴后复制核对": True})
        self.config_description.update({
            "发言文字": "每次发送的单行文字",
            "发送间隔（秒）": "两次发送之间的等待秒数",
            "持续发送": "开启后持续发送，忽略次数",
            "发送次数": "关闭持续发送时生效",
            "粘贴后复制核对": "关闭可跳过 Ctrl+C 剪贴板回读，仅靠输入框非空确认粘贴，彻底避免与第三方剪贴板工具冲突",
        })
        self.config_type.update({"发言文字": {"type": "line_edit"},
                                 "发送间隔（秒）": {"min": .1, "max": 86400},
                                 "发送次数": {"min": 1, "max": 1000000}})
        self._last_frame = None
        self._run_dir = None
        self._stop_reason = None
        self._stop_is_manual = None
        self._ctrl_down = False
        self._ctrl_lock = threading.Lock()
        self._ctrl_interaction = None
        self._run_interaction = None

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

    def _event(self, event, **details):
        if self._run_dir is not None:
            with (self._run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"time": datetime.now().isoformat(), "event": event,
                                         **details}, ensure_ascii=False) + "\n")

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

    def _check_active(self):
        self.executor.check_enabled(check_pause=False)
        if not self.enabled or self.exit_is_set() or self.paused or self.executor.paused:
            raise ChatStopped(self._stop_reason or "任务已停止或暂停")
        self._verify_target()
        original = getattr(self, "_run_interaction", None)
        if original is not None and self.executor.interaction is not original:
            raise ChatStopped("输入方式已变化，停止发言")
        if not self.executor.interaction.clickable():
            raise ChatStopped("游戏失去前台焦点，停止发言")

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
        try:
            self.click(target, **kwargs)
        finally:
            release_left_button(interaction)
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

    def require_world(self, *, input_state=True, send_target=True):
        view = self._detect(self._frame(), input_state=input_state, send_target=send_target)
        if not view.opened or not view.world:
            raise ChatStopped("已离开世界聊天发送界面，停止发言")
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
            self.send_key("enter", down_time=.1)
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
        try:
            self.send_key_down("ctrl")
            try:
                self._check_active()
                self.send_key(key, down_time=.07)
            except Exception:
                release_key(interaction, key)
                raise
        finally:
            # Key-up must not depend on the task staying enabled or focused.
            self._release_ctrl()

    def paste_verified(self, text):
        self.require_world(send_target=False)
        frame = self._last_frame
        self._check_active()
        self._click_control(self._region("box_chat_input", frame), down_time=.08)
        cfg = getattr(self, "config", None)
        verify_copy = bool(cfg.get("粘贴后复制核对", True)) if isinstance(cfg, dict) else True
        with preserved_clipboard(self) as clip:
            owned_texts = clip.setdefault("owned_texts", set())
            owned_texts.add(text)
            clip["owned_sequence"] = set_clipboard_text(self, text)
            self._chord("a")
            self._chord("v")
            self.wait(.15)
            self.require_world(input_state=False, send_target=False)
            if verify_copy:
                actual = None
                for paste_attempt in range(2):
                    if paste_attempt > 0:
                        self._event("paste_retry", attempt=paste_attempt)
                        clip["owned_sequence"] = set_clipboard_text(self, text)
                        self._chord("a")
                        self._chord("v")
                        self.wait(.15)
                        self.require_world(input_state=False, send_target=False)
                    self._chord("a")
                    sentinel = "ok-script-clipboard-check-" + uuid4().hex
                    owned_texts.add(sentinel)
                    sequence = replace_owned_text(self, clip["owned_sequence"], text, sentinel)
                    if sequence is None:
                        raise ChatError("剪贴板在粘贴期间被修改，未点击发送")
                    clip["owned_sequence"] = sequence
                    # Retry Ctrl+C up to 3 times to survive transient OpenClipboard locks
                    # from third-party clipboard history monitors.
                    actual = sentinel
                    for copy_attempt in range(3):
                        if copy_attempt > 0:
                            self._event("copy_probe_retry", attempt=copy_attempt)
                            self._chord("a")
                        else:
                            self.wait(.06)
                        self._chord("c")
                        probe_deadline = self.now() + 0.7
                        while True:
                            actual, sequence = read_clipboard(self)
                            if actual != sentinel:
                                if actual == text:
                                    clip["owned_sequence"] = sequence
                                break
                            if self.now() >= probe_deadline:
                                break
                            self.wait(.05)
                        if actual != sentinel:
                            break
                    if actual == sentinel:
                        if paste_attempt == 0:
                            continue
                        raise ChatError("无法复制核对输入框，未点击发送")
                    if actual == text:
                        break
                if actual != text:
                    raise ChatError("输入框文字与设置不一致，未点击发送")
        deadline = self.now() + 2
        while self.require_world(send_target=False).empty:
            if self.now() >= deadline:
                raise ChatError("输入框仍为空，未点击发送")
            self.wait(.1)
        self._event("paste_verified", characters=len(text))

    def submit_once(self):
        view = self.require_world()
        if view.empty or view.send is None:
            raise ChatError("发送按钮或输入内容未确认，未点击发送")
        self._check_active()
        self._event("send_click")
        self._click_control(view.send, down_time=.08)

    def verify_submission(self):
        deadline = self.now() + 5
        while self.now() < deadline:
            if self.require_world(send_target=False).empty:
                self._event("input_cleared")
                return
            self.wait(.15)
        raise ChatError("点击后输入框未清空；发送结果不确定，停止且不重试")

    def sent_status(self, count):
        self.info_set("已发送次数", count)
        self.info_set("状态", "等待下一条")
        self._event("submitted", count=count)
        if count == 1:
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
        self._stop_reason = None
        self._stop_is_manual = None
        self._last_frame = None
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
                        self._stop_reason = "游戏失去前台焦点，停止发言"
                        self._stop_is_manual = False
                        disable = getattr(self, "disable", None)
                        if callable(disable):
                            disable()
                        return
            watcher = threading.Thread(target=watch_focus, name="world-chat-focus", daemon=True)
            watcher.start()
            self._event("start", interval=settings.interval, continuous=settings.continuous, count=settings.count)
            flow = WorldChatFlow(self, settings)
            count = flow.run()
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
            sent = flow.sent if flow else 0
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
