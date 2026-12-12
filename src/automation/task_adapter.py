"""OK-Script adapter for the independent dungeon workflow."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
import time
import threading
from uuid import uuid4

from ok import BaseTask, Logger
from .farm_flow import FarmError, FarmInterrupted, TargetNotVisible, RecoveryExhausted, FarmFlow, FarmSettings, Observation, Target
from .farm_vision import FarmVision
from .game_focus import activate_game
from .recovery import Recovery
from .native_runtime import save_frame, verify_game_target
from .native_safety import FrameUnavailable, read_native_frame, release_key, release_left_button

logger = Logger.get_logger(__name__)

TEAM_OPTIONS = ("团队1", "团队2")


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

    @property
    def project_root(self):
        return Path(__file__).resolve().parents[2]

    def _farm_vision_config(self):
        bundled = self.project_root / "assets" / "nshm_features" / "farm_vision.json"
        return bundled if bundled.is_file() else self.project_root / "configs" / "farm_vision.json"

    def _event(self, kind, **details):
        logger.info(f"farm {kind}: {details}")
        if self._run_dir is not None:
            with (self._run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"time": datetime.now().isoformat(), "event": kind, **details}, ensure_ascii=False) + "\n")

    def _save_frame(self, label):
        save_frame(self, label)

    def run(self, resume_instance=False):
        self._run_dir = self.project_root / "runs" / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
        self._run_dir.mkdir(parents=True, exist_ok=False)
        self._last_state = None
        self._last_frame = None
        self._event("start", version="0.2.0", config=dict(self.config))
        try:
            self._release_w()
            backend = OkFarmBackend(self)
            backend.recovery.execute(self._activate_game)
            settings = FarmSettings(
                repeat_count=self.config.get("Repeat Count", 2),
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
            flow = FarmFlow(backend, settings)
            success = flow.run(start_in_instance=resume_instance)
            self._event("complete" if success else "stopped", completed=flow.completed_runs)
            if success:
                self._save_frame("complete")
                self.info_set("current state", "已完成")
                self.notification(f"已通关 {flow.completed_runs} 场", title="刷副本完成", tray=True, screenshot=False)
            return success
        except (FarmError, ValueError, OSError) as error:
            self._event("error", message=str(error))
            self._save_frame("error")
            self.notification(str(error), title="刷副本已停止", error=True, tray=True, screenshot=False)
            self.disable()
            self._release_w()
            if isinstance(error, RecoveryExhausted) or (isinstance(error, FarmError) and error.state in {"combat", "page_recovery", "revive"}):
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
            self._held = False
            self._held_interaction = None
            self._event("release", key=key)


class OkFarmBackend:
    def __init__(self, task):
        self.task = task
        self._ocr_timings_logged = set()
        self.recovery = Recovery(self._recovery_wait, self._check_cancelled,
                                 self._recovery_event, self.task._release_w, self._restore)
        self._state_before_retry = None
        self._pointer_parked = False
        self._instance_context = False
        self._target_searching = False
        self._frame_ocr_cache = None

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
        if callable(getattr(interaction, "clickable", None)) and not interaction.clickable() and self.task.config.get("Auto Focus Game", True):
            self.task._activate_game()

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
                self.task._event("mouse_release", button="left")
            self._check_input()
        else:
            try:
                self.task.click(x, y)
            finally:
                release_left_button(interaction)

    def press(self, key):
        def operation():
            self._check_input()
            interaction = self.task.executor.interaction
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
                    self.task._event("press", key="tab")
                    self.task._health_probe_pending = True
                    interaction = self.task.executor.interaction
                    try:
                        self.task.send_key("tab", down_time=.12)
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
        self.task.info_set("current state", labels.get(label, label))
        self.task.info_set("completed runs", completed)
        self.task._event("workflow", state=label, completed=completed)
        if label == "boss":
            self.task._save_frame("combat_started")
        elif label == "revive_ready":
            self.task._save_frame("revive_ready")
