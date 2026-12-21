"""Verify ok-nsh application config, registered tasks, native assets, and task integrations."""
import copy
import importlib
from pathlib import Path
import tempfile
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ok.feature.FeatureSet import FeatureSet
from src.automation.cart_flow import CartResult
from src.automation.cart_task import NshmCartTask, OkCartBackend
from src.automation.cart_vision import CART_NAME, CartView
from src.automation.daily_task import NshmDailyTask, OkDailyActivityBackend
from src.automation.farm_flow import FarmInterrupted, Observation
from src.automation.task_adapter import NshmFarmTask, OkFarmBackend
from src.config import config
from src.notifications import (
    MANUAL_STOP_PARAM,
    QQ_BOT_EXT_OPTION_NAME,
    get_qq_ext_config,
    qq_bot_ext_options,
)
from src.recovery import (
    AI_RECOVERY_OPTION_NAME,
    FocusGuard,
    InterruptionKind,
    RecoveryOutcome,
    SmartRecoveryManager,
    ai_recovery_options,
    get_ai_recovery_config,
)

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_TEMPLATES = (
    # nshm_automation templates
    "cart_points_label",
    "cart_respawn_choice",
    "cart_respawn_prompt",
    "cart_target_first_glyph",
    "cart_target_first_glyph_snow",
    "cart_target_left",
    "cart_target_name",
    "cart_target_name_snow",
    "cart_target_right",
    "moments_all_servers",
    "moments_same_city",
    "moments_this_server",
    "party_host_stream_label",
    "town_claim_prompt",
    # world_chat templates
    "box_chat_collapse",
    "box_chat_input",
    "box_world_label",
    "box_world_tab",
    "chat_microphone",
    "chat_navigation",
    "input_hint",
    "input_placeholder",
    "main_daily",
    "main_daily_mark",
    "main_menu",
    "send_button",
    "world_selected",
)


class AppConfigTests(unittest.TestCase):
    def test_identity_and_target_config(self):
        self.assertEqual(config["gui_title"], "ok-nsh")
        self.assertEqual(config["windows"]["exe"], ["nshm.exe"])
        self.assertIn("Pynput", config["windows"]["interaction"])
        self.assertIn("BitBlt_RenderFull", config["windows"]["capture_method"])
        self.assertTrue((ROOT / config["gui_icon"]).is_file())
        self.assertTrue((ROOT / "assets" / "nshm_features" / "farm_vision.json").is_file())

    def test_all_registered_tasks_are_importable(self):
        registered = [tuple(item) for item in config["onetime_tasks"]]
        for expected in (
            ("src.automation.task_adapter", "NshmFarmTask"),
            ("src.automation.daily_task", "NshmDailyTask"),
            ("src.automation.cart_task", "NshmCartTask"),
            ("src.world_chat.world_chat_task", "WorldChatTask"),
        ):
            self.assertIn(expected, registered)
        for module_name, class_name in registered:
            module = importlib.import_module(module_name)
            self.assertTrue(hasattr(module, class_name), f"Missing {module_name}.{class_name}")

    def test_all_native_templates_load_without_prefix(self):
        template_folder = ROOT / config["template_matching"]["template_folder"]
        self.assertTrue(template_folder.is_dir())
        features = FeatureSet(False, None, 0.01, 0.01, template_folder=str(template_folder))
        features.width, features.height = 2560, 1440
        self.assertTrue(features.process_data())
        for name in EXPECTED_TEMPLATES:
            self.assertIn(name, features.feature_dict, f"Template missing: {name}")

    def test_global_configs_register_qq_notify_and_ai_recovery_options(self):
        global_configs = config.get("global_configs")
        self.assertIsInstance(global_configs, list)
        self.assertIn(qq_bot_ext_options, global_configs)
        self.assertIn(ai_recovery_options, global_configs)
        names = [opt.name for opt in global_configs]
        self.assertIn(QQ_BOT_EXT_OPTION_NAME, names)
        self.assertIn(AI_RECOVERY_OPTION_NAME, names)
        self.assertFalse(qq_bot_ext_options.default_config["启用 QQ 扩展通知"])
        self.assertFalse(ai_recovery_options.default_config["启用 AI 视觉故障接管"])
        self.assertTrue(ai_recovery_options.default_config["启用非人工失焦自动切回"])

    def test_headless_ok_loads_global_configs_cleanly(self):
        import ok
        from ok import og
        from ok.util.config import Config

        prev_folder = Config.config_folder
        prev_og = {
            attr: getattr(og, attr, None)
            for attr in ("ok", "config", "global_config", "app", "my_app", "task_manager", "executor", "exit_event")
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = copy.deepcopy(config)
            cfg["gui"] = None
            cfg["ocr"] = None
            cfg["check_mutex"] = False
            cfg["config_folder"] = str(tmp_path / "configs")
            cfg["screenshots_folder"] = str(tmp_path / "screenshots")
            cfg["log_file"] = str(tmp_path / "logs" / "ok-nsh.log")
            cfg["error_log_file"] = str(tmp_path / "logs" / "ok-nsh_error.log")
            app_ok = None
            try:
                app_ok = ok.OK(cfg)
                qq_cfg = app_ok.global_config.get_config(QQ_BOT_EXT_OPTION_NAME)
                ai_cfg = app_ok.global_config.get_config(AI_RECOVERY_OPTION_NAME)
                self.assertIsNotNone(qq_cfg)
                self.assertIsNotNone(ai_cfg)
                self.assertIsNotNone(get_qq_ext_config())
                self.assertIsNotNone(get_ai_recovery_config())
                self.assertIsNotNone(getattr(og.my_app, "qq_notification_bridge", None))
                # Privacy isolation: real instantiated NshmFarmTask keeps Game Executable Path empty.
                farm_tasks = [t for t in app_ok.task_executor.onetime_tasks if isinstance(t, NshmFarmTask)]
                self.assertEqual(len(farm_tasks), 1)
                self.assertEqual(farm_tasks[0].default_config["Game Executable Path"], "")
            finally:
                if app_ok is not None:
                    app_ok.quit()
                Config.config_folder = prev_folder
                for attr, val in prev_og.items():
                    setattr(og, attr, val)


class TaskIntegrationRecoveryAndNotifyTests(unittest.TestCase):
    def test_farm_focus_recovery_and_l2_ai_fallback_with_vision_verify(self):
        focus = [False]
        frame = np.zeros((720, 1280, 3), np.uint8)
        interaction = SimpleNamespace(
            clickable=lambda: focus[0],
            send_key_up=Mock(),
            mouse_up=Mock(),
        )
        obs_main = Observation(frozenset({"main"}), {})
        task = SimpleNamespace(
            name="千蛊迷阵自动刷副本",
            enabled=True,
            paused=False,
            exit_is_set=lambda: False,
            config={"OCR Fallback": False, "Auto Focus Game": True},
            executor=SimpleNamespace(paused=False, interaction=interaction, check_enabled=Mock()),
            _held=False,
            _held_key="w",
            _health_probe_pending=False,
            _last_state=None,
            _last_frame=frame,
            _last_interruption_manual=False,
            _recent_events=[],
            _run_dir=None,
            _event=Mock(),
            _save_frame=Mock(),
            info={},
            info_set=Mock(),
            notification=Mock(),
            click=Mock(),
            send_key=Mock(),
            send_key_down=Mock(),
            next_frame=Mock(return_value=frame),
            _vision=SimpleNamespace(observe=Mock(return_value=obs_main), last_scores={}),
        )
        task._release_w = MethodType(NshmFarmTask._release_w, task)

        # L1 non-human focus loss auto-refocus
        guard = FocusGuard(idle_provider=lambda: 10.0)
        smart = SmartRecoveryManager(
            config_getter=lambda: {"启用非人工失焦自动切回": True, "启用 AI 视觉故障接管": False},
            focus_guard=guard,
        )
        backend = OkFarmBackend(task, smart_recovery=smart)
        backend.recovery.wait = Mock()
        with patch("src.automation.task_adapter.verify_game_target"), patch(
            "src.automation.task_adapter.activate_game", side_effect=lambda *_: focus.__setitem__(0, True)
        ):
            result = backend.observe()
        self.assertEqual(result.signals, frozenset({"main"}))

        # L2 AI fallback after 3 L1 retries exhausted verifies via FarmVision and resumes in place
        ai_healer = SimpleNamespace(
            heal=Mock(
                side_effect=lambda **kw: SimpleNamespace(
                    recovered=bool(kw["verify_resumable"](kw["capture_frame"]())),
                    reason="AI 已关闭遮挡弹窗",
                    steps_taken=1,
                    aborted_reason=None,
                    protocol_used="chat_completions",
                )
            )
        )
        smart_ai = SmartRecoveryManager(
            config_getter=lambda: {
                "启用非人工失焦自动切回": True,
                "启用 AI 视觉故障接管": True,
                "AI API 地址": "https://api.example.com/v1",
                "AI 模型名称": "gpt-4o",
            },
            focus_guard=FocusGuard(idle_provider=lambda: 10.0),
            healer_factory=lambda cfg: ai_healer,
        )
        backend_ai = OkFarmBackend(task, smart_recovery=smart_ai)
        backend_ai.recovery.wait = Mock()
        calls = [0]

        def flaky_op():
            calls[0] += 1
            if calls[0] <= 4:
                raise FarmInterrupted("target_lock", "未知弹窗遮挡画面")
            return "resumed-ok"

        with patch("src.automation.task_adapter.verify_game_target"):
            self.assertEqual(backend_ai.recovery.execute(flaky_op), "resumed-ok")
        self.assertEqual(calls[0], 5)
        ai_healer.heal.assert_called_once()
        task.notification.assert_called()
        self.assertIn("AI 自愈恢复", task.notification.call_args.args[0])

    def test_daily_focus_recovery_ai_obstruction_and_error_frame_notify(self):
        focus = [False]
        frame = np.zeros((720, 1280, 3), np.uint8)
        interaction = SimpleNamespace(clickable=lambda: focus[0], send_key_up=Mock(), mouse_up=Mock())
        task = SimpleNamespace(
            name="青崖书自动每日任务",
            enabled=True,
            paused=False,
            exit_is_set=lambda: False,
            config={},
            executor=SimpleNamespace(paused=False, interaction=interaction),
            _last_frame=frame,
            _last_interruption_manual=False,
            _recent_events=[],
            _run_dir=None,
            _event=Mock(),
            info_set=Mock(),
            notification=Mock(),
            next_frame=Mock(return_value=frame),
            click=Mock(),
            send_key=Mock(),
            _vision=SimpleNamespace(
                obstruction_clear_target=Mock(return_value=None),
                is_daily=Mock(return_value=True),
                is_main=Mock(return_value=False),
            ),
            _main_vision=None,
            _activity_vision=None,
        )
        ai_healer = SimpleNamespace(
            heal=Mock(
                side_effect=lambda **kw: SimpleNamespace(
                    recovered=bool(kw["verify_resumable"](kw["capture_frame"]())),
                    reason="AI 已关闭活动弹窗",
                    steps_taken=1,
                    aborted_reason=None,
                    protocol_used="responses",
                )
            )
        )
        smart = SmartRecoveryManager(
            config_getter=lambda: {
                "启用非人工失焦自动切回": True,
                "启用 AI 视觉故障接管": True,
                "AI API 地址": "https://api.example.com/v1/responses",
                "AI 模型名称": "gpt-4.1",
            },
            focus_guard=FocusGuard(idle_provider=lambda: 10.0),
            healer_factory=lambda cfg: ai_healer,
        )
        backend = OkDailyActivityBackend(task, smart_recovery=smart)
        with patch("src.automation.daily_task.verify_game_target"), patch(
            "src.automation.daily_task.activate_game", side_effect=lambda *_: focus.__setitem__(0, True)
        ):
            backend._check_input()
            self.assertTrue(focus[0])
            self.assertTrue(backend.clear_obstruction())
        ai_healer.heal.assert_called_once()
        task.notification.assert_called()
        self.assertIn("AI 自愈恢复", task.notification.call_args.args[0])

    def test_cart_focus_loss_releases_e_before_recovery_and_ai_resumes_goal(self):
        focus = [True]
        frame = np.zeros((720, 1280, 3), np.uint8)
        window = SimpleNamespace(hwnd=42, is_foreground=lambda: focus[0])
        interaction = SimpleNamespace(hwnd_window=window, send_key_up=Mock())
        executor = SimpleNamespace(
            interaction=interaction,
            current_job=None,
            paused=False,
            check_enabled=Mock(),
            next_frame=Mock(return_value=frame),
        )
        task = SimpleNamespace(
            name="八荒会战自动攻击辎重车",
            executor=executor,
            paused=False,
            enabled=True,
            exit_is_set=lambda: False,
            send_key_down=Mock(),
            send_key=Mock(),
            click=Mock(),
            info_set=Mock(),
            notification=Mock(),
            _last_frame=None,
            _last_interruption_manual=False,
            _recent_events=[],
            _run_dir=None,
        )
        smart = SmartRecoveryManager(
            config_getter=lambda: {"启用非人工失焦自动切回": True, "启用 AI 视觉故障接管": False},
            focus_guard=FocusGuard(idle_provider=lambda: 10.0),
        )
        backend = OkCartBackend(task, smart_recovery=smart)
        events = []

        def fake_release(inter, key):
            events.append(("release", key))

        def fake_activate(inter):
            events.append(("activate",))
            focus[0] = True

        with patch("src.automation.cart_task.verify_game_target"), patch(
            "src.automation.cart_task.release_key", side_effect=fake_release
        ), patch("src.automation.cart_task.activate_game", side_effect=fake_activate):
            backend.start_combo()
            focus[0] = False
            self.assertFalse(backend.refresh_combo_hold())
        self.assertTrue(focus[0])
        self.assertFalse(backend._holding)
        # Key E must be released BEFORE attempting refocus.
        self.assertEqual(events[:2], [("release", "e"), ("activate",)])

        # Cart task L2 AI recovery on 'outside' resumes current goal and notifies completion.
        cart_task = SimpleNamespace(
            name="八荒会战自动攻击辎重车",
            config={"目标金戈点": 20000},
            info_set=Mock(),
            notification=Mock(),
            executor=executor,
            project_root=ROOT,
            _last_frame=None,
            _last_interruption_manual=False,
            _recent_events=[],
            _run_dir=None,
        )
        cart_task._finished = MethodType(NshmCartTask._finished, cart_task)
        class FakeCartBackend:
            def __init__(self):
                self.last_frame = frame
                self.release_attack = Mock()
                self.try_ai_recover_obstruction = Mock(
                    return_value=RecoveryOutcome(
                        recovered=True,
                        kind=InterruptionKind.GAME_OBSTRUCTION,
                        tier="L2_ai",
                        reason="AI 已关闭遮挡界面",
                    )
                )

            def _smart_recovery_active(self):
                return True

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        fake_backend = FakeCartBackend()
        with patch("src.automation.cart_task.verify_game_target"), patch(
            "src.automation.cart_task.activate_game"
        ), patch("src.automation.cart_task.OkCartBackend", return_value=fake_backend), patch(
            "src.automation.cart_task.run_cart_attack",
            side_effect=[CartResult("outside", 15000, 3, 1), CartResult("goal", 20050, 5, 2)],
        ) as run_flow:
            self.assertTrue(NshmCartTask.run(cart_task))
        self.assertEqual(run_flow.call_count, 2)
        fake_backend.release_attack.assert_called_once()
        fake_backend.try_ai_recover_obstruction.assert_called_once()
        # Both AI recovery and final completion notifications were emitted.
        self.assertGreaterEqual(cart_task.notification.call_count, 2)
        last_msg = cart_task.notification.call_args.args[0]
        self.assertIn("已完成", last_msg)
        self.assertNotIn(MANUAL_STOP_PARAM, cart_task.notification.call_args.kwargs.get("params") or {})

    def test_farm_run_ai_recovery_preserves_completed_runs_and_error_attaches_frame(self):
        from src.automation.farm_flow import FarmError

        frame = np.zeros((720, 1280, 3), np.uint8)
        interaction = SimpleNamespace(clickable=lambda: True, send_key_up=Mock(), mouse_up=Mock())
        task = SimpleNamespace(
            name="千蛊迷阵自动刷副本",
            project_root=ROOT,
            enabled=True,
            paused=False,
            exit_is_set=lambda: False,
            config={"Repeat Count": 3, "团队选择": "团队1"},
            executor=SimpleNamespace(paused=False, interaction=interaction, check_enabled=Mock()),
            _held=False,
            _held_key="w",
            _held_interaction=None,
            _last_state=None,
            _last_frame=frame,
            _last_interruption_manual=False,
            _recent_events=[],
            _run_dir=None,
            _vision=None,
            _event=Mock(),
            _save_frame=Mock(),
            _activate_game=Mock(),
            _stopped_popup=Mock(),
            info_set=Mock(),
            notification=Mock(),
            disable=Mock(),
        )
        task._release_w = MethodType(NshmFarmTask._release_w, task)
        task._is_manual_stop = MethodType(NshmFarmTask._is_manual_stop, task)
        task._farm_vision_config = MethodType(NshmFarmTask._farm_vision_config, task)

        fake_backend = SimpleNamespace(
            recovery=SimpleNamespace(execute=lambda fn: fn()),
            _completed_offset=0,
            _smart_recovery_active=lambda: True,
            try_ai_recover_obstruction=Mock(
                return_value=RecoveryOutcome(
                    recovered=True,
                    kind=InterruptionKind.GAME_OBSTRUCTION,
                    tier="L2_ai",
                    reason="AI 已关闭未知弹窗",
                )
            ),
        )
        seen_repeat_counts = []

        class FakeFlow:
            def __init__(self, backend, settings):
                seen_repeat_counts.append((backend._completed_offset, settings.repeat_count))
                self.completed_runs = 0

            def run(self, start_in_instance=False):
                if len(seen_repeat_counts) == 1:
                    self.completed_runs = 1
                    raise FarmError("page_recovery", "页面恢复超过 3 次")
                self.completed_runs = 2
                return True

        with patch("src.automation.task_adapter.OkFarmBackend", return_value=fake_backend), patch(
            "src.automation.task_adapter.FarmVision"
        ), patch("src.automation.task_adapter.FarmFlow", FakeFlow), patch.object(Path, "mkdir"):
            self.assertTrue(NshmFarmTask.run(task))
        # First pass completed 1/3, AI recovered, second pass ran remaining 2 with offset=1.
        self.assertEqual(seen_repeat_counts, [(0, 3), (1, 2)])
        self.assertEqual(task.notification.call_count, 2)
        self.assertIn("AI 自愈恢复", task.notification.call_args_list[0].args[0])
        self.assertIn("已通关 3 场", task.notification.call_args_list[1].args[0])

        # Error notification attaches self._last_frame when non-manual.
        task.notification.reset_mock()
        task._last_frame = frame
        fake_backend.try_ai_recover_obstruction = Mock(
            return_value=RecoveryOutcome(
                recovered=False,
                kind=InterruptionKind.GAME_OBSTRUCTION,
                tier="L2_ai",
                reason="熔断",
            )
        )

        class FailingFlow:
            def __init__(self, backend, settings):
                self.completed_runs = 0

            def run(self, start_in_instance=False):
                task._last_frame = frame
                raise FarmError("combat", "血量未下降")

        with patch("src.automation.task_adapter.OkFarmBackend", return_value=fake_backend), patch(
            "src.automation.task_adapter.FarmVision"
        ), patch("src.automation.task_adapter.FarmFlow", FailingFlow), patch.object(Path, "mkdir"):
            self.assertFalse(NshmFarmTask.run(task))
        task.notification.assert_called_once()
        self.assertTrue(task.notification.call_args.kwargs.get("error"))
        images = task.notification.call_args.kwargs.get("images")
        self.assertIsNotNone(images)
        self.assertEqual(len(images), 1)
        self.assertIs(images[0], frame)

    def test_daily_activity_timeouts_trigger_ai_fallback_and_resume_while_forbidden_never_do(self):
        from src.automation.daily_activities import ActivityObservation, DailyActivityError
        from src.automation.daily_flow import DailyError
        from src.automation.farm_flow import Target

        frame = np.zeros((720, 1280, 3), np.uint8)

        def make_daily_task():
            return SimpleNamespace(
                name="青崖书自动每日任务",
                project_root=ROOT,
                enabled=True,
                paused=False,
                exit_is_set=lambda: False,
                config={"仅筛选任务": False, "好感度角色": "自动"},
                executor=SimpleNamespace(paused=False, interaction=SimpleNamespace(clickable=lambda: True)),
                _last_frame=frame,
                _last_titles=None,
                _last_interruption_manual=False,
                _recent_events=[],
                _run_dir=None,
                _vision=None,
                _main_vision=None,
                _activity_vision=None,
                _event=Mock(),
                _save_frame=Mock(),
                info_set=Mock(),
                notification=Mock(),
                disable=Mock(),
            )

        # 1) Activity timeouts (moments_like / party_exit / photo_close / affection_return / town_scene)
        #    and DailyError obstruction timeouts trigger AI fallback and resume cleanly.
        for err in (
            DailyActivityError("moments_like", "等待目标页面或控件超时"),
            DailyActivityError("party_exit", "等待目标页面或控件超时"),
            DailyActivityError("photo_close", "三次关闭后仍停留拍照预览页"),
            DailyActivityError("affection_return", "连续多组 Esc 后仍未确认主界面"),
            DailyActivityError("town_scene", "等待目标页面或控件超时"),
            DailyError("title_timeout", "无法确认全部五个卡位标题，停止刷新"),
        ):
            with self.subTest(recoverable_state=err.state):
                task = make_daily_task()
                calls = {"resume": 0, "activity_run": 0}
                ai_recover = Mock(
                    return_value=RecoveryOutcome(
                        recovered=True,
                        kind=InterruptionKind.GAME_OBSTRUCTION,
                        tier="L2_ai",
                        reason="AI 已关闭遮挡弹窗",
                    )
                )
                fake_backend = SimpleNamespace(
                    activate_game=Mock(),
                    _smart_recovery_active=lambda: True,
                    try_ai_recover_obstruction=ai_recover,
                )

                class FakeDailyFlow:
                    def __init__(self, backend, settings):
                        self.locked_slots = {0: "朋友圈", 1: "扮演派对"}
                        self.completed_slots = {2: "拍照", 3: "好感度", 4: "小镇"}
                        self.refresh_counts = [0] * 5

                    def run(self):
                        return True

                class FakeActivitiesFlow:
                    def __init__(self, backend, settings=None, *, already_completed=0):
                        self.completed_tasks = set()

                    def resume_from_current(self, *, selection_only=False):
                        calls["resume"] += 1
                        return True

                    def run(self, *, tasks=None):
                        calls["activity_run"] += 1
                        if calls["activity_run"] == 1:
                            raise err
                        self.completed_tasks = set(tasks or ())
                        return True

                with patch("src.automation.daily_task.DailyVision"), patch(
                    "src.automation.daily_task.FarmVision"
                ), patch("src.automation.daily_activity_vision.DailyActivityVision"), patch(
                    "src.automation.daily_task.OkDailyActivityBackend", return_value=fake_backend
                ), patch("src.automation.daily_task.DailyFlow", FakeDailyFlow), patch(
                    "src.automation.daily_task.DailyActivitiesFlow", FakeActivitiesFlow
                ), patch.object(Path, "mkdir"):
                    self.assertTrue(NshmDailyTask.run(task))
                ai_recover.assert_called_once()
                self.assertEqual(ai_recover.call_args.kwargs.get("error_state"), err.state)
                self.assertEqual(calls["resume"], 2)
                self.assertEqual(calls["activity_run"], 2)
                self.assertEqual(task.notification.call_count, 2)
                self.assertIn("AI 自愈恢复", task.notification.call_args_list[0].args[0])
                self.assertIn("已完成", task.notification.call_args_list[1].args[0])

        # 2) Forbidden states (claim_unverified / refresh_limit / refresh_unchanged / stopped)
        #    MUST NEVER trigger AI fallback.
        for err in (
            DailyError("claim_unverified", "领奖后未确认已领取，停止且不重试"),
            DailyActivityError("claim_unverified", "无法确认「朋友圈」奖励已领取"),
            DailyError("refresh_limit", "已达到青崖书总刷新次数上限"),
            DailyError("refresh_unchanged", "第 1 个卡位连续刷新后标题未变化"),
            DailyError("stopped", "任务已停止或暂停"),
            DailyActivityError("stopped", "任务已停止或暂停"),
        ):
            with self.subTest(forbidden_state=f"{type(err).__name__}:{err.state}"):
                task = make_daily_task()
                ai_recover = Mock()
                fake_backend = SimpleNamespace(
                    activate_game=Mock(),
                    _smart_recovery_active=lambda: True,
                    try_ai_recover_obstruction=ai_recover,
                )

                class RaisingFlow:
                    def __init__(self, backend, settings):
                        self.locked_slots = {}
                        self.completed_slots = {}
                        self.refresh_counts = [0] * 5

                    def run(self):
                        raise err

                class PassResumeFlow:
                    def __init__(self, backend, settings=None, *, already_completed=0):
                        self.completed_tasks = set()

                    def resume_from_current(self, *, selection_only=False):
                        return True

                with patch("src.automation.daily_task.DailyVision"), patch(
                    "src.automation.daily_task.FarmVision"
                ), patch("src.automation.daily_activity_vision.DailyActivityVision"), patch(
                    "src.automation.daily_task.OkDailyActivityBackend", return_value=fake_backend
                ), patch("src.automation.daily_task.DailyFlow", RaisingFlow), patch(
                    "src.automation.daily_task.DailyActivitiesFlow", PassResumeFlow
                ), patch.object(Path, "mkdir"):
                    self.assertFalse(NshmDailyTask.run(task))
                ai_recover.assert_not_called()

        # 3) _verify_daily_resumable rejects still-blocked activity control / incomplete daily titles
        #    so AI is not skipped with L2_already_resumable on partial-overlay obstructions.
        blocked_moments = ActivityObservation("moments", {}, liked=False)
        clear_moments = ActivityObservation("moments", {"moments_like": Target(10, 10, 20, 20)}, liked=False)
        vision_state = [blocked_moments]
        titles_state = [(None, "拍照", "朋友圈", "好感度", "小镇")]
        verify_task = SimpleNamespace(
            name="青崖书自动每日任务",
            enabled=True,
            paused=False,
            exit_is_set=lambda: False,
            executor=SimpleNamespace(paused=False, interaction=SimpleNamespace(clickable=lambda: True)),
            _last_frame=frame,
            _vision=SimpleNamespace(
                is_daily=Mock(return_value=False),
                is_main=Mock(return_value=False),
                read_titles=Mock(side_effect=lambda _f, _ocr: titles_state[0]),
            ),
            _main_vision=None,
            _activity_vision=SimpleNamespace(
                observe=Mock(side_effect=lambda *a, **k: vision_state[0]),
                read_card_statuses=Mock(return_value=None),
            ),
            ocr=Mock(return_value=[]),
            _event=Mock(),
        )
        backend = OkDailyActivityBackend(verify_task)
        self.assertFalse(backend._verify_daily_resumable(frame, error_state="moments_like"))
        vision_state[0] = clear_moments
        self.assertTrue(backend._verify_daily_resumable(frame, error_state="moments_like"))
        verify_task._vision.is_daily.return_value = True
        self.assertFalse(backend._verify_daily_resumable(frame, error_state="title_timeout"))
        titles_state[0] = ("扮演派对", "拍照", "朋友圈", "好感度", "小镇")
        self.assertTrue(backend._verify_daily_resumable(frame, error_state="title_timeout"))

    def test_farm_expanded_timeouts_and_cart_obstruction_fallback_preserve_progress_and_bounds(self):
        from src.automation.farm_flow import FarmError, RecoveryExhausted
        from src.automation.native_safety import FrameUnavailable

        frame = np.zeros((720, 1280, 3), np.uint8)
        interaction = SimpleNamespace(clickable=lambda: True, send_key_up=Mock(), mouse_up=Mock())

        def make_farm_task():
            t = SimpleNamespace(
                name="千蛊迷阵自动刷副本",
                project_root=ROOT,
                enabled=True,
                paused=False,
                exit_is_set=lambda: False,
                config={"Repeat Count": 3, "团队选择": "团队1"},
                executor=SimpleNamespace(paused=False, interaction=interaction, check_enabled=Mock()),
                _held=False,
                _held_key="w",
                _held_interaction=None,
                _last_state=None,
                _last_frame=frame,
                _last_interruption_manual=False,
                _recent_events=[],
                _run_dir=None,
                _vision=None,
                _event=Mock(),
                _save_frame=Mock(),
                _activate_game=Mock(),
                _stopped_popup=Mock(),
                info_set=Mock(),
                notification=Mock(),
                disable=Mock(),
            )
            t._release_w = MethodType(NshmFarmTask._release_w, t)
            t._is_manual_stop = MethodType(NshmFarmTask._is_manual_stop, t)
            t._farm_vision_config = MethodType(NshmFarmTask._farm_vision_config, t)
            return t

        # 1) Farm entry_timeout / state_timeout states (e.g. entering_instance, menu) trigger AI and keep progress.
        task = make_farm_task()
        seen_runs = []
        ai_recover = Mock(
            return_value=RecoveryOutcome(
                recovered=True,
                kind=InterruptionKind.GAME_OBSTRUCTION,
                tier="L2_ai",
                reason="AI 已关闭进入副本弹窗",
            )
        )
        fake_backend = SimpleNamespace(
            recovery=SimpleNamespace(execute=lambda fn: fn()),
            _completed_offset=0,
            _smart_recovery_active=lambda: True,
            try_ai_recover_obstruction=ai_recover,
        )

        class TimeoutThenFinishFlow:
            def __init__(self, backend, settings):
                seen_runs.append((backend._completed_offset, settings.repeat_count))
                self.completed_runs = 0

            def run(self, start_in_instance=False):
                if len(seen_runs) == 1:
                    self.completed_runs = 2
                    raise FarmError("entering_instance", "timed out")
                self.completed_runs = 1
                return True

        with patch("src.automation.task_adapter.OkFarmBackend", return_value=fake_backend), patch(
            "src.automation.task_adapter.FarmVision"
        ), patch("src.automation.task_adapter.FarmFlow", TimeoutThenFinishFlow), patch.object(Path, "mkdir"):
            self.assertTrue(NshmFarmTask.run(task))
        self.assertEqual(seen_runs, [(0, 3), (2, 1)])
        ai_recover.assert_called_once()
        self.assertEqual(ai_recover.call_args.kwargs.get("error_state"), "entering_instance")
        self.assertEqual(task.notification.call_count, 2)
        self.assertIn("AI 自愈恢复", task.notification.call_args_list[0].args[0])

        # 2) Farm forbidden states (input_uncertain / revive limit exceeded / recovery exhausted) never call AI.
        for err in (
            FarmError("input_uncertain", "点击结果不确定"),
            FarmError("boss", "revive limit exceeded"),
            RecoveryExhausted("recovery", "重试 3 次仍未恢复"),
        ):
            with self.subTest(farm_forbidden=f"{err.state}:{err.description}"):
                t = make_farm_task()
                mock_ai = Mock()
                fb = SimpleNamespace(
                    recovery=SimpleNamespace(execute=lambda fn: fn()),
                    _completed_offset=0,
                    _smart_recovery_active=lambda: True,
                    try_ai_recover_obstruction=mock_ai,
                )

                class FailFlow:
                    def __init__(self, backend, settings):
                        self.completed_runs = 0

                    def run(self, start_in_instance=False):
                        raise err

                with patch("src.automation.task_adapter.OkFarmBackend", return_value=fb), patch(
                    "src.automation.task_adapter.FarmVision"
                ), patch("src.automation.task_adapter.FarmFlow", FailFlow), patch.object(Path, "mkdir"):
                    self.assertFalse(NshmFarmTask.run(t))
                mock_ai.assert_not_called()

        # 3) Passive L2_already_resumable never emits AI notify and never infinite-loops.
        t_passive = make_farm_task()
        passive_ai = Mock(
            return_value=RecoveryOutcome(
                recovered=True,
                kind=InterruptionKind.GAME_OBSTRUCTION,
                tier="L2_already_resumable",
                reason="画面已可恢复",
            )
        )
        fb_passive = SimpleNamespace(
            recovery=SimpleNamespace(execute=lambda fn: fn()),
            _completed_offset=0,
            _smart_recovery_active=lambda: True,
            try_ai_recover_obstruction=passive_ai,
        )

        class AlwaysMenuTimeoutFlow:
            def __init__(self, backend, settings):
                self.completed_runs = 0

            def run(self, start_in_instance=False):
                raise FarmError("menu", "timed out")

        with patch("src.automation.task_adapter.OkFarmBackend", return_value=fb_passive), patch(
            "src.automation.task_adapter.FarmVision"
        ), patch("src.automation.task_adapter.FarmFlow", AlwaysMenuTimeoutFlow), patch.object(Path, "mkdir"):
            self.assertFalse(NshmFarmTask.run(t_passive))
        self.assertEqual(passive_ai.call_count, 2)
        t_passive.notification.assert_called_once()
        self.assertNotIn("AI 自愈恢复", t_passive.notification.call_args.args[0])

        # 4) Cart task recovers from FrameUnavailable obstruction, preserves goal, and skips AI when paused.
        executor = SimpleNamespace(interaction=interaction, current_job=None, paused=False)
        cart_task = SimpleNamespace(
            name="八荒会战自动攻击辎重车",
            config={"目标金戈点": 20000},
            enabled=True,
            paused=False,
            exit_is_set=lambda: False,
            info_set=Mock(),
            notification=Mock(),
            executor=executor,
            project_root=ROOT,
            _last_frame=None,
            _last_interruption_manual=False,
            _recent_events=[],
            _run_dir=None,
        )
        cart_task._finished = MethodType(NshmCartTask._finished, cart_task)

        class FakeCartBackend:
            def __init__(self, outcome):
                self.last_frame = frame
                self.release_attack = Mock()
                self.try_ai_recover_obstruction = Mock(return_value=outcome)

            def _smart_recovery_active(self):
                return True

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        fb_cart = FakeCartBackend(
            RecoveryOutcome(
                recovered=True,
                kind=InterruptionKind.GAME_OBSTRUCTION,
                tier="L2_ai",
                reason="AI 已恢复战场画面",
            )
        )
        with patch("src.automation.cart_task.verify_game_target"), patch(
            "src.automation.cart_task.activate_game"
        ), patch("src.automation.cart_task.OkCartBackend", return_value=fb_cart), patch(
            "src.automation.cart_task.run_cart_attack",
            side_effect=[FrameUnavailable("画面短暂不可用"), CartResult("goal", 20100, 2, 1)],
        ) as run_cart:
            self.assertTrue(NshmCartTask.run(cart_task))
        self.assertEqual(run_cart.call_count, 2)
        fb_cart.release_attack.assert_called_once()
        fb_cart.try_ai_recover_obstruction.assert_called_once()
        self.assertIn("AI 自愈恢复", cart_task.notification.call_args_list[0].args[0])
        self.assertIn("已完成", cart_task.notification.call_args_list[1].args[0])

        # Manual pause must prevent AI fallback even on 'outside' result.
        cart_task.paused = True
        cart_task.notification.reset_mock()
        fb_paused = FakeCartBackend(
            RecoveryOutcome(recovered=True, kind=InterruptionKind.GAME_OBSTRUCTION, tier="L2_ai")
        )
        with patch("src.automation.cart_task.verify_game_target"), patch(
            "src.automation.cart_task.activate_game"
        ), patch("src.automation.cart_task.OkCartBackend", return_value=fb_paused), patch(
            "src.automation.cart_task.run_cart_attack",
            return_value=CartResult("outside", 10000, 1, 0),
        ):
            self.assertFalse(NshmCartTask.run(cart_task))
        fb_paused.try_ai_recover_obstruction.assert_not_called()


class ImBindTabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls._app = QApplication.instance() or QApplication([])

    def _pump_events(self, predicate, timeout: float = 2.0):
        import time

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._app.processEvents()
            if predicate():
                return True
            time.sleep(0.01)
        self._app.processEvents()
        return bool(predicate())

    def test_custom_tabs_registered_and_importable(self):
        from ok.core.icons import Icon
        from ok.ui.qt.widget.CustomTab import CustomTab

        custom_tabs = config.get("custom_tabs")
        self.assertIsInstance(custom_tabs, list)
        self.assertIn(["src.ui.im_bind_tab", "ImBindTab"], custom_tabs)
        module = importlib.import_module("src.ui.im_bind_tab")
        tab_cls = getattr(module, "ImBindTab", None)
        self.assertIsNotNone(tab_cls)
        self.assertTrue(issubclass(tab_cls, CustomTab))
        self.assertIsInstance(tab_cls.icon, Icon)

    def test_summary_formatters_never_expose_secrets(self):
        from src.notifications.options import (
            KEY_ENABLED,
            KEY_MODE,
            KEY_QQ_APP_ID,
            KEY_QQ_CLIENT_SECRET,
            KEY_QQ_TARGET_ID,
            KEY_QQ_TARGET_TYPE,
            KEY_WECHAT_BASE_URL,
            KEY_WECHAT_BOT_TOKEN,
            KEY_WECHAT_CONTEXT_TOKEN,
            KEY_WECHAT_USER_ID,
            MODE_QQ_OAUTH,
            MODE_WECHAT_ILINK,
            QQ_TARGET_USER,
        )
        from src.recovery.options import (
            KEY_AI_API_KEY,
            KEY_AI_API_URL,
            KEY_AI_ENABLED,
            KEY_AI_MODEL,
            KEY_AI_PROTOCOL,
            PROTOCOL_RESPONSES,
        )
        from src.ui.im_bind_tab import format_ai_summary, format_qq_summary, format_wechat_summary

        qq_secret = "SUPER_SECRET_QQ_99887766"
        qq_openid = "OPENID_PREFIX_ABCDEF123456"
        qq_text = format_qq_summary(
            {
                KEY_ENABLED: True,
                KEY_MODE: MODE_QQ_OAUTH,
                KEY_QQ_APP_ID: "102030405",
                KEY_QQ_CLIENT_SECRET: qq_secret,
                KEY_QQ_TARGET_TYPE: QQ_TARGET_USER,
                KEY_QQ_TARGET_ID: qq_openid,
            }
        )
        self.assertIn("已生效", qq_text)
        self.assertIn("102030405", qq_text)
        self.assertIn("123456", qq_text)
        self.assertNotIn(qq_secret, qq_text)
        self.assertNotIn(qq_openid, qq_text)

        wx_token = "WX_BOT_TOKEN_SECRET_XYZ999"
        wx_ctx = "WX_CONTEXT_TOKEN_SECRET_888"
        wx_user = "wx_user_full_identifier_987654"
        wx_text = format_wechat_summary(
            {
                KEY_ENABLED: True,
                KEY_MODE: MODE_WECHAT_ILINK,
                KEY_WECHAT_BASE_URL: "https://ilinkai.weixin.qq.com?token=LEAK_ME",
                KEY_WECHAT_BOT_TOKEN: wx_token,
                KEY_WECHAT_USER_ID: wx_user,
                KEY_WECHAT_CONTEXT_TOKEN: wx_ctx,
            }
        )
        self.assertIn("已生效", wx_text)
        self.assertIn("987654", wx_text)
        self.assertNotIn(wx_token, wx_text)
        self.assertNotIn(wx_ctx, wx_text)
        self.assertNotIn(wx_user, wx_text)
        self.assertNotIn("LEAK_ME", wx_text)

        ai_key = "sk-secret-ai-key-never-display"
        ai_text = format_ai_summary(
            {
                KEY_AI_ENABLED: False,
                KEY_AI_PROTOCOL: PROTOCOL_RESPONSES,
                KEY_AI_MODEL: "gpt-4.1",
                KEY_AI_API_URL: "https://user:pass@api.example.com/v1/responses?api_key=URL_SECRET",
                KEY_AI_API_KEY: ai_key,
            }
        )
        self.assertIn("未开启", ai_text)
        self.assertIn("gpt-4.1", ai_text)
        self.assertIn("已配置", ai_text)
        self.assertNotIn(ai_key, ai_text)
        self.assertNotIn("URL_SECRET", ai_text)
        self.assertNotIn("pass@", ai_text)

    def test_im_bind_tab_qr_render_config_writeback_probes_and_stop(self):
        from src.notifications import (
            MODE_WECHAT_ILINK,
            QrBindState,
            STATUS_BOUND,
            STATUS_QR_READY,
            STATUS_WAITING_CLAIM,
            render_qr_png_bytes,
        )
        from src.notifications.options import (
            KEY_ENABLED,
            KEY_MODE,
            KEY_QQ_APP_ID,
            KEY_QQ_CLIENT_SECRET,
            KEY_QQ_TARGET_ID,
            KEY_WECHAT_BOT_TOKEN,
            KEY_WECHAT_CONTEXT_TOKEN,
            KEY_WECHAT_USER_ID,
            MODE_QQ_OAUTH,
            QQ_TARGET_USER,
        )
        from src.ui.im_bind_tab import ImBindTab

        class TrackingConfig(dict):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.save_calls = 0

            def save_file(self):
                self.save_calls += 1

        class FakeExitEvent:
            def __init__(self):
                self.bound = []

            def bind_stop(self, obj):
                self.bound.append(obj)

            def unbind_stop(self, obj):
                if obj in self.bound:
                    self.bound.remove(obj)

        qq_cfg = TrackingConfig()
        ai_cfg = {"启用 AI 视觉故障接管": False, "AI API 地址": "https://api.example.com/v1", "AI 模型名称": "gpt-4o"}
        fake_qq_binder = SimpleNamespace(start=Mock(), start_claim_openid=Mock(), stop=Mock())
        fake_wx_binder = SimpleNamespace(start=Mock(), start_claim_session=Mock(), stop=Mock())
        fake_exit = FakeExitEvent()

        def fake_notify(cfg, *, mode=None):
            return True, f"{mode} 发送成功"

        def fake_ai_probe(cfg):
            return True, "接口连通正常（当前 AI 兜底开关未开启）"

        tab = ImBindTab(
            qq_binder=fake_qq_binder,
            wechat_binder=fake_wx_binder,
            qq_config_getter=lambda: qq_cfg,
            ai_config_getter=lambda: ai_cfg,
            test_notify_fn=fake_notify,
            test_ai_fn=fake_ai_probe,
            exit_event=fake_exit,
        )
        try:
            self.assertEqual(tab.name, "通知与自愈")
            self.assertTrue(tab.add_after_default_tabs)
            self.assertEqual(len(fake_exit.bound), 1)

            # 1) QQ QR render -> waiting_claim -> bound writeback
            qr_png = render_qr_png_bytes("https://q.qq.com/qqbot/openclaw/connect.html?task_id=demo")
            tab._emit_qq_state(QrBindState(status=STATUS_QR_READY, message="请扫码", qr_png_bytes=qr_png))
            self.assertTrue(self._pump_events(lambda: not tab.qq_qr_label.pixmap().isNull()))

            tab._emit_qq_state(
                QrBindState(
                    status=STATUS_BOUND,
                    message="QQ 绑定成功",
                    credentials={
                        "app_id": "102999888",
                        "app_secret": "QQ_RAW_SECRET_VALUE",
                        "target_type": QQ_TARGET_USER,
                        "target_id": "QQ_USER_OPENID_778899",
                    },
                )
            )
            self.assertTrue(self._pump_events(lambda: qq_cfg.get(KEY_QQ_APP_ID) == "102999888"))
            self.assertEqual(qq_cfg[KEY_QQ_CLIENT_SECRET], "QQ_RAW_SECRET_VALUE")
            self.assertEqual(qq_cfg[KEY_QQ_TARGET_ID], "QQ_USER_OPENID_778899")
            self.assertEqual(qq_cfg[KEY_MODE], MODE_QQ_OAUTH)
            self.assertTrue(qq_cfg[KEY_ENABLED])
            self.assertGreaterEqual(qq_cfg.save_calls, 1)
            self.assertIn("102999888", tab.qq_summary_label.text())
            self.assertIn("778899", tab.qq_summary_label.text())
            self.assertNotIn("QQ_RAW_SECRET_VALUE", tab.qq_summary_label.text())

            # 2) WeChat waiting_claim preserves active QQ mode until WeChat is fully bound
            tab._emit_wechat_state(
                QrBindState(
                    status=STATUS_WAITING_CLAIM,
                    message="请在微信发送任意消息",
                    credentials={
                        "base_url": "https://ilinkai.weixin.qq.com",
                        "bot_token": "WX_SECRET_TOKEN_STEP1",
                    },
                )
            )
            self.assertTrue(self._pump_events(lambda: qq_cfg.get(KEY_WECHAT_BOT_TOKEN) == "WX_SECRET_TOKEN_STEP1"))
            self.assertEqual(qq_cfg[KEY_MODE], MODE_QQ_OAUTH)

            tab._emit_wechat_state(
                QrBindState(
                    status=STATUS_BOUND,
                    message="微信绑定成功",
                    credentials={
                        "base_url": "https://ilinkai.weixin.qq.com",
                        "bot_token": "WX_SECRET_TOKEN_FINAL",
                        "from_user_id": "wx_receiver_abcdef",
                        "context_token": "WX_CONTEXT_SECRET_FINAL",
                    },
                )
            )
            self.assertTrue(self._pump_events(lambda: qq_cfg.get(KEY_MODE) == MODE_WECHAT_ILINK))
            self.assertEqual(qq_cfg[KEY_WECHAT_USER_ID], "wx_receiver_abcdef")
            self.assertEqual(qq_cfg[KEY_WECHAT_CONTEXT_TOKEN], "WX_CONTEXT_SECRET_FINAL")
            self.assertIn("abcdef", tab.wechat_summary_label.text())
            self.assertNotIn("WX_SECRET_TOKEN_FINAL", tab.wechat_summary_label.text())
            self.assertNotIn("WX_CONTEXT_SECRET_FINAL", tab.wechat_summary_label.text())

            # 3) Background probe buttons update UI via Qt signals cleanly
            tab.run_qq_test()
            tab.run_wechat_test()
            tab.run_ai_probe()
            self.assertTrue(
                self._pump_events(
                    lambda: (
                        "检测通过" in tab.qq_status_label.text()
                        and "检测通过" in tab.wechat_status_label.text()
                        and "检测通过" in tab.ai_status_label.text()
                        and tab.qq_test_btn.isEnabled()
                        and tab.wechat_test_btn.isEnabled()
                        and tab.ai_test_btn.isEnabled()
                    )
                )
            )
        finally:
            tab.close()
            tab.deleteLater()
            self._app.processEvents()

        fake_qq_binder.stop.assert_called_once()
        fake_wx_binder.stop.assert_called_once()
        self.assertEqual(fake_exit.bound, [])

    def test_im_bind_tab_default_init_claim_guards_and_real_config_persistence(self):
        from ok.util.clazz import init_class_by_name
        from ok.util.config import Config
        from src.notifications import QrBindState, STATUS_BOUND
        from src.notifications.options import (
            KEY_QQ_APP_ID,
            KEY_QQ_CLIENT_SECRET,
            KEY_QQ_TARGET_ID,
            KEY_WECHAT_BOT_TOKEN,
            QQ_TARGET_USER,
            qq_bot_ext_options,
        )
        from src.ui.im_bind_tab import ImBindTab

        # Zero-arg construction matches MainWindow's init_class_by_name path.
        default_tab = init_class_by_name("src.ui.im_bind_tab", "ImBindTab")
        try:
            self.assertIsInstance(default_tab, ImBindTab)
            self.assertEqual(default_tab.name, "通知与自愈")
        finally:
            default_tab.close()
            default_tab.deleteLater()
            self._app.processEvents()

        # Real ok.Config persistence + claim preconditions.
        with tempfile.TemporaryDirectory() as tmp:
            real_cfg = Config(
                QQ_BOT_EXT_OPTION_NAME,
                dict(qq_bot_ext_options.default_config),
                folder=tmp,
            )
            fake_qq_binder = SimpleNamespace(start=Mock(), start_claim_openid=Mock(), stop=Mock())
            fake_wx_binder = SimpleNamespace(start=Mock(), start_claim_session=Mock(), stop=Mock())
            tab = ImBindTab(
                qq_binder=fake_qq_binder,
                wechat_binder=fake_wx_binder,
                qq_config_getter=lambda: real_cfg,
                ai_config_getter=lambda: {},
            )
            try:
                tab.start_qq_claim()
                fake_qq_binder.start_claim_openid.assert_not_called()
                self.assertIn("请先完成", tab.qq_status_label.text())

                tab.start_wechat_claim()
                fake_wx_binder.start_claim_session.assert_not_called()
                self.assertIn("请先完成", tab.wechat_status_label.text())

                tab._emit_qq_state(
                    QrBindState(
                        status=STATUS_BOUND,
                        message="QQ 绑定成功",
                        credentials={
                            "app_id": "102111222",
                            "app_secret": "PERSIST_SECRET_123456",
                            "target_type": QQ_TARGET_USER,
                            "target_id": "OPENID_PERSIST_654321",
                        },
                    )
                )
                self.assertTrue(self._pump_events(lambda: real_cfg.get(KEY_QQ_APP_ID) == "102111222"))

                reloaded = Config(
                    QQ_BOT_EXT_OPTION_NAME,
                    dict(qq_bot_ext_options.default_config),
                    folder=tmp,
                )
                self.assertEqual(reloaded[KEY_QQ_APP_ID], "102111222")
                self.assertEqual(reloaded[KEY_QQ_CLIENT_SECRET], "PERSIST_SECRET_123456")
                self.assertEqual(reloaded[KEY_QQ_TARGET_ID], "OPENID_PERSIST_654321")

                tab.start_qq_claim()
                fake_qq_binder.start_claim_openid.assert_called_once()

                real_cfg[KEY_WECHAT_BOT_TOKEN] = "WX_TOKEN_FOR_REFRESH"
                tab.start_wechat_claim()
                fake_wx_binder.start_claim_session.assert_called_once()
            finally:
                tab.close()
                self._app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
