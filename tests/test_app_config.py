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


if __name__ == "__main__":
    unittest.main(verbosity=2)
