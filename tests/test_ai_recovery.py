"""Offline unit tests for layered fault recovery (src/recovery/)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.recovery import (
    AI_RECOVERY_OPTION_NAME,
    KEY_AI_API_KEY,
    KEY_AI_API_URL,
    KEY_AI_ENABLED,
    KEY_AI_MAX_INTERVENTIONS,
    KEY_AI_MAX_STEPS,
    KEY_AI_MODEL,
    KEY_AI_PROTOCOL,
    KEY_AI_TIMEOUT_SEC,
    KEY_AUTO_REFOCUS,
    KEY_HUMAN_IDLE_RESUME_SEC,
    KEY_HUMAN_WINDOW_SEC,
    PROTOCOL_AUTO,
    PROTOCOL_CHAT_COMPLETIONS,
    PROTOCOL_RESPONSES,
    AiAction,
    AiFaultHealer,
    AiRecoveryResult,
    FocusGuard,
    InterruptionKind,
    RecoveryOutcome,
    SmartRecoveryManager,
    ai_recovery_options,
    get_ai_recovery_config,
    test_ai_recovery_connection,
)
from src.recovery.ai_healer import (
    build_chat_completions_payload,
    build_responses_payload,
    extract_response_text,
    parse_and_validate_action,
    resolve_endpoint_and_protocol,
)


class _FakeResponse:
    def __init__(self, status_code: int = 200, json_data=None, json_error: Exception | None = None):
        self.status_code = status_code
        self._json_data = json_data
        self._json_error = json_error

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._json_data


def _sample_frame() -> np.ndarray:
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    frame[:, :, 1] = 120
    return frame


class TestRecoveryOptionsAndExports(unittest.TestCase):
    def test_option_defaults_and_keys(self):
        self.assertEqual(AI_RECOVERY_OPTION_NAME, "智能故障恢复")
        self.assertEqual(ai_recovery_options.name, AI_RECOVERY_OPTION_NAME)
        defaults = ai_recovery_options.default_config
        self.assertTrue(defaults[KEY_AUTO_REFOCUS])
        self.assertEqual(defaults[KEY_HUMAN_WINDOW_SEC], 3.0)
        self.assertEqual(defaults[KEY_HUMAN_IDLE_RESUME_SEC], 15.0)
        self.assertFalse(defaults[KEY_AI_ENABLED])
        self.assertEqual(defaults[KEY_AI_PROTOCOL], PROTOCOL_AUTO)
        self.assertEqual(defaults[KEY_AI_API_URL], "")
        self.assertEqual(defaults[KEY_AI_API_KEY], "")
        self.assertEqual(defaults[KEY_AI_MODEL], "")
        self.assertEqual(defaults[KEY_AI_MAX_STEPS], 5)
        self.assertEqual(defaults[KEY_AI_MAX_INTERVENTIONS], 3)
        self.assertEqual(defaults[KEY_AI_TIMEOUT_SEC], 20.0)
        self.assertEqual(
            ai_recovery_options.config_type[KEY_AI_PROTOCOL]["options"],
            [PROTOCOL_AUTO, PROTOCOL_CHAT_COMPLETIONS, PROTOCOL_RESPONSES],
        )

    def test_get_ai_recovery_config_handles_missing_and_present_app(self):
        class _FakeGlobalConfig:
            def get_config(self, name):
                if name == AI_RECOVERY_OPTION_NAME:
                    return {KEY_AI_ENABLED: True, KEY_AI_MODEL: "gpt-4o"}
                return None

        class _FakeApp:
            global_config = _FakeGlobalConfig()

        class _FakeOg:
            app = _FakeApp()

        with patch("ok.og", _FakeOg):
            cfg = get_ai_recovery_config()
            self.assertEqual(cfg, {KEY_AI_ENABLED: True, KEY_AI_MODEL: "gpt-4o"})

        class _EmptyOg:
            app = None

        with patch("ok.og", _EmptyOg):
            self.assertIsNone(get_ai_recovery_config())


class TestFocusGuard(unittest.TestCase):
    def test_distinguishes_script_input_from_physical_human_input(self):
        clock_now = [100.0]
        last_os_input = [90.0]

        guard = FocusGuard(
            idle_provider=lambda: clock_now[0] - last_os_input[0],
            clock=lambda: clock_now[0],
            auto_input_grace_sec=0.15,
        )

        # No recent input -> non-human system focus loss
        self.assertFalse(guard.is_recent_human_input(3.0))
        self.assertEqual(
            guard.classify_interruption(False, False, 3.0),
            InterruptionKind.SYSTEM_FOCUS_LOSS,
        )

        # Script simulates input at t=100.0 -> OS last input updates to 100.02
        guard.record_automation_input()
        last_os_input[0] = 100.02
        clock_now[0] = 100.08
        self.assertFalse(guard.is_recent_human_input(3.0))
        self.assertEqual(
            guard.classify_interruption(False, False, 3.0),
            InterruptionKind.SYSTEM_FOCUS_LOSS,
        )

        # Human physically presses Alt+Tab at t=100.5 -> strictly outside script grace window
        last_os_input[0] = 100.5
        clock_now[0] = 100.7
        self.assertTrue(guard.is_recent_human_input(3.0))
        self.assertEqual(
            guard.classify_interruption(False, False, 3.0),
            InterruptionKind.MANUAL_FOCUS_SWITCH,
        )

        # Manual stop takes precedence; focused means in-game obstruction
        self.assertEqual(
            guard.classify_interruption(True, False, 3.0),
            InterruptionKind.MANUAL_STOP,
        )
        self.assertEqual(
            guard.classify_interruption(False, True, 3.0),
            InterruptionKind.GAME_OBSTRUCTION,
        )

    def test_idle_seconds_guards_nan_negative_and_errors(self):
        self.assertEqual(FocusGuard(idle_provider=lambda: float("nan")).idle_seconds(), float("inf"))
        self.assertEqual(FocusGuard(idle_provider=lambda: -2.5).idle_seconds(), 0.0)
        self.assertEqual(
            FocusGuard(idle_provider=lambda: (_ for _ in ()).throw(RuntimeError("boom"))).idle_seconds(),
            float("inf"),
        )

    def test_wait_for_human_idle_resets_on_new_input_and_resumes_after_15s(self):
        now = [100.0]
        last_human_input = [99.5]
        moved_once = [False]

        def fake_wait(sec: float):
            now[0] += sec
            # User moves mouse again at t=108.0 -> resets continuous idle timer
            if not moved_once[0] and now[0] >= 108.0:
                moved_once[0] = True
                last_human_input[0] = now[0]

        guard = FocusGuard(
            idle_provider=lambda: now[0] - last_human_input[0],
            clock=lambda: now[0],
        )

        resumed = guard.wait_for_human_idle(
            idle_target_sec=15.0,
            check_cancelled=lambda: False,
            wait_fn=fake_wait,
            is_game_focused=lambda: False,
            poll_interval=0.5,
        )
        self.assertTrue(resumed)
        # Must wait full 15s AFTER the t=108 mouse movement (i.e. >= 123.0)
        self.assertGreaterEqual(now[0], 123.0)

    def test_wait_for_human_idle_returns_immediately_when_user_refocuses_game(self):
        now = [50.0]
        focused = [False]

        def fake_wait(sec: float):
            now[0] += sec
            if now[0] >= 52.0:
                focused[0] = True

        guard = FocusGuard(idle_provider=lambda: 0.1, clock=lambda: now[0])
        resumed = guard.wait_for_human_idle(
            idle_target_sec=15.0,
            check_cancelled=lambda: False,
            wait_fn=fake_wait,
            is_game_focused=lambda: focused[0],
            poll_interval=0.5,
        )
        self.assertTrue(resumed)
        self.assertLess(now[0], 55.0)

    def test_wait_for_human_idle_zero_target_never_steals_focus_on_idle(self):
        now = [0.0]
        focused = [False]

        def fake_wait(sec: float):
            now[0] += sec
            if now[0] >= 25.0:
                focused[0] = True

        # Even though idle_seconds is 999s, idle_target_sec=0 waits until user refocuses manually.
        guard = FocusGuard(idle_provider=lambda: 999.0, clock=lambda: now[0])
        resumed = guard.wait_for_human_idle(
            idle_target_sec=0.0,
            check_cancelled=lambda: False,
            wait_fn=fake_wait,
            is_game_focused=lambda: focused[0],
            poll_interval=1.0,
        )
        self.assertTrue(resumed)
        self.assertGreaterEqual(now[0], 25.0)

    def test_wait_for_human_idle_honors_cancel_bool_and_exception(self):
        now = [0.0]
        cancelled = [False]

        def fake_wait(sec: float):
            now[0] += sec
            if now[0] >= 2.0:
                cancelled[0] = True

        guard = FocusGuard(idle_provider=lambda: 0.0, clock=lambda: now[0])
        self.assertFalse(
            guard.wait_for_human_idle(
                idle_target_sec=15.0,
                check_cancelled=lambda: cancelled[0],
                wait_fn=fake_wait,
                poll_interval=0.5,
            )
        )

        class _TaskStopped(Exception):
            pass

        def raise_stop():
            raise _TaskStopped("stopped")

        with self.assertRaises(_TaskStopped):
            guard.wait_for_human_idle(
                idle_target_sec=15.0,
                check_cancelled=raise_stop,
                wait_fn=fake_wait,
            )


class TestDualProtocolParsing(unittest.TestCase):
    def test_resolve_endpoint_and_protocol(self):
        self.assertEqual(
            resolve_endpoint_and_protocol("https://api.openai.com/v1", PROTOCOL_AUTO),
            ("https://api.openai.com/v1/chat/completions", "chat_completions"),
        )
        self.assertEqual(
            resolve_endpoint_and_protocol("https://api.openai.com/v1/chat/completions/", PROTOCOL_AUTO),
            ("https://api.openai.com/v1/chat/completions", "chat_completions"),
        )
        self.assertEqual(
            resolve_endpoint_and_protocol("https://api.openai.com/v1/responses", PROTOCOL_AUTO),
            ("https://api.openai.com/v1/responses", "responses"),
        )
        self.assertEqual(
            resolve_endpoint_and_protocol("https://api.openai.com/v1", PROTOCOL_RESPONSES),
            ("https://api.openai.com/v1/responses", "responses"),
        )
        self.assertEqual(
            resolve_endpoint_and_protocol("https://api.openai.com/v1/responses", PROTOCOL_RESPONSES),
            ("https://api.openai.com/v1/responses", "responses"),
        )
        self.assertEqual(
            resolve_endpoint_and_protocol("https://api.openai.com/v1", PROTOCOL_CHAT_COMPLETIONS),
            ("https://api.openai.com/v1/chat/completions", "chat_completions"),
        )
        self.assertEqual(
            resolve_endpoint_and_protocol("https://api.openai.com/v1/chat/completions", PROTOCOL_CHAT_COMPLETIONS),
            ("https://api.openai.com/v1/chat/completions", "chat_completions"),
        )

    def test_payload_builders_match_openai_schemas(self):
        chat_payload = build_chat_completions_payload("gpt-4o", "sys", "usr", "QUJD")
        self.assertEqual(chat_payload["model"], "gpt-4o")
        user_content = chat_payload["messages"][1]["content"]
        self.assertEqual(user_content[0], {"type": "text", "text": "usr"})
        self.assertEqual(
            user_content[1],
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}},
        )

        resp_payload = build_responses_payload("gpt-4.1", "sys", "usr", "QUJD")
        self.assertEqual(resp_payload["model"], "gpt-4.1")
        self.assertEqual(resp_payload["instructions"], "sys")
        input_content = resp_payload["input"][0]["content"]
        self.assertEqual(input_content[0], {"type": "input_text", "text": "usr"})
        self.assertEqual(
            input_content[1],
            {"type": "input_image", "image_url": "data:image/jpeg;base64,QUJD"},
        )

    def test_extract_response_text_both_protocols_and_fallbacks(self):
        # Chat Completions string content
        self.assertEqual(
            extract_response_text(
                {"choices": [{"message": {"content": '{"action":"wait","seconds":1}'}}]},
                "chat_completions",
            ),
            '{"action":"wait","seconds":1}',
        )
        # Chat Completions list content
        self.assertEqual(
            extract_response_text(
                {"choices": [{"message": {"content": [{"type": "text", "text": '{"action":"abort"}'}]}}]},
                "chat_completions",
            ),
            '{"action":"abort"}',
        )
        # Responses top-level output_text
        self.assertEqual(
            extract_response_text(
                {"output_text": '{"action":"press_key","key":"esc"}'},
                "responses",
            ),
            '{"action":"press_key","key":"esc"}',
        )
        # Responses fallback to output[].content[] skipping reasoning items
        self.assertEqual(
            extract_response_text(
                {
                    "output_text": "",
                    "output": [
                        {"type": "reasoning", "summary": []},
                        {
                            "type": "message",
                            "content": [
                                {"type": "output_text", "text": '{"action":"ready_to_resume","risk_level":"safe"}'}
                            ],
                        },
                    ],
                },
                "responses",
            ),
            '{"action":"ready_to_resume","risk_level":"safe"}',
        )

    def test_action_validation_guardrails(self):
        ok_click = parse_and_validate_action(
            '```json\n{"action":"click","x":0.5,"y":0.6,"risk_level":"safe","reason":"关闭弹窗"}\n```'
        )
        self.assertEqual(ok_click.action, "click")
        self.assertEqual(ok_click.x, 0.5)
        self.assertEqual(ok_click.y, 0.6)

        ok_key = parse_and_validate_action('{"action":"press_key","key":"ESC","risk_level":"caution"}')
        self.assertEqual(ok_key.key, "esc")

        for bad_json in (
            "not json at all",
            '["click"]',
            '{"action":"click","x":0.01,"y":0.5,"risk_level":"safe"}',
            '{"action":"click","x":0.5,"y":0.99,"risk_level":"safe"}',
            '{"action":"click","x":true,"y":0.5,"risk_level":"safe"}',
            '{"action":"press_key","key":"alt+f4","risk_level":"safe"}',
            '{"action":"press_key","key":"e","risk_level":"safe"}',
            '{"action":"wait","seconds":5.5,"risk_level":"safe"}',
            '{"action":"wait","seconds":0,"risk_level":"safe"}',
            '{"action":"drag","x":0.5,"y":0.5,"risk_level":"safe"}',
            '{"action":"click","x":0.5,"y":0.5,"risk_level":"high_risk","reason":"发现充值界面"}',
        ):
            with self.assertRaises(ValueError, msg=f"Should reject: {bad_json}"):
                parse_and_validate_action(bad_json)


class TestAiFaultHealer(unittest.TestCase):
    def test_chat_completions_multistep_heal_and_audit_sanitization(self):
        secret_key = "sk-top-secret-never-log-123456"
        requests_seen = []
        clicks = []
        keys = []
        auto_marks = []
        step_state = [0]

        responses = [
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "action": "click",
                                        "x": 0.88,
                                        "y": 0.12,
                                        "risk_level": "safe",
                                        "reason": "点击关闭活动广告",
                                    }
                                )
                            }
                        }
                    ]
                },
            ),
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "action": "press_key",
                                        "key": "esc",
                                        "risk_level": "safe",
                                        "reason": "按 Esc 关闭二级弹窗",
                                    }
                                )
                            }
                        }
                    ]
                },
            ),
        ]

        def fake_post(url, json=None, headers=None, timeout=None):
            requests_seen.append((url, json, headers, timeout))
            return responses[len(requests_seen) - 1]

        def verify_resumable(_frame):
            return step_state[0] >= 2

        def do_click(x, y):
            clicks.append((x, y))
            step_state[0] += 1

        def do_key(k):
            keys.append(k)
            step_state[0] += 1

        healer = AiFaultHealer(
            api_url="https://api.example.com/v1?api_key=leak-query-token",
            api_key=secret_key,
            model="gpt-4o-mini",
            protocol=PROTOCOL_AUTO,
            max_steps=5,
            timeout_sec=12.0,
            settle_delay_sec=0.0,
            http_post=fake_post,
        )
        self.assertNotIn(secret_key, repr(healer))
        self.assertNotIn("leak-query-token", repr(healer))

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_001"
            result = healer.heal(
                task_name="千蛊迷阵自动刷副本",
                expected_state="副本准备或战斗界面",
                capture_frame=_sample_frame,
                execute_click=do_click,
                execute_key=do_key,
                refocus_game=lambda: None,
                verify_resumable=verify_resumable,
                check_cancelled=lambda: False,
                recent_events=["popup_detected"],
                run_dir=run_dir,
                wait_fn=lambda _s: None,
                on_automation_input=lambda: auto_marks.append(1),
            )

            self.assertTrue(result.recovered)
            self.assertEqual(result.steps_taken, 2)
            self.assertEqual(result.protocol_used, "chat_completions")
            self.assertEqual(clicks, [(0.88, 0.12)])
            self.assertEqual(keys, ["esc"])
            self.assertEqual(len(auto_marks), 4)  # before & after click + before & after key
            self.assertTrue(requests_seen[0][0].endswith("/chat/completions"))
            self.assertEqual(requests_seen[0][2]["Authorization"], f"Bearer {secret_key}")

            audit_dir = run_dir / "ai_recovery"
            jpg_files = list(audit_dir.glob("*.jpg"))
            json_files = list(audit_dir.glob("*.json"))
            self.assertEqual(len(jpg_files), 2)
            self.assertEqual(len(json_files), 2)
            for jf in json_files:
                content = jf.read_text(encoding="utf-8")
                self.assertNotIn(secret_key, content)
                self.assertNotIn("leak-query-token", content)

    def test_responses_protocol_heal_and_fallback_extraction(self):
        requests_seen = []
        done = [False]

        def fake_post(url, json=None, headers=None, timeout=None):
            requests_seen.append((url, json, headers))
            return _FakeResponse(
                200,
                {
                    "output_text": "",
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": '{"action":"press_key","key":"space","risk_level":"safe","reason":"确认提示"}',
                                }
                            ],
                        }
                    ],
                },
            )

        healer = AiFaultHealer(
            api_url="https://api.openai.com/v1/responses",
            api_key="sk-test",
            model="gpt-4.1",
            protocol=PROTOCOL_AUTO,
            settle_delay_sec=0.0,
            http_post=fake_post,
        )

        def on_key(k):
            if k == "space":
                done[0] = True

        result = healer.heal(
            task_name="青崖书每日",
            expected_state="日常面板",
            capture_frame=_sample_frame,
            execute_click=lambda _x, _y: None,
            execute_key=on_key,
            refocus_game=lambda: None,
            verify_resumable=lambda _f: done[0],
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
        )
        self.assertTrue(result.recovered)
        self.assertEqual(result.protocol_used, "responses")
        self.assertEqual(requests_seen[0][0], "https://api.openai.com/v1/responses")
        self.assertIn("input", requests_seen[0][1])
        self.assertEqual(requests_seen[0][1]["input"][0]["content"][1]["type"], "input_image")

    def test_high_risk_and_abort_never_execute_input_and_never_log_key(self):
        secret = "sk-ultra-secret-xyz"
        clicks = []

        def fake_post(_url, **_kwargs):
            return _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": '{"action":"click","x":0.5,"y":0.5,"risk_level":"high_risk","reason":"充值界面"}'
                            }
                        }
                    ]
                },
            )

        healer = AiFaultHealer(
            api_url="https://api.example.com/v1",
            api_key=secret,
            model="gpt-4o",
            settle_delay_sec=0.0,
            http_post=fake_post,
        )
        res = healer.heal(
            task_name="test",
            expected_state="ok",
            capture_frame=_sample_frame,
            execute_click=lambda x, y: clicks.append((x, y)),
            execute_key=lambda _k: None,
            refocus_game=lambda: None,
            verify_resumable=lambda _f: False,
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
        )
        self.assertFalse(res.recovered)
        self.assertEqual(res.aborted_reason, "guardrail_rejected")
        self.assertEqual(clicks, [])

        # Verify explicit abort action also stops cleanly
        healer_abort = AiFaultHealer(
            api_url="https://api.example.com/v1",
            api_key=secret,
            model="gpt-4o",
            settle_delay_sec=0.0,
            http_post=lambda _u, **_kw: _FakeResponse(
                200,
                {"choices": [{"message": {"content": '{"action":"abort","risk_level":"safe","reason":"无法安全恢复"}'}}]},
            ),
        )
        res_abort = healer_abort.heal(
            task_name="test",
            expected_state="ok",
            capture_frame=_sample_frame,
            execute_click=lambda x, y: clicks.append((x, y)),
            execute_key=lambda _k: None,
            refocus_game=lambda: None,
            verify_resumable=lambda _f: False,
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
        )
        self.assertFalse(res_abort.recovered)
        self.assertEqual(res_abort.aborted_reason, "ai_abort")
        self.assertEqual(clicks, [])

    def test_ready_to_resume_cannot_bypass_independent_verification(self):
        healer = AiFaultHealer(
            api_url="https://api.example.com/v1",
            api_key="sk-test",
            model="gpt-4o",
            max_steps=2,
            settle_delay_sec=0.0,
            http_post=lambda _u, **_kw: _FakeResponse(
                200,
                {"choices": [{"message": {"content": '{"action":"ready_to_resume","risk_level":"safe"}'}}]},
            ),
        )
        res = healer.heal(
            task_name="test",
            expected_state="战斗界面",
            capture_frame=_sample_frame,
            execute_click=lambda _x, _y: None,
            execute_key=lambda _k: None,
            refocus_game=lambda: None,
            verify_resumable=lambda _f: False,
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
        )
        self.assertFalse(res.recovered)
        self.assertEqual(res.steps_taken, 2)
        self.assertEqual(res.aborted_reason, "max_steps_exceeded")

    def test_human_preemption_during_http_request_blocks_execution(self):
        human_active = [False]
        clicks = []

        def slow_post(_u, **_kw):
            # User touches mouse while model is thinking
            human_active[0] = True
            return _FakeResponse(
                200,
                {"choices": [{"message": {"content": '{"action":"click","x":0.5,"y":0.5,"risk_level":"safe"}'}}]},
            )

        healer = AiFaultHealer(
            api_url="https://api.example.com/v1",
            api_key="sk-test",
            model="gpt-4o",
            settle_delay_sec=0.0,
            http_post=slow_post,
        )
        res = healer.heal(
            task_name="test",
            expected_state="战斗界面",
            capture_frame=_sample_frame,
            execute_click=lambda x, y: clicks.append((x, y)),
            execute_key=lambda _k: None,
            refocus_game=lambda: None,
            verify_resumable=lambda _f: False,
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
            is_human_intervening=lambda: human_active[0],
        )
        self.assertFalse(res.recovered)
        self.assertEqual(res.aborted_reason, "human_input_detected")
        self.assertEqual(clicks, [])

    def test_http_exception_does_not_leak_api_key_in_logs(self):
        secret = "sk-do-not-expose-999"

        def failing_post(_u, **_kw):
            raise RuntimeError(f"failed with header Bearer {secret}")

        healer = AiFaultHealer(
            api_url="https://api.example.com/v1",
            api_key=secret,
            model="gpt-4o",
            settle_delay_sec=0.0,
            http_post=failing_post,
        )
        records = []

        class _CaptureHandler(logging.Handler):
            def emit(self, record):
                records.append(self.format(record))

        handler = _CaptureHandler()
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        try:
            res = healer.heal(
                task_name="test",
                expected_state="ok",
                capture_frame=_sample_frame,
                execute_click=lambda _x, _y: None,
                execute_key=lambda _k: None,
                refocus_game=lambda: None,
                verify_resumable=lambda _f: False,
                check_cancelled=lambda: False,
                wait_fn=lambda _s: None,
            )
        finally:
            root_logger.removeHandler(handler)

        self.assertFalse(res.recovered)
        self.assertNotIn(secret, res.reason)
        for line in records:
            self.assertNotIn(secret, line)


class TestSmartRecoveryManager(unittest.TestCase):
    def test_l0_manual_focus_switch_waits_15s_idle_then_refocuses(self):
        now = [200.0]
        last_input = [199.5]  # 0.5s ago -> physical human switch
        focused = [False]
        refocus_calls = []
        released = []

        guard = FocusGuard(
            idle_provider=lambda: now[0] - last_input[0],
            clock=lambda: now[0],
        )
        mgr = SmartRecoveryManager(
            config_getter=lambda: {
                KEY_AUTO_REFOCUS: True,
                KEY_HUMAN_WINDOW_SEC: 3.0,
                KEY_HUMAN_IDLE_RESUME_SEC: 15.0,
            },
            focus_guard=guard,
        )

        def fake_wait(sec: float):
            now[0] += sec

        def do_refocus():
            refocus_calls.append(now[0])
            focused[0] = True

        outcome = mgr.recover_focus(
            task_name="八荒会战",
            is_focused=lambda: focused[0],
            refocus_game=do_refocus,
            check_cancelled=lambda: False,
            wait_fn=fake_wait,
            release_inputs=lambda: released.append("released"),
            refocus_settle_sec=0.0,
        )
        self.assertTrue(outcome.recovered)
        self.assertEqual(outcome.kind, InterruptionKind.MANUAL_FOCUS_SWITCH)
        self.assertEqual(outcome.tier, "L0_human_idle_resume")
        self.assertEqual(released, ["released"])
        self.assertEqual(len(refocus_calls), 1)
        # Refocus must only occur after continuous 15s idle (199.5 + 15.0 = 214.5)
        self.assertGreaterEqual(refocus_calls[0], 214.5)

    def test_l1_non_human_focus_loss_refocuses_immediately_and_upgrades_to_l2_on_failure(self):
        now = [500.0]
        last_input = [500.0]
        focused = [False]

        guard = FocusGuard(
            idle_provider=lambda: now[0] - last_input[0],
            clock=lambda: now[0],
        )
        # Script just sent an input -> not human!
        guard.record_automation_input()
        now[0] = 500.05

        mgr = SmartRecoveryManager(
            config_getter=lambda: {
                KEY_AUTO_REFOCUS: True,
                KEY_HUMAN_WINDOW_SEC: 3.0,
                KEY_AI_ENABLED: True,
                KEY_AI_API_URL: "https://api.example.com/v1",
                KEY_AI_MODEL: "gpt-4o",
                KEY_AI_MAX_INTERVENTIONS: 3,
            },
            focus_guard=guard,
        )

        # Case 1: L1 succeeds directly
        outcome_l1 = mgr.recover_focus(
            task_name="千蛊迷阵",
            is_focused=lambda: focused[0],
            refocus_game=lambda: focused.__setitem__(0, True),
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
            refocus_settle_sec=0.0,
        )
        self.assertTrue(outcome_l1.recovered)
        self.assertEqual(outcome_l1.kind, InterruptionKind.SYSTEM_FOCUS_LOSS)
        self.assertEqual(outcome_l1.tier, "L1_refocus")

        # Case 2: L1 fails -> falls back to L2 AI
        focused[0] = False
        fixed = [False]
        mgr_l2 = SmartRecoveryManager(
            config_getter=lambda: {
                KEY_AUTO_REFOCUS: True,
                KEY_HUMAN_WINDOW_SEC: 3.0,
                KEY_AI_ENABLED: True,
                KEY_AI_API_URL: "https://api.example.com/v1",
                KEY_AI_MODEL: "gpt-4o",
                KEY_AI_MAX_INTERVENTIONS: 3,
            },
            focus_guard=guard,
            healer_factory=lambda _cfg: AiFaultHealer(
                api_url="https://api.example.com/v1",
                api_key="sk-test",
                model="gpt-4o",
                settle_delay_sec=0.0,
                http_post=lambda _u, **_kw: _FakeResponse(
                    200,
                    {"choices": [{"message": {"content": '{"action":"press_key","key":"esc","risk_level":"safe"}'}}]},
                ),
            ),
        )
        outcome_l2 = mgr_l2.recover_focus(
            task_name="千蛊迷阵",
            is_focused=lambda: False,
            refocus_game=lambda: None,
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
            allow_ai_fallback=True,
            capture_frame=_sample_frame,
            execute_click=lambda _x, _y: None,
            execute_key=lambda _k: fixed.__setitem__(0, True),
            verify_resumable=lambda _f: fixed[0],
            refocus_retries=2,
            refocus_settle_sec=0.0,
        )
        self.assertTrue(outcome_l2.recovered)
        self.assertEqual(outcome_l2.tier, "L2_ai")
        self.assertIsNotNone(outcome_l2.ai_result)
        self.assertEqual(mgr_l2.ai_interventions, 1)

    def test_l2_disabled_by_default_and_intervention_cap_enforced(self):
        guard = FocusGuard(idle_provider=lambda: 100.0)
        # Default config has AI disabled
        mgr_default = SmartRecoveryManager(config_getter=lambda: None, focus_guard=guard)
        out_disabled = mgr_default.recover_obstruction(
            task_name="青崖书每日",
            expected_state="任务面板",
            capture_frame=_sample_frame,
            execute_click=lambda _x, _y: None,
            execute_key=lambda _k: None,
            refocus_game=lambda: None,
            verify_resumable=lambda _f: False,
            check_cancelled=lambda: False,
        )
        self.assertFalse(out_disabled.recovered)
        self.assertEqual(out_disabled.tier, "L2_disabled")

        # Enabled with max_interventions=2 -> 3rd call blocked without invoking HTTP
        http_calls = []

        def fake_post(_u, **_kw):
            http_calls.append(1)
            return _FakeResponse(
                200,
                {"choices": [{"message": {"content": '{"action":"abort","risk_level":"safe","reason":"test"}'}}]},
            )

        mgr_capped = SmartRecoveryManager(
            config_getter=lambda: {
                KEY_AI_ENABLED: True,
                KEY_AI_API_URL: "https://api.example.com/v1",
                KEY_AI_MODEL: "gpt-4o",
                KEY_AI_MAX_INTERVENTIONS: 2,
            },
            focus_guard=guard,
            healer_factory=lambda _cfg: AiFaultHealer(
                api_url="https://api.example.com/v1",
                api_key="sk-test",
                model="gpt-4o",
                settle_delay_sec=0.0,
                http_post=fake_post,
            ),
        )
        for _ in range(2):
            res = mgr_capped.recover_obstruction(
                task_name="青崖书每日",
                expected_state="任务面板",
                capture_frame=_sample_frame,
                execute_click=lambda _x, _y: None,
                execute_key=lambda _k: None,
                refocus_game=lambda: None,
                verify_resumable=lambda _f: False,
                check_cancelled=lambda: False,
                wait_fn=lambda _s: None,
            )
            self.assertEqual(res.tier, "L2_ai")
        self.assertEqual(len(http_calls), 2)

        res_third = mgr_capped.recover_obstruction(
            task_name="青崖书每日",
            expected_state="任务面板",
            capture_frame=_sample_frame,
            execute_click=lambda _x, _y: None,
            execute_key=lambda _k: None,
            refocus_game=lambda: None,
            verify_resumable=lambda _f: False,
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
        )
        self.assertFalse(res_third.recovered)
        self.assertEqual(res_third.tier, "L2_limit_reached")
        self.assertEqual(len(http_calls), 2)

    def test_first_frame_already_resumable_makes_zero_model_calls_and_no_intervention_increment(self):
        http_calls = []
        events = []
        guard = FocusGuard(idle_provider=lambda: 100.0)

        def failing_if_called(*_args, **_kwargs):
            http_calls.append(1)
            raise AssertionError("首帧已可续跑时绝不应发起任何 AI HTTP 请求")

        mgr = SmartRecoveryManager(
            config_getter=lambda: {
                KEY_AUTO_REFOCUS: True,
                KEY_HUMAN_WINDOW_SEC: 3.0,
                KEY_AI_ENABLED: True,
                KEY_AI_API_URL: "https://api.example.com/v1",
                KEY_AI_MODEL: "gpt-4o",
                KEY_AI_MAX_INTERVENTIONS: 3,
            },
            focus_guard=guard,
            healer_factory=lambda _cfg: AiFaultHealer(
                api_url="https://api.example.com/v1",
                api_key="sk-test",
                model="gpt-4o",
                settle_delay_sec=0.0,
                http_post=failing_if_called,
            ),
            event_logger=lambda name, details: events.append((name, details)),
        )

        # Direct recover_obstruction: first frame passes verify_resumable
        outcome = mgr.recover_obstruction(
            task_name="千蛊迷阵",
            expected_state="战斗界面",
            capture_frame=_sample_frame,
            execute_click=lambda _x, _y: None,
            execute_key=lambda _k: None,
            refocus_game=lambda: None,
            verify_resumable=lambda _f: True,
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
        )
        self.assertTrue(outcome.recovered)
        self.assertEqual(outcome.tier, "L2_already_resumable")
        self.assertNotEqual(outcome.tier, "L2_ai")
        self.assertIsNotNone(outcome.ai_result)
        self.assertEqual(outcome.ai_result.steps_taken, 0)
        self.assertEqual(outcome.ai_result.model_calls, 0)
        self.assertEqual(mgr.ai_interventions, 0)
        self.assertEqual(http_calls, [])
        self.assertFalse(any(name in ("l2_ai_start", "l2_ai_finish") for name, _ in events))

        # recover_focus falling back to recover_obstruction when first frame is already resumable
        focus_outcome = mgr.recover_focus(
            task_name="八荒会战",
            is_focused=lambda: False,
            refocus_game=lambda: None,
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
            allow_ai_fallback=True,
            capture_frame=_sample_frame,
            execute_click=lambda _x, _y: None,
            execute_key=lambda _k: None,
            verify_resumable=lambda _f: True,
            refocus_retries=1,
            refocus_settle_sec=0.0,
        )
        self.assertTrue(focus_outcome.recovered)
        self.assertEqual(focus_outcome.tier, "L2_already_resumable")
        self.assertNotEqual(focus_outcome.tier, "L2_ai")
        self.assertEqual(mgr.ai_interventions, 0)
        self.assertEqual(http_calls, [])

    def test_l1_success_human_preempt_and_frame_unavailable_never_count_ai_intervention(self):
        http_calls = []
        events = []
        now = [100.0]
        last_input = [90.0]
        guard = FocusGuard(idle_provider=lambda: now[0] - last_input[0], clock=lambda: now[0])

        def forbidden_post(*_args, **_kwargs):
            http_calls.append(1)
            raise AssertionError("不应调用 AI 模型")

        mgr = SmartRecoveryManager(
            config_getter=lambda: {
                KEY_AUTO_REFOCUS: True,
                KEY_HUMAN_WINDOW_SEC: 3.0,
                KEY_AI_ENABLED: True,
                KEY_AI_API_URL: "https://api.example.com/v1",
                KEY_AI_MODEL: "gpt-4o",
                KEY_AI_MAX_INTERVENTIONS: 3,
            },
            focus_guard=guard,
            healer_factory=lambda _cfg: AiFaultHealer(
                api_url="https://api.example.com/v1",
                api_key="sk-test",
                model="gpt-4o",
                settle_delay_sec=0.0,
                http_post=forbidden_post,
            ),
            event_logger=lambda name, details: events.append((name, details)),
        )

        # 1. L1 refocus succeeds
        focused = [False]
        l1_out = mgr.recover_focus(
            task_name="青崖书每日",
            is_focused=lambda: focused[0],
            refocus_game=lambda: focused.__setitem__(0, True),
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
            allow_ai_fallback=True,
            capture_frame=_sample_frame,
            execute_click=lambda _x, _y: None,
            execute_key=lambda _k: None,
            verify_resumable=lambda _f: False,
            refocus_settle_sec=0.0,
        )
        self.assertTrue(l1_out.recovered)
        self.assertEqual(l1_out.tier, "L1_refocus")
        self.assertEqual(mgr.ai_interventions, 0)

        # 2. Frame unavailable before any model call
        no_frame_out = mgr.recover_obstruction(
            task_name="青崖书每日",
            expected_state="任务面板",
            capture_frame=lambda: None,
            execute_click=lambda _x, _y: None,
            execute_key=lambda _k: None,
            refocus_game=lambda: None,
            verify_resumable=lambda _f: False,
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
        )
        self.assertFalse(no_frame_out.recovered)
        self.assertEqual(no_frame_out.tier, "L2_skipped")
        self.assertEqual(mgr.ai_interventions, 0)

        # 3. Recent human input blocks AI completely
        last_input[0] = 99.5
        human_out = mgr.recover_obstruction(
            task_name="青崖书每日",
            expected_state="任务面板",
            capture_frame=_sample_frame,
            execute_click=lambda _x, _y: None,
            execute_key=lambda _k: None,
            refocus_game=lambda: None,
            verify_resumable=lambda _f: False,
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
        )
        self.assertFalse(human_out.recovered)
        self.assertTrue(human_out.manual)
        self.assertEqual(human_out.tier, "L0_human_preempt")
        self.assertEqual(mgr.ai_interventions, 0)
        self.assertEqual(http_calls, [])
        self.assertFalse(any(name in ("l2_ai_start", "l2_ai_finish") for name, _ in events))


class TestAiRecoveryConnectionProbe(unittest.TestCase):
    def test_chat_completions_probe_success_enabled_and_disabled_notice(self):
        requests_seen = []

        def fake_post(url, json=None, headers=None, timeout=None):
            requests_seen.append((url, json, headers, timeout))
            return _FakeResponse(
                200,
                {"choices": [{"message": {"content": "OK"}}]},
            )

        ok_enabled, msg_enabled = test_ai_recovery_connection(
            {
                KEY_AI_ENABLED: True,
                KEY_AI_PROTOCOL: PROTOCOL_CHAT_COMPLETIONS,
                KEY_AI_API_URL: "https://api.example.com/v1",
                KEY_AI_API_KEY: "sk-probe-secret-1",
                KEY_AI_MODEL: "gpt-4o-mini",
                KEY_AI_TIMEOUT_SEC: 15.0,
            },
            http_post=fake_post,
        )
        self.assertTrue(ok_enabled)
        self.assertIn("接口连通正常", msg_enabled)
        self.assertIn("gpt-4o-mini", msg_enabled)
        self.assertNotIn("开关未开启", msg_enabled)
        self.assertNotIn("sk-probe-secret-1", msg_enabled)
        self.assertEqual(len(requests_seen), 1)
        url, payload, headers, timeout = requests_seen[0]
        self.assertEqual(url, "https://api.example.com/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer sk-probe-secret-1")
        self.assertEqual(timeout, 15.0)
        # Ensure text-only low-token probe with no image data
        self.assertNotIn("image_url", json.dumps(payload, ensure_ascii=False))
        self.assertEqual(payload["max_tokens"], 16)

        # Disabled switch with valid URL + model still probes and adds explicit hint
        ok_disabled, msg_disabled = test_ai_recovery_connection(
            {
                KEY_AI_ENABLED: False,
                KEY_AI_PROTOCOL: PROTOCOL_AUTO,
                KEY_AI_API_URL: "https://api.example.com/v1",
                KEY_AI_API_KEY: "sk-probe-secret-2",
                KEY_AI_MODEL: "gpt-4o-mini",
            },
            http_post=fake_post,
            timeout=7.5,
        )
        self.assertTrue(ok_disabled)
        self.assertIn(
            "接口连通正常（当前 AI 兜底开关未开启，如需生效请在设置中开启）",
            msg_disabled,
        )
        self.assertNotIn("sk-probe-secret-2", msg_disabled)
        self.assertEqual(requests_seen[-1][3], 7.5)

    def test_responses_protocol_probe_success_and_auto_detect(self):
        requests_seen = []

        def fake_post(url, json=None, headers=None, timeout=None):
            requests_seen.append((url, json, headers, timeout))
            return _FakeResponse(
                200,
                {
                    "output_text": "",
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "OK"}],
                        }
                    ],
                },
            )

        ok_resp, msg_resp = test_ai_recovery_connection(
            {
                KEY_AI_ENABLED: True,
                KEY_AI_PROTOCOL: PROTOCOL_RESPONSES,
                KEY_AI_API_URL: "https://api.openai.com/v1",
                KEY_AI_API_KEY: "sk-resp-key",
                KEY_AI_MODEL: "gpt-4.1",
            },
            http_post=fake_post,
        )
        self.assertTrue(ok_resp)
        self.assertIn("接口连通正常", msg_resp)
        self.assertIn(PROTOCOL_RESPONSES, msg_resp)
        self.assertEqual(requests_seen[0][0], "https://api.openai.com/v1/responses")
        self.assertIn("input", requests_seen[0][1])
        self.assertNotIn("input_image", json.dumps(requests_seen[0][1], ensure_ascii=False))

        # Auto-detect /responses suffix
        ok_auto, _msg_auto = test_ai_recovery_connection(
            {
                KEY_AI_ENABLED: True,
                KEY_AI_PROTOCOL: PROTOCOL_AUTO,
                KEY_AI_API_URL: "https://api.openai.com/v1/responses",
                KEY_AI_API_KEY: "sk-resp-key",
                KEY_AI_MODEL: "gpt-4.1",
            },
            http_post=fake_post,
        )
        self.assertTrue(ok_auto)
        self.assertEqual(requests_seen[1][0], "https://api.openai.com/v1/responses")

    def test_chat_completions_400_retries_once_without_optional_params(self):
        payloads_seen = []

        def fake_post(_url, json=None, headers=None, timeout=None):
            payloads_seen.append(dict(json or {}))
            if len(payloads_seen) == 1:
                return _FakeResponse(400, {"error": {"message": "max_tokens is not supported"}})
            return _FakeResponse(200, {"choices": [{"message": {"content": "OK"}}]})

        ok, msg = test_ai_recovery_connection(
            {
                KEY_AI_ENABLED: True,
                KEY_AI_PROTOCOL: PROTOCOL_CHAT_COMPLETIONS,
                KEY_AI_API_URL: "https://api.openai.com/v1",
                KEY_AI_API_KEY: "sk-gpt5-secret",
                KEY_AI_MODEL: "gpt-5",
            },
            http_post=fake_post,
        )
        self.assertTrue(ok)
        self.assertIn("接口连通正常", msg)
        self.assertEqual(len(payloads_seen), 2)
        self.assertIn("max_tokens", payloads_seen[0])
        self.assertIn("temperature", payloads_seen[0])
        self.assertNotIn("max_tokens", payloads_seen[1])
        self.assertNotIn("temperature", payloads_seen[1])
        self.assertEqual(payloads_seen[1]["model"], "gpt-5")
        self.assertIn("messages", payloads_seen[1])

        # Also verify AiFaultHealer._request_action retries once on HTTP 400
        heal_payloads = []

        def fake_heal_post(_url, json=None, headers=None, timeout=None):
            heal_payloads.append(dict(json or {}))
            if len(heal_payloads) == 1:
                return _FakeResponse(400, {"error": {"message": "unsupported parameter"}})
            return _FakeResponse(
                200,
                {"choices": [{"message": {"content": '{"action":"press_key","key":"esc","risk_level":"safe"}'}}]},
            )

        healer = AiFaultHealer(
            api_url="https://api.openai.com/v1",
            api_key="sk-gpt5-secret",
            model="gpt-5",
            settle_delay_sec=0.0,
            http_post=fake_heal_post,
        )
        done = [False]
        heal_res = healer.heal(
            task_name="测试",
            expected_state="正常画面",
            capture_frame=_sample_frame,
            execute_click=lambda _x, _y: None,
            execute_key=lambda _k: done.__setitem__(0, True),
            refocus_game=lambda: None,
            verify_resumable=lambda _f: done[0],
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
        )
        self.assertTrue(heal_res.recovered)
        self.assertEqual(len(heal_payloads), 2)
        self.assertIn("max_tokens", heal_payloads[0])
        self.assertNotIn("max_tokens", heal_payloads[1])
        self.assertNotIn("temperature", heal_payloads[1])
        self.assertNotIn("response_format", heal_payloads[1])

    def test_missing_config_and_default_config_loader(self):
        http_calls = []

        def should_not_call(*_args, **_kwargs):
            http_calls.append(1)
            return _FakeResponse(200, {})

        ok_both, msg_both = test_ai_recovery_connection(
            {KEY_AI_API_URL: "", KEY_AI_MODEL: ""},
            http_post=should_not_call,
        )
        self.assertFalse(ok_both)
        self.assertIn("API 地址", msg_both)
        self.assertIn("模型", msg_both)

        ok_url, msg_url = test_ai_recovery_connection(
            {KEY_AI_API_URL: "  ", KEY_AI_MODEL: "gpt-4o"},
            http_post=should_not_call,
        )
        self.assertFalse(ok_url)
        self.assertIn("API 地址", msg_url)

        ok_model, msg_model = test_ai_recovery_connection(
            {KEY_AI_API_URL: "https://api.example.com/v1", KEY_AI_MODEL: ""},
            http_post=should_not_call,
        )
        self.assertFalse(ok_model)
        self.assertIn("模型", msg_model)

        ok_scheme, msg_scheme = test_ai_recovery_connection(
            {KEY_AI_API_URL: "ftp://api.example.com/v1", KEY_AI_MODEL: "gpt-4o"},
            http_post=should_not_call,
        )
        self.assertFalse(ok_scheme)
        self.assertIn("http", msg_scheme)
        self.assertEqual(http_calls, [])

        # config=None falls back to get_ai_recovery_config()
        with patch(
            "src.recovery.ai_healer.get_ai_recovery_config",
            return_value={
                KEY_AI_ENABLED: True,
                KEY_AI_API_URL: "https://api.example.com/v1",
                KEY_AI_API_KEY: "sk-from-global",
                KEY_AI_MODEL: "gpt-4o",
            },
        ):
            ok_global, msg_global = test_ai_recovery_connection(
                None,
                http_post=lambda _u, **_kw: _FakeResponse(
                    200, {"choices": [{"message": {"content": "OK"}}]}
                ),
            )
        self.assertTrue(ok_global)
        self.assertIn("gpt-4o", msg_global)
        self.assertNotIn("sk-from-global", msg_global)

    def test_probe_failures_and_secret_redaction_in_return_and_logs(self):
        secret = "sk-never-leak-probe-987654"
        query_token = "query-secret-token-xyz"
        records = []

        class _CaptureHandler(logging.Handler):
            def emit(self, record):
                records.append(self.format(record))

        handler = _CaptureHandler()
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        try:
            # 1. HTTP 401
            ok_401, msg_401 = test_ai_recovery_connection(
                {
                    KEY_AI_ENABLED: True,
                    KEY_AI_API_URL: f"https://api.example.com/v1?token={query_token}",
                    KEY_AI_API_KEY: secret,
                    KEY_AI_MODEL: "gpt-4o",
                },
                http_post=lambda _u, **_kw: _FakeResponse(401, {"error": {"message": f"bad key {secret}"}}),
            )
            self.assertFalse(ok_401)
            self.assertIn("401", msg_401)
            self.assertNotIn(secret, msg_401)
            self.assertNotIn(query_token, msg_401)

            # 2. Exception containing plaintext secret
            def raising_post(_u, **_kw):
                raise RuntimeError(f"connection failed with Bearer {secret}")

            ok_exc, msg_exc = test_ai_recovery_connection(
                {
                    KEY_AI_ENABLED: True,
                    KEY_AI_API_URL: f"https://api.example.com/v1?token={query_token}",
                    KEY_AI_API_KEY: secret,
                    KEY_AI_MODEL: "gpt-4o",
                },
                http_post=raising_post,
            )
            self.assertFalse(ok_exc)
            self.assertIn("RuntimeError", msg_exc)
            self.assertNotIn(secret, msg_exc)
            self.assertNotIn(query_token, msg_exc)

            # 3. Non-JSON response
            ok_bad_json, msg_bad_json = test_ai_recovery_connection(
                {
                    KEY_AI_ENABLED: True,
                    KEY_AI_API_URL: "https://api.example.com/v1",
                    KEY_AI_API_KEY: secret,
                    KEY_AI_MODEL: "gpt-4o",
                },
                http_post=lambda _u, **_kw: _FakeResponse(200, json_error=ValueError("bad json")),
            )
            self.assertFalse(ok_bad_json)
            self.assertIn("JSON", msg_bad_json)
            self.assertNotIn(secret, msg_bad_json)

            # 4. Empty / invalid response structure
            ok_empty, msg_empty = test_ai_recovery_connection(
                {
                    KEY_AI_ENABLED: True,
                    KEY_AI_API_URL: "https://api.example.com/v1",
                    KEY_AI_API_KEY: secret,
                    KEY_AI_MODEL: "gpt-4o",
                },
                http_post=lambda _u, **_kw: _FakeResponse(200, {"choices": []}),
            )
            self.assertFalse(ok_empty)
            self.assertIn("响应格式异常", msg_empty)
            self.assertNotIn(secret, msg_empty)

            # 5. Request timeout
            import requests as _requests

            def timeout_post(_u, **_kw):
                raise _requests.Timeout(f"timed out for {secret}")

            ok_timeout, msg_timeout = test_ai_recovery_connection(
                {
                    KEY_AI_ENABLED: True,
                    KEY_AI_API_URL: "https://api.example.com/v1",
                    KEY_AI_API_KEY: secret,
                    KEY_AI_MODEL: "gpt-4o",
                },
                http_post=timeout_post,
                timeout=5.0,
            )
            self.assertFalse(ok_timeout)
            self.assertIn("超时", msg_timeout)
            self.assertIn("5s", msg_timeout)
            self.assertNotIn(secret, msg_timeout)
        finally:
            root_logger.removeHandler(handler)

        for line in records:
            self.assertNotIn(secret, line)
            self.assertNotIn(query_token, line)

    def test_force_consult_first_bypasses_initial_verify_and_tracks_frame_change_in_history(self):
        prompts_seen = []
        frame_a = np.zeros((360, 640, 3), dtype=np.uint8)
        frame_a[:, :, 1] = 80
        frame_b = frame_a.copy()
        frame_b[40:180, 120:420, 2] = 220

        current_frame = [frame_a]
        clicks = []
        responses = [
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "action": "click",
                                        "x": 0.25,
                                        "y": 0.25,
                                        "risk_level": "safe",
                                        "diagnosis": "活动推广弹窗",
                                        "reason": "第一次尝试点空白处关闭",
                                    }
                                )
                            }
                        }
                    ]
                },
            ),
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "action": "click",
                                        "x": 0.89,
                                        "y": 0.14,
                                        "risk_level": "safe",
                                        "diagnosis": "活动推广弹窗仍在",
                                        "reason": "改点右上角关闭按钮",
                                    }
                                )
                            }
                        }
                    ]
                },
            ),
        ]

        def fake_post(_url, json=None, **_kw):
            prompts_seen.append(json["messages"][1]["content"][0]["text"])
            return responses[len(prompts_seen) - 1]

        def do_click(x, y):
            clicks.append((x, y))
            if len(clicks) == 2:
                current_frame[0] = frame_b

        healer = AiFaultHealer(
            api_url="https://api.example.com/v1",
            api_key="sk-test",
            model="gpt-4o",
            max_steps=4,
            settle_delay_sec=0.0,
            http_post=fake_post,
        )
        # Background corner anchor returns True even while popup is centered;
        # force_consult_first=True ensures AI is still consulted and step-1
        # unchanged frame continues to step-2 self-correction.
        res = healer.heal(
            task_name="青崖书自动每日任务",
            expected_state="青崖书面板无弹窗",
            capture_frame=lambda: current_frame[0],
            execute_click=do_click,
            execute_key=lambda _k: None,
            refocus_game=lambda: None,
            verify_resumable=lambda _f: True,
            check_cancelled=lambda: False,
            wait_fn=lambda _s: None,
            force_consult_first=True,
        )
        self.assertTrue(res.recovered)
        self.assertEqual(res.steps_taken, 2)
        self.assertEqual(res.model_calls, 2)
        self.assertEqual(clicks, [(0.25, 0.25), (0.89, 0.14)])
        self.assertIn('"frame_changed": false', prompts_seen[1])
        self.assertIn('"x": 0.25', prompts_seen[1])


if __name__ == "__main__":
    unittest.main()
