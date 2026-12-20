"""Offline unit tests for QQ Bot extended notifications, Globals bridge, and WorldChatTask reporting."""
from __future__ import annotations

import base64
import importlib
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from ok.core.events import EventBus, communicate
from ok.task.exceptions import TaskDisabledException
from ok.util.handler import ExitEvent

from src.notifications import (
    MANUAL_STOP_PARAM,
    QQ_BOT_EXT_OPTION_NAME,
    OneBotV11Sender,
    QQExtNotificationBridge,
    QQOfficialOAuthSender,
    WebhookSender,
    encode_frame_jpeg_base64,
    format_task_notification,
    mask_secret,
    notify_task_event,
    qq_bot_ext_options,
)
from src.notifications.options import (
    KEY_ATTACH_SCREENSHOT,
    KEY_ENABLED,
    KEY_IGNORE_MANUAL_STOP,
    KEY_MODE,
    KEY_ONEBOT_TARGET_ID,
    KEY_ONEBOT_TARGET_TYPE,
    KEY_ONEBOT_TOKEN,
    KEY_ONEBOT_URL,
    KEY_QQ_APP_ID,
    KEY_QQ_CLIENT_SECRET,
    KEY_QQ_SANDBOX,
    KEY_QQ_TARGET_ID,
    KEY_QQ_TARGET_TYPE,
    KEY_WEBHOOK_TOKEN,
    KEY_WEBHOOK_URL,
    MODE_ONEBOT,
    MODE_QQ_OAUTH,
    MODE_WEBHOOK,
    ONEBOT_GROUP,
    ONEBOT_PRIVATE,
    QQ_TARGET_CHANNEL,
    QQ_TARGET_GROUP,
    QQ_TARGET_USER,
)
from src.world_chat.world_chat_flow import ChatError, ChatStopped
from src.world_chat.world_chat_task import WorldChatTask


class _FakeResponse:
    def __init__(self, status_code: int = 200, data=None, json_error: Exception | None = None):
        self.status_code = status_code
        self._data = data if data is not None else {}
        self._json_error = json_error

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._data


class ImageEncodeTests(unittest.TestCase):
    def test_encode_bgr_bgra_gray_and_resize(self):
        bgr = np.full((60, 80, 3), 120, dtype=np.uint8)
        bgra = np.full((60, 80, 4), 200, dtype=np.uint8)
        gray = np.full((40, 40), 90, dtype=np.uint8)
        float_img = np.full((40, 40, 3), 150.5, dtype=np.float32)

        for frame in (bgr, bgra, gray, float_img):
            encoded = encode_frame_jpeg_base64(frame, max_side=64)
            self.assertIsInstance(encoded, str)
            raw = base64.b64decode(encoded)
            self.assertTrue(raw.startswith(b"\xff\xd8"))

    def test_encode_invalid_inputs_return_none(self):
        self.assertIsNone(encode_frame_jpeg_base64(None))
        self.assertIsNone(encode_frame_jpeg_base64("not-an-image"))
        self.assertIsNone(encode_frame_jpeg_base64(np.zeros((0, 10, 3), dtype=np.uint8)))
        self.assertIsNone(encode_frame_jpeg_base64(np.zeros((10, 10, 1), dtype=np.uint8)))


class OneBotSenderTests(unittest.TestCase):
    def test_private_message_with_screenshot_and_bearer_token(self):
        calls = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            calls.append((url, json, headers, timeout))
            return _FakeResponse(200, {"status": "ok", "retcode": 0})

        frame = np.full((32, 48, 3), 64, dtype=np.uint8)
        sender = OneBotV11Sender(http_post=fake_post, timeout=5.0)
        ok = sender.send(
            "http://127.0.0.1:3000/",
            "onebot-secret-token",
            ONEBOT_PRIVATE,
            "123456789",
            "刷本完成",
            "共完成 10 次",
            images=[frame],
        )
        self.assertTrue(ok)
        self.assertEqual(len(calls), 1)
        url, payload, headers, timeout = calls[0]
        self.assertEqual(url, "http://127.0.0.1:3000/send_private_msg")
        self.assertEqual(timeout, 5.0)
        self.assertEqual(headers, {"Authorization": "Bearer onebot-secret-token"})
        self.assertEqual(payload["user_id"], 123456789)
        self.assertEqual(len(payload["message"]), 2)
        self.assertEqual(payload["message"][0]["type"], "text")
        self.assertIn("刷本完成", payload["message"][0]["data"]["text"])
        self.assertEqual(payload["message"][1]["type"], "image")
        self.assertTrue(payload["message"][1]["data"]["file"].startswith("base64://"))

    def test_group_message_and_async_status(self):
        calls = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            calls.append((url, json, headers))
            return _FakeResponse(200, {"status": "async", "retcode": 1})

        sender = OneBotV11Sender(http_post=fake_post)
        ok = sender.send("http://127.0.0.1:3000", "", ONEBOT_GROUP, "987654321", "通知", "正文")
        self.assertTrue(ok)
        url, payload, headers = calls[0]
        self.assertEqual(url, "http://127.0.0.1:3000/send_group_msg")
        self.assertEqual(payload["group_id"], 987654321)
        self.assertEqual(headers, {})

    def test_onebot_error_handling_and_redacted_logs(self):
        secret = "OB_SUPER_SECRET_999"
        sender_failed = OneBotV11Sender(
            http_post=lambda *a, **k: _FakeResponse(200, {"status": "failed", "retcode": 0})
        )
        sender_exc = OneBotV11Sender(
            http_post=Mock(side_effect=RuntimeError(f"boom {secret} http://host/?access_token={secret}"))
        )
        sender_bad_json = OneBotV11Sender(
            http_post=lambda *a, **k: _FakeResponse(200, json_error=ValueError(f"bad {secret}"))
        )

        with patch("src.notifications.qq_notifier.logger") as mock_logger:
            self.assertFalse(sender_failed.send("http://127.0.0.1:3000", secret, ONEBOT_PRIVATE, "1001", "t", "m"))
            self.assertFalse(sender_exc.send("http://127.0.0.1:3000", secret, ONEBOT_PRIVATE, "1001", "t", "m"))
            self.assertFalse(sender_bad_json.send("http://127.0.0.1:3000", secret, ONEBOT_PRIVATE, "1001", "t", "m"))
            self.assertFalse(sender_failed.send("", secret, ONEBOT_PRIVATE, "1001", "t", "m"))

            logged = " ".join(str(call) for call in mock_logger.warning.call_args_list)
            self.assertNotIn(secret, logged)


class QQOfficialOAuthSenderTests(unittest.TestCase):
    def test_token_cache_expiry_refresh_and_targets(self):
        now = [100.0]
        calls = []
        token_counter = [0]

        def fake_post(url, *, json=None, headers=None, timeout=None):
            calls.append((url, json, headers))
            if url == QQOfficialOAuthSender.TOKEN_URL:
                token_counter[0] += 1
                return _FakeResponse(200, {"access_token": f"tok-{token_counter[0]}", "expires_in": "120"})
            return _FakeResponse(200, {"id": "msg-1"})

        sender = QQOfficialOAuthSender(http_post=fake_post, clock=lambda: now[0])

        # First call fetches token and sends to channel
        self.assertTrue(
            sender.send("app1", "sec1", QQ_TARGET_CHANNEL, "ch-1", "标题", "内容")
        )
        # Second call within TTL reuses cached token and sends to group OpenID in sandbox
        now[0] += 50.0
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        self.assertTrue(
            sender.send("app1", "sec1", QQ_TARGET_GROUP, "grp-1", "标题", "异常", images=[frame], sandbox=True)
        )
        self.assertEqual(token_counter[0], 1)

        # Advance past TTL (120 -> 96s TTL) so token refreshes automatically
        now[0] += 60.0
        self.assertTrue(
            sender.send("app1", "sec1", QQ_TARGET_USER, "usr-1", "标题", "单聊")
        )
        self.assertEqual(token_counter[0], 2)

        # Verify endpoints and payloads
        msg_calls = [c for c in calls if c[0] != QQOfficialOAuthSender.TOKEN_URL]
        self.assertEqual(msg_calls[0][0], f"{QQOfficialOAuthSender.PROD_BASE}/channels/ch-1/messages")
        self.assertEqual(msg_calls[0][2], {"Authorization": "QQBot tok-1"})
        self.assertEqual(msg_calls[1][0], f"{QQOfficialOAuthSender.SANDBOX_BASE}/v2/groups/grp-1/messages")
        self.assertEqual(msg_calls[1][1]["msg_type"], 0)
        self.assertIn("1 张故障截图", msg_calls[1][1]["content"])
        self.assertEqual(msg_calls[2][0], f"{QQOfficialOAuthSender.PROD_BASE}/v2/users/usr-1/messages")
        self.assertEqual(msg_calls[2][2], {"Authorization": "QQBot tok-2"})

    def test_short_ttl_does_not_outlive_server_expiry(self):
        now = [0.0]
        token_counter = [0]

        def fake_post(url, *, json=None, headers=None, timeout=None):
            if url == QQOfficialOAuthSender.TOKEN_URL:
                token_counter[0] += 1
                return _FakeResponse(200, {"access_token": f"short-{token_counter[0]}", "expires_in": 10})
            return _FakeResponse(200, {"id": "ok"})

        sender = QQOfficialOAuthSender(http_post=fake_post, clock=lambda: now[0])
        self.assertTrue(sender.send("app1", "sec1", QQ_TARGET_CHANNEL, "c1", "t", "m1"))
        now[0] += 9.0
        self.assertTrue(sender.send("app1", "sec1", QQ_TARGET_CHANNEL, "c1", "t", "m2"))
        self.assertEqual(token_counter[0], 2)

    def test_401_invalidates_token_and_retries_once(self):
        token_counter = [0]
        send_tokens = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            if url == QQOfficialOAuthSender.TOKEN_URL:
                token_counter[0] += 1
                return _FakeResponse(200, {"access_token": f"tok-{token_counter[0]}", "expires_in": 7200})
            send_tokens.append(headers["Authorization"])
            if len(send_tokens) == 1:
                return _FakeResponse(401, {"message": "token expired"})
            return _FakeResponse(200, {"id": "ok"})

        sender = QQOfficialOAuthSender(http_post=fake_post)
        self.assertTrue(sender.send("app1", "sec1", QQ_TARGET_CHANNEL, "c1", "t", "m"))
        self.assertEqual(token_counter[0], 2)
        self.assertEqual(send_tokens, ["QQBot tok-1", "QQBot tok-2"])

    def test_oauth_logs_never_leak_secret_or_token(self):
        secret = "QQ_CLIENT_SECRET_XYZ789"

        def fake_post(url, *, json=None, headers=None, timeout=None):
            raise RuntimeError(f"network error secret={secret}")

        sender = QQOfficialOAuthSender(http_post=fake_post)
        with patch("src.notifications.qq_notifier.logger") as mock_logger:
            self.assertFalse(sender.send("app1", secret, QQ_TARGET_CHANNEL, "c1", "t", "m"))
            logged = " ".join(str(call) for call in mock_logger.warning.call_args_list)
            self.assertNotIn(secret, logged)


class WebhookSenderTests(unittest.TestCase):
    def test_webhook_payload_headers_and_redacted_error_logs(self):
        calls = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            calls.append((url, json, headers))
            return _FakeResponse(200, {"ok": True})

        frame = np.full((24, 32, 3), 200, dtype=np.uint8)
        sender = WebhookSender(http_post=fake_post)
        ok = sender.send(
            "https://relay.example.com/hook",
            "wh-secret-42",
            "异常中断",
            "失焦停止",
            error=True,
            images=[frame],
        )
        self.assertTrue(ok)
        url, payload, headers = calls[0]
        self.assertEqual(url, "https://relay.example.com/hook")
        self.assertEqual(headers, {"Authorization": "Bearer wh-secret-42"})
        self.assertEqual(payload["app"], "ok-nsh")
        self.assertEqual(payload["title"], "异常中断")
        self.assertEqual(payload["message"], "失焦停止")
        self.assertTrue(payload["error"])
        self.assertEqual(len(payload["images_base64"]), 1)

        secret = "WH_TOP_SECRET_KEY"
        bad_sender = WebhookSender(http_post=Mock(side_effect=OSError(f"fail token={secret}")))
        with patch("src.notifications.qq_notifier.logger") as mock_logger:
            self.assertFalse(bad_sender.send(f"https://relay.example.com/?token={secret}", secret, "t", "m"))
            logged = " ".join(str(call) for call in mock_logger.warning.call_args_list)
            self.assertNotIn(secret, logged)


class BridgeAndGlobalsTests(unittest.TestCase):
    def test_async_dispatch_manual_stop_filter_and_coexistence(self):
        bus = EventBus()
        native_received = []
        bus.notification.connect(lambda *args: native_received.append(args))

        sent_requests = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            sent_requests.append((url, json, headers))
            return _FakeResponse(200, {"status": "ok", "retcode": 0})

        cfg = {
            KEY_ENABLED: True,
            KEY_MODE: MODE_ONEBOT,
            KEY_ONEBOT_URL: "http://127.0.0.1:3000",
            KEY_ONEBOT_TOKEN: "secret-tok",
            KEY_ONEBOT_TARGET_TYPE: ONEBOT_PRIVATE,
            KEY_ONEBOT_TARGET_ID: "12345",
            KEY_ATTACH_SCREENSHOT: True,
            KEY_IGNORE_MANUAL_STOP: True,
        }
        exit_event = ExitEvent()
        bridge = QQExtNotificationBridge(
            lambda: cfg,
            exit_event=exit_event,
            http_post=fake_post,
            min_interval=0.0,
        )
        bridge.attach(bus)
        try:
            # 1) Manual stop via TaskExecutor ('Stopped') -> ignored by QQ bridge, delivered to native subscriber
            bus.notification.emit("Stopped", "世界频道自动发言", False, False, None, None, None)
            # 2) Manual stop via MANUAL_STOP_PARAM -> ignored by QQ bridge
            bus.notification.emit(
                "已手动停止",
                "世界频道自动发言 - 已手动停止",
                False,
                True,
                None,
                {MANUAL_STOP_PARAM: True},
                None,
            )
            # 3) Real error with screenshot -> dispatched asynchronously
            frame = np.full((20, 20, 3), 180, dtype=np.uint8)
            bus.notification.emit("游戏失焦中断", "世界频道自动发言 - 异常中断", True, True, None, None, [frame])
            self.assertTrue(bridge.wait_until_idle(timeout=3.0))

            self.assertEqual(len(native_received), 3)
            self.assertEqual(len(sent_requests), 1)
            self.assertEqual(sent_requests[0][0], "http://127.0.0.1:3000/send_private_msg")
            self.assertEqual(len(sent_requests[0][1]["message"]), 2)

            # 4) Turn off ignore-manual-stop and screenshot attachment
            cfg[KEY_IGNORE_MANUAL_STOP] = False
            cfg[KEY_ATTACH_SCREENSHOT] = False
            bus.notification.emit(
                "手动停止详情 {{ok}}",
                "标题",
                False,
                True,
                None,
                {MANUAL_STOP_PARAM: True},
                [frame],
            )
            self.assertTrue(bridge.wait_until_idle(timeout=3.0))
            self.assertEqual(len(sent_requests), 2)
            self.assertEqual(len(sent_requests[1][1]["message"]), 1)
            self.assertIn("{ok}", sent_requests[1][1]["message"][0]["data"]["text"])
        finally:
            exit_event.set()
            bridge.stop()

        # After exit_event.set(), bridge must be disconnected and worker stopped
        self.assertFalse(bridge._worker.is_alive())
        self.assertNotIn(bridge.on_notification, bus.notification._subscribers)

    def test_bridge_disconnects_on_plain_threading_event(self):
        bus = EventBus()
        plain_exit = threading.Event()
        bridge = QQExtNotificationBridge(lambda: {KEY_ENABLED: False}, exit_event=plain_exit, min_interval=0.0)
        bridge.attach(bus)
        self.assertIn(bridge.on_notification, bus.notification._subscribers)

        plain_exit.set()
        bridge._worker.join(timeout=2.0)
        self.assertFalse(bridge._worker.is_alive())
        self.assertNotIn(bridge.on_notification, bus.notification._subscribers)

    def test_bridge_queue_overflow_and_config_error_isolation(self):
        bus = EventBus()
        native_calls = []
        bus.notification.connect(lambda *a: native_calls.append(a))

        def broken_config():
            raise RuntimeError("config read failed")

        bridge = QQExtNotificationBridge(broken_config, min_interval=0.0)
        bridge.attach(bus)
        try:
            bus.notification.emit("msg", "title", False, True, None, None, None)
            self.assertEqual(len(native_calls), 1)
        finally:
            bridge.stop()

        # Verify queue overflow (>32 items while worker is blocked) never blocks or raises
        release_worker = threading.Event()
        delivered = []

        def slow_post(url, *, json=None, headers=None, timeout=None):
            release_worker.wait(timeout=2.0)
            delivered.append(json["message"])
            return _FakeResponse(200, {"ok": True})

        cfg = {
            KEY_ENABLED: True,
            KEY_MODE: MODE_WEBHOOK,
            KEY_WEBHOOK_URL: "https://relay.example.com/hook",
            KEY_WEBHOOK_TOKEN: "tok",
        }
        overflow_bridge = QQExtNotificationBridge(lambda: cfg, http_post=slow_post, min_interval=0.0)
        try:
            for idx in range(40):
                overflow_bridge.on_notification(f"msg-{idx}", "title", error=False, tray=True)
            release_worker.set()
            self.assertTrue(overflow_bridge.wait_until_idle(timeout=3.0))
            self.assertGreaterEqual(len(delivered), 1)
            self.assertLessEqual(len(delivered), 33)
            self.assertIn("msg-39", delivered)
        finally:
            release_worker.set()
            overflow_bridge.stop()

    def test_bridge_dispatches_qq_oauth_and_webhook_modes(self):
        calls = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            calls.append((url, json, headers))
            if url == QQOfficialOAuthSender.TOKEN_URL:
                return _FakeResponse(200, {"access_token": "oauth-tok", "expires_in": 3600})
            return _FakeResponse(200, {"ok": True})

        cfg = {
            KEY_ENABLED: True,
            KEY_MODE: MODE_QQ_OAUTH,
            KEY_QQ_APP_ID: "app-id",
            KEY_QQ_CLIENT_SECRET: "app-sec",
            KEY_QQ_TARGET_TYPE: QQ_TARGET_GROUP,
            KEY_QQ_TARGET_ID: "grp-openid",
            KEY_QQ_SANDBOX: False,
        }
        bridge = QQExtNotificationBridge(lambda: cfg, http_post=fake_post, min_interval=0.0)
        try:
            bridge.on_notification("测试内容", "测试标题", error=False, tray=True)
            self.assertTrue(bridge.wait_until_idle(timeout=3.0))
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][0], QQOfficialOAuthSender.TOKEN_URL)
            self.assertEqual(calls[1][0], f"{QQOfficialOAuthSender.PROD_BASE}/v2/groups/grp-openid/messages")
        finally:
            bridge.stop()

    def test_globals_attaches_and_cleans_up_on_exit_event(self):
        from src.globals import Globals

        exit_event = ExitEvent()
        g = Globals(exit_event)
        try:
            self.assertIn(g.qq_notification_bridge.on_notification, communicate.notification._subscribers)
        finally:
            exit_event.set()
            g.stop()

        self.assertNotIn(g.qq_notification_bridge.on_notification, communicate.notification._subscribers)
        self.assertFalse(g.qq_notification_bridge._worker.is_alive())

    def test_globals_import_without_pyside6(self):
        # Verify src.globals degrades cleanly to object base when PySide6 is absent.
        saved_modules = {
            k: v for k, v in sys.modules.items() if k == "PySide6" or k.startswith("PySide6.")
        }
        saved_globals = sys.modules.pop("src.globals", None)
        try:
            sys.modules["PySide6"] = None
            sys.modules["PySide6.QtCore"] = None
            mod = importlib.import_module("src.globals")
            self.assertIs(mod.Globals.__bases__[0], object)
            exit_event = ExitEvent()
            instance = mod.Globals(exit_event)
            try:
                self.assertIn(instance.qq_notification_bridge.on_notification, communicate.notification._subscribers)
            finally:
                exit_event.set()
                instance.stop()
        finally:
            sys.modules.pop("src.globals", None)
            sys.modules.pop("PySide6", None)
            sys.modules.pop("PySide6.QtCore", None)
            sys.modules.update(saved_modules)
            if saved_globals is not None:
                sys.modules["src.globals"] = saved_globals
            else:
                importlib.import_module("src.globals")


class ReporterAndOptionsTests(unittest.TestCase):
    def test_config_option_contract(self):
        self.assertEqual(QQ_BOT_EXT_OPTION_NAME, "QQ 机器人扩展通知")
        self.assertEqual(qq_bot_ext_options.name, QQ_BOT_EXT_OPTION_NAME)
        self.assertFalse(qq_bot_ext_options.default_config[KEY_ENABLED])
        self.assertTrue(qq_bot_ext_options.default_config[KEY_ATTACH_SCREENSHOT])
        self.assertTrue(qq_bot_ext_options.default_config[KEY_IGNORE_MANUAL_STOP])
        self.assertEqual(mask_secret("abcd1234"), "ab***34")
        self.assertEqual(mask_secret("123"), "***")
        self.assertEqual(mask_secret(""), "")

    def test_notify_task_event_escapes_braces_with_manual_stop_params(self):
        captured = {}

        class _Task:
            name = "测试任务"

            def notification(self, message, **kwargs):
                captured["message"] = message
                captured["kwargs"] = kwargs

        body = notify_task_event(
            _Task(),
            status="已手动停止",
            detail="用户停止 {raw_key}",
            progress="1/3",
            error=False,
            manual_stop=True,
        )
        self.assertIn("用户停止 {raw_key}", body)
        self.assertEqual(captured["kwargs"]["params"], {MANUAL_STOP_PARAM: True})
        # Upstream MainWindow/HeadlessApp executes message.format(**params); must not raise KeyError.
        rendered = captured["message"].format(**captured["kwargs"]["params"])
        self.assertEqual(rendered, body)

    def test_notify_task_event_fallback_for_simple_notifier(self):
        calls = []

        class _SimpleTask:
            name = "简化任务"

            def notification(self, message, title=None, error=False, tray=False):
                calls.append((message, title, error, tray))

        body = notify_task_event(_SimpleTask(), status="已完成", detail="全部完成", error=False, tray=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], body)
        self.assertEqual(calls[0][1], "简化任务 - 已完成")


class WorldChatNotificationTests(unittest.TestCase):
    def _make_task(self, *, clickable: bool = True, enabled: bool = True, paused: bool = False):
        interaction = type("PynputInteraction", (), {"clickable": lambda self: clickable})()
        task = SimpleNamespace(
            name="世界频道自动发言",
            config={"发言文字": "大家好", "发送间隔（秒）": 1.0, "持续发送": False, "发送次数": 2},
            enabled=enabled,
            paused=paused,
            exit_is_set=lambda: False,
            executor=SimpleNamespace(
                interaction=interaction,
                paused=False,
                feature_set=SimpleNamespace(process_data=Mock()),
            ),
            _verify_target=Mock(),
            activate_target=Mock(return_value=True),
            info_set=Mock(),
            _event=Mock(),
            _evidence=Mock(),
            _release_ctrl=Mock(),
            notification=Mock(),
            disable=Mock(),
        )
        return task

    def test_world_chat_complete_emits_structured_notification(self):
        task = self._make_task()
        flow = Mock()
        flow.sent = 2
        flow.run.return_value = 2
        with patch("src.world_chat.world_chat_task.Path.mkdir"), \
             patch("src.world_chat.clipboard_bridge.on_ui"), \
             patch("src.world_chat.world_chat_task.WorldChatFlow", return_value=flow):
            self.assertTrue(WorldChatTask.run(task))

        task.notification.assert_called_once()
        body = task.notification.call_args.args[0]
        kwargs = task.notification.call_args.kwargs
        self.assertIn("已完成", body)
        self.assertIn("2/2", body)
        self.assertFalse(kwargs["error"])
        self.assertNotIn("params", kwargs)

    def test_world_chat_manual_stop_marks_manual_stop_true_without_screenshot(self):
        task = self._make_task()
        frame = np.full((32, 32, 3), 100, dtype=np.uint8)
        flow = Mock()
        flow.sent = 1

        def stop_by_user():
            task._last_frame = frame
            raise TaskDisabledException()

        flow.run.side_effect = stop_by_user
        with patch("src.world_chat.world_chat_task.Path.mkdir"), \
             patch("src.world_chat.clipboard_bridge.on_ui"), \
             patch("src.world_chat.world_chat_task.WorldChatFlow", return_value=flow):
            self.assertFalse(WorldChatTask.run(task))

        task.notification.assert_called_once()
        kwargs = task.notification.call_args.kwargs
        self.assertFalse(kwargs["error"])
        self.assertEqual(kwargs.get("params"), {MANUAL_STOP_PARAM: True})
        self.assertNotIn("images", kwargs)

    def test_world_chat_focus_loss_marks_non_manual_error_with_last_frame(self):
        task = self._make_task()
        frame = np.full((32, 32, 3), 77, dtype=np.uint8)
        flow = Mock()
        flow.sent = 1

        def focus_lost():
            task._last_frame = frame
            raise ChatStopped("游戏失去前台焦点，停止发言")

        flow.run.side_effect = focus_lost
        with patch("src.world_chat.world_chat_task.Path.mkdir"), \
             patch("src.world_chat.clipboard_bridge.on_ui"), \
             patch("src.world_chat.world_chat_task.WorldChatFlow", return_value=flow):
            self.assertFalse(WorldChatTask.run(task))

        task.notification.assert_called_once()
        body = task.notification.call_args.args[0]
        kwargs = task.notification.call_args.kwargs
        self.assertIn("游戏失去前台焦点", body)
        self.assertTrue(kwargs["error"])
        self.assertNotIn("params", kwargs)
        self.assertEqual(len(kwargs["images"]), 1)
        self.assertTrue(np.array_equal(kwargs["images"][0], frame))

    def test_world_chat_watchdog_focus_loss_overrides_task_disabled_as_non_manual(self):
        # When focus watchdog detects focus loss and calls disable(), flow raises TaskDisabledException,
        # which must still be classified as non-manual focus interruption with screenshot attached.
        clickable = [True]
        interaction = type("PynputInteraction", (), {"clickable": lambda self: clickable[0]})()
        disabled_event = threading.Event()
        task = self._make_task()
        task.executor.interaction = interaction
        task.disable = Mock(side_effect=lambda: disabled_event.set())
        frame = np.full((24, 24, 3), 55, dtype=np.uint8)

        flow = Mock()
        flow.sent = 0

        def wait_for_watchdog():
            task._last_frame = frame
            clickable[0] = False
            self.assertTrue(disabled_event.wait(timeout=1.5))
            raise TaskDisabledException()

        flow.run.side_effect = wait_for_watchdog
        with patch("src.world_chat.world_chat_task.Path.mkdir"), \
             patch("src.world_chat.clipboard_bridge.on_ui"), \
             patch("src.world_chat.world_chat_task.WorldChatFlow", return_value=flow):
            self.assertFalse(WorldChatTask.run(task))

        task.notification.assert_called_once()
        body = task.notification.call_args.args[0]
        kwargs = task.notification.call_args.kwargs
        self.assertIn("游戏失去前台焦点", body)
        self.assertTrue(kwargs["error"])
        self.assertNotIn("params", kwargs)
        self.assertEqual(len(kwargs["images"]), 1)

    def test_world_chat_error_emits_error_notification_with_last_frame(self):
        task = self._make_task()
        frame = np.full((24, 24, 3), 123, dtype=np.uint8)
        flow = Mock()
        flow.sent = 0

        def raise_chat_error():
            task._last_frame = frame
            raise ChatError("输入框文字与设置不一致，未点击发送")

        flow.run.side_effect = raise_chat_error
        with patch("src.world_chat.world_chat_task.Path.mkdir"), \
             patch("src.world_chat.clipboard_bridge.on_ui"), \
             patch("src.world_chat.world_chat_task.WorldChatFlow", return_value=flow):
            self.assertFalse(WorldChatTask.run(task))

        task.notification.assert_called_once()
        body = task.notification.call_args.args[0]
        kwargs = task.notification.call_args.kwargs
        self.assertIn("输入框文字与设置不一致", body)
        self.assertTrue(kwargs["error"])
        self.assertNotIn("params", kwargs)
        self.assertEqual(len(kwargs["images"]), 1)

    def test_world_chat_manual_pause_marks_manual_stop_true(self):
        task = self._make_task(paused=True)
        flow = Mock()
        flow.sent = 1
        flow.run.side_effect = ChatStopped("任务已停止或暂停")
        with patch("src.world_chat.world_chat_task.Path.mkdir"), \
             patch("src.world_chat.clipboard_bridge.on_ui"), \
             patch("src.world_chat.world_chat_task.WorldChatFlow", return_value=flow):
            self.assertFalse(WorldChatTask.run(task))

        task.notification.assert_called_once()
        kwargs = task.notification.call_args.kwargs
        self.assertFalse(kwargs["error"])
        self.assertEqual(kwargs.get("params"), {MANUAL_STOP_PARAM: True})
        self.assertNotIn("images", kwargs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
