"""Offline unit tests for QQ Bot extended notifications, Globals bridge, and WorldChatTask reporting."""
from __future__ import annotations

import base64
import hashlib
import importlib
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import urllib.parse

from cryptography.hazmat.primitives import padding as crypto_padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
import numpy as np
from ok.core.events import EventBus, communicate
from ok.task.exceptions import TaskDisabledException
from ok.util.handler import ExitEvent

from src.notifications import (
    ILINK_DEFAULT_BASE_URL,
    KEY_DELETE_LOCAL_AFTER_PUSH,
    KEY_WECHAT_BASE_URL,
    KEY_WECHAT_BOT_TOKEN,
    KEY_WECHAT_CONTEXT_TOKEN,
    KEY_WECHAT_USER_ID,
    MANUAL_STOP_PARAM,
    MODE_WECHAT_ILINK,
    QQ_BOT_EXT_OPTION_NAME,
    OneBotV11Sender,
    QQExtNotificationBridge,
    QQOfficialOAuthSender,
    WebhookSender,
    WechatIlinkSender,
    encode_frame_jpeg_base64,
    encode_frame_jpeg_bytes,
    format_task_notification,
    mask_secret,
    notify_task_event,
    qq_bot_ext_options,
    validate_ilink_base_url,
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
    def __init__(
        self,
        status_code: int = 200,
        data=None,
        json_error: Exception | None = None,
        headers: dict | None = None,
        text: str | None = None,
    ):
        self.status_code = status_code
        self._data = data if data is not None else {}
        self._json_error = json_error
        self.headers = headers or {}
        if text is not None:
            self.text = text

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
            raw_direct = encode_frame_jpeg_bytes(frame, max_side=64)
            self.assertIsInstance(raw_direct, bytes)
            self.assertTrue(raw_direct.startswith(b"\xff\xd8"))
            encoded = encode_frame_jpeg_base64(frame, max_side=64)
            self.assertIsInstance(encoded, str)
            raw = base64.b64decode(encoded)
            self.assertEqual(raw, raw_direct)

    def test_encode_invalid_inputs_return_none(self):
        self.assertIsNone(encode_frame_jpeg_bytes(None))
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
        ok, images_pushed = sender.send_with_status(
            "http://127.0.0.1:3000/",
            "onebot-secret-token",
            ONEBOT_PRIVATE,
            "123456789",
            "刷本完成",
            "共完成 10 次",
            images=[frame],
        )
        self.assertTrue(ok)
        self.assertTrue(images_pushed)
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
        ok, images_pushed = sender.send_with_status(
            "http://127.0.0.1:3000", "", ONEBOT_GROUP, "987654321", "通知", "正文"
        )
        self.assertTrue(ok)
        self.assertFalse(images_pushed)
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

        # Verify endpoints and payloads (group upload lacks file_info -> falls back to text message)
        msg_calls = [c for c in calls if c[0].endswith("/messages")]
        file_calls = [c for c in calls if c[0].endswith("/files")]
        self.assertEqual(len(file_calls), 1)
        self.assertEqual(file_calls[0][0], f"{QQOfficialOAuthSender.SANDBOX_BASE}/v2/groups/grp-1/files")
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

    def test_user_short_text_single_image_combined_msg_type_7(self):
        calls = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            calls.append((url, json, headers))
            if url == QQOfficialOAuthSender.TOKEN_URL:
                return _FakeResponse(200, {"access_token": "tok-c2c", "expires_in": 7200})
            if url.endswith("/v2/users/user-open-1/files"):
                return _FakeResponse(200, {"file_info": "qq-file-info-001"})
            if url.endswith("/v2/users/user-open-1/messages"):
                return _FakeResponse(200, {"id": "msg-rich-1"})
            raise AssertionError(f"Unexpected URL: {url}")

        frame = np.full((24, 32, 3), 90, dtype=np.uint8)
        sender = QQOfficialOAuthSender(http_post=fake_post)
        ok, images_pushed = sender.send_with_status(
            "app1", "sec1", QQ_TARGET_USER, "user-open-1", "异常告警", "失焦中断", images=[frame]
        )
        self.assertTrue(ok)
        self.assertTrue(images_pushed)

        api_calls = [c for c in calls if c[0] != QQOfficialOAuthSender.TOKEN_URL]
        self.assertEqual(len(api_calls), 2)
        upload_url, upload_payload, upload_headers = api_calls[0]
        self.assertEqual(upload_url, f"{QQOfficialOAuthSender.PROD_BASE}/v2/users/user-open-1/files")
        self.assertEqual(upload_headers, {"Authorization": "QQBot tok-c2c"})
        self.assertEqual(upload_payload["file_type"], 1)
        self.assertEqual(upload_payload["file_name"], "fault_1.jpg")
        self.assertFalse(upload_payload["srv_send_msg"])
        self.assertTrue(base64.b64decode(upload_payload["file_data"]).startswith(b"\xff\xd8"))

        msg_url, msg_payload, _ = api_calls[1]
        self.assertEqual(msg_url, f"{QQOfficialOAuthSender.PROD_BASE}/v2/users/user-open-1/messages")
        self.assertEqual(msg_payload["msg_type"], 7)
        self.assertEqual(msg_payload["media"], {"file_info": "qq-file-info-001"})
        self.assertEqual(msg_payload["content"], "异常告警\n失焦中断")
        self.assertNotIn("本地留存", msg_payload["content"])

    def test_group_long_text_and_multi_image_split_messages(self):
        calls = []
        file_idx = [0]

        def fake_post(url, *, json=None, headers=None, timeout=None):
            calls.append((url, json, headers))
            if url == QQOfficialOAuthSender.TOKEN_URL:
                return _FakeResponse(200, {"access_token": "tok-grp", "expires_in": 7200})
            if url.endswith("/v2/groups/grp-open-2/files"):
                file_idx[0] += 1
                return _FakeResponse(200, {"file_info": f"fi-{file_idx[0]}"})
            if url.endswith("/v2/groups/grp-open-2/messages"):
                return _FakeResponse(200, {"id": "msg-ok"})
            raise AssertionError(f"Unexpected URL: {url}")

        frame1 = np.full((24, 32, 3), 10, dtype=np.uint8)
        frame2 = np.full((24, 32, 3), 200, dtype=np.uint8)
        sender = QQOfficialOAuthSender(http_post=fake_post)

        # Case 1: Long text (>200 chars) + single image -> split text (msg_type=0) + media (msg_type=7)
        long_msg = "长文本详情" * 50
        self.assertGreater(len(long_msg), 200)
        ok_long, pushed_long = sender.send_with_status(
            "app1", "sec1", QQ_TARGET_GROUP, "grp-open-2", "标题", long_msg, images=[frame1]
        )
        self.assertTrue(ok_long)
        self.assertTrue(pushed_long)
        msg_calls_1 = [c[1] for c in calls if c[0].endswith("/messages")]
        self.assertEqual(len(msg_calls_1), 2)
        self.assertEqual(msg_calls_1[0]["msg_type"], 0)
        self.assertIn(long_msg, msg_calls_1[0]["content"])
        self.assertNotIn("本地留存", msg_calls_1[0]["content"])
        self.assertEqual(msg_calls_1[1], {"msg_type": 7, "media": {"file_info": "fi-1"}})

        # Case 2: Short text + 2 images -> split text (msg_type=0) + 2 media messages
        calls.clear()
        ok_multi, pushed_multi = sender.send_with_status(
            "app1", "sec1", QQ_TARGET_GROUP, "grp-open-2", "多图标题", "短正文", images=[frame1, frame2]
        )
        self.assertTrue(ok_multi)
        self.assertTrue(pushed_multi)
        msg_calls_2 = [c[1] for c in calls if c[0].endswith("/messages")]
        self.assertEqual(len(msg_calls_2), 3)
        self.assertEqual(msg_calls_2[0]["msg_type"], 0)
        self.assertEqual(msg_calls_2[0]["content"], "多图标题\n短正文")
        self.assertEqual(msg_calls_2[1], {"msg_type": 7, "media": {"file_info": "fi-2"}})
        self.assertEqual(msg_calls_2[2], {"msg_type": 7, "media": {"file_info": "fi-3"}})

    def test_channel_multipart_file_image_and_401_retry(self):
        token_counter = [0]
        calls = []

        def fake_post(url, *, json=None, data=None, files=None, headers=None, timeout=None):
            calls.append((url, json, data, files, headers))
            if url == QQOfficialOAuthSender.TOKEN_URL:
                token_counter[0] += 1
                return _FakeResponse(200, {"access_token": f"ch-tok-{token_counter[0]}", "expires_in": 7200})
            if len([c for c in calls if c[0] != QQOfficialOAuthSender.TOKEN_URL]) == 1:
                return _FakeResponse(401, {"message": "expired"})
            return _FakeResponse(200, {"id": "ch-msg-ok"})

        frame1 = np.full((24, 32, 3), 50, dtype=np.uint8)
        frame2 = np.full((24, 32, 3), 180, dtype=np.uint8)
        sender = QQOfficialOAuthSender(http_post=fake_post)
        ok, images_pushed = sender.send_with_status(
            "app1", "sec1", QQ_TARGET_CHANNEL, "ch-99", "频道标题", "频道正文", images=[frame1, frame2]
        )
        self.assertTrue(ok)
        self.assertTrue(images_pushed)
        self.assertEqual(token_counter[0], 2)

        ch_calls = [c for c in calls if c[0].endswith("/channels/ch-99/messages")]
        # 1st attempt 401 + 2nd attempt succeeds with content & fault_1.jpg + 3rd attempt fault_2.jpg without content
        self.assertEqual(len(ch_calls), 3)
        self.assertEqual(ch_calls[0][4], {"Authorization": "QQBot ch-tok-1"})
        self.assertEqual(ch_calls[1][4], {"Authorization": "QQBot ch-tok-2"})
        self.assertIsNone(ch_calls[1][1])
        self.assertEqual(ch_calls[1][2], {"content": "频道标题\n频道正文"})
        fname1, fbytes1, fmime1 = ch_calls[1][3]["file_image"]
        self.assertEqual((fname1, fmime1), ("fault_1.jpg", "image/jpeg"))
        self.assertTrue(fbytes1.startswith(b"\xff\xd8"))
        self.assertIsNone(ch_calls[2][2])
        fname2, fbytes2, fmime2 = ch_calls[2][3]["file_image"]
        self.assertEqual((fname2, fmime2), ("fault_2.jpg", "image/jpeg"))
        self.assertTrue(fbytes2.startswith(b"\xff\xd8"))

    def test_v2_files_401_retry_and_upload_failure_fallback_to_text(self):
        # 1) /v2/users/.../files 401 refreshes token and succeeds on retry
        token_counter = [0]
        file_tokens = []

        def fake_post_retry(url, *, json=None, headers=None, timeout=None):
            if url == QQOfficialOAuthSender.TOKEN_URL:
                token_counter[0] += 1
                return _FakeResponse(200, {"access_token": f"u-tok-{token_counter[0]}", "expires_in": 7200})
            if url.endswith("/files"):
                file_tokens.append(headers["Authorization"])
                if len(file_tokens) == 1:
                    return _FakeResponse(401, {"message": "expired"})
                return _FakeResponse(200, {"file_info": "fi-retry-ok"})
            return _FakeResponse(200, {"id": "ok"})

        frame = np.full((16, 16, 3), 120, dtype=np.uint8)
        sender_retry = QQOfficialOAuthSender(http_post=fake_post_retry)
        ok_r, pushed_r = sender_retry.send_with_status(
            "app1", "sec1", QQ_TARGET_USER, "u1", "告警", "重试成功", images=[frame]
        )
        self.assertTrue(ok_r)
        self.assertTrue(pushed_r)
        self.assertEqual(file_tokens, ["QQBot u-tok-1", "QQBot u-tok-2"])

        # 2) Upload fails -> degrades to plain text with fallback note and images_pushed=False, no secret/b64 leaked
        secret = "QQ_SECRET_NO_LEAK_555"
        fallback_calls = []

        def fake_post_fail_upload(url, *, json=None, data=None, files=None, headers=None, timeout=None):
            if url == QQOfficialOAuthSender.TOKEN_URL:
                return _FakeResponse(200, {"access_token": "tok-fallback", "expires_in": 7200})
            if url.endswith("/files") or files is not None:
                return _FakeResponse(500, {"message": "upload error"})
            fallback_calls.append((url, json))
            return _FakeResponse(200, {"id": "fallback-ok"})

        sender_fb = QQOfficialOAuthSender(http_post=fake_post_fail_upload)
        with patch("src.notifications.qq_notifier.logger") as mock_logger:
            ok_u, pushed_u = sender_fb.send_with_status(
                "app1", secret, QQ_TARGET_USER, "u2", "标题", "正文", images=[frame, frame]
            )
            ok_c, pushed_c = sender_fb.send_with_status(
                "app1", secret, QQ_TARGET_CHANNEL, "c2", "频道标题", "频道正文", images=[frame]
            )
            logged = " ".join(str(c) for c in mock_logger.warning.call_args_list)
            self.assertNotIn(secret, logged)
            self.assertNotIn("tok-fallback", logged)
            self.assertNotIn("/9j/", logged)

        self.assertTrue(ok_u)
        self.assertFalse(pushed_u)
        self.assertEqual(fallback_calls[0][1]["msg_type"], 0)
        self.assertIn("[已本地留存 2 张故障截图]", fallback_calls[0][1]["content"])

        self.assertTrue(ok_c)
        self.assertFalse(pushed_c)
        self.assertIn("[已本地留存 1 张故障截图]", fallback_calls[1][1]["content"])


class WechatIlinkImageTests(unittest.TestCase):
    @staticmethod
    def _decrypt_aes_ecb_pkcs7(ciphertext: bytes, key_raw: bytes) -> bytes:
        cipher = Cipher(algorithms.AES(key_raw), modes.ECB())
        decryptor = cipher.decryptor()
        padded = decryptor.update(ciphertext) + decryptor.finalize()
        unpadder = crypto_padding.PKCS7(128).unpadder()
        return unpadder.update(padded) + unpadder.finalize()

    def test_upload_full_url_aes_ecb_encrypt_and_image_item_send(self):
        frame = np.full((32, 48, 3), 140, dtype=np.uint8)
        expected_jpeg = encode_frame_jpeg_bytes(frame)
        self.assertIsNotNone(expected_jpeg)

        captured_upload_req = []
        captured_cdn = []
        sent_messages = []

        def fake_post(url, *, json=None, data=None, headers=None, timeout=None):
            if url == f"{ILINK_DEFAULT_BASE_URL}/ilink/bot/getuploadurl":
                captured_upload_req.append((json, headers))
                return _FakeResponse(
                    200,
                    {
                        "ret": 0,
                        "upload_full_url": "https://novac2c.cdn.weixin.qq.com/c2c/upload?sig=abc123",
                    },
                )
            if url == "https://novac2c.cdn.weixin.qq.com/c2c/upload?sig=abc123":
                captured_cdn.append((url, data, headers))
                return _FakeResponse(200, {}, headers={"X-Encrypted-Param": "enc-param-hdr-001"})
            if url == f"{ILINK_DEFAULT_BASE_URL}/ilink/bot/sendmessage":
                sent_messages.append((json, headers))
                return _FakeResponse(200, {"ret": 0})
            raise AssertionError(f"Unexpected URL: {url}")

        sender = WechatIlinkSender(http_post=fake_post)
        ok, reason, images_pushed = sender.send_with_detail(
            ILINK_DEFAULT_BASE_URL,
            "wx-bot-token",
            "wx-user-1",
            "wx-ctx-1",
            "故障通知",
            "检测到失焦",
            images=[frame],
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "发送成功")
        self.assertTrue(images_pushed)

        # Verify getuploadurl payload and reversible AES-128-ECB encryption
        self.assertEqual(len(captured_upload_req), 1)
        up_payload, up_headers = captured_upload_req[0]
        self.assertEqual(up_headers["Authorization"], "Bearer wx-bot-token")
        self.assertEqual(up_headers["AuthorizationType"], "ilink_bot_token")
        self.assertEqual(up_payload["media_type"], 1)
        self.assertEqual(up_payload["to_user_id"], "wx-user-1")
        self.assertTrue(up_payload["no_need_thumb"])
        self.assertEqual(up_payload["rawsize"], len(expected_jpeg))
        self.assertEqual(up_payload["rawfilemd5"], hashlib.md5(expected_jpeg).hexdigest())
        aes_key_hex = up_payload["aeskey"]
        self.assertEqual(len(aes_key_hex), 32)
        aes_key_raw = bytes.fromhex(aes_key_hex)

        self.assertEqual(len(captured_cdn), 1)
        _, ciphertext, cdn_headers = captured_cdn[0]
        self.assertEqual(cdn_headers, {"Content-Type": "application/octet-stream"})
        self.assertEqual(len(ciphertext), up_payload["filesize"])
        decrypted = self._decrypt_aes_ecb_pkcs7(ciphertext, aes_key_raw)
        self.assertEqual(decrypted, expected_jpeg)

        # Verify 2 sendmessage calls: plain text (no local-saved suffix) then image_item
        self.assertEqual(len(sent_messages), 2)
        text_item = sent_messages[0][0]["msg"]["item_list"][0]
        self.assertEqual(text_item["type"], 1)
        self.assertEqual(text_item["text_item"]["text"], "故障通知\n检测到失焦")
        self.assertNotIn("本地留存", text_item["text_item"]["text"])

        img_item = sent_messages[1][0]["msg"]["item_list"][0]
        self.assertEqual(img_item["type"], 2)
        media = img_item["image_item"]["media"]
        self.assertEqual(media["encrypt_query_param"], "enc-param-hdr-001")
        self.assertEqual(
            media["aes_key"],
            base64.b64encode(aes_key_hex.encode("ascii")).decode("ascii"),
        )
        self.assertEqual(media["encrypt_type"], 1)
        self.assertEqual(img_item["image_item"]["mid_size"], len(ciphertext))

    def test_upload_param_fallback_url_and_json_encrypt_query_param(self):
        frame = np.full((20, 20, 3), 77, dtype=np.uint8)
        cdn_urls = []
        captured_filekey = []

        def fake_post(url, *, json=None, data=None, headers=None, timeout=None):
            if url.endswith("/ilink/bot/getuploadurl"):
                captured_filekey.append(json["filekey"])
                return _FakeResponse(200, {"ret": 0, "upload_param": "p/a+b=c"})
            if url.startswith("https://novac2c.cdn.weixin.qq.com/c2c/upload?"):
                cdn_urls.append(url)
                return _FakeResponse(200, {"encrypt_query_param": "enc-from-json-2"})
            if url.endswith("/ilink/bot/sendmessage"):
                return _FakeResponse(200, {"ret": 0})
            raise AssertionError(f"Unexpected URL: {url}")

        sender = WechatIlinkSender(http_post=fake_post)
        ok, _, images_pushed = sender.send_with_detail(
            ILINK_DEFAULT_BASE_URL, "tok", "u1", "ctx1", "标题", "正文", images=[frame]
        )
        self.assertTrue(ok)
        self.assertTrue(images_pushed)
        self.assertEqual(len(cdn_urls), 1)
        expected_url = (
            "https://novac2c.cdn.weixin.qq.com/c2c/upload"
            f"?encrypted_query_param={urllib.parse.quote('p/a+b=c', safe='')}"
            f"&filekey={urllib.parse.quote(captured_filekey[0], safe='')}"
        )
        self.assertEqual(cdn_urls[0], expected_url)

    def test_upload_full_url_ssrf_rejected_and_degrades_to_text(self):
        frame = np.full((16, 16, 3), 88, dtype=np.uint8)
        for bad_base in (
            "https://evil.com\\.weixin.qq.com",
            "https://.weixin.qq.com",
            "https://evil.com%5c.weixin.qq.com",
        ):
            with self.assertRaises(ValueError, msg=f"validate_ilink_base_url should reject {bad_base}"):
                validate_ilink_base_url(bad_base)

        for bad_url in (
            "https://evil.example.com/upload",
            "http://novac2c.cdn.weixin.qq.com/c2c/upload",
            "https://weixin.qq.com.evil.com/upload",
            "https://user:pass@novac2c.cdn.weixin.qq.com/upload",
            "https://novac2c.cdn.weixin.qq.com:8443/upload",
            "https://evil.com\\.weixin.qq.com/upload",
            "https://.weixin.qq.com/upload",
            "https://evil.com%5c.weixin.qq.com/upload",
            "https://-bad.weixin.qq.com/upload",
        ):
            visited_urls = []
            sent_texts = []

            def fake_post(url, *, json=None, data=None, headers=None, timeout=None):
                visited_urls.append(url)
                if url.endswith("/ilink/bot/getuploadurl"):
                    return _FakeResponse(200, {"ret": 0, "upload_full_url": bad_url})
                if url.endswith("/ilink/bot/sendmessage"):
                    sent_texts.append(json["msg"]["item_list"][0]["text_item"]["text"])
                    return _FakeResponse(200, {"ret": 0})
                raise AssertionError(f"SSRF URL must not be requested: {url}")

            sender = WechatIlinkSender(http_post=fake_post)
            ok, _, images_pushed = sender.send_with_detail(
                ILINK_DEFAULT_BASE_URL, "tok", "u1", "ctx1", "告警", "详情", images=[frame]
            )
            self.assertTrue(ok, msg=f"Should degrade cleanly for {bad_url}")
            self.assertFalse(images_pushed, msg=f"Should not mark images_pushed for {bad_url}")
            self.assertNotIn(bad_url, visited_urls)
            self.assertEqual(len(sent_texts), 1)
            self.assertIn("[已本地留存 1 张故障截图]", sent_texts[0])

    def test_upload_failure_degrades_and_preserves_ret_minus_14_and_redacts_secrets(self):
        frame = np.full((16, 16, 3), 66, dtype=np.uint8)
        secret_tok = "WX_SECRET_TOKEN_ABC"
        secret_ctx = "WX_SECRET_CTX_DEF"

        # Case 1: CDN upload fails -> degrades to plain text with fallback note, images_pushed=False
        sent_texts = []

        def fake_post_cdn_fail(url, *, json=None, data=None, headers=None, timeout=None):
            if url.endswith("/ilink/bot/getuploadurl"):
                return _FakeResponse(200, {"ret": 0, "upload_param": "up-1"})
            if "novac2c.cdn.weixin.qq.com" in url:
                return _FakeResponse(502, {})
            if url.endswith("/ilink/bot/sendmessage"):
                sent_texts.append(json["msg"]["item_list"][0]["text_item"]["text"])
                return _FakeResponse(200, {"ret": 0})
            raise AssertionError(f"Unexpected URL: {url}")

        sender1 = WechatIlinkSender(http_post=fake_post_cdn_fail)
        with patch("src.notifications.qq_notifier.logger") as mock_logger:
            ok1, reason1, pushed1 = sender1.send_with_detail(
                ILINK_DEFAULT_BASE_URL, secret_tok, "u1", secret_ctx, "告警", "内容", images=[frame]
            )
            logged = " ".join(str(c) for c in mock_logger.warning.call_args_list)
            self.assertNotIn(secret_tok, logged)
            self.assertNotIn(secret_ctx, logged)
        self.assertTrue(ok1)
        self.assertEqual(reason1, "发送成功")
        self.assertFalse(pushed1)
        self.assertIn("[已本地留存 1 张故障截图]", sent_texts[0])

        # Case 2: ret == -14 preserves session expiration hint
        sender2 = WechatIlinkSender(
            http_post=lambda *a, **k: _FakeResponse(200, {"ret": -14, "errmsg": secret_tok})
        )
        ok2, reason2, pushed2 = sender2.send_with_detail(
            ILINK_DEFAULT_BASE_URL, secret_tok, "u1", secret_ctx, "告警", "内容", images=[frame]
        )
        self.assertFalse(ok2)
        self.assertFalse(pushed2)
        self.assertIn("-14", reason2)
        self.assertNotIn(secret_tok, reason2)


class WebhookSenderTests(unittest.TestCase):
    def test_webhook_payload_headers_and_redacted_error_logs(self):
        calls = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            calls.append((url, json, headers))
            return _FakeResponse(200, {"ok": True})

        frame = np.full((24, 32, 3), 200, dtype=np.uint8)
        sender = WebhookSender(http_post=fake_post)
        ok, images_pushed = sender.send_with_status(
            "https://relay.example.com/hook",
            "wh-secret-42",
            "异常中断",
            "失焦停止",
            error=True,
            images=[frame],
        )
        self.assertTrue(ok)
        self.assertTrue(images_pushed)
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
            cleanup_wait_timeout=0.0,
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
            self.assertEqual(calls[0][1]["clientSecret"], "app-sec")
            self.assertEqual(calls[1][0], f"{QQOfficialOAuthSender.PROD_BASE}/v2/groups/grp-openid/messages")

            # Encrypted DPAPI secret in config must be transparently decrypted before dispatch.
            from src.security import protect_secret

            calls.clear()
            cfg[KEY_QQ_CLIENT_SECRET] = protect_secret("app-sec-dpapi")
            bridge.on_notification("加密测试", "标题", error=False, tray=True)
            self.assertTrue(bridge.wait_until_idle(timeout=3.0))
            self.assertEqual(calls[0][0], QQOfficialOAuthSender.TOKEN_URL)
            self.assertEqual(calls[0][1]["clientSecret"], "app-sec-dpapi")
        finally:
            bridge.stop()

    def test_bridge_cleans_up_current_notification_screenshots_including_delayed_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            notif_dir = Path(tmp) / "notification"
            notif_dir.mkdir(parents=True, exist_ok=True)
            nested_dir = notif_dir / "nested"
            nested_dir.mkdir(parents=True, exist_ok=True)

            # Historical screenshot (older than queued_at - 2.0) -> must NOT be deleted
            old_file = notif_dir / "2026-12-20_08-00-00-000_notification_1_original.png"
            old_file.write_bytes(b"old-png")
            old_mtime = time.time() - 30.0
            os.utime(old_file, (old_mtime, old_mtime))

            # Unrelated file in notification/ -> must NOT be deleted
            other_file = notif_dir / "2026-12-21_10-00-00-000_world_chat_original.png"
            other_file.write_bytes(b"other-png")

            # Matching filename inside nested subdirectory -> must NOT be deleted (direct children only)
            nested_file = nested_dir / "2026-12-21_10-00-00-000_notification_1_original.png"
            nested_file.write_bytes(b"nested-png")

            # Current notification screenshot written slightly AFTER enqueue/push (async Screenshot worker)
            delayed_orig = notif_dir / "2026-12-21_10-00-01-000_notification_1_original.png"
            delayed_boxed = notif_dir / "2026-12-21_10-00-01-000_notification_1_boxed.png"

            def fake_post(url, *, json=None, headers=None, timeout=None):
                return _FakeResponse(200, {"status": "ok", "retcode": 0})

            cfg = {
                KEY_ENABLED: True,
                KEY_MODE: MODE_ONEBOT,
                KEY_ONEBOT_URL: "http://127.0.0.1:3000",
                KEY_ONEBOT_TOKEN: "",
                KEY_ONEBOT_TARGET_TYPE: ONEBOT_PRIVATE,
                KEY_ONEBOT_TARGET_ID: "12345",
                KEY_ATTACH_SCREENSHOT: True,
                KEY_DELETE_LOCAL_AFTER_PUSH: True,
            }
            bridge = QQExtNotificationBridge(
                lambda: cfg,
                http_post=fake_post,
                min_interval=0.0,
                notification_screenshot_dir_getter=lambda: notif_dir,
                cleanup_wait_timeout=1.0,
                cleanup_poll_interval=0.02,
            )
            writer_thread = None
            try:
                def delayed_write():
                    time.sleep(0.08)
                    delayed_orig.write_bytes(b"new-orig")
                    delayed_boxed.write_bytes(b"new-boxed")

                writer_thread = threading.Thread(target=delayed_write)
                writer_thread.start()

                frame = np.full((16, 16, 3), 100, dtype=np.uint8)
                bridge.on_notification("异常中断", "告警", error=True, tray=True, images=[frame])
                self.assertTrue(bridge.wait_until_idle(timeout=3.0))
                writer_thread.join(timeout=1.0)
            finally:
                bridge.stop()

            self.assertFalse(delayed_orig.exists())
            self.assertFalse(delayed_boxed.exists())
            self.assertTrue(old_file.exists())
            self.assertTrue(other_file.exists())
            self.assertTrue(nested_file.exists())

    def test_bridge_keeps_local_screenshots_on_image_push_fallback_or_toggle_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            notif_dir = Path(tmp) / "notification"
            notif_dir.mkdir(parents=True, exist_ok=True)
            shot_file = notif_dir / "2026-12-21_10-05-00-000_notification_1_original.png"
            shot_file.write_bytes(b"keep-me")
            frame = np.full((16, 16, 3), 150, dtype=np.uint8)

            # Case 1: QQ Official upload fails -> degrades to text (sent_ok=True, images_pushed=False) -> keep file
            def fake_qq_fallback(url, *, json=None, headers=None, timeout=None):
                if url == QQOfficialOAuthSender.TOKEN_URL:
                    return _FakeResponse(200, {"access_token": "tok", "expires_in": 3600})
                if url.endswith("/files"):
                    return _FakeResponse(500, {"message": "fail"})
                return _FakeResponse(200, {"id": "text-only-ok"})

            cfg_qq = {
                KEY_ENABLED: True,
                KEY_MODE: MODE_QQ_OAUTH,
                KEY_QQ_APP_ID: "app",
                KEY_QQ_CLIENT_SECRET: "sec",
                KEY_QQ_TARGET_TYPE: QQ_TARGET_USER,
                KEY_QQ_TARGET_ID: "u-1",
                KEY_ATTACH_SCREENSHOT: True,
                KEY_DELETE_LOCAL_AFTER_PUSH: True,
            }
            bridge_qq = QQExtNotificationBridge(
                lambda: cfg_qq,
                http_post=fake_qq_fallback,
                min_interval=0.0,
                notification_screenshot_dir_getter=lambda: notif_dir,
                cleanup_wait_timeout=0.2,
                cleanup_poll_interval=0.02,
            )
            try:
                bridge_qq.on_notification("降级测试", "标题", error=True, tray=True, images=[frame])
                self.assertTrue(bridge_qq.wait_until_idle(timeout=3.0))
            finally:
                bridge_qq.stop()
            self.assertTrue(shot_file.exists())

            # Case 2: Image push succeeds, but KEY_DELETE_LOCAL_AFTER_PUSH=False -> keep file
            cfg_off = {
                KEY_ENABLED: True,
                KEY_MODE: MODE_ONEBOT,
                KEY_ONEBOT_URL: "http://127.0.0.1:3000",
                KEY_ONEBOT_TOKEN: "",
                KEY_ONEBOT_TARGET_TYPE: ONEBOT_PRIVATE,
                KEY_ONEBOT_TARGET_ID: "12345",
                KEY_ATTACH_SCREENSHOT: True,
                KEY_DELETE_LOCAL_AFTER_PUSH: False,
            }
            bridge_off = QQExtNotificationBridge(
                lambda: cfg_off,
                http_post=lambda *a, **k: _FakeResponse(200, {"status": "ok", "retcode": 0}),
                min_interval=0.0,
                notification_screenshot_dir_getter=lambda: notif_dir,
                cleanup_wait_timeout=0.2,
                cleanup_poll_interval=0.02,
            )
            try:
                bridge_off.on_notification("保留测试", "标题", error=True, tray=True, images=[frame])
                self.assertTrue(bridge_off.wait_until_idle(timeout=3.0))
            finally:
                bridge_off.stop()
            self.assertTrue(shot_file.exists())

    def test_bridge_cleanup_handles_unlink_permission_error_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            notif_dir = Path(tmp) / "notification"
            notif_dir.mkdir(parents=True, exist_ok=True)
            locked_file = notif_dir / "2026-12-21_10-06-00-000_notification_1_original.png"
            locked_file.write_bytes(b"locked")
            frame = np.full((16, 16, 3), 120, dtype=np.uint8)

            cfg = {
                KEY_ENABLED: True,
                KEY_MODE: MODE_ONEBOT,
                KEY_ONEBOT_URL: "http://127.0.0.1:3000",
                KEY_ONEBOT_TOKEN: "",
                KEY_ONEBOT_TARGET_TYPE: ONEBOT_PRIVATE,
                KEY_ONEBOT_TARGET_ID: "12345",
                KEY_ATTACH_SCREENSHOT: True,
                KEY_DELETE_LOCAL_AFTER_PUSH: True,
            }
            bridge = QQExtNotificationBridge(
                lambda: cfg,
                http_post=lambda *a, **k: _FakeResponse(200, {"status": "ok", "retcode": 0}),
                min_interval=0.0,
                notification_screenshot_dir_getter=lambda: notif_dir,
                cleanup_wait_timeout=0.05,
                cleanup_poll_interval=0.02,
            )
            try:
                with patch.object(Path, "unlink", side_effect=PermissionError("locked")), \
                     patch("src.notifications.qq_notifier.logger") as mock_logger:
                    bridge.on_notification("占用测试", "标题", error=True, tray=True, images=[frame])
                    self.assertTrue(bridge.wait_until_idle(timeout=3.0))
                    self.assertTrue(mock_logger.warning.called)
            finally:
                bridge.stop()
            self.assertTrue(locked_file.exists())

    def test_bridge_cleanup_caps_deleted_stems_to_expected_count_and_keeps_newer_notification(self):
        with tempfile.TemporaryDirectory() as tmp:
            notif_dir = Path(tmp) / "notification"
            notif_dir.mkdir(parents=True, exist_ok=True)
            base_t = time.time()

            # Earlier notification A (paired _original + _boxed)
            a_orig = notif_dir / "2026-12-21_10-10-00-100_notification_1_original.png"
            a_boxed = notif_dir / "2026-12-21_10-10-00-100_notification_1_boxed.png"
            a_orig.write_bytes(b"a-orig")
            a_boxed.write_bytes(b"a-boxed")
            os.utime(a_orig, (base_t - 0.5, base_t - 0.5))
            os.utime(a_boxed, (base_t - 0.4, base_t - 0.4))

            # Newer notification B (paired _original + _boxed), written before A finishes pushing
            b_orig = notif_dir / "2026-12-21_10-10-00-900_notification_1_original.png"
            b_boxed = notif_dir / "2026-12-21_10-10-00-900_notification_1_boxed.png"
            b_orig.write_bytes(b"b-orig")
            b_boxed.write_bytes(b"b-boxed")
            os.utime(b_orig, (base_t + 0.2, base_t + 0.2))
            os.utime(b_boxed, (base_t + 0.3, base_t + 0.3))

            cfg = {
                KEY_ENABLED: True,
                KEY_MODE: MODE_ONEBOT,
                KEY_ONEBOT_URL: "http://127.0.0.1:3000",
                KEY_ONEBOT_TOKEN: "",
                KEY_ONEBOT_TARGET_TYPE: ONEBOT_PRIVATE,
                KEY_ONEBOT_TARGET_ID: "12345",
                KEY_ATTACH_SCREENSHOT: True,
                KEY_DELETE_LOCAL_AFTER_PUSH: True,
            }
            bridge = QQExtNotificationBridge(
                lambda: cfg,
                http_post=lambda *a, **k: _FakeResponse(200, {"status": "ok", "retcode": 0}),
                min_interval=0.0,
                notification_screenshot_dir_getter=lambda: notif_dir,
                cleanup_wait_timeout=0.05,
                cleanup_poll_interval=0.02,
            )
            try:
                frame = np.full((16, 16, 3), 99, dtype=np.uint8)
                ok = bridge.dispatch_now(
                    {
                        "config": cfg,
                        "title": "通知A",
                        "message": "推送成功",
                        "error": True,
                        "images": [frame],
                        "queued_at": base_t,
                        "image_count": 1,
                    }
                )
                self.assertTrue(ok)
            finally:
                bridge.stop()

            # Group A (both paired files) removed; newer Group B completely preserved
            self.assertFalse(a_orig.exists())
            self.assertFalse(a_boxed.exists())
            self.assertTrue(b_orig.exists())
            self.assertTrue(b_boxed.exists())

    def test_bridge_cleanup_skips_symlink_file_and_symlink_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            notif_dir = tmp_path / "notification"
            notif_dir.mkdir(parents=True, exist_ok=True)
            outside_target = tmp_path / "outside_secret.png"
            outside_target.write_bytes(b"outside")
            file_in_dir = notif_dir / "2026-12-21_10-12-00-000_notification_1_original.png"
            file_in_dir.write_bytes(b"real")

            bridge = QQExtNotificationBridge(
                lambda: {KEY_ENABLED: False},
                min_interval=0.0,
                notification_screenshot_dir_getter=lambda: notif_dir,
                cleanup_wait_timeout=0.02,
                cleanup_poll_interval=0.01,
            )
            try:
                # 1) Symlink file inside notification dir is skipped
                orig_is_symlink = Path.is_symlink

                def fake_file_symlink(path_self: Path) -> bool:
                    if path_self == file_in_dir:
                        return True
                    return orig_is_symlink(path_self)

                with patch.object(Path, "is_symlink", fake_file_symlink):
                    deleted = bridge._cleanup_notification_screenshots(
                        queued_at=time.time(),
                        expected_count=1,
                    )
                self.assertEqual(deleted, 0)
                self.assertTrue(file_in_dir.exists())

                # 2) Symlink notification directory itself is skipped with warning
                def fake_dir_symlink(path_self: Path) -> bool:
                    if path_self == notif_dir:
                        return True
                    return orig_is_symlink(path_self)

                with patch.object(Path, "is_symlink", fake_dir_symlink), \
                     patch("src.notifications.qq_notifier.logger") as mock_logger:
                    deleted_dir = bridge._cleanup_notification_screenshots(
                        queued_at=time.time(),
                        expected_count=1,
                    )
                self.assertEqual(deleted_dir, 0)
                self.assertTrue(mock_logger.warning.called)
                self.assertTrue(file_in_dir.exists())
                self.assertTrue(outside_target.exists())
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
        self.assertTrue(qq_bot_ext_options.default_config[KEY_DELETE_LOCAL_AFTER_PUSH])
        self.assertTrue(qq_bot_ext_options.default_config[KEY_IGNORE_MANUAL_STOP])
        for key in qq_bot_ext_options.default_config:
            meta = qq_bot_ext_options.config_type[key]
            self.assertEqual(meta.get("group"), "_ok_nsh_managed", msg=f"{key} missing managed group")
            self.assertTrue(meta.get("hidden"), msg=f"{key} must be hidden from native SettingsPage")
            self.assertNotIn("sub_configs", meta, msg=f"{key} must not declare sub_configs")
        self.assertEqual(
            qq_bot_ext_options.config_type[KEY_MODE]["options"],
            [MODE_ONEBOT, MODE_QQ_OAUTH, MODE_WECHAT_ILINK, MODE_WEBHOOK],
        )
        self.assertEqual(
            qq_bot_ext_options.config_type[KEY_ONEBOT_TARGET_TYPE]["options"],
            [ONEBOT_PRIVATE, ONEBOT_GROUP],
        )
        self.assertEqual(
            qq_bot_ext_options.config_type[KEY_QQ_TARGET_TYPE]["options"],
            [QQ_TARGET_CHANNEL, QQ_TARGET_GROUP, QQ_TARGET_USER],
        )
        attach_desc = qq_bot_ext_options.config_description[KEY_ATTACH_SCREENSHOT]
        self.assertIn("QQ 官方 Bot", attach_desc)
        self.assertIn("微信 iLink", attach_desc)
        self.assertIn("OneBot v11", attach_desc)
        self.assertIn("Webhook", attach_desc)
        self.assertIn("screenshots/notification/", qq_bot_ext_options.config_description[KEY_DELETE_LOCAL_AFTER_PUSH])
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
