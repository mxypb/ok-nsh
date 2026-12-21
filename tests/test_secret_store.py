"""Unit tests for Windows DPAPI secret storage, hidden config keys, and transparent decryption."""
from __future__ import annotations

import base64
import ctypes
import logging
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from ok.core.config_schema import build_config_fields
from ok.util.config import Config
from ok.util.handler import ExitEvent

from src.globals import Globals
from src.notifications import (
    ILINK_DEFAULT_BASE_URL,
    KEY_WECHAT_BASE_URL,
    KEY_WECHAT_BOT_TOKEN,
    KEY_WECHAT_CONTEXT_TOKEN,
    KEY_WECHAT_USER_ID,
    MODE_WECHAT_ILINK,
    QQ_BOT_EXT_OPTION_NAME,
    QQExtNotificationBridge,
    QQOfficialOAuthSender,
    apply_qq_bind_result,
    apply_wechat_bind_result,
    qq_bot_ext_options,
    send_test_notification,
)
from src.notifications.options import (
    KEY_ENABLED,
    KEY_MODE,
    KEY_ONEBOT_TARGET_ID,
    KEY_ONEBOT_TARGET_TYPE,
    KEY_ONEBOT_TOKEN,
    KEY_ONEBOT_URL,
    KEY_QQ_APP_ID,
    KEY_QQ_CLIENT_SECRET,
    KEY_QQ_TARGET_ID,
    KEY_QQ_TARGET_TYPE,
    KEY_WEBHOOK_TOKEN,
    KEY_WEBHOOK_URL,
    MODE_ONEBOT,
    MODE_QQ_OAUTH,
    MODE_WEBHOOK,
    NOTIFICATION_SECRET_KEYS,
    ONEBOT_PRIVATE,
    QQ_TARGET_USER,
)
from src.recovery import (
    AI_RECOVERY_OPTION_NAME,
    KEY_AI_API_KEY,
    KEY_AI_API_URL,
    KEY_AI_ENABLED,
    KEY_AI_MODEL,
    KEY_AI_PROTOCOL,
    PROTOCOL_CHAT_COMPLETIONS,
    AiFaultHealer,
    FocusGuard,
    SmartRecoveryManager,
    ai_recovery_options,
    test_ai_recovery_connection,
)
from src.recovery.options import AI_RECOVERY_SECRET_KEYS
from src.security import (
    SECRET_PREFIX,
    has_secret_value,
    is_protected_secret,
    migrate_plaintext_secrets,
    protect_secret,
    unprotect_secret,
)
import src.security.secret_store as secret_store


class _FakeResponse:
    def __init__(self, status_code: int = 200, data=None):
        self.status_code = status_code
        self._data = data if data is not None else {}

    def json(self):
        return self._data


class _SaveableConfig(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.save_calls = 0

    def save_file(self) -> None:
        self.save_calls += 1


class _CaptureLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


class SecretStoreDpapiTests(unittest.TestCase):
    def test_real_windows_dpapi_roundtrip_idempotency_and_empty_values(self):
        samples = [
            "sk-simple-ascii-1234567890",
            "中文密钥-逆水寒-测试！@#￥%……&*（）",
            "special+/=chars:bearer?token=1&foo=bar\t",
            "sk-long-" + ("A1b2C3d4" * 80),
        ]
        for raw in samples:
            expected = raw.strip()
            cipher = protect_secret(raw)
            self.assertTrue(is_protected_secret(cipher))
            self.assertTrue(cipher.startswith(SECRET_PREFIX))
            self.assertNotEqual(cipher, expected)
            self.assertNotIn(expected, cipher)
            self.assertEqual(unprotect_secret(cipher), expected)
            self.assertTrue(has_secret_value(cipher))

            # Idempotency: protecting valid ciphertext again must not double-wrap.
            self.assertEqual(protect_secret(cipher), cipher)
            self.assertEqual(unprotect_secret(f"  {cipher}  "), expected)

        for empty in (None, "", "   ", "\t\n"):
            self.assertEqual(protect_secret(empty), "")
            self.assertEqual(unprotect_secret(empty), "")
            self.assertFalse(is_protected_secret(empty))
            self.assertFalse(has_secret_value(empty))

        self.assertFalse(is_protected_secret(12345))
        self.assertFalse(is_protected_secret(["dpapi:v1:abc"]))

    def test_legacy_plaintext_compatibility(self):
        self.assertEqual(unprotect_secret("  sk-legacy-plain-key  "), "sk-legacy-plain-key")
        self.assertTrue(has_secret_value("sk-legacy-plain-key"))
        self.assertFalse(is_protected_secret("sk-legacy-plain-key"))

    def test_corrupted_truncated_and_tampered_ciphertext_fail_closed_without_log_leak(self):
        real_secret = "sk-tamper-check-secret-xyz"
        valid_cipher = protect_secret(real_secret)
        raw_bytes = bytearray(base64.b64decode(valid_cipher[len(SECRET_PREFIX) :]))
        raw_bytes[-1] ^= 0xFF
        tampered_cipher = f"{SECRET_PREFIX}{base64.b64encode(bytes(raw_bytes)).decode('ascii')}"
        truncated_cipher = valid_cipher[: len(SECRET_PREFIX) + 12]

        bad_inputs = [
            SECRET_PREFIX,
            f"{SECRET_PREFIX}!!!not-base64!!!",
            f"{SECRET_PREFIX}QUJD",
            tampered_cipher,
            truncated_cipher,
        ]
        handler = _CaptureLogHandler()
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        try:
            for bad in bad_inputs:
                self.assertEqual(unprotect_secret(bad), "", msg=f"Must fail-closed for {bad}")
                self.assertFalse(has_secret_value(bad), msg=f"has_secret_value must be False for {bad}")
        finally:
            root_logger.removeHandler(handler)

        joined_logs = "\n".join(handler.messages)
        self.assertNotIn(real_secret, joined_logs)
        self.assertNotIn(tampered_cipher, joined_logs)
        self.assertNotIn(valid_cipher, joined_logs)

    def test_protect_rejects_unreadable_prefixed_value_and_unprotect_rejects_nested_ciphertext(self):
        unreadable_inputs = [
            SECRET_PREFIX,
            f"{SECRET_PREFIX}corrupted_or_other_machine",
            f"{SECRET_PREFIX}AQAAANCMnd8BFdERjHoAwE/Cl+sBAAAAcrossmachine==",
        ]
        for bad in unreadable_inputs:
            with self.assertRaises(ValueError, msg=f"Must reject re-wrapping {bad}"):
                protect_secret(bad)

        # Manually crafted nested ciphertext (DPAPI encrypting a "dpapi:v1:..." payload) must fail-closed.
        nested_payload = f"{SECRET_PREFIX}nested_inner_secret"
        nested_cipher_bytes = secret_store._dpapi_protect(nested_payload.encode("utf-8"))
        nested_cipher = f"{SECRET_PREFIX}{base64.b64encode(nested_cipher_bytes).decode('ascii')}"

        handler = _CaptureLogHandler()
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        try:
            self.assertEqual(unprotect_secret(nested_cipher), "")
            self.assertFalse(has_secret_value(nested_cipher))
            with self.assertRaises(ValueError):
                protect_secret(nested_cipher)
        finally:
            root_logger.removeHandler(handler)

        joined_logs = "\n".join(handler.messages)
        self.assertNotIn(nested_payload, joined_logs)
        self.assertNotIn(nested_cipher, joined_logs)

    def test_non_windows_raises_on_protect_and_fails_closed_on_unprotect(self):
        valid_cipher = protect_secret("sk-win-only-secret")
        with patch.object(secret_store, "_DPAPI_DLLS", None), patch.object(
            secret_store.sys, "platform", "linux"
        ):
            with self.assertRaises(RuntimeError):
                protect_secret("sk-new-secret")
            self.assertEqual(unprotect_secret(valid_cipher), "")
            self.assertFalse(has_secret_value(valid_cipher))
            # Legacy plaintext still passes through on non-Windows.
            self.assertEqual(unprotect_secret("plain-token"), "plain-token")

    def test_dpapi_local_free_called_on_success_and_error(self):
        crypt32, real_kernel32 = secret_store._get_dpapi_dlls()
        freed_ptrs: list[int] = []

        class _Kernel32Spy:
            def LocalFree(self, ptr):
                freed_ptrs.append(int(ptr.value if hasattr(ptr, "value") else ptr))
                return real_kernel32.LocalFree(ptr)

        with patch.object(secret_store, "_get_dpapi_dlls", return_value=(crypt32, _Kernel32Spy())):
            cipher = protect_secret("sk-localfree-verify")
            self.assertEqual(len(freed_ptrs), 1)
            self.assertEqual(unprotect_secret(cipher), "sk-localfree-verify")
            self.assertEqual(len(freed_ptrs), 2)

        # Even if string_at raises after CryptProtectData allocates pbData, finally must still LocalFree.
        freed_on_err: list[int] = []

        class _Kernel32ErrSpy:
            def LocalFree(self, ptr):
                freed_on_err.append(int(ptr.value if hasattr(ptr, "value") else ptr))
                return real_kernel32.LocalFree(ptr)

        with patch.object(secret_store, "_get_dpapi_dlls", return_value=(crypt32, _Kernel32ErrSpy())), patch.object(
            ctypes, "string_at", side_effect=RuntimeError("simulated copy error")
        ):
            with self.assertRaises(RuntimeError):
                protect_secret("sk-localfree-exception")
            self.assertEqual(len(freed_on_err), 1)

    def test_migrate_plaintext_secrets_idempotent_and_isolated(self):
        cfg = _SaveableConfig(
            {
                KEY_QQ_CLIENT_SECRET: "qq-plain-secret",
                KEY_ONEBOT_TOKEN: "",
                KEY_WECHAT_BOT_TOKEN: protect_secret("wx-already-protected"),
                KEY_WEBHOOK_TOKEN: "wh-plain-token",
            }
        )
        original_wx_cipher = cfg[KEY_WECHAT_BOT_TOKEN]

        changed = migrate_plaintext_secrets(cfg, NOTIFICATION_SECRET_KEYS)
        self.assertTrue(changed)
        self.assertEqual(cfg.save_calls, 1)
        self.assertTrue(is_protected_secret(cfg[KEY_QQ_CLIENT_SECRET]))
        self.assertEqual(unprotect_secret(cfg[KEY_QQ_CLIENT_SECRET]), "qq-plain-secret")
        self.assertEqual(cfg[KEY_ONEBOT_TOKEN], "")
        self.assertEqual(cfg[KEY_WECHAT_BOT_TOKEN], original_wx_cipher)
        self.assertTrue(is_protected_secret(cfg[KEY_WEBHOOK_TOKEN]))
        self.assertEqual(unprotect_secret(cfg[KEY_WEBHOOK_TOKEN]), "wh-plain-token")

        # Second pass must be a no-op and must not rewrite/save again.
        changed_again = migrate_plaintext_secrets(cfg, NOTIFICATION_SECRET_KEYS)
        self.assertFalse(changed_again)
        self.assertEqual(cfg.save_calls, 1)

        # None or broken objects must be safely isolated without raising.
        self.assertFalse(migrate_plaintext_secrets(None, NOTIFICATION_SECRET_KEYS))
        self.assertFalse(migrate_plaintext_secrets(object(), NOTIFICATION_SECRET_KEYS))

        class _BrokenSaveConfig(_SaveableConfig):
            def save_file(self) -> None:
                raise OSError("disk full")

        broken_cfg = _BrokenSaveConfig({KEY_AI_API_KEY: "sk-disk-err"})
        self.assertTrue(migrate_plaintext_secrets(broken_cfg, AI_RECOVERY_SECRET_KEYS))
        self.assertTrue(is_protected_secret(broken_cfg[KEY_AI_API_KEY]))


class OptionsHiddenMetadataTests(unittest.TestCase):
    def test_all_six_sensitive_keys_hidden_in_options_and_schema(self):
        self.assertEqual(len(AI_RECOVERY_SECRET_KEYS) + len(NOTIFICATION_SECRET_KEYS), 6)

        # 1) AI recovery option: every key is hidden under _ok_nsh_managed with zero sub_configs
        for key in ai_recovery_options.default_config:
            meta = ai_recovery_options.config_type[key]
            self.assertEqual(meta.get("group"), "_ok_nsh_managed", msg=f"{key} missing group")
            self.assertTrue(meta.get("hidden"), msg=f"{key} must have hidden=True")
            self.assertNotIn("sub_configs", meta, msg=f"{key} must not have sub_configs")
        self.assertIn("通知与自愈", ai_recovery_options.config_description[KEY_AI_API_KEY])
        self.assertIn("通知与自愈", ai_recovery_options.config_description[KEY_AI_ENABLED])

        ai_cfg = dict(ai_recovery_options.default_config)
        ai_cfg[KEY_AI_ENABLED] = True
        ai_fields = build_config_fields(
            ai_cfg,
            descriptions=ai_recovery_options.config_description,
            config_types=ai_recovery_options.config_type,
            defaults=ai_recovery_options.default_config,
        )
        self.assertEqual(ai_fields, [])

        # 2) Notification options: every key is hidden under _ok_nsh_managed with zero sub_configs
        for key in qq_bot_ext_options.default_config:
            meta = qq_bot_ext_options.config_type[key]
            self.assertEqual(meta.get("group"), "_ok_nsh_managed", msg=f"{key} missing group")
            self.assertTrue(meta.get("hidden"), msg=f"{key} must have hidden=True")
            self.assertNotIn("sub_configs", meta, msg=f"{key} must not have sub_configs")
        for key in NOTIFICATION_SECRET_KEYS:
            self.assertIn("DPAPI", qq_bot_ext_options.config_description[key])

        for mode in (MODE_ONEBOT, MODE_QQ_OAUTH, MODE_WECHAT_ILINK, MODE_WEBHOOK):
            notif_cfg = dict(qq_bot_ext_options.default_config)
            notif_cfg[KEY_ENABLED] = True
            notif_cfg[KEY_MODE] = mode
            fields = build_config_fields(
                notif_cfg,
                descriptions=qq_bot_ext_options.config_description,
                config_types=qq_bot_ext_options.config_type,
                defaults=qq_bot_ext_options.default_config,
            )
            self.assertEqual(fields, [])

    def test_qt_config_section_and_settings_page_hide_duplicate_options_completely(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ok import og
        from ok.ui.qt.settings.config_section import ConfigSection, group_config_keys
        from ok.ui.qt.settings.settings_page import SettingsPage

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)

        with tempfile.TemporaryDirectory() as tmp:
            ai_cfg = Config(AI_RECOVERY_OPTION_NAME, dict(ai_recovery_options.default_config), folder=tmp)
            ai_cfg[KEY_AI_ENABLED] = True
            ai_cfg[KEY_AI_API_KEY] = protect_secret("sk-qt-hidden-check")

            ai_groups = group_config_keys(ai_cfg, ai_recovery_options.config_type)
            self.assertIsNotNone(ai_groups)
            self.assertEqual([g for g, _ in ai_groups], ["_ok_nsh_managed"])
            for group, keys in ai_groups:
                sec_ai = ConfigSection(ai_cfg, ai_recovery_options, group=group, keys=keys)
                try:
                    self.assertTrue(sec_ai.is_empty)
                    self.assertEqual(sec_ai.config_widget_by_key, {})
                finally:
                    sec_ai.deleteLater()

            notif_cfgs = []
            for mode in (MODE_ONEBOT, MODE_QQ_OAUTH, MODE_WECHAT_ILINK, MODE_WEBHOOK):
                notif_cfg = Config(
                    f"{QQ_BOT_EXT_OPTION_NAME}_{mode}",
                    dict(qq_bot_ext_options.default_config),
                    folder=tmp,
                )
                notif_cfg[KEY_ENABLED] = True
                notif_cfg[KEY_MODE] = mode
                for secret_key in NOTIFICATION_SECRET_KEYS:
                    notif_cfg[secret_key] = protect_secret(f"secret-for-{mode}")
                notif_cfgs.append(notif_cfg)

                notif_groups = group_config_keys(notif_cfg, qq_bot_ext_options.config_type)
                self.assertIsNotNone(notif_groups)
                self.assertEqual([g for g, _ in notif_groups], ["_ok_nsh_managed"])
                for group, keys in notif_groups:
                    sec_notif = ConfigSection(notif_cfg, qq_bot_ext_options, group=group, keys=keys)
                    try:
                        self.assertTrue(sec_notif.is_empty, msg=f"mode={mode} group={group} must be empty")
                        self.assertEqual(sec_notif.config_widget_by_key, {})
                    finally:
                        sec_notif.deleteLater()

            # Verify real SettingsPage adds zero sections and zero nav anchors for both managed options.
            class _FakeGlobalConfig:
                def get_all_visible_configs(self):
                    return [
                        (QQ_BOT_EXT_OPTION_NAME, notif_cfgs[0], qq_bot_ext_options),
                        (AI_RECOVERY_OPTION_NAME, ai_cfg, ai_recovery_options),
                    ]

            fake_executor = Mock(global_config=_FakeGlobalConfig())
            prev_executor = getattr(og, "executor", None)
            prev_app = getattr(og, "app", None)
            try:
                og.executor = fake_executor
                og.app = None
                page = SettingsPage()
                try:
                    self.assertEqual(page.sections, [])
                    anchor_texts = [a.text() for a in page.anchors]
                    self.assertNotIn(QQ_BOT_EXT_OPTION_NAME, anchor_texts)
                    self.assertNotIn(AI_RECOVERY_OPTION_NAME, anchor_texts)
                    self.assertNotIn("_ok_nsh_managed", anchor_texts)
                finally:
                    page.close()
                    page.deleteLater()
                    app.processEvents()
            finally:
                og.executor = prev_executor
                og.app = prev_app


class TransparentConsumersAndStartupMigrationTests(unittest.TestCase):
    def test_ai_healer_and_recovery_manager_decrypt_and_fail_closed(self):
        plain_key = "sk-ai-secret-dpapi-9988"
        cipher_key = protect_secret(plain_key)
        requests_seen = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            requests_seen.append((url, json, headers))
            return _FakeResponse(200, {"choices": [{"message": {"content": "OK"}}]})

        handler = _CaptureLogHandler()
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        try:
            ok, msg = test_ai_recovery_connection(
                {
                    KEY_AI_ENABLED: True,
                    KEY_AI_PROTOCOL: PROTOCOL_CHAT_COMPLETIONS,
                    KEY_AI_API_URL: "https://api.example.com/v1",
                    KEY_AI_API_KEY: cipher_key,
                    KEY_AI_MODEL: "gpt-4o",
                },
                http_post=fake_post,
            )
            self.assertTrue(ok)
            self.assertEqual(requests_seen[-1][2]["Authorization"], f"Bearer {plain_key}")
            self.assertNotIn(plain_key, msg)
            self.assertNotIn(cipher_key, msg)

            # Corrupted ciphertext must fail-closed (never sent as Bearer dpapi:v1:...)
            corrupted = f"{SECRET_PREFIX}corrupted_payload!!"
            ok_bad, _ = test_ai_recovery_connection(
                {
                    KEY_AI_ENABLED: True,
                    KEY_AI_PROTOCOL: PROTOCOL_CHAT_COMPLETIONS,
                    KEY_AI_API_URL: "https://api.example.com/v1",
                    KEY_AI_API_KEY: corrupted,
                    KEY_AI_MODEL: "gpt-4o",
                },
                http_post=fake_post,
            )
            self.assertTrue(ok_bad)
            self.assertNotIn("Authorization", requests_seen[-1][2])

            # SmartRecoveryManager builds AiFaultHealer with decrypted key.
            mgr_headers = []

            def fake_heal_post(url, *, json=None, headers=None, timeout=None):
                mgr_headers.append(dict(headers or {}))
                return _FakeResponse(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"action":"press_key","key":"esc","risk_level":"safe"}'
                                }
                            }
                        ]
                    },
                )

            mgr = SmartRecoveryManager(
                config_getter=lambda: {
                    KEY_AI_ENABLED: True,
                    KEY_AI_API_URL: "https://api.example.com/v1",
                    KEY_AI_API_KEY: cipher_key,
                    KEY_AI_MODEL: "gpt-4o",
                },
                focus_guard=FocusGuard(idle_provider=lambda: 99.0),
            )
            healer = mgr._build_healer(mgr._current_config())
            healer._http_post = fake_heal_post
            healer._settle_delay_sec = 0.0
            fixed = [False]
            frame = np.zeros((32, 32, 3), dtype=np.uint8)
            res = healer.heal(
                task_name="加密单测",
                expected_state="主界面",
                capture_frame=lambda: frame,
                execute_click=lambda _x, _y: None,
                execute_key=lambda _k: fixed.__setitem__(0, True),
                refocus_game=lambda: None,
                verify_resumable=lambda _f: fixed[0],
                check_cancelled=lambda: False,
                wait_fn=lambda _s: None,
            )
            self.assertTrue(res.recovered)
            self.assertEqual(mgr_headers[0]["Authorization"], f"Bearer {plain_key}")
            self.assertNotIn(plain_key, repr(healer))
            self.assertNotIn(cipher_key, repr(healer))

            # Direct AiFaultHealer with corrupted ciphertext never emits Authorization header.
            bad_healer = AiFaultHealer(
                api_url="https://api.example.com/v1",
                api_key=corrupted,
                model="gpt-4o",
                settle_delay_sec=0.0,
                http_post=fake_heal_post,
            )
            mgr_headers.clear()
            fixed[0] = False
            bad_healer.heal(
                task_name="坏密文测试",
                expected_state="主界面",
                capture_frame=lambda: frame,
                execute_click=lambda _x, _y: None,
                execute_key=lambda _k: fixed.__setitem__(0, True),
                refocus_game=lambda: None,
                verify_resumable=lambda _f: fixed[0],
                check_cancelled=lambda: False,
                wait_fn=lambda _s: None,
            )
            self.assertNotIn("Authorization", mgr_headers[0])
        finally:
            root_logger.removeHandler(handler)

        joined_logs = "\n".join(handler.messages)
        self.assertNotIn(plain_key, joined_logs)
        self.assertNotIn(cipher_key, joined_logs)

    def test_notifications_apply_bind_dispatch_and_send_test_use_dpapi(self):
        # 1) apply_qq_bind_result encrypts ClientSecret on write
        qq_cfg: dict = {}
        qq_summary = apply_qq_bind_result(
            qq_cfg,
            {
                "app_id": "102030",
                "app_secret": "qq-plain-secret-001",
                "target_type": QQ_TARGET_USER,
                "target_id": "openid-123456",
            },
        )
        self.assertTrue(is_protected_secret(qq_cfg[KEY_QQ_CLIENT_SECRET]))
        self.assertNotEqual(qq_cfg[KEY_QQ_CLIENT_SECRET], "qq-plain-secret-001")
        self.assertEqual(unprotect_secret(qq_cfg[KEY_QQ_CLIENT_SECRET]), "qq-plain-secret-001")
        self.assertTrue(qq_summary["has_secret"])

        # 2) apply_wechat_bind_result encrypts Bot Token & Context Token on write
        wx_cfg: dict = {}
        wx_summary = apply_wechat_bind_result(
            wx_cfg,
            {
                "base_url": ILINK_DEFAULT_BASE_URL,
                "bot_token": "wx-plain-bot-002",
                "to_user_id": "wx-user-888",
                "context_token": "wx-plain-ctx-003",
            },
        )
        self.assertTrue(is_protected_secret(wx_cfg[KEY_WECHAT_BOT_TOKEN]))
        self.assertTrue(is_protected_secret(wx_cfg[KEY_WECHAT_CONTEXT_TOKEN]))
        self.assertEqual(unprotect_secret(wx_cfg[KEY_WECHAT_BOT_TOKEN]), "wx-plain-bot-002")
        self.assertEqual(unprotect_secret(wx_cfg[KEY_WECHAT_CONTEXT_TOKEN]), "wx-plain-ctx-003")
        self.assertTrue(wx_summary["has_bot_token"])
        self.assertTrue(wx_summary["has_context_token"])

        # 3) send_test_notification & bridge.dispatch_now decrypt across all 4 modes
        captured = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            captured.append((url, json, headers))
            if url == QQOfficialOAuthSender.TOKEN_URL:
                return _FakeResponse(200, {"access_token": "qq-at-1", "expires_in": 3600})
            return _FakeResponse(200, {"status": "ok", "retcode": 0, "ret": 0})

        # OneBot
        onebot_cfg = {
            KEY_ENABLED: True,
            KEY_MODE: MODE_ONEBOT,
            KEY_ONEBOT_URL: "http://127.0.0.1:3000",
            KEY_ONEBOT_TOKEN: protect_secret("ob-plain-tok"),
            KEY_ONEBOT_TARGET_TYPE: ONEBOT_PRIVATE,
            KEY_ONEBOT_TARGET_ID: "123456",
        }
        ok_ob, _ = send_test_notification(onebot_cfg, http_post=fake_post)
        self.assertTrue(ok_ob)
        self.assertEqual(captured[-1][2]["Authorization"], "Bearer ob-plain-tok")

        # QQ OAuth
        ok_qq, _ = send_test_notification(qq_cfg, http_post=fake_post)
        self.assertTrue(ok_qq)
        token_reqs = [c for c in captured if c[0] == QQOfficialOAuthSender.TOKEN_URL]
        self.assertEqual(token_reqs[-1][1]["clientSecret"], "qq-plain-secret-001")

        # WeChat iLink
        ok_wx, _ = send_test_notification(wx_cfg, http_post=fake_post)
        self.assertTrue(ok_wx)
        wx_req = captured[-1]
        self.assertEqual(wx_req[2]["Authorization"], "Bearer wx-plain-bot-002")
        self.assertEqual(wx_req[1]["msg"]["context_token"], "wx-plain-ctx-003")

        # Webhook
        wh_cfg = {
            KEY_ENABLED: True,
            KEY_MODE: MODE_WEBHOOK,
            KEY_WEBHOOK_URL: "https://relay.example.com/hook",
            KEY_WEBHOOK_TOKEN: protect_secret("wh-plain-tok"),
        }
        ok_wh, _ = send_test_notification(wh_cfg, http_post=fake_post)
        self.assertTrue(ok_wh)
        self.assertEqual(captured[-1][2]["Authorization"], "Bearer wh-plain-tok")

        # Corrupted ciphertext must fail-closed (never sent over HTTP)
        captured.clear()
        corrupted = f"{SECRET_PREFIX}bad_cipher_blob"
        ok_qq_bad, _ = send_test_notification(
            {
                KEY_MODE: MODE_QQ_OAUTH,
                KEY_QQ_APP_ID: "102030",
                KEY_QQ_CLIENT_SECRET: corrupted,
                KEY_QQ_TARGET_TYPE: QQ_TARGET_USER,
                KEY_QQ_TARGET_ID: "openid-123",
            },
            http_post=fake_post,
        )
        self.assertFalse(ok_qq_bad)
        self.assertEqual(captured, [])

        ok_wx_bad, _ = send_test_notification(
            {
                KEY_MODE: MODE_WECHAT_ILINK,
                KEY_WECHAT_BASE_URL: ILINK_DEFAULT_BASE_URL,
                KEY_WECHAT_BOT_TOKEN: corrupted,
                KEY_WECHAT_USER_ID: "u1",
                KEY_WECHAT_CONTEXT_TOKEN: corrupted,
            },
            http_post=fake_post,
        )
        self.assertFalse(ok_wx_bad)
        self.assertEqual(captured, [])

        ok_ob_bad, _ = send_test_notification(
            {
                KEY_MODE: MODE_ONEBOT,
                KEY_ONEBOT_URL: "http://127.0.0.1:3000",
                KEY_ONEBOT_TOKEN: corrupted,
                KEY_ONEBOT_TARGET_TYPE: ONEBOT_PRIVATE,
                KEY_ONEBOT_TARGET_ID: "123456",
            },
            http_post=fake_post,
        )
        self.assertTrue(ok_ob_bad)
        self.assertNotIn("Authorization", captured[-1][2])

        # QQExtNotificationBridge.dispatch_now decrypts encrypted secrets cleanly
        bridge = QQExtNotificationBridge(lambda: wh_cfg, http_post=fake_post, min_interval=0.0)
        try:
            self.assertTrue(
                bridge.dispatch_now(
                    {
                        "config": wh_cfg,
                        "title": "告警",
                        "message": "内容",
                        "error": False,
                        "images": [],
                    }
                )
            )
            self.assertEqual(captured[-1][2]["Authorization"], "Bearer wh-plain-tok")
            self.assertTrue(
                bridge.dispatch_now(
                    {
                        "config": wx_cfg,
                        "title": "告警",
                        "message": "内容",
                        "error": False,
                        "images": [],
                    }
                )
            )
            self.assertEqual(captured[-1][2]["Authorization"], "Bearer wx-plain-bot-002")
            self.assertEqual(captured[-1][1]["msg"]["context_token"], "wx-plain-ctx-003")
        finally:
            bridge.stop()

    def test_globals_startup_auto_migrates_plaintext_secrets(self):
        qq_cfg = _SaveableConfig(
            {
                KEY_QQ_CLIENT_SECRET: "startup-qq-plain",
                KEY_ONEBOT_TOKEN: "startup-ob-plain",
                KEY_WECHAT_BOT_TOKEN: "",
                KEY_WECHAT_CONTEXT_TOKEN: "",
                KEY_WEBHOOK_TOKEN: "startup-wh-plain",
            }
        )
        ai_cfg = _SaveableConfig(
            {
                KEY_AI_API_KEY: "startup-ai-plain",
            }
        )

        class _FakeGlobalConfig:
            def get_config(self, name: str):
                if name == QQ_BOT_EXT_OPTION_NAME:
                    return qq_cfg
                if name == AI_RECOVERY_OPTION_NAME:
                    return ai_cfg
                return None

        class _FakeApp:
            global_config = _FakeGlobalConfig()

        class _FakeOg:
            app = _FakeApp()

        exit_event = ExitEvent()
        with patch("ok.og", _FakeOg):
            g = Globals(exit_event)
            try:
                self.assertTrue(is_protected_secret(qq_cfg[KEY_QQ_CLIENT_SECRET]))
                self.assertEqual(unprotect_secret(qq_cfg[KEY_QQ_CLIENT_SECRET]), "startup-qq-plain")
                self.assertTrue(is_protected_secret(qq_cfg[KEY_ONEBOT_TOKEN]))
                self.assertEqual(unprotect_secret(qq_cfg[KEY_ONEBOT_TOKEN]), "startup-ob-plain")
                self.assertTrue(is_protected_secret(qq_cfg[KEY_WEBHOOK_TOKEN]))
                self.assertEqual(unprotect_secret(qq_cfg[KEY_WEBHOOK_TOKEN]), "startup-wh-plain")
                self.assertEqual(qq_cfg.save_calls, 1)

                self.assertTrue(is_protected_secret(ai_cfg[KEY_AI_API_KEY]))
                self.assertEqual(unprotect_secret(ai_cfg[KEY_AI_API_KEY]), "startup-ai-plain")
                self.assertEqual(ai_cfg.save_calls, 1)
            finally:
                exit_event.set()
                g.stop()

        # Without og.app, Globals startup must still succeed cleanly.
        class _EmptyOg:
            app = None

        exit_event2 = ExitEvent()
        with patch("ok.og", _EmptyOg):
            g2 = Globals(exit_event2)
            exit_event2.set()
            g2.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
