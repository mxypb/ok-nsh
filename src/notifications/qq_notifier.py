"""Extended QQ & WeChat Bot senders (OneBot v11, QQ Official OAuth2, WeChat iLink, Webhook) and event bridge."""
from __future__ import annotations

import base64
import fnmatch
import hashlib
import io
import os
from pathlib import Path
import queue
import random
import secrets
import threading
import time
import urllib.parse
import uuid
from typing import Any, Callable

from cryptography.hazmat.primitives import padding as crypto_padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
import cv2
import numpy as np
from PIL import Image
import requests

from ok.util.logger import Logger
from src.security import has_secret_value, protect_secret, unprotect_secret

from .options import (
    KEY_ATTACH_SCREENSHOT,
    KEY_DELETE_LOCAL_AFTER_PUSH,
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
    KEY_WECHAT_BASE_URL,
    KEY_WECHAT_BOT_TOKEN,
    KEY_WECHAT_CONTEXT_TOKEN,
    KEY_WECHAT_USER_ID,
    KEY_WEBHOOK_TOKEN,
    KEY_WEBHOOK_URL,
    MODE_ONEBOT,
    MODE_QQ_OAUTH,
    MODE_WECHAT_ILINK,
    MODE_WEBHOOK,
    ONEBOT_GROUP,
    QQ_BOT_EXT_OPTION_NAME,
    QQ_TARGET_CHANNEL,
    QQ_TARGET_GROUP,
    QQ_TARGET_USER,
)

logger = Logger.get_logger(__name__)

MANUAL_STOP_KEY = "ok_nsh_manual_stop"
ILINK_DEFAULT_BASE_URL = "https://ilinkai.weixin.qq.com"


def _validate_host_url(
    raw_url: str | None,
    *,
    default_url: str | None,
    allowed_scheme: str,
    allowed_suffix: str,
    field_label: str,
    strip_path: bool = False,
) -> str:
    text = str(raw_url or "").strip()
    if not text:
        if default_url:
            text = default_url
        else:
            raise ValueError(f"{field_label}不能为空")
    if any(ch.isspace() or ord(ch) < 32 for ch in text):
        raise ValueError(f"{field_label}包含非法空白字符")
    if "\\" in text:
        raise ValueError(f"{field_label}不允许包含反斜杠字符")

    parsed = urllib.parse.urlparse(text)
    if parsed.scheme.lower() != allowed_scheme:
        raise ValueError(f"{field_label}仅允许 {allowed_scheme}:// 协议")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{field_label}不允许包含认证凭据")
    raw_host = (parsed.hostname or "").strip().lower()
    host = raw_host[:-1] if raw_host.endswith(".") else raw_host
    if not host:
        raise ValueError(f"{field_label}缺少有效主机名")
    labels = host.split(".")
    if len(labels) < 2 or any(
        not label
        or len(label) > 63
        or label.startswith("-")
        or label.endswith("-")
        or any(not (ch.isascii() and (ch.isalnum() or ch == "-")) for ch in label)
        for label in labels
    ):
        raise ValueError(f"{field_label}主机名格式无效")
    if host != allowed_suffix and not host.endswith(f".{allowed_suffix}"):
        raise ValueError(f"{field_label}域名必须属于 {allowed_suffix}")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"{field_label}端口格式无效") from exc
    if port is not None and port != 443:
        raise ValueError(f"{field_label}仅允许标准 443 端口")
    if parsed.query or parsed.fragment:
        if strip_path:
            raise ValueError(f"{field_label}不允许附带查询参数或片段")
    if strip_path:
        path = parsed.path.rstrip("/")
        return f"{allowed_scheme}://{host}{path}"
    return text


def validate_ilink_base_url(url: str | None) -> str:
    """Strictly validate WeChat iLink base URL (HTTPS + weixin.qq.com) to prevent SSRF."""
    return _validate_host_url(
        url,
        default_url=ILINK_DEFAULT_BASE_URL,
        allowed_scheme="https",
        allowed_suffix="weixin.qq.com",
        field_label="微信 iLink 服务地址",
        strip_path=True,
    )


def _validate_ilink_upload_url(url: str | None) -> str:
    """Strictly validate WeChat iLink CDN upload URL (HTTPS + weixin.qq.com) to prevent SSRF."""
    return _validate_host_url(
        url,
        default_url=None,
        allowed_scheme="https",
        allowed_suffix="weixin.qq.com",
        field_label="微信 iLink 上传地址",
        strip_path=False,
    )


def validate_qq_gateway_url(url: str | None) -> str:
    """Strictly validate QQ Bot WebSocket gateway URL (WSS + qq.com) to prevent SSRF."""
    return _validate_host_url(
        url,
        default_url=None,
        allowed_scheme="wss",
        allowed_suffix="qq.com",
        field_label="QQ 网关地址",
        strip_path=False,
    )


def build_ilink_headers(bot_token: str) -> dict[str, str]:
    """Build standard WeChat iLink Bot API authentication headers."""
    rand_uin = random.randint(0, 0xFFFFFFFF)
    uin_b64 = base64.b64encode(str(rand_uin).encode("utf-8")).decode("ascii")
    return {
        "Content-Type": "application/json",
        "AuthorizationType": "ilink_bot_token",
        "Authorization": f"Bearer {str(bot_token or '').strip()}",
        "X-WECHAT-UIN": uin_b64,
    }


def mask_secret(value: Any) -> str:
    """Return a non-reversible masked representation safe for diagnostics."""
    text = str(value or "").strip()
    if not text:
        return ""
    if len(text) <= 4:
        return "***"
    return f"{text[:2]}***{text[-2:]}"


def encode_frame_jpeg_bytes(frame: Any, *, max_side: int = 1280, quality: int = 80) -> bytes | None:
    """Convert an OpenCV BGR/BGRA/gray ndarray frame into compact JPEG bytes."""
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    if frame.ndim not in (2, 3) or frame.shape[0] <= 0 or frame.shape[1] <= 0:
        return None
    try:
        image = frame
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        if image.ndim == 2:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.ndim == 3 and image.shape[2] == 4:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        elif image.ndim == 3 and image.shape[2] >= 3:
            rgb = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2RGB)
        else:
            return None

        height, width = rgb.shape[:2]
        longest = max(height, width)
        if max_side > 0 and longest > max_side:
            scale = max_side / float(longest)
            new_w = max(1, round(width * scale))
            new_h = max(1, round(height * scale))
            rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="JPEG", quality=quality, optimize=True)
        return buffer.getvalue()
    except Exception as error:
        logger.warning(f"通知截图编码失败 ({type(error).__name__})")
        return None


def encode_frame_jpeg_base64(frame: Any, *, max_side: int = 1280, quality: int = 80) -> str | None:
    """Convert an OpenCV BGR/BGRA/gray ndarray frame into a compact JPEG base64 string."""
    raw = encode_frame_jpeg_bytes(frame, max_side=max_side, quality=quality)
    if raw is None:
        return None
    return base64.b64encode(raw).decode("ascii")


def _append_local_image_fallback_note(text: str, count: int) -> str:
    if count <= 0:
        return text
    suffix = f"[已本地留存 {count} 张故障截图]"
    return f"{text}\n{suffix}" if text else suffix


def _encrypt_ilink_aes_ecb(plaintext: bytes, key_raw: bytes) -> bytes:
    """Encrypt bytes with AES-128-ECB + PKCS7 padding for WeChat iLink CDN upload."""
    padder = crypto_padding.PKCS7(128).padder()
    padded = padder.update(plaintext) + padder.finalize()
    cipher = Cipher(algorithms.AES(key_raw), modes.ECB())
    encryptor = cipher.encryptor()
    return encryptor.update(padded) + encryptor.finalize()


def _default_notification_screenshot_dir() -> Path | None:
    """Resolve <screenshots_folder>/notification from ok.og.ok without importing UI modules."""
    try:
        from ok import og
        from ok.util.file import get_relative_path

        ok_inst = getattr(og, "ok", None)
        screenshot_obj = getattr(ok_inst, "screenshot", None)
        folder = getattr(screenshot_obj, "screenshot_folder", None)
        if not folder:
            ok_cfg = getattr(ok_inst, "config", None)
            raw_folder = ok_cfg.get("screenshots_folder") if isinstance(ok_cfg, dict) else None
            folder = get_relative_path(str(raw_folder or "screenshots"))
        return Path(str(folder)) / "notification"
    except Exception:
        return Path("screenshots") / "notification"


def _format_text(title: str | None, message: str | None) -> str:
    title_str = str(title or "").strip()
    msg_str = str(message or "").strip()
    if title_str and msg_str:
        if msg_str.startswith(title_str):
            return msg_str
        return f"{title_str}\n{msg_str}"
    return title_str or msg_str


class OneBotV11Sender:
    """OneBot v11 HTTP API sender supporting private/group messages and base64 images."""

    def __init__(self, http_post: Callable[..., Any] = requests.post, timeout: float = 15.0):
        self._post = http_post
        self._timeout = timeout

    def send_with_status(
        self,
        base_url: str,
        access_token: str,
        target_type: str,
        target_id: str,
        title: str | None,
        message: str | None,
        images: list[Any] | None = None,
    ) -> tuple[bool, bool]:
        url_root = str(base_url or "").strip().rstrip("/")
        target = str(target_id or "").strip()
        if not url_root or not target:
            logger.warning("OneBot v11 通知已启用但 API 地址或目标号码为空")
            return False, False

        is_group = str(target_type or "").strip() == ONEBOT_GROUP
        endpoint = f"{url_root}/send_group_msg" if is_group else f"{url_root}/send_private_msg"
        id_field = "group_id" if is_group else "user_id"
        parsed_target: int | str = int(target) if target.isdigit() else target

        text = _format_text(title, message)
        segments: list[dict[str, Any]] = []
        if text:
            segments.append({"type": "text", "data": {"text": text}})
        encoded_image_count = 0
        for frame in images or []:
            encoded = encode_frame_jpeg_base64(frame)
            if encoded:
                segments.append({"type": "image", "data": {"file": f"base64://{encoded}"}})
                encoded_image_count += 1
        if not segments:
            return False, False

        headers: dict[str, str] = {}
        token = unprotect_secret(access_token)
        if token:
            headers["Authorization"] = f"Bearer {token}"

        payload = {id_field: parsed_target, "message": segments}
        try:
            response = self._post(endpoint, json=payload, headers=headers, timeout=self._timeout)
            status_code = getattr(response, "status_code", 0)
            if not 200 <= status_code < 300:
                logger.warning(f"OneBot v11 推送失败 (HTTP {status_code or 'unknown'})")
                return False, False
            data = response.json()
            if not isinstance(data, dict):
                logger.warning("OneBot v11 响应格式异常")
                return False, False
            status_val = str(data.get("status") or "").strip().lower()
            retcode = data.get("retcode")
            if status_val == "failed":
                logger.warning(f"OneBot v11 推送被拒绝 (retcode={retcode})")
                return False, False
            if status_val not in ("ok", "async") and retcode not in (None, 0):
                logger.warning(f"OneBot v11 推送被拒绝 (retcode={retcode})")
                return False, False
            return True, encoded_image_count > 0
        except Exception as error:
            logger.warning(f"OneBot v11 推送异常 ({type(error).__name__})")
            return False, False

    def send(
        self,
        base_url: str,
        access_token: str,
        target_type: str,
        target_id: str,
        title: str | None,
        message: str | None,
        images: list[Any] | None = None,
    ) -> bool:
        sent_ok, _ = self.send_with_status(
            base_url,
            access_token,
            target_type,
            target_id,
            title,
            message,
            images,
        )
        return sent_ok


class QQOfficialOAuthSender:
    """QQ Open Platform Bot sender using OAuth2 AppID + ClientSecret access tokens."""

    TOKEN_URL = "https://bots.qq.com/app/getAppAccessToken"
    PROD_BASE = "https://api.sgroup.qq.com"
    SANDBOX_BASE = "https://sandbox.api.sgroup.qq.com"

    def __init__(
        self,
        http_post: Callable[..., Any] = requests.post,
        timeout: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._post = http_post
        self._timeout = timeout
        self._clock = clock
        self._lock = threading.Lock()
        self._cached_key: tuple[str, str] | None = None
        self._cached_token: str | None = None
        self._token_expires_at: float = 0.0

    def _invalidate_token(self, key: tuple[str, str], token: str) -> None:
        with self._lock:
            if self._cached_key == key and self._cached_token == token:
                self._cached_token = None
                self._token_expires_at = 0.0

    def _get_access_token(self, app_id: str, client_secret: str) -> str | None:
        key = (app_id, client_secret)
        now = self._clock()
        with self._lock:
            if self._cached_key == key and self._cached_token and now < self._token_expires_at:
                return self._cached_token

        try:
            response = self._post(
                self.TOKEN_URL,
                json={"appId": app_id, "clientSecret": client_secret},
                timeout=self._timeout,
            )
            status_code = getattr(response, "status_code", 0)
            if not 200 <= status_code < 300:
                logger.warning(f"QQ 开放平台获取 AccessToken 失败 (HTTP {status_code or 'unknown'})")
                return None
            data = response.json()
            if not isinstance(data, dict):
                logger.warning("QQ 开放平台鉴权响应格式异常")
                return None
            token = str(data.get("access_token") or "").strip()
            try:
                expires_in = int(data.get("expires_in") or 0)
            except (TypeError, ValueError):
                expires_in = 0
            if not token:
                logger.warning("QQ 开放平台返回空 access_token")
                return None
            if expires_in <= 0:
                ttl = 60.0
            elif expires_in > 120:
                ttl = float(expires_in - 60)
            else:
                ttl = float(max(1, expires_in - max(1, expires_in // 5)))
            with self._lock:
                self._cached_key = key
                self._cached_token = token
                self._token_expires_at = self._clock() + ttl
            return token
        except Exception as error:
            logger.warning(f"QQ 开放平台鉴权异常 ({type(error).__name__})")
            return None

    def _post_with_auth(
        self,
        app_id: str,
        client_secret: str,
        endpoint: str,
        *,
        json_payload: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        action_label: str = "推送",
    ) -> Any | None:
        key = (app_id, client_secret)
        for attempt in range(2):
            token = self._get_access_token(app_id, client_secret)
            if not token:
                return None
            headers = {"Authorization": f"QQBot {token}"}
            kwargs: dict[str, Any] = {"headers": headers, "timeout": self._timeout}
            if json_payload is not None:
                kwargs["json"] = json_payload
            if data is not None:
                kwargs["data"] = data
            if files is not None:
                kwargs["files"] = files
            try:
                response = self._post(endpoint, **kwargs)
                status_code = getattr(response, "status_code", 0)
                if 200 <= status_code < 300:
                    return response
                if status_code == 401 and attempt == 0:
                    self._invalidate_token(key, token)
                    continue
                logger.warning(f"QQ 开放平台{action_label}失败 (HTTP {status_code or 'unknown'})")
                return None
            except Exception as error:
                logger.warning(f"QQ 开放平台{action_label}异常 ({type(error).__name__})")
                return None
        return None

    def send_with_status(
        self,
        app_id: str,
        client_secret: str,
        target_type: str,
        target_id: str,
        title: str | None,
        message: str | None,
        images: list[Any] | None = None,
        *,
        sandbox: bool = False,
    ) -> tuple[bool, bool]:
        app_id_clean = str(app_id or "").strip()
        secret_clean = unprotect_secret(client_secret)
        target = str(target_id or "").strip()
        if not app_id_clean or not secret_clean or not target:
            logger.warning("QQ 开放平台通知已启用但凭据或目标 ID 不完整")
            return False, False

        valid_images = [img for img in (images or []) if img is not None]
        jpeg_list: list[bytes] = []
        for img in valid_images:
            raw = encode_frame_jpeg_bytes(img)
            if raw:
                jpeg_list.append(raw)

        text = _format_text(title, message)
        if not text and not valid_images:
            return False, False

        api_base = self.SANDBOX_BASE if sandbox else self.PROD_BASE
        mode = str(target_type or QQ_TARGET_CHANNEL).strip()

        if mode in (QQ_TARGET_GROUP, QQ_TARGET_USER):
            scope = "groups" if mode == QQ_TARGET_GROUP else "users"
            files_endpoint = f"{api_base}/v2/{scope}/{target}/files"
            msg_endpoint = f"{api_base}/v2/{scope}/{target}/messages"

            if jpeg_list:
                file_infos: list[str] = []
                for idx, jpeg_bytes in enumerate(jpeg_list, start=1):
                    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
                    upload_payload = {
                        "file_type": 1,
                        "file_name": f"fault_{idx}.jpg",
                        "file_data": b64,
                        "srv_send_msg": False,
                    }
                    resp = self._post_with_auth(
                        app_id_clean,
                        secret_clean,
                        files_endpoint,
                        json_payload=upload_payload,
                        action_label="上传富媒体",
                    )
                    if resp is None:
                        continue
                    try:
                        resp_data = resp.json()
                    except Exception as error:
                        logger.warning(f"QQ 开放平台富媒体响应解析异常 ({type(error).__name__})")
                        continue
                    if isinstance(resp_data, dict):
                        file_info = str(resp_data.get("file_info") or "").strip()
                        if file_info:
                            file_infos.append(file_info)
                        else:
                            logger.warning("QQ 开放平台富媒体响应缺少 file_info")
                    else:
                        logger.warning("QQ 开放平台富媒体响应格式异常")

                if file_infos:
                    if text and len(text) <= 200 and len(file_infos) == 1:
                        combined_payload: dict[str, Any] = {
                            "content": text,
                            "msg_type": 7,
                            "media": {"file_info": file_infos[0]},
                        }
                        if self._post_with_auth(
                            app_id_clean,
                            secret_clean,
                            msg_endpoint,
                            json_payload=combined_payload,
                            action_label="推送富媒体",
                        ) is not None:
                            return True, True
                    else:
                        text_sent_ok = False
                        if text:
                            text_sent_ok = (
                                self._post_with_auth(
                                    app_id_clean,
                                    secret_clean,
                                    msg_endpoint,
                                    json_payload={"content": text, "msg_type": 0},
                                    action_label="推送文本",
                                )
                                is not None
                            )
                        media_sent_count = 0
                        for info in file_infos:
                            media_payload: dict[str, Any] = {
                                "msg_type": 7,
                                "media": {"file_info": info},
                            }
                            if self._post_with_auth(
                                app_id_clean,
                                secret_clean,
                                msg_endpoint,
                                json_payload=media_payload,
                                action_label="推送富媒体",
                            ) is not None:
                                media_sent_count += 1
                        if media_sent_count > 0:
                            return True, True
                        if text_sent_ok:
                            note_only = _append_local_image_fallback_note("", len(valid_images))
                            if note_only:
                                self._post_with_auth(
                                    app_id_clean,
                                    secret_clean,
                                    msg_endpoint,
                                    json_payload={"content": note_only, "msg_type": 0},
                                    action_label="推送降级提示",
                                )
                            return True, False

            fallback_text = _append_local_image_fallback_note(text, len(valid_images))
            if not fallback_text:
                return False, False
            ok = (
                self._post_with_auth(
                    app_id_clean,
                    secret_clean,
                    msg_endpoint,
                    json_payload={"content": fallback_text, "msg_type": 0},
                    action_label="推送",
                )
                is not None
            )
            return ok, False

        # Channel mode (QQ_TARGET_CHANNEL)
        channel_endpoint = f"{api_base}/channels/{target}/messages"
        if jpeg_list:
            media_sent_count = 0
            text_sent = False
            for idx, jpeg_bytes in enumerate(jpeg_list, start=1):
                data_payload = {"content": text} if (text and not text_sent) else None
                files_payload = {"file_image": (f"fault_{idx}.jpg", jpeg_bytes, "image/jpeg")}
                if self._post_with_auth(
                    app_id_clean,
                    secret_clean,
                    channel_endpoint,
                    data=data_payload,
                    files=files_payload,
                    action_label="推送频道图片",
                ) is not None:
                    media_sent_count += 1
                    if data_payload is not None:
                        text_sent = True
            if media_sent_count > 0:
                return True, True

        fallback_text = _append_local_image_fallback_note(text, len(valid_images))
        if not fallback_text:
            return False, False
        ok = (
            self._post_with_auth(
                app_id_clean,
                secret_clean,
                channel_endpoint,
                json_payload={"content": fallback_text},
                action_label="推送",
            )
            is not None
        )
        return ok, False

    def send(
        self,
        app_id: str,
        client_secret: str,
        target_type: str,
        target_id: str,
        title: str | None,
        message: str | None,
        images: list[Any] | None = None,
        *,
        sandbox: bool = False,
    ) -> bool:
        sent_ok, _ = self.send_with_status(
            app_id,
            client_secret,
            target_type,
            target_id,
            title,
            message,
            images,
            sandbox=sandbox,
        )
        return sent_ok


class WechatIlinkSender:
    """WeChat iLink Bot HTTP sender with strict weixin.qq.com HTTPS validation."""

    CDN_UPLOAD_BASE = "https://novac2c.cdn.weixin.qq.com/c2c/upload"

    def __init__(self, http_post: Callable[..., Any] = requests.post, timeout: float = 15.0):
        self._post = http_post
        self._timeout = timeout

    def _post_sendmessage(
        self,
        validated_base: str,
        token_clean: str,
        user_clean: str,
        ctx_clean: str,
        item_list: list[dict[str, Any]],
    ) -> tuple[bool, str]:
        payload = {
            "base_info": {"channel_version": "2.0.0"},
            "msg": {
                "to_user_id": user_clean,
                "context_token": ctx_clean,
                "client_id": str(uuid.uuid4()),
                "message_type": 2,
                "message_state": 2,
                "item_list": item_list,
            },
        }
        endpoint = f"{validated_base}/ilink/bot/sendmessage"
        try:
            response = self._post(
                endpoint,
                json=payload,
                headers=build_ilink_headers(token_clean),
                timeout=self._timeout,
            )
            status_code = getattr(response, "status_code", 0)
            if not 200 <= status_code < 300:
                logger.warning(f"微信 iLink 推送失败 (HTTP {status_code or 'unknown'})")
                return False, f"微信 iLink 推送失败 (HTTP {status_code or 'unknown'})"

            raw_text = getattr(response, "text", None)
            if isinstance(raw_text, str) and not raw_text.strip():
                return True, "发送成功"

            data = response.json()
            if isinstance(data, dict):
                ret = data.get("ret", data.get("errcode", 0))
                if ret not in (0, None):
                    if ret == -14:
                        msg = "微信会话令牌已过期 (errcode=-14)，请在微信给机器人发送任意消息并点击刷新微信会话"
                        logger.warning("微信 iLink 推送失败 (errcode=-14，会话令牌已过期)")
                        return False, msg
                    logger.warning(f"微信 iLink 推送被拒绝 (ret={ret})")
                    return False, f"微信 iLink 推送失败 (ret={ret})"
            return True, "发送成功"
        except Exception as exc:
            logger.warning(f"微信 iLink 推送异常 ({type(exc).__name__})")
            return False, f"微信 iLink 推送异常 ({type(exc).__name__})"

    def _upload_ilink_image(
        self,
        validated_base: str,
        token_clean: str,
        user_clean: str,
        jpeg_bytes: bytes,
    ) -> tuple[dict[str, Any] | None, str | None]:
        try:
            aes_key_raw = secrets.token_bytes(16)
            aes_key_hex = aes_key_raw.hex()
            filekey = secrets.token_hex(16)
            rawfilemd5 = hashlib.md5(jpeg_bytes).hexdigest()
            ciphertext = _encrypt_ilink_aes_ecb(jpeg_bytes, aes_key_raw)
        except Exception as exc:
            logger.warning(f"微信 iLink 图片加密异常 ({type(exc).__name__})")
            return None, f"微信 iLink 图片加密异常 ({type(exc).__name__})"

        upload_req = {
            "filekey": filekey,
            "media_type": 1,
            "to_user_id": user_clean,
            "rawsize": len(jpeg_bytes),
            "rawfilemd5": rawfilemd5,
            "filesize": len(ciphertext),
            "no_need_thumb": True,
            "aeskey": aes_key_hex,
            "base_info": {"channel_version": "2.0.0"},
        }
        getupload_endpoint = f"{validated_base}/ilink/bot/getuploadurl"
        try:
            resp = self._post(
                getupload_endpoint,
                json=upload_req,
                headers=build_ilink_headers(token_clean),
                timeout=self._timeout,
            )
            status_code = getattr(resp, "status_code", 0)
            if not 200 <= status_code < 300:
                logger.warning(f"微信 iLink 获取上传地址失败 (HTTP {status_code or 'unknown'})")
                return None, f"微信 iLink 获取上传地址失败 (HTTP {status_code or 'unknown'})"
            data = resp.json()
            if not isinstance(data, dict):
                logger.warning("微信 iLink getuploadurl 响应格式异常")
                return None, "微信 iLink 上传地址响应格式异常"
            ret = data.get("ret", data.get("errcode", 0))
            if ret not in (0, None):
                if ret == -14:
                    msg = "微信会话令牌已过期 (errcode=-14)，请在微信给机器人发送任意消息并点击刷新微信会话"
                    logger.warning("微信 iLink 获取上传地址失败 (errcode=-14，会话令牌已过期)")
                    return None, msg
                logger.warning(f"微信 iLink 获取上传地址被拒绝 (ret={ret})")
                return None, f"微信 iLink 获取上传地址失败 (ret={ret})"
        except Exception as exc:
            logger.warning(f"微信 iLink 获取上传地址异常 ({type(exc).__name__})")
            return None, f"微信 iLink 获取上传地址异常 ({type(exc).__name__})"

        raw_full_url = str(data.get("upload_full_url") or "").strip()
        if raw_full_url:
            try:
                cdn_url = _validate_ilink_upload_url(raw_full_url)
            except ValueError as err:
                logger.warning(f"微信 iLink 上传地址校验失败: {err}")
                return None, str(err)
        else:
            upload_param = str(data.get("upload_param") or "").strip()
            if not upload_param:
                logger.warning("微信 iLink getuploadurl 响应缺少上传参数")
                return None, "微信 iLink 上传参数缺失"
            cdn_url = (
                f"{self.CDN_UPLOAD_BASE}"
                f"?encrypted_query_param={urllib.parse.quote(upload_param, safe='')}"
                f"&filekey={urllib.parse.quote(filekey, safe='')}"
            )

        try:
            cdn_resp = self._post(
                cdn_url,
                data=ciphertext,
                headers={"Content-Type": "application/octet-stream"},
                timeout=self._timeout,
            )
            cdn_status = getattr(cdn_resp, "status_code", 0)
            if not 200 <= cdn_status < 300:
                logger.warning(f"微信 iLink CDN 图片上传失败 (HTTP {cdn_status or 'unknown'})")
                return None, f"微信 iLink CDN 上传失败 (HTTP {cdn_status or 'unknown'})"

            encrypt_query_param = ""
            resp_headers = getattr(cdn_resp, "headers", None)
            if isinstance(resp_headers, dict) or hasattr(resp_headers, "items"):
                for hdr_key, hdr_val in resp_headers.items():
                    if str(hdr_key).lower() == "x-encrypted-param" and str(hdr_val or "").strip():
                        encrypt_query_param = str(hdr_val).strip()
                        break
            if not encrypt_query_param:
                try:
                    cdn_data = cdn_resp.json()
                    if isinstance(cdn_data, dict):
                        encrypt_query_param = str(cdn_data.get("encrypt_query_param") or "").strip()
                except Exception:
                    pass
            if not encrypt_query_param:
                logger.warning("微信 iLink CDN 上传响应缺少加密查询参数")
                return None, "微信 iLink CDN 响应缺少加密参数"
        except Exception as exc:
            logger.warning(f"微信 iLink CDN 上传异常 ({type(exc).__name__})")
            return None, f"微信 iLink CDN 上传异常 ({type(exc).__name__})"

        aes_key_b64 = base64.b64encode(aes_key_hex.encode("ascii")).decode("ascii")
        return {
            "encrypt_query_param": encrypt_query_param,
            "aes_key_b64": aes_key_b64,
            "mid_size": len(ciphertext),
        }, None

    def send_with_detail(
        self,
        base_url: str,
        bot_token: str,
        to_user_id: str,
        context_token: str,
        title: str | None,
        message: str | None,
        images: list[Any] | None = None,
    ) -> tuple[bool, str, bool]:
        try:
            validated_base = validate_ilink_base_url(base_url)
        except ValueError as err:
            logger.warning(f"微信 iLink 服务地址校验失败: {err}")
            return False, str(err), False

        token_clean = unprotect_secret(bot_token)
        user_clean = str(to_user_id or "").strip()
        ctx_clean = unprotect_secret(context_token)
        if not token_clean:
            logger.warning("微信 iLink 通知已启用但缺少 Bot Token")
            return False, "缺少微信 iLink Bot Token，请先扫码绑定", False
        if not user_clean or not ctx_clean:
            logger.warning("微信 iLink 通知已启用但尚未完成会话认领")
            return False, "尚未完成微信会话认领，请用微信给机器人发送任意消息并刷新会话", False

        valid_images = [img for img in (images or []) if img is not None]
        jpeg_list: list[bytes] = []
        for img in valid_images:
            raw = encode_frame_jpeg_bytes(img)
            if raw:
                jpeg_list.append(raw)

        base_text = _format_text(title, message)
        if not base_text and not valid_images:
            return False, "通知内容为空", False

        if jpeg_list:
            uploaded_items: list[dict[str, Any]] = []
            upload_expired_reason: str | None = None
            for jpeg_bytes in jpeg_list:
                media_info, err_reason = self._upload_ilink_image(
                    validated_base,
                    token_clean,
                    user_clean,
                    jpeg_bytes,
                )
                if media_info is not None:
                    uploaded_items.append(media_info)
                elif err_reason and "-14" in err_reason:
                    upload_expired_reason = err_reason
                    break

            if uploaded_items:
                text_sent_ok = False
                text_reason = ""
                if base_text:
                    text_sent_ok, text_reason = self._post_sendmessage(
                        validated_base,
                        token_clean,
                        user_clean,
                        ctx_clean,
                        [{"type": 1, "text_item": {"text": base_text}}],
                    )
                    if not text_sent_ok and "-14" in text_reason:
                        return False, text_reason, False

                images_sent_count = 0
                last_img_reason = ""
                for media in uploaded_items:
                    img_ok, img_reason = self._post_sendmessage(
                        validated_base,
                        token_clean,
                        user_clean,
                        ctx_clean,
                        [
                            {
                                "type": 2,
                                "image_item": {
                                    "media": {
                                        "encrypt_query_param": media["encrypt_query_param"],
                                        "aes_key": media["aes_key_b64"],
                                        "encrypt_type": 1,
                                    },
                                    "mid_size": media["mid_size"],
                                },
                            }
                        ],
                    )
                    if img_ok:
                        images_sent_count += 1
                    else:
                        last_img_reason = img_reason
                        if "-14" in img_reason:
                            break

                if images_sent_count > 0:
                    return True, "发送成功", True

                if "-14" in last_img_reason:
                    return False, last_img_reason, False

                if text_sent_ok:
                    note_only = _append_local_image_fallback_note("", len(valid_images))
                    if note_only:
                        note_ok, note_reason = self._post_sendmessage(
                            validated_base,
                            token_clean,
                            user_clean,
                            ctx_clean,
                            [{"type": 1, "text_item": {"text": note_only}}],
                        )
                        if not note_ok and "-14" in note_reason:
                            return False, note_reason, False
                    return True, "发送成功", False

            if upload_expired_reason:
                return False, upload_expired_reason, False

        fallback_text = _append_local_image_fallback_note(base_text, len(valid_images))
        if not fallback_text:
            return False, "通知内容为空", False
        ok, reason = self._post_sendmessage(
            validated_base,
            token_clean,
            user_clean,
            ctx_clean,
            [{"type": 1, "text_item": {"text": fallback_text}}],
        )
        return ok, reason, False

    def send_with_reason(
        self,
        base_url: str,
        bot_token: str,
        to_user_id: str,
        context_token: str,
        title: str | None,
        message: str | None,
        images: list[Any] | None = None,
    ) -> tuple[bool, str]:
        ok, reason, _ = self.send_with_detail(
            base_url,
            bot_token,
            to_user_id,
            context_token,
            title,
            message,
            images,
        )
        return ok, reason

    def send(
        self,
        base_url: str,
        bot_token: str,
        to_user_id: str,
        context_token: str,
        title: str | None,
        message: str | None,
        images: list[Any] | None = None,
    ) -> bool:
        ok, _, _ = self.send_with_detail(
            base_url,
            bot_token,
            to_user_id,
            context_token,
            title,
            message,
            images,
        )
        return ok


class WebhookSender:
    """Generic JSON Webhook sender for custom QQ bot bridges or relays."""

    def __init__(self, http_post: Callable[..., Any] = requests.post, timeout: float = 15.0):
        self._post = http_post
        self._timeout = timeout

    def send_with_status(
        self,
        url: str,
        token: str,
        title: str | None,
        message: str | None,
        error: bool = False,
        images: list[Any] | None = None,
    ) -> tuple[bool, bool]:
        endpoint = str(url or "").strip()
        if not endpoint:
            logger.warning("自定义 Webhook 通知已启用但地址为空")
            return False, False

        headers: dict[str, str] = {}
        secret = unprotect_secret(token)
        if secret:
            headers["Authorization"] = f"Bearer {secret}"

        encoded_images = [b64 for frame in (images or []) if (b64 := encode_frame_jpeg_base64(frame))]
        title_str = str(title or "")
        message_str = str(message or "")
        if not title_str.strip() and not message_str.strip() and not encoded_images:
            return False, False
        payload = {
            "app": "ok-nsh",
            "title": title_str,
            "message": message_str,
            "error": bool(error),
            "images_base64": encoded_images,
        }
        try:
            response = self._post(endpoint, json=payload, headers=headers, timeout=self._timeout)
            status_code = getattr(response, "status_code", 0)
            if not 200 <= status_code < 300:
                logger.warning(f"Webhook 推送失败 (HTTP {status_code or 'unknown'})")
                return False, False
            return True, bool(encoded_images)
        except Exception as exc:
            logger.warning(f"Webhook 推送异常 ({type(exc).__name__})")
            return False, False

    def send(
        self,
        url: str,
        token: str,
        title: str | None,
        message: str | None,
        error: bool = False,
        images: list[Any] | None = None,
    ) -> bool:
        sent_ok, _ = self.send_with_status(
            url,
            token,
            title,
            message,
            error=error,
            images=images,
        )
        return sent_ok


class QQExtNotificationBridge:
    """Non-invasive subscriber on ok-script's communicate.notification bus."""

    def __init__(
        self,
        config_getter: Callable[[], dict[str, Any] | None],
        exit_event: threading.Event | None = None,
        *,
        http_post: Callable[..., Any] = requests.post,
        min_interval: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        notification_screenshot_dir_getter: Callable[[], Path | None] | None = None,
        cleanup_wait_timeout: float = 1.5,
        cleanup_poll_interval: float = 0.15,
    ):
        self._config_getter = config_getter
        self._exit_event = exit_event
        self._clock = clock
        self._min_interval = max(0.0, float(min_interval))
        self._notification_dir_getter = (
            notification_screenshot_dir_getter
            if notification_screenshot_dir_getter is not None
            else _default_notification_screenshot_dir
        )
        self._cleanup_wait_timeout = max(0.0, float(cleanup_wait_timeout))
        self._cleanup_poll_interval = max(0.01, float(cleanup_poll_interval))
        self._lock = threading.RLock()
        self._idle_cond = threading.Condition(self._lock)
        self._pending = 0
        self._stop_event = threading.Event()
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=32)
        self._onebot = OneBotV11Sender(http_post=http_post)
        self._qq_oauth = QQOfficialOAuthSender(http_post=http_post, clock=clock)
        self._wechat_ilink = WechatIlinkSender(http_post=http_post)
        self._webhook = WebhookSender(http_post=http_post)
        self._last_sent_at: float | None = None
        self._connected_bus = None
        if exit_event is not None and hasattr(exit_event, "bind_stop"):
            try:
                exit_event.bind_stop(self)
            except Exception as error:
                logger.warning(f"QQ 扩展通知绑定退出事件失败 ({type(error).__name__})")
        self._worker = threading.Thread(
            target=self._loop,
            name="ok-nsh-qq-notifier",
            daemon=True,
        )
        self._worker.start()

    def attach(self, bus: Any) -> None:
        with self._lock:
            if self._connected_bus is not None or self._stop_event.is_set():
                return
            bus.notification.connect(self.on_notification)
            self._connected_bus = bus

    def _disconnect_bus(self) -> None:
        with self._lock:
            bus = self._connected_bus
            self._connected_bus = None
        if bus is not None:
            try:
                bus.notification.disconnect(self.on_notification)
            except Exception:
                pass

    def stop(self, timeout: float = 2.0) -> None:
        self._disconnect_bus()
        if self._exit_event is not None and hasattr(self._exit_event, "unbind_stop"):
            try:
                self._exit_event.unbind_stop(self)
            except Exception:
                pass
        with self._lock:
            self._stop_event.set()
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    if self._pending > 0:
                        self._pending -= 1
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(None)
                except queue.Full:
                    pass
        if self._worker.is_alive() and self._worker is not threading.current_thread():
            self._worker.join(timeout=timeout)

    def wait_until_idle(self, timeout: float = 3.0) -> bool:
        """Wait until all queued notifications have been dispatched or stopped."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._idle_cond:
            while self._pending > 0 and self._worker.is_alive():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._idle_cond.wait(timeout=remaining)
            return self._pending == 0

    def _current_config(self) -> dict[str, Any]:
        try:
            cfg = self._config_getter()
            return dict(cfg) if isinstance(cfg, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _is_manual_stop(message: Any, error: bool, tray: bool, params: Any) -> bool:
        if isinstance(params, dict) and params.get(MANUAL_STOP_KEY):
            return True
        # TaskExecutor emits ('Stopped', task.name, False, False, None, None, None) on manual stop.
        if not error and not tray and str(message or "").strip().lower() == "stopped":
            return True
        return False

    def on_notification(
        self,
        message: Any,
        title: Any = None,
        error: bool = False,
        tray: bool = False,
        show_tab: Any = None,
        params: Any = None,
        images: Any = None,
    ) -> None:
        try:
            if self._stop_event.is_set() or (self._exit_event is not None and self._exit_event.is_set()):
                return
            cfg = self._current_config()
            if not cfg.get(KEY_ENABLED, False):
                return
            if cfg.get(KEY_IGNORE_MANUAL_STOP, True) and self._is_manual_stop(message, error, tray, params):
                return

            formatted_message = str(message or "")
            if isinstance(params, dict):
                try:
                    formatted_message = formatted_message.format(**params)
                except Exception:
                    pass

            frame_list: list[Any] = []
            if cfg.get(KEY_ATTACH_SCREENSHOT, True) and images is not None:
                raw_images = images if isinstance(images, (list, tuple)) else [images]
                for img in raw_images:
                    if img is None:
                        continue
                    frame_list.append(img.copy() if isinstance(img, np.ndarray) else img)

            item = {
                "config": cfg,
                "title": str(title or "ok-nsh"),
                "message": formatted_message,
                "error": bool(error),
                "images": frame_list,
                "queued_at": time.time(),
                "image_count": len(frame_list),
            }
            with self._lock:
                if self._stop_event.is_set():
                    return
                try:
                    self._queue.put_nowait(item)
                    self._pending += 1
                except queue.Full:
                    try:
                        dropped = self._queue.get_nowait()
                        if dropped is not None and self._pending > 0:
                            self._pending -= 1
                    except queue.Empty:
                        pass
                    try:
                        self._queue.put_nowait(item)
                        self._pending += 1
                    except queue.Full:
                        pass
        except Exception as exc:
            logger.warning(f"QQ 扩展通知入队异常 ({type(exc).__name__})")

    @staticmethod
    def _notification_file_stem(filename: str) -> str | None:
        if fnmatch.fnmatch(filename, "*_notification_*_original.png"):
            return filename[: -len("_original.png")]
        if fnmatch.fnmatch(filename, "*_notification_*_boxed.png"):
            return filename[: -len("_boxed.png")]
        return None

    def _cleanup_notification_screenshots(self, *, queued_at: float, expected_count: int) -> int:
        if expected_count <= 0:
            return 0
        try:
            target_dir = self._notification_dir_getter()
        except Exception as exc:
            logger.warning(f"解析通知截图目录失败 ({type(exc).__name__})")
            return 0
        if target_dir is None:
            return 0

        dir_path = Path(target_dir)
        deleted_stems: set[str] = set()
        deleted_files = 0
        cutoff_mtime = queued_at - 2.0
        deadline = time.monotonic() + self._cleanup_wait_timeout

        is_junction_fn = getattr(os.path, "isjunction", None)

        while True:
            if dir_path.exists():
                is_dir_link = dir_path.is_symlink() or (
                    callable(is_junction_fn) and bool(is_junction_fn(dir_path))
                )
                if is_dir_link or not dir_path.is_dir():
                    logger.warning("通知截图清理目录无效或为符号链接，已跳过清理")
                    return deleted_files
                try:
                    resolved_dir = dir_path.resolve()
                    entries = list(dir_path.iterdir())
                except Exception as exc:
                    logger.warning(f"扫描通知截图目录失败 ({type(exc).__name__})")
                    return deleted_files

                candidates: list[tuple[float, str, Path, str]] = []
                for path in entries:
                    stem = self._notification_file_stem(path.name)
                    if stem is None:
                        continue
                    try:
                        if path.is_symlink() or not path.is_file():
                            continue
                        if path.resolve().parent != resolved_dir:
                            continue
                        stat_result = path.stat()
                        if stat_result.st_mtime < cutoff_mtime:
                            continue
                        candidates.append((stat_result.st_mtime, path.name, path, stem))
                    except FileNotFoundError:
                        continue
                    except Exception as exc:
                        logger.warning(f"读取本地通知截图属性失败 ({type(exc).__name__})")

                candidates.sort(key=lambda item: (item[0], item[1]))
                for _, _, path, stem in candidates:
                    if stem not in deleted_stems and len(deleted_stems) >= expected_count:
                        continue
                    try:
                        path.unlink()
                        deleted_files += 1
                        deleted_stems.add(stem)
                    except FileNotFoundError:
                        continue
                    except Exception as exc:
                        logger.warning(f"删除本地通知截图失败 ({type(exc).__name__})")

            if len(deleted_stems) >= expected_count:
                break
            if self._stop_event.is_set() or (self._exit_event is not None and self._exit_event.is_set()):
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if self._stop_event.wait(min(self._cleanup_poll_interval, remaining)):
                break

        return deleted_files

    def dispatch_now(self, item: dict[str, Any]) -> bool:
        cfg = item["config"]
        mode = str(cfg.get(KEY_MODE, MODE_ONEBOT))
        title = item["title"]
        message = item["message"]
        images = item.get("images") or []
        sent_ok = False
        images_pushed = False
        if mode == MODE_ONEBOT:
            sent_ok, images_pushed = self._onebot.send_with_status(
                cfg.get(KEY_ONEBOT_URL, ""),
                unprotect_secret(cfg.get(KEY_ONEBOT_TOKEN, "")),
                cfg.get(KEY_ONEBOT_TARGET_TYPE, ""),
                cfg.get(KEY_ONEBOT_TARGET_ID, ""),
                title,
                message,
                images,
            )
        elif mode == MODE_QQ_OAUTH:
            sent_ok, images_pushed = self._qq_oauth.send_with_status(
                cfg.get(KEY_QQ_APP_ID, ""),
                unprotect_secret(cfg.get(KEY_QQ_CLIENT_SECRET, "")),
                cfg.get(KEY_QQ_TARGET_TYPE, ""),
                cfg.get(KEY_QQ_TARGET_ID, ""),
                title,
                message,
                images,
                sandbox=bool(cfg.get(KEY_QQ_SANDBOX, False)),
            )
        elif mode == MODE_WECHAT_ILINK:
            sent_ok, _, images_pushed = self._wechat_ilink.send_with_detail(
                cfg.get(KEY_WECHAT_BASE_URL, ILINK_DEFAULT_BASE_URL),
                unprotect_secret(cfg.get(KEY_WECHAT_BOT_TOKEN, "")),
                cfg.get(KEY_WECHAT_USER_ID, ""),
                unprotect_secret(cfg.get(KEY_WECHAT_CONTEXT_TOKEN, "")),
                title,
                message,
                images,
            )
        elif mode == MODE_WEBHOOK:
            sent_ok, images_pushed = self._webhook.send_with_status(
                cfg.get(KEY_WEBHOOK_URL, ""),
                unprotect_secret(cfg.get(KEY_WEBHOOK_TOKEN, "")),
                title,
                message,
                error=bool(item.get("error", False)),
                images=images,
            )
        else:
            logger.warning(f"未知的 QQ 扩展通知模式: {mode}")
            return False

        image_count = int(item.get("image_count") or 0)
        queued_at = item.get("queued_at")
        if (
            sent_ok
            and images_pushed
            and cfg.get(KEY_DELETE_LOCAL_AFTER_PUSH, True)
            and image_count > 0
            and isinstance(queued_at, (int, float))
        ):
            self._cleanup_notification_screenshots(
                queued_at=float(queued_at),
                expected_count=image_count,
            )
        return sent_ok

    def _wait_interval(self, wait_sec: float) -> bool:
        """Sleep up to wait_sec; return True if interrupted by stop/exit."""
        remaining = wait_sec
        while remaining > 0:
            if self._stop_event.is_set() or (self._exit_event is not None and self._exit_event.is_set()):
                return True
            step = min(0.2, remaining)
            if self._stop_event.wait(step):
                return True
            remaining -= step
        return self._stop_event.is_set() or (self._exit_event is not None and self._exit_event.is_set())

    def _loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                if self._exit_event is not None and self._exit_event.is_set():
                    break
                try:
                    item = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:
                    break
                try:
                    if self._last_sent_at is not None and self._min_interval > 0:
                        wait_sec = self._min_interval - (self._clock() - self._last_sent_at)
                        if wait_sec > 0 and self._wait_interval(wait_sec):
                            break
                    self.dispatch_now(item)
                except Exception as error:
                    logger.warning(f"QQ 扩展通知线程异常 ({type(error).__name__})")
                finally:
                    self._last_sent_at = self._clock()
                    with self._idle_cond:
                        if self._pending > 0:
                            self._pending -= 1
                        if self._pending == 0:
                            self._idle_cond.notify_all()
        finally:
            self._disconnect_bus()
            with self._idle_cond:
                self._pending = 0
                self._idle_cond.notify_all()


def apply_qq_bind_result(
    config_dict: Any,
    creds: dict[str, Any],
    *,
    enable: bool = True,
    sandbox: bool | None = None,
) -> dict[str, Any]:
    """Write QQ Bot scan/claim credentials into config_dict (supports ok.Config auto-save).

    Returns a non-sensitive summary dict safe for UI display or logging.
    """
    if config_dict is None or not isinstance(creds, dict):
        raise ValueError("配置对象或 QQ 绑定凭据无效")

    app_id = str(creds.get("app_id") or "").strip()
    app_secret = str(creds.get("app_secret") or creds.get("client_secret") or "").strip()
    target_type = str(creds.get("target_type") or "").strip()
    target_id = str(creds.get("target_id") or "").strip()

    if not target_id:
        group_openid = str(creds.get("group_openid") or "").strip()
        user_openid = str(creds.get("user_openid") or "").strip()
        if group_openid:
            target_id = group_openid
            if not target_type:
                target_type = QQ_TARGET_GROUP
        elif user_openid:
            target_id = user_openid
            if not target_type:
                target_type = QQ_TARGET_USER

    if app_id:
        config_dict[KEY_QQ_APP_ID] = app_id
    if app_secret:
        config_dict[KEY_QQ_CLIENT_SECRET] = protect_secret(app_secret)
    if target_type in (QQ_TARGET_CHANNEL, QQ_TARGET_GROUP, QQ_TARGET_USER):
        config_dict[KEY_QQ_TARGET_TYPE] = target_type
    if target_id:
        config_dict[KEY_QQ_TARGET_ID] = target_id

    effective_sandbox = sandbox if sandbox is not None else creds.get("sandbox")
    if effective_sandbox is not None:
        config_dict[KEY_QQ_SANDBOX] = bool(effective_sandbox)

    config_dict[KEY_MODE] = MODE_QQ_OAUTH
    if enable:
        config_dict[KEY_ENABLED] = True

    final_target_id = str(config_dict.get(KEY_QQ_TARGET_ID) or "")
    return {
        "mode": MODE_QQ_OAUTH,
        "app_id": str(config_dict.get(KEY_QQ_APP_ID) or ""),
        "target_type": str(config_dict.get(KEY_QQ_TARGET_TYPE) or ""),
        "target_id_masked": mask_secret(final_target_id),
        "has_secret": has_secret_value(config_dict.get(KEY_QQ_CLIENT_SECRET)),
    }


def apply_wechat_bind_result(
    config_dict: Any,
    creds: dict[str, Any],
    *,
    enable: bool = True,
) -> dict[str, Any]:
    """Write WeChat iLink scan/session credentials into config_dict (supports ok.Config auto-save).

    Returns a non-sensitive summary dict safe for UI display or logging.
    """
    if config_dict is None or not isinstance(creds, dict):
        raise ValueError("配置对象或微信绑定凭据无效")

    raw_base_url = str(creds.get("base_url") or creds.get("baseurl") or "").strip()
    validated_base = validate_ilink_base_url(raw_base_url or config_dict.get(KEY_WECHAT_BASE_URL))
    bot_token = str(creds.get("bot_token") or "").strip()
    user_id = str(
        creds.get("to_user_id")
        or creds.get("from_user_id")
        or creds.get("user_id")
        or ""
    ).strip()
    context_token = str(creds.get("context_token") or "").strip()

    config_dict[KEY_WECHAT_BASE_URL] = validated_base
    if bot_token:
        config_dict[KEY_WECHAT_BOT_TOKEN] = protect_secret(bot_token)
    if user_id:
        config_dict[KEY_WECHAT_USER_ID] = user_id
    if context_token:
        config_dict[KEY_WECHAT_CONTEXT_TOKEN] = protect_secret(context_token)

    config_dict[KEY_MODE] = MODE_WECHAT_ILINK
    if enable:
        config_dict[KEY_ENABLED] = True

    final_user_id = str(config_dict.get(KEY_WECHAT_USER_ID) or "")
    return {
        "mode": MODE_WECHAT_ILINK,
        "base_url": validated_base,
        "user_id_masked": mask_secret(final_user_id),
        "has_bot_token": has_secret_value(config_dict.get(KEY_WECHAT_BOT_TOKEN)),
        "has_context_token": has_secret_value(config_dict.get(KEY_WECHAT_CONTEXT_TOKEN)),
    }


def send_test_notification(
    config_dict: dict[str, Any] | None,
    *,
    mode: str | None = None,
    http_post: Callable[..., Any] = requests.post,
    timeout: float = 15.0,
) -> tuple[bool, str]:
    """Send a synchronous test notification for the active or specified channel mode."""
    cfg = dict(config_dict) if isinstance(config_dict, dict) else {}
    target_mode = str(mode or cfg.get(KEY_MODE) or MODE_ONEBOT).strip()
    title = "ok-nsh 测试通知"
    body = "这是一条来自 ok-nsh 的测试通知，当前推送通道配置正常。"

    if target_mode == MODE_WECHAT_ILINK:
        sender = WechatIlinkSender(http_post=http_post, timeout=timeout)
        ok, reason = sender.send_with_reason(
            cfg.get(KEY_WECHAT_BASE_URL, ILINK_DEFAULT_BASE_URL),
            unprotect_secret(cfg.get(KEY_WECHAT_BOT_TOKEN, "")),
            cfg.get(KEY_WECHAT_USER_ID, ""),
            unprotect_secret(cfg.get(KEY_WECHAT_CONTEXT_TOKEN, "")),
            title,
            body,
        )
        return (True, "微信测试通知发送成功") if ok else (False, reason)

    if target_mode == MODE_QQ_OAUTH:
        app_id = str(cfg.get(KEY_QQ_APP_ID) or "").strip()
        secret = unprotect_secret(cfg.get(KEY_QQ_CLIENT_SECRET, ""))
        target_id = str(cfg.get(KEY_QQ_TARGET_ID) or "").strip()
        if not app_id or not secret:
            return False, "缺少 QQ Bot AppID 或 ClientSecret，请先扫码绑定"
        if not target_id:
            return False, "缺少 QQ 接收目标 ID，请先完成 OpenID 认领或填写目标 ID"
        sender = QQOfficialOAuthSender(http_post=http_post, timeout=timeout)
        ok = sender.send(
            app_id,
            secret,
            cfg.get(KEY_QQ_TARGET_TYPE, QQ_TARGET_USER),
            target_id,
            title,
            body,
            sandbox=bool(cfg.get(KEY_QQ_SANDBOX, False)),
        )
        return (True, "QQ 测试通知发送成功") if ok else (False, "QQ 测试通知发送失败，请检查凭据与目标 ID")

    if target_mode == MODE_ONEBOT:
        url = str(cfg.get(KEY_ONEBOT_URL) or "").strip()
        target_id = str(cfg.get(KEY_ONEBOT_TARGET_ID) or "").strip()
        if not url or not target_id:
            return False, "OneBot API 地址或目标号码为空"
        sender = OneBotV11Sender(http_post=http_post, timeout=timeout)
        ok = sender.send(
            url,
            unprotect_secret(cfg.get(KEY_ONEBOT_TOKEN, "")),
            cfg.get(KEY_ONEBOT_TARGET_TYPE, ""),
            target_id,
            title,
            body,
        )
        return (True, "OneBot 测试通知发送成功") if ok else (False, "OneBot 测试通知发送失败")

    if target_mode == MODE_WEBHOOK:
        url = str(cfg.get(KEY_WEBHOOK_URL) or "").strip()
        if not url:
            return False, "Webhook 地址为空"
        sender = WebhookSender(http_post=http_post, timeout=timeout)
        ok = sender.send(url, unprotect_secret(cfg.get(KEY_WEBHOOK_TOKEN, "")), title, body)
        return (True, "Webhook 测试通知发送成功") if ok else (False, "Webhook 测试通知发送失败")

    return False, f"不支持的通知协议: {target_mode}"


def get_qq_ext_config() -> dict[str, Any] | None:
    """Read current QQ Bot extension config from ok.og.app.global_config if available."""
    try:
        from ok import og

        app = getattr(og, "app", None)
        gc = getattr(app, "global_config", None)
        if gc is None:
            return None
        return gc.get_config(QQ_BOT_EXT_OPTION_NAME)
    except Exception:
        return None
