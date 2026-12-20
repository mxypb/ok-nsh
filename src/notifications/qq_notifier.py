"""Extended QQ & WeChat Bot senders (OneBot v11, QQ Official OAuth2, WeChat iLink, Webhook) and event bridge."""
from __future__ import annotations

import base64
import io
import queue
import random
import threading
import time
import urllib.parse
import uuid
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image
import requests

from ok.util.logger import Logger

from .options import (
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

    parsed = urllib.parse.urlparse(text)
    if parsed.scheme.lower() != allowed_scheme:
        raise ValueError(f"{field_label}仅允许 {allowed_scheme}:// 协议")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{field_label}不允许包含认证凭据")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError(f"{field_label}缺少有效主机名")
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


def encode_frame_jpeg_base64(frame: Any, *, max_side: int = 1280, quality: int = 80) -> str | None:
    """Convert an OpenCV BGR/BGRA/gray ndarray frame into a compact JPEG base64 string."""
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
        return base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception as error:
        logger.warning(f"通知截图编码失败 ({type(error).__name__})")
        return None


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
        url_root = str(base_url or "").strip().rstrip("/")
        target = str(target_id or "").strip()
        if not url_root or not target:
            logger.warning("OneBot v11 通知已启用但 API 地址或目标号码为空")
            return False

        is_group = str(target_type or "").strip() == ONEBOT_GROUP
        endpoint = f"{url_root}/send_group_msg" if is_group else f"{url_root}/send_private_msg"
        id_field = "group_id" if is_group else "user_id"
        parsed_target: int | str = int(target) if target.isdigit() else target

        text = _format_text(title, message)
        segments: list[dict[str, Any]] = []
        if text:
            segments.append({"type": "text", "data": {"text": text}})
        for frame in images or []:
            encoded = encode_frame_jpeg_base64(frame)
            if encoded:
                segments.append({"type": "image", "data": {"file": f"base64://{encoded}"}})
        if not segments:
            return False

        headers: dict[str, str] = {}
        token = str(access_token or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"

        payload = {id_field: parsed_target, "message": segments}
        try:
            response = self._post(endpoint, json=payload, headers=headers, timeout=self._timeout)
            status_code = getattr(response, "status_code", 0)
            if not 200 <= status_code < 300:
                logger.warning(f"OneBot v11 推送失败 (HTTP {status_code or 'unknown'})")
                return False
            data = response.json()
            if not isinstance(data, dict):
                logger.warning("OneBot v11 响应格式异常")
                return False
            status_val = str(data.get("status") or "").strip().lower()
            retcode = data.get("retcode")
            if status_val == "failed":
                logger.warning(f"OneBot v11 推送被拒绝 (retcode={retcode})")
                return False
            if status_val not in ("ok", "async") and retcode not in (None, 0):
                logger.warning(f"OneBot v11 推送被拒绝 (retcode={retcode})")
                return False
            return True
        except Exception as error:
            logger.warning(f"OneBot v11 推送异常 ({type(error).__name__})")
            return False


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
        app_id_clean = str(app_id or "").strip()
        secret_clean = str(client_secret or "").strip()
        target = str(target_id or "").strip()
        if not app_id_clean or not secret_clean or not target:
            logger.warning("QQ 开放平台通知已启用但凭据或目标 ID 不完整")
            return False

        valid_images = [img for img in (images or []) if img is not None]
        text = _format_text(title, message)
        if valid_images:
            suffix = f"[已本地留存 {len(valid_images)} 张故障截图]"
            text = f"{text}\n{suffix}" if text else suffix
        if not text:
            return False

        api_base = self.SANDBOX_BASE if sandbox else self.PROD_BASE
        mode = str(target_type or QQ_TARGET_CHANNEL).strip()
        if mode == QQ_TARGET_GROUP:
            endpoint = f"{api_base}/v2/groups/{target}/messages"
            payload: dict[str, Any] = {"content": text, "msg_type": 0}
        elif mode == QQ_TARGET_USER:
            endpoint = f"{api_base}/v2/users/{target}/messages"
            payload = {"content": text, "msg_type": 0}
        else:
            endpoint = f"{api_base}/channels/{target}/messages"
            payload = {"content": text}

        key = (app_id_clean, secret_clean)
        for attempt in range(2):
            token = self._get_access_token(app_id_clean, secret_clean)
            if not token:
                return False
            headers = {"Authorization": f"QQBot {token}"}
            try:
                response = self._post(endpoint, json=payload, headers=headers, timeout=self._timeout)
                status_code = getattr(response, "status_code", 0)
                if 200 <= status_code < 300:
                    return True
                if status_code == 401 and attempt == 0:
                    self._invalidate_token(key, token)
                    continue
                logger.warning(f"QQ 开放平台推送失败 (HTTP {status_code or 'unknown'})")
                return False
            except Exception as error:
                logger.warning(f"QQ 开放平台推送异常 ({type(error).__name__})")
                return False
        return False


class WechatIlinkSender:
    """WeChat iLink Bot HTTP sender with strict weixin.qq.com HTTPS validation."""

    def __init__(self, http_post: Callable[..., Any] = requests.post, timeout: float = 15.0):
        self._post = http_post
        self._timeout = timeout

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
        try:
            validated_base = validate_ilink_base_url(base_url)
        except ValueError as err:
            logger.warning(f"微信 iLink 服务地址校验失败: {err}")
            return False, str(err)

        token_clean = str(bot_token or "").strip()
        user_clean = str(to_user_id or "").strip()
        ctx_clean = str(context_token or "").strip()
        if not token_clean:
            logger.warning("微信 iLink 通知已启用但缺少 Bot Token")
            return False, "缺少微信 iLink Bot Token，请先扫码绑定"
        if not user_clean or not ctx_clean:
            logger.warning("微信 iLink 通知已启用但尚未完成会话认领")
            return False, "尚未完成微信会话认领，请用微信给机器人发送任意消息并刷新会话"

        valid_images = [img for img in (images or []) if img is not None]
        text = _format_text(title, message)
        if valid_images:
            suffix = f"[已本地留存 {len(valid_images)} 张故障截图]"
            text = f"{text}\n{suffix}" if text else suffix
        if not text:
            return False, "通知内容为空"

        payload = {
            "base_info": {"channel_version": "2.0.0"},
            "msg": {
                "to_user_id": user_clean,
                "context_token": ctx_clean,
                "client_id": str(uuid.uuid4()),
                "message_type": 2,
                "message_state": 2,
                "item_list": [
                    {
                        "type": 1,
                        "text_item": {"text": text},
                    }
                ],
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
        ok, _ = self.send_with_reason(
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

    def send(
        self,
        url: str,
        token: str,
        title: str | None,
        message: str | None,
        error: bool = False,
        images: list[Any] | None = None,
    ) -> bool:
        endpoint = str(url or "").strip()
        if not endpoint:
            logger.warning("自定义 Webhook 通知已启用但地址为空")
            return False

        headers: dict[str, str] = {}
        secret = str(token or "").strip()
        if secret:
            headers["Authorization"] = f"Bearer {secret}"

        encoded_images = [b64 for frame in (images or []) if (b64 := encode_frame_jpeg_base64(frame))]
        title_str = str(title or "")
        message_str = str(message or "")
        if not title_str.strip() and not message_str.strip() and not encoded_images:
            return False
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
                return False
            return True
        except Exception as exc:
            logger.warning(f"Webhook 推送异常 ({type(exc).__name__})")
            return False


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
    ):
        self._config_getter = config_getter
        self._exit_event = exit_event
        self._clock = clock
        self._min_interval = max(0.0, float(min_interval))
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

    def dispatch_now(self, item: dict[str, Any]) -> bool:
        cfg = item["config"]
        mode = str(cfg.get(KEY_MODE, MODE_ONEBOT))
        title = item["title"]
        message = item["message"]
        images = item.get("images") or []
        if mode == MODE_ONEBOT:
            return self._onebot.send(
                cfg.get(KEY_ONEBOT_URL, ""),
                cfg.get(KEY_ONEBOT_TOKEN, ""),
                cfg.get(KEY_ONEBOT_TARGET_TYPE, ""),
                cfg.get(KEY_ONEBOT_TARGET_ID, ""),
                title,
                message,
                images,
            )
        if mode == MODE_QQ_OAUTH:
            return self._qq_oauth.send(
                cfg.get(KEY_QQ_APP_ID, ""),
                cfg.get(KEY_QQ_CLIENT_SECRET, ""),
                cfg.get(KEY_QQ_TARGET_TYPE, ""),
                cfg.get(KEY_QQ_TARGET_ID, ""),
                title,
                message,
                images,
                sandbox=bool(cfg.get(KEY_QQ_SANDBOX, False)),
            )
        if mode == MODE_WECHAT_ILINK:
            return self._wechat_ilink.send(
                cfg.get(KEY_WECHAT_BASE_URL, ILINK_DEFAULT_BASE_URL),
                cfg.get(KEY_WECHAT_BOT_TOKEN, ""),
                cfg.get(KEY_WECHAT_USER_ID, ""),
                cfg.get(KEY_WECHAT_CONTEXT_TOKEN, ""),
                title,
                message,
                images,
            )
        if mode == MODE_WEBHOOK:
            return self._webhook.send(
                cfg.get(KEY_WEBHOOK_URL, ""),
                cfg.get(KEY_WEBHOOK_TOKEN, ""),
                title,
                message,
                error=bool(item.get("error", False)),
                images=images,
            )
        logger.warning(f"未知的 QQ 扩展通知模式: {mode}")
        return False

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
        config_dict[KEY_QQ_CLIENT_SECRET] = app_secret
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
        "has_secret": bool(str(config_dict.get(KEY_QQ_CLIENT_SECRET) or "").strip()),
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
        config_dict[KEY_WECHAT_BOT_TOKEN] = bot_token
    if user_id:
        config_dict[KEY_WECHAT_USER_ID] = user_id
    if context_token:
        config_dict[KEY_WECHAT_CONTEXT_TOKEN] = context_token

    config_dict[KEY_MODE] = MODE_WECHAT_ILINK
    if enable:
        config_dict[KEY_ENABLED] = True

    final_user_id = str(config_dict.get(KEY_WECHAT_USER_ID) or "")
    return {
        "mode": MODE_WECHAT_ILINK,
        "base_url": validated_base,
        "user_id_masked": mask_secret(final_user_id),
        "has_bot_token": bool(str(config_dict.get(KEY_WECHAT_BOT_TOKEN) or "").strip()),
        "has_context_token": bool(str(config_dict.get(KEY_WECHAT_CONTEXT_TOKEN) or "").strip()),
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
            cfg.get(KEY_WECHAT_BOT_TOKEN, ""),
            cfg.get(KEY_WECHAT_USER_ID, ""),
            cfg.get(KEY_WECHAT_CONTEXT_TOKEN, ""),
            title,
            body,
        )
        return (True, "微信测试通知发送成功") if ok else (False, reason)

    if target_mode == MODE_QQ_OAUTH:
        app_id = str(cfg.get(KEY_QQ_APP_ID) or "").strip()
        secret = str(cfg.get(KEY_QQ_CLIENT_SECRET) or "").strip()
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
            cfg.get(KEY_ONEBOT_TOKEN, ""),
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
        ok = sender.send(url, cfg.get(KEY_WEBHOOK_TOKEN, ""), title, body)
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
