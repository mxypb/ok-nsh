"""QQ Official Bot & WeChat iLink QR-code binding and automatic session/OpenID claiming."""
from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
import json
import os
import threading
import time
import urllib.parse
import uuid
from typing import Any, Callable

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import requests

from ok.util.logger import Logger

from .options import QQ_TARGET_GROUP, QQ_TARGET_USER
from .qq_notifier import (
    ILINK_DEFAULT_BASE_URL,
    build_ilink_headers,
    validate_ilink_base_url,
    validate_qq_gateway_url,
)
from .qr_render import decode_data_image_bytes, render_qr_png_bytes

logger = Logger.get_logger(__name__)

STATUS_IDLE = "idle"
STATUS_QR_READY = "qr_ready"
STATUS_SCANNED = "scanned"
STATUS_WAITING_CLAIM = "waiting_claim"
STATUS_BOUND = "bound"
STATUS_EXPIRED = "expired"
STATUS_ERROR = "error"


@dataclass
class QrBindState:
    """Unified state snapshot delivered to UI callbacks during QR binding and claiming."""

    status: str = STATUS_IDLE
    message: str = ""
    qr_png_bytes: bytes | None = None
    qr_url: str = ""
    credentials: dict[str, Any] | None = None
    error: str = ""


def encrypt_qqbot_secret(plaintext: str, key_b64: str, iv: bytes | None = None) -> str:
    """Encrypt QQ Bot client secret with AES-256-GCM (12-byte IV + ciphertext + 16-byte tag)."""
    try:
        key = base64.b64decode(key_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("AES-256 密钥格式无效") from exc
    if len(key) != 32:
        raise ValueError("AES-256 密钥长度必须为 32 字节")

    nonce = iv if iv is not None else os.urandom(12)
    if len(nonce) != 12:
        raise ValueError("AES-GCM IV 长度必须为 12 字节")

    ct_and_tag = AESGCM(key).encrypt(nonce, plaintext.encode("utf-8"), None)
    return base64.b64encode(nonce + ct_and_tag).decode("ascii")


def decrypt_qqbot_secret(encrypted_b64: str, key_b64: str) -> str:
    """Decrypt QQ Bot bot_encrypt_secret using AES-256-GCM (12-byte IV + ciphertext + 16-byte tag)."""
    try:
        key = base64.b64decode(key_b64, validate=True)
        raw = base64.b64decode(encrypted_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("QQ Bot 加密凭据或密钥格式无效") from exc
    if len(key) != 32:
        raise ValueError("AES-256 密钥长度必须为 32 字节")
    if len(raw) < 28:
        raise ValueError("QQ Bot 加密凭据长度无效")

    iv = raw[:12]
    ct_and_tag = raw[12:]
    try:
        plain = AESGCM(key).decrypt(iv, ct_and_tag, None)
    except InvalidTag as exc:
        raise ValueError("QQ Bot 凭据 AES-GCM 认证标签校验失败") from exc
    return plain.decode("utf-8")


class _BaseQrBinder:
    """Shared lifecycle management (single active daemon worker, exit_event binding, safe stop)."""

    def __init__(
        self,
        *,
        exit_event: threading.Event | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._exit_event = exit_event
        self._clock = clock
        self._lock = threading.RLock()
        self._stop_event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._active_ws: Any = None
        if exit_event is not None and hasattr(exit_event, "bind_stop"):
            try:
                exit_event.bind_stop(self)
            except Exception as exc:
                logger.warning(f"扫码绑定器注册退出事件失败 ({type(exc).__name__})")

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def _should_stop(self, stop_event: threading.Event) -> bool:
        return stop_event.is_set() or (self._exit_event is not None and self._exit_event.is_set())

    def _sleep(self, stop_event: threading.Event, seconds: float) -> bool:
        """Sleep up to seconds; return True if interrupted by stop or exit_event."""
        remaining = max(0.0, float(seconds))
        while remaining > 0.0:
            if self._should_stop(stop_event):
                return True
            step = min(0.2, remaining)
            if stop_event.wait(step):
                return True
            remaining -= step
        return self._should_stop(stop_event)

    def _emit(
        self,
        on_update: Callable[[QrBindState], None] | None,
        stop_event: threading.Event | None,
        state: QrBindState,
    ) -> None:
        if on_update is None:
            return
        if stop_event is not None and self._should_stop(stop_event):
            return
        try:
            on_update(state)
        except Exception as exc:
            logger.warning(f"扫码绑定状态回调异常 ({type(exc).__name__})")

    def _start_worker(
        self,
        name: str,
        target: Callable[[threading.Event], None],
    ) -> None:
        self.stop(unbind_exit=False)
        stop_event = threading.Event()

        def _runner() -> None:
            try:
                target(stop_event)
            except Exception as exc:
                logger.warning(f"扫码绑定后台线程异常 ({type(exc).__name__})")

        thread = threading.Thread(target=_runner, name=name, daemon=True)
        with self._lock:
            self._stop_event = stop_event
            self._thread = thread
        thread.start()

    def _set_active_ws(self, ws: Any) -> None:
        with self._lock:
            self._active_ws = ws

    def _close_active_ws(self) -> None:
        with self._lock:
            ws = self._active_ws
            self._active_ws = None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the active background worker thread to finish."""
        with self._lock:
            thread = self._thread
        if thread is None:
            return True
        if thread is threading.current_thread():
            return False
        thread.join(timeout=timeout)
        return not thread.is_alive()

    def stop(self, timeout: float = 2.0, *, unbind_exit: bool = True) -> None:
        """Signal any active binding/claim worker to stop and clean up resources."""
        if unbind_exit and self._exit_event is not None and hasattr(self._exit_event, "unbind_stop"):
            try:
                self._exit_event.unbind_stop(self)
            except Exception:
                pass
        with self._lock:
            stop_event = self._stop_event
            thread = self._thread
        if stop_event is not None:
            stop_event.set()
        self._close_active_ws()
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)


class QQBotQrBinder(_BaseQrBinder):
    """QQ Official Bot QR binding and WebSocket OpenID auto-claim binder."""

    LITE_BASE_URL = "https://q.qq.com"
    TOKEN_URL = "https://bots.qq.com/app/getAppAccessToken"
    PROD_API_BASE = "https://api.sgroup.qq.com"
    SANDBOX_API_BASE = "https://sandbox.api.sgroup.qq.com"
    INTENTS_GROUP_AND_C2C = 1 << 25
    DEFAULT_QR_TIMEOUT = 300.0
    DEFAULT_CLAIM_TIMEOUT = 180.0
    BIND_SUCCESS_REPLY = "ok-nsh QQ 通知绑定成功！"

    def __init__(
        self,
        *,
        exit_event: threading.Event | None = None,
        http_get: Callable[..., Any] = requests.get,
        http_post: Callable[..., Any] = requests.post,
        ws_connect: Callable[[str], Any] | None = None,
        qr_timeout: float = DEFAULT_QR_TIMEOUT,
        claim_timeout: float = DEFAULT_CLAIM_TIMEOUT,
        poll_interval: float = 2.0,
        request_timeout: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(exit_event=exit_event, clock=clock)
        self._get = http_get
        self._post = http_post
        self._ws_connect = ws_connect
        self._qr_timeout = max(0.1, float(qr_timeout))
        self._claim_timeout = max(0.1, float(claim_timeout))
        self._poll_interval = max(0.0, float(poll_interval))
        self._request_timeout = max(1.0, float(request_timeout))

    def _open_websocket(self, ws_url: str) -> Any:
        if self._ws_connect is not None:
            return self._ws_connect(ws_url)
        from websockets.sync.client import connect as ws_sync_connect

        return ws_sync_connect(ws_url, open_timeout=self._request_timeout)

    def _fetch_access_token(self, app_id: str, app_secret: str) -> str:
        resp = self._post(
            self.TOKEN_URL,
            json={"appId": app_id, "clientSecret": app_secret},
            timeout=self._request_timeout,
        )
        status_code = getattr(resp, "status_code", 0)
        if not 200 <= status_code < 300:
            raise RuntimeError(f"获取 QQ Bot 访问令牌失败 (HTTP {status_code or 'unknown'})")
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError("QQ Bot 鉴权响应格式异常")
        token = str(data.get("access_token") or "").strip()
        if not token:
            raise RuntimeError("QQ Bot 鉴权返回空令牌")
        return token

    def _fetch_gateway_url(self, api_base: str, access_token: str) -> str:
        resp = self._get(
            f"{api_base}/gateway",
            headers={"Authorization": f"QQBot {access_token}"},
            timeout=self._request_timeout,
        )
        status_code = getattr(resp, "status_code", 0)
        if not 200 <= status_code < 300:
            raise RuntimeError(f"获取 QQ Bot 网关地址失败 (HTTP {status_code or 'unknown'})")
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError("QQ Bot 网关响应格式异常")
        raw_url = str(data.get("url") or "").strip()
        return validate_qq_gateway_url(raw_url)

    def _send_passive_reply(
        self,
        api_base: str,
        access_token: str,
        *,
        is_group: bool,
        target_id: str,
        msg_id: str,
    ) -> None:
        endpoint = (
            f"{api_base}/v2/groups/{target_id}/messages"
            if is_group
            else f"{api_base}/v2/users/{target_id}/messages"
        )
        payload: dict[str, Any] = {
            "content": self.BIND_SUCCESS_REPLY,
            "msg_type": 0,
        }
        if msg_id:
            payload["msg_id"] = msg_id
            payload["msg_seq"] = 1
        try:
            resp = self._post(
                endpoint,
                headers={"Authorization": f"QQBot {access_token}"},
                json=payload,
                timeout=self._request_timeout,
            )
            status_code = getattr(resp, "status_code", 0)
            if not 200 <= status_code < 300:
                logger.warning(f"QQ 绑定成功被动回复失败 (HTTP {status_code or 'unknown'})")
        except Exception as exc:
            logger.warning(f"QQ 绑定成功被动回复异常 ({type(exc).__name__})")

    def start(
        self,
        on_update: Callable[[QrBindState], None],
        *,
        sandbox: bool = False,
        source: str = "ok-nsh",
    ) -> None:
        """Start QQ Bot QR binding in a background daemon thread."""
        clean_source = str(source or "ok-nsh").strip() or "ok-nsh"
        self._start_worker(
            "ok-nsh-qq-qr-bind",
            lambda stop_event: self._run_qr_flow(
                on_update,
                stop_event,
                sandbox=bool(sandbox),
                source=clean_source,
            ),
        )

    def start_claim_openid(
        self,
        app_id: str,
        app_secret: str,
        on_update: Callable[[QrBindState], None],
        *,
        sandbox: bool = False,
    ) -> None:
        """Connect to QQ official WebSocket gateway in background to claim user/group OpenID."""
        clean_app_id = str(app_id or "").strip()
        clean_secret = str(app_secret or "").strip()
        if not clean_app_id or not clean_secret:
            self._emit(
                on_update,
                None,
                QrBindState(
                    status=STATUS_ERROR,
                    message="请先完成 QQ 扫码绑定或填写 AppID 与 ClientSecret",
                    error="缺少 QQ Bot AppID 或 ClientSecret",
                ),
            )
            return

        self._start_worker(
            "ok-nsh-qq-claim",
            lambda stop_event: self._run_claim_openid(
                clean_app_id,
                clean_secret,
                on_update,
                stop_event,
                sandbox=bool(sandbox),
            ),
        )

    def _run_qr_flow(
        self,
        on_update: Callable[[QrBindState], None],
        stop_event: threading.Event,
        *,
        sandbox: bool,
        source: str,
    ) -> None:
        key_b64 = base64.b64encode(os.urandom(32)).decode("ascii")
        try:
            resp = self._post(
                f"{self.LITE_BASE_URL}/lite/create_bind_task",
                json={"key": key_b64},
                headers={"Accept": "application/json"},
                timeout=self._request_timeout,
            )
            status_code = getattr(resp, "status_code", 0)
            if not 200 <= status_code < 300:
                raise RuntimeError(f"创建 QQ 扫码任务失败 (HTTP {status_code or 'unknown'})")
            body = resp.json()
            if not isinstance(body, dict) or body.get("retcode") != 0:
                retcode = body.get("retcode") if isinstance(body, dict) else "invalid"
                raise RuntimeError(f"创建 QQ 扫码任务失败 (retcode={retcode})")
            task_id = str((body.get("data") or {}).get("task_id") or "").strip()
            if not task_id:
                raise RuntimeError("QQ 扫码接口未返回 task_id")

            connect_url = (
                f"{self.LITE_BASE_URL}/qqbot/openclaw/connect.html"
                f"?task_id={urllib.parse.quote(task_id)}&source={urllib.parse.quote(source)}&_wv=2"
            )
            qr_png = render_qr_png_bytes(connect_url)
        except Exception as exc:
            logger.warning(f"初始化 QQ 扫码绑定任务失败 ({type(exc).__name__})")
            err_msg = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else f"创建 QQ 二维码失败 ({type(exc).__name__})"
            self._emit(
                on_update,
                stop_event,
                QrBindState(status=STATUS_ERROR, message=err_msg, error=err_msg),
            )
            return

        self._emit(
            on_update,
            stop_event,
            QrBindState(
                status=STATUS_QR_READY,
                message="请使用手机 QQ 扫描二维码",
                qr_png_bytes=qr_png,
                qr_url=connect_url,
            ),
        )

        deadline = self._clock() + self._qr_timeout
        scanned_notified = False
        while not self._should_stop(stop_event) and self._clock() < deadline:
            if self._sleep(stop_event, self._poll_interval):
                return
            if self._clock() >= deadline:
                break
            try:
                poll_resp = self._post(
                    f"{self.LITE_BASE_URL}/lite/poll_bind_result",
                    json={"task_id": task_id},
                    headers={"Accept": "application/json"},
                    timeout=self._request_timeout,
                )
                status_code = getattr(poll_resp, "status_code", 0)
                if not 200 <= status_code < 300:
                    continue
                body = poll_resp.json()
                if not isinstance(body, dict) or body.get("retcode") != 0:
                    continue
                data = body.get("data") or {}
                if not isinstance(data, dict):
                    continue
                try:
                    status_num = int(data.get("status") or 0)
                except (TypeError, ValueError):
                    continue

                if status_num == 1:
                    if not scanned_notified:
                        scanned_notified = True
                        self._emit(
                            on_update,
                            stop_event,
                            QrBindState(
                                status=STATUS_SCANNED,
                                message="已扫码，请在手机 QQ 点击确认绑定",
                                qr_url=connect_url,
                            ),
                        )
                    continue

                if status_num == 3:
                    self._emit(
                        on_update,
                        stop_event,
                        QrBindState(
                            status=STATUS_EXPIRED,
                            message="QQ 二维码已过期，请重新生成",
                        ),
                    )
                    return

                if status_num == 2:
                    app_id = str(data.get("bot_appid") or "").strip()
                    enc_secret = str(data.get("bot_encrypt_secret") or "").strip()
                    user_openid = str(data.get("user_openid") or "").strip()
                    if not app_id or not enc_secret:
                        err_msg = "QQ 绑定完成但未返回完整凭据"
                        self._emit(
                            on_update,
                            stop_event,
                            QrBindState(status=STATUS_ERROR, message=err_msg, error=err_msg),
                        )
                        return
                    try:
                        app_secret = decrypt_qqbot_secret(enc_secret, key_b64)
                    except ValueError as exc:
                        logger.warning("QQ 扫码凭据解密失败")
                        err_msg = str(exc)
                        self._emit(
                            on_update,
                            stop_event,
                            QrBindState(status=STATUS_ERROR, message=err_msg, error=err_msg),
                        )
                        return

                    if user_openid:
                        creds = {
                            "app_id": app_id,
                            "app_secret": app_secret,
                            "target_type": QQ_TARGET_USER,
                            "target_id": user_openid,
                            "user_openid": user_openid,
                            "sandbox": sandbox,
                        }
                        self._emit(
                            on_update,
                            stop_event,
                            QrBindState(
                                status=STATUS_BOUND,
                                message="QQ 机器人扫码绑定成功",
                                credentials=creds,
                            ),
                        )
                        return

                    # No user_openid returned directly -> automatically transition to WS claim.
                    self._run_claim_openid(
                        app_id,
                        app_secret,
                        on_update,
                        stop_event,
                        sandbox=sandbox,
                    )
                    return
            except Exception as exc:
                logger.warning(f"轮询 QQ 扫码状态异常 ({type(exc).__name__})")

        if not self._should_stop(stop_event):
            self._emit(
                on_update,
                stop_event,
                QrBindState(
                    status=STATUS_EXPIRED,
                    message="QQ 二维码已超时，请重新生成",
                ),
            )

    def _run_claim_openid(
        self,
        app_id: str,
        app_secret: str,
        on_update: Callable[[QrBindState], None],
        stop_event: threading.Event,
        *,
        sandbox: bool,
    ) -> None:
        api_base = self.SANDBOX_API_BASE if sandbox else self.PROD_API_BASE
        base_creds = {
            "app_id": app_id,
            "app_secret": app_secret,
            "sandbox": sandbox,
        }
        self._emit(
            on_update,
            stop_event,
            QrBindState(
                status=STATUS_WAITING_CLAIM,
                message="正在连接 QQ 网关，请给机器人发送任意消息（或在群里 @机器人）",
                credentials=dict(base_creds),
            ),
        )

        ws = None
        try:
            access_token = self._fetch_access_token(app_id, app_secret)
            ws_url = self._fetch_gateway_url(api_base, access_token)
            if self._should_stop(stop_event):
                return
            ws = self._open_websocket(ws_url)
            self._set_active_ws(ws)

            deadline = self._clock() + self._claim_timeout
            hb_interval = 41.25
            last_hb = self._clock()
            last_seq: int | None = None
            identified = False

            while not self._should_stop(stop_event):
                now = self._clock()
                remaining = deadline - now
                if remaining <= 0:
                    self._emit(
                        on_update,
                        stop_event,
                        QrBindState(
                            status=STATUS_EXPIRED,
                            message="等待认领 OpenID 超时，请点击监听认领重试",
                            credentials=dict(base_creds),
                        ),
                    )
                    return

                if identified and (now - last_hb) >= hb_interval:
                    ws.send(json.dumps({"op": 1, "d": last_seq}))
                    last_hb = now

                recv_timeout = min(1.0, remaining)
                try:
                    raw = ws.recv(timeout=recv_timeout)
                except TimeoutError:
                    continue

                if raw is None or raw == "":
                    raise RuntimeError("QQ 网关连接已断开")
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="ignore")
                pkt = json.loads(raw)
                if not isinstance(pkt, dict):
                    continue

                if pkt.get("s") is not None:
                    last_seq = pkt["s"]
                op = pkt.get("op")
                data = pkt.get("d")

                if op == 10:
                    d_dict = data if isinstance(data, dict) else {}
                    try:
                        hb_ms = float(d_dict.get("heartbeat_interval") or 41250)
                    except (TypeError, ValueError):
                        hb_ms = 41250.0
                    hb_interval = max(5.0, hb_ms / 1000.0)
                    ws.send(
                        json.dumps(
                            {
                                "op": 2,
                                "d": {
                                    "token": f"QQBot {access_token}",
                                    "intents": self.INTENTS_GROUP_AND_C2C,
                                    "shard": [0, 1],
                                    "properties": {
                                        "$os": "windows",
                                        "$browser": "ok-nsh",
                                        "$device": "ok-nsh",
                                    },
                                },
                            }
                        )
                    )
                    identified = True
                    last_hb = self._clock()
                elif op == 1:
                    ws.send(json.dumps({"op": 1, "d": last_seq}))
                    last_hb = self._clock()
                elif op in (7, 9):
                    raise RuntimeError("QQ 网关鉴权失效或要求重连，请重新点击监听认领")
                elif op == 0:
                    ev_type = str(pkt.get("t") or "")
                    d_dict = data if isinstance(data, dict) else {}
                    if ev_type == "C2C_MESSAGE_CREATE":
                        author = d_dict.get("author") or {}
                        user_openid = str(
                            (author.get("user_openid") if isinstance(author, dict) else "")
                            or (author.get("member_openid") if isinstance(author, dict) else "")
                            or ""
                        ).strip()
                        if user_openid:
                            msg_id = str(d_dict.get("id") or "").strip()
                            self._send_passive_reply(
                                api_base,
                                access_token,
                                is_group=False,
                                target_id=user_openid,
                                msg_id=msg_id,
                            )
                            creds = {
                                **base_creds,
                                "target_type": QQ_TARGET_USER,
                                "target_id": user_openid,
                                "user_openid": user_openid,
                            }
                            self._emit(
                                on_update,
                                stop_event,
                                QrBindState(
                                    status=STATUS_BOUND,
                                    message="已认领 QQ 单聊 OpenID，绑定完成",
                                    credentials=creds,
                                ),
                            )
                            return
                    elif ev_type == "GROUP_AT_MESSAGE_CREATE":
                        group_openid = str(d_dict.get("group_openid") or "").strip()
                        if group_openid:
                            msg_id = str(d_dict.get("id") or "").strip()
                            self._send_passive_reply(
                                api_base,
                                access_token,
                                is_group=True,
                                target_id=group_openid,
                                msg_id=msg_id,
                            )
                            creds = {
                                **base_creds,
                                "target_type": QQ_TARGET_GROUP,
                                "target_id": group_openid,
                                "group_openid": group_openid,
                            }
                            self._emit(
                                on_update,
                                stop_event,
                                QrBindState(
                                    status=STATUS_BOUND,
                                    message="已认领 QQ 群聊 OpenID，绑定完成",
                                    credentials=creds,
                                ),
                            )
                            return
        except Exception as exc:
            if not self._should_stop(stop_event):
                logger.warning(f"QQ 网关认领 OpenID 异常 ({type(exc).__name__})")
                err_msg = (
                    str(exc)
                    if isinstance(exc, (ValueError, RuntimeError))
                    else f"QQ 网关连接异常 ({type(exc).__name__})"
                )
                self._emit(
                    on_update,
                    stop_event,
                    QrBindState(
                        status=STATUS_ERROR,
                        message=err_msg,
                        credentials=dict(base_creds),
                        error=err_msg,
                    ),
                )
        finally:
            self._close_active_ws()
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass


class WechatIlinkQrBinder(_BaseQrBinder):
    """WeChat iLink QR binding and getupdates long-poll session claiming binder."""

    DEFAULT_BASE_URL = ILINK_DEFAULT_BASE_URL
    DEFAULT_QR_TIMEOUT = 300.0
    DEFAULT_CLAIM_TIMEOUT = 180.0
    BIND_SUCCESS_REPLY = "ok-nsh 微信通知绑定成功！"

    def __init__(
        self,
        *,
        exit_event: threading.Event | None = None,
        http_get: Callable[..., Any] = requests.get,
        http_post: Callable[..., Any] = requests.post,
        qr_timeout: float = DEFAULT_QR_TIMEOUT,
        claim_timeout: float = DEFAULT_CLAIM_TIMEOUT,
        poll_interval: float = 1.0,
        request_timeout: float = 35.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(exit_event=exit_event, clock=clock)
        self._get = http_get
        self._post = http_post
        self._qr_timeout = max(0.1, float(qr_timeout))
        self._claim_timeout = max(0.1, float(claim_timeout))
        self._poll_interval = max(0.0, float(poll_interval))
        self._request_timeout = max(1.0, float(request_timeout))

    def start(
        self,
        on_update: Callable[[QrBindState], None],
        *,
        base_url: str = DEFAULT_BASE_URL,
    ) -> None:
        """Validate base_url synchronously and start WeChat iLink QR binding in background."""
        validated_base = validate_ilink_base_url(base_url)
        self._start_worker(
            "ok-nsh-wx-qr-bind",
            lambda stop_event: self._run_qr_flow(on_update, stop_event, base_url=validated_base),
        )

    def start_claim_session(
        self,
        bot_token: str,
        base_url: str,
        on_update: Callable[[QrBindState], None],
    ) -> None:
        """Validate base_url synchronously and start getupdates long-poll to refresh session."""
        validated_base = validate_ilink_base_url(base_url)
        clean_token = str(bot_token or "").strip()
        if not clean_token:
            self._emit(
                on_update,
                None,
                QrBindState(
                    status=STATUS_ERROR,
                    message="缺少微信 iLink Bot Token，请先扫码绑定",
                    error="缺少微信 iLink Bot Token",
                ),
            )
            return

        self._start_worker(
            "ok-nsh-wx-claim",
            lambda stop_event: self._run_claim_session(
                clean_token,
                validated_base,
                on_update,
                stop_event,
            ),
        )

    def _send_bind_reply(
        self,
        base_url: str,
        bot_token: str,
        to_user_id: str,
        context_token: str,
    ) -> None:
        payload = {
            "base_info": {"channel_version": "2.0.0"},
            "msg": {
                "to_user_id": to_user_id,
                "context_token": context_token,
                "client_id": str(uuid.uuid4()),
                "message_type": 2,
                "message_state": 2,
                "item_list": [
                    {
                        "type": 1,
                        "text_item": {"text": self.BIND_SUCCESS_REPLY},
                    }
                ],
            },
        }
        try:
            resp = self._post(
                f"{base_url}/ilink/bot/sendmessage",
                headers=build_ilink_headers(bot_token),
                json=payload,
                timeout=min(15.0, self._request_timeout),
            )
            status_code = getattr(resp, "status_code", 0)
            if not 200 <= status_code < 300:
                logger.warning(f"微信绑定成功回复发送失败 (HTTP {status_code or 'unknown'})")
        except Exception as exc:
            logger.warning(f"微信绑定成功回复发送异常 ({type(exc).__name__})")

    def _run_qr_flow(
        self,
        on_update: Callable[[QrBindState], None],
        stop_event: threading.Event,
        *,
        base_url: str,
    ) -> None:
        try:
            resp = self._get(
                f"{base_url}/ilink/bot/get_bot_qrcode",
                params={"bot_type": 3},
                headers={"Accept": "application/json"},
                timeout=min(20.0, self._request_timeout),
            )
            status_code = getattr(resp, "status_code", 0)
            if not 200 <= status_code < 300:
                raise RuntimeError(f"获取微信二维码失败 (HTTP {status_code or 'unknown'})")
            data = resp.json()
            if not isinstance(data, dict):
                raise RuntimeError("微信二维码接口响应格式异常")
            qrcode_token = str(data.get("qrcode") or "").strip()
            qr_content = str(data.get("qrcode_img_content") or "").strip()
            if not qrcode_token or not qr_content:
                raise RuntimeError("微信二维码接口未返回有效二维码内容")

            qr_bytes = decode_data_image_bytes(qr_content)
            if qr_bytes is None:
                qr_bytes = render_qr_png_bytes(qr_content)
        except Exception as exc:
            logger.warning(f"获取微信 iLink 二维码失败 ({type(exc).__name__})")
            err_msg = (
                str(exc)
                if isinstance(exc, (ValueError, RuntimeError))
                else f"获取微信二维码失败 ({type(exc).__name__})"
            )
            self._emit(
                on_update,
                stop_event,
                QrBindState(status=STATUS_ERROR, message=err_msg, error=err_msg),
            )
            return

        self._emit(
            on_update,
            stop_event,
            QrBindState(
                status=STATUS_QR_READY,
                message="请使用手机微信扫描二维码并确认授权",
                qr_png_bytes=qr_bytes,
                qr_url=qr_content,
            ),
        )

        deadline = self._clock() + self._qr_timeout
        scanned_notified = False
        while not self._should_stop(stop_event) and self._clock() < deadline:
            try:
                remaining = max(1.0, deadline - self._clock())
                poll_resp = self._get(
                    f"{base_url}/ilink/bot/get_qrcode_status",
                    params={"qrcode": qrcode_token},
                    headers={"Accept": "application/json", "iLink-App-ClientVersion": "1"},
                    timeout=min(self._request_timeout, remaining),
                )
                status_code = getattr(poll_resp, "status_code", 0)
                if not 200 <= status_code < 300:
                    if self._sleep(stop_event, self._poll_interval):
                        return
                    continue
                data = poll_resp.json()
                if not isinstance(data, dict):
                    if self._sleep(stop_event, self._poll_interval):
                        return
                    continue
                status = str(data.get("status") or "").strip().lower()

                if status == "wait":
                    if self._sleep(stop_event, self._poll_interval):
                        return
                    continue

                if status in ("scaned", "scanned"):
                    if not scanned_notified:
                        scanned_notified = True
                        self._emit(
                            on_update,
                            stop_event,
                            QrBindState(
                                status=STATUS_SCANNED,
                                message="微信已扫码，请在手机上点击确认授权",
                                qr_url=qr_content,
                            ),
                        )
                    if self._sleep(stop_event, self._poll_interval):
                        return
                    continue

                if status in ("expired", "cancelled", "canceled"):
                    self._emit(
                        on_update,
                        stop_event,
                        QrBindState(
                            status=STATUS_EXPIRED,
                            message="微信二维码已过期或已取消，请重新生成",
                        ),
                    )
                    return

                if status == "confirmed":
                    bot_token = str(data.get("bot_token") or "").strip()
                    nested = data.get("data")
                    if not bot_token and isinstance(nested, dict):
                        bot_token = str(nested.get("bot_token") or "").strip()
                    if not bot_token:
                        err_msg = "微信扫码已确认但未返回 Bot Token"
                        self._emit(
                            on_update,
                            stop_event,
                            QrBindState(status=STATUS_ERROR, message=err_msg, error=err_msg),
                        )
                        return

                    raw_next_base = str(data.get("baseurl") or "").strip()
                    try:
                        target_base = (
                            validate_ilink_base_url(raw_next_base) if raw_next_base else base_url
                        )
                    except ValueError as exc:
                        logger.warning("微信扫码返回非法服务地址，已拦截")
                        err_msg = str(exc)
                        self._emit(
                            on_update,
                            stop_event,
                            QrBindState(status=STATUS_ERROR, message=err_msg, error=err_msg),
                        )
                        return

                    ilink_bot_id = str(data.get("ilink_bot_id") or "").strip()
                    ilink_user_id = str(data.get("ilink_user_id") or "").strip()
                    self._run_claim_session(
                        bot_token,
                        target_base,
                        on_update,
                        stop_event,
                        ilink_bot_id=ilink_bot_id,
                        ilink_user_id=ilink_user_id,
                    )
                    return

                if self._sleep(stop_event, self._poll_interval):
                    return
            except (requests.Timeout, TimeoutError):
                continue
            except Exception as exc:
                logger.warning(f"轮询微信扫码状态异常 ({type(exc).__name__})")
                if self._sleep(stop_event, max(1.0, self._poll_interval)):
                    return

        if not self._should_stop(stop_event):
            self._emit(
                on_update,
                stop_event,
                QrBindState(
                    status=STATUS_EXPIRED,
                    message="微信二维码已超时，请重新生成",
                ),
            )

    def _run_claim_session(
        self,
        bot_token: str,
        base_url: str,
        on_update: Callable[[QrBindState], None],
        stop_event: threading.Event,
        *,
        ilink_bot_id: str = "",
        ilink_user_id: str = "",
    ) -> None:
        base_creds = {
            "bot_token": bot_token,
            "base_url": base_url,
            "ilink_bot_id": ilink_bot_id,
            "ilink_user_id": ilink_user_id,
        }
        self._emit(
            on_update,
            stop_event,
            QrBindState(
                status=STATUS_WAITING_CLAIM,
                message="微信已授权，请在微信中给机器人发送任意消息以激活会话",
                credentials=dict(base_creds),
            ),
        )

        cursor = ""
        deadline = self._clock() + self._claim_timeout
        while not self._should_stop(stop_event):
            remaining = deadline - self._clock()
            if remaining <= 0:
                self._emit(
                    on_update,
                    stop_event,
                    QrBindState(
                        status=STATUS_EXPIRED,
                        message="等待微信会话消息超时，请点击刷新微信会话重试",
                        credentials=dict(base_creds),
                    ),
                )
                return

            try:
                resp = self._post(
                    f"{base_url}/ilink/bot/getupdates",
                    headers=build_ilink_headers(bot_token),
                    json={
                        "get_updates_buf": cursor,
                        "base_info": {"channel_version": "2.0.0"},
                    },
                    timeout=min(self._request_timeout, max(1.0, remaining)),
                )
                status_code = getattr(resp, "status_code", 0)
                if not 200 <= status_code < 300:
                    if self._sleep(stop_event, max(0.5, self._poll_interval)):
                        return
                    continue
                data = resp.json()
                if not isinstance(data, dict):
                    if self._sleep(stop_event, max(0.5, self._poll_interval)):
                        return
                    continue

                ret = data.get("ret", data.get("errcode", 0))
                if ret not in (0, None):
                    if ret == -14:
                        err_msg = "微信 Bot Token 已失效 (errcode=-14)，请重新扫码绑定"
                    else:
                        err_msg = f"监听微信会话失败 (ret={ret})"
                    logger.warning(f"微信 getupdates 返回错误 (ret={ret})")
                    self._emit(
                        on_update,
                        stop_event,
                        QrBindState(
                            status=STATUS_ERROR,
                            message=err_msg,
                            credentials=dict(base_creds),
                            error=err_msg,
                        ),
                    )
                    return

                new_cursor = str(data.get("get_updates_buf") or "")
                if new_cursor:
                    cursor = new_cursor

                msgs = data.get("msgs") or []
                if isinstance(msgs, list):
                    for msg in msgs:
                        if not isinstance(msg, dict):
                            continue
                        if msg.get("message_type") not in (1, None):
                            continue
                        from_user_id = str(msg.get("from_user_id") or "").strip()
                        context_token = str(msg.get("context_token") or "").strip()
                        if not from_user_id or not context_token:
                            continue

                        self._send_bind_reply(base_url, bot_token, from_user_id, context_token)
                        creds = {
                            **base_creds,
                            "to_user_id": from_user_id,
                            "from_user_id": from_user_id,
                            "context_token": context_token,
                        }
                        self._emit(
                            on_update,
                            stop_event,
                            QrBindState(
                                status=STATUS_BOUND,
                                message="微信会话认领成功，绑定完成",
                                credentials=creds,
                            ),
                        )
                        return
            except (requests.Timeout, TimeoutError):
                continue
            except Exception as exc:
                logger.warning(f"监听微信会话异常 ({type(exc).__name__})")
                if self._sleep(stop_event, max(1.0, self._poll_interval)):
                    return
