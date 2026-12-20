"""Minimal native desktop tab for QQ/WeChat QR binding and AI recovery probe."""
from __future__ import annotations

import threading
import urllib.parse
import weakref
from typing import Any, Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ok.core.icons import Icon
from ok.ui.qt.widget.CustomTab import CustomTab

try:
    from ok.ui.qt.kit.buttons import Button as KitButton
except Exception:  # pragma: no cover - fallback when kit button is unavailable
    KitButton = None

try:
    from ok.ui.qt.kit.labels import Label as KitLabel
except Exception:  # pragma: no cover - fallback when kit label is unavailable
    KitLabel = None

from src.notifications import (
    ILINK_DEFAULT_BASE_URL,
    KEY_WECHAT_BASE_URL,
    KEY_WECHAT_BOT_TOKEN,
    KEY_WECHAT_CONTEXT_TOKEN,
    KEY_WECHAT_USER_ID,
    MODE_WECHAT_ILINK,
    QQBotQrBinder,
    QQ_BOT_EXT_OPTION_NAME,
    QrBindState,
    STATUS_BOUND,
    STATUS_ERROR,
    STATUS_EXPIRED,
    STATUS_IDLE,
    STATUS_QR_READY,
    STATUS_SCANNED,
    STATUS_WAITING_CLAIM,
    WechatIlinkQrBinder,
    apply_qq_bind_result,
    apply_wechat_bind_result,
    get_qq_ext_config,
    send_test_notification,
)
from src.notifications.options import (
    KEY_ENABLED,
    KEY_MODE,
    KEY_QQ_APP_ID,
    KEY_QQ_CLIENT_SECRET,
    KEY_QQ_SANDBOX,
    KEY_QQ_TARGET_ID,
    KEY_QQ_TARGET_TYPE,
    MODE_QQ_OAUTH,
)
from src.recovery import (
    AI_RECOVERY_OPTION_NAME,
    DEFAULT_AI_RECOVERY_CONFIG,
    KEY_AI_API_KEY,
    KEY_AI_API_URL,
    KEY_AI_ENABLED,
    KEY_AI_MODEL,
    KEY_AI_PROTOCOL,
    PROTOCOL_AUTO,
    get_ai_recovery_config,
    test_ai_recovery_connection,
)

_QR_DISPLAY_SIZE = 220


def mask_tail(value: Any, keep: int = 6) -> str:
    """Return a masked identifier keeping at most the trailing ``keep`` characters."""
    text = str(value or "").strip()
    if not text:
        return "未配置"
    if len(text) <= 4:
        return "****"
    if len(text) <= keep:
        return f"***{text[-2:]}"
    return f"***{text[-keep:]}"


def sanitize_url_for_display(url: Any) -> str:
    """Strip userinfo, query parameters, and fragments before showing any URL in UI."""
    text = str(url or "").strip()
    if not text:
        return "未配置"
    try:
        parsed = urllib.parse.urlsplit(text)
    except Exception:
        return "已配置"
    if not parsed.scheme or not parsed.hostname:
        return "格式无效"
    host = parsed.hostname
    if parsed.port:
        host = f"{host}:{parsed.port}"
    path = parsed.path.rstrip("/")
    clean = f"{parsed.scheme}://{host}{path}"
    if len(clean) > 64:
        return f"{clean[:61]}..."
    return clean


def format_qq_summary(config_dict: dict[str, Any] | None) -> str:
    """Build a non-sensitive Chinese summary for the QQ Bot notification card."""
    cfg = config_dict if isinstance(config_dict, dict) else {}
    enabled = bool(cfg.get(KEY_ENABLED, False))
    mode = str(cfg.get(KEY_MODE) or "").strip()
    app_id = str(cfg.get(KEY_QQ_APP_ID) or "").strip()
    has_secret = bool(str(cfg.get(KEY_QQ_CLIENT_SECRET) or "").strip())
    target_type = str(cfg.get(KEY_QQ_TARGET_TYPE) or "").strip()
    target_id = str(cfg.get(KEY_QQ_TARGET_ID) or "").strip()
    sandbox = bool(cfg.get(KEY_QQ_SANDBOX, False))

    if enabled and mode == MODE_QQ_OAUTH and app_id and has_secret and target_id:
        active_text = "已生效"
    elif app_id and has_secret and target_id:
        active_text = "已绑定（未设为当前生效通道）"
    elif app_id and has_secret:
        active_text = "已扫码（待认领 OpenID）"
    else:
        active_text = "未绑定"

    target_text = (
        f"{target_type or '目标'} {mask_tail(target_id, 6)}"
        if target_id
        else "待认领"
    )
    env_text = "（沙箱）" if sandbox else ""
    return (
        f"状态：{active_text}{env_text}\n"
        f"AppID：{app_id or '未绑定'} ｜ 密钥：{'已保存' if has_secret else '未绑定'}\n"
        f"接收目标：{target_text}"
    )


def format_wechat_summary(config_dict: dict[str, Any] | None) -> str:
    """Build a non-sensitive Chinese summary for the WeChat iLink notification card."""
    cfg = config_dict if isinstance(config_dict, dict) else {}
    enabled = bool(cfg.get(KEY_ENABLED, False))
    mode = str(cfg.get(KEY_MODE) or "").strip()
    base_url = sanitize_url_for_display(cfg.get(KEY_WECHAT_BASE_URL) or ILINK_DEFAULT_BASE_URL)
    has_bot_token = bool(str(cfg.get(KEY_WECHAT_BOT_TOKEN) or "").strip())
    user_id = str(cfg.get(KEY_WECHAT_USER_ID) or "").strip()
    has_context_token = bool(str(cfg.get(KEY_WECHAT_CONTEXT_TOKEN) or "").strip())

    if enabled and mode == MODE_WECHAT_ILINK and has_bot_token and user_id and has_context_token:
        active_text = "已生效"
    elif has_bot_token and user_id and has_context_token:
        active_text = "已绑定（未设为当前生效通道）"
    elif has_bot_token:
        active_text = "已扫码（待刷新会话）"
    else:
        active_text = "未绑定"

    return (
        f"状态：{active_text}\n"
        f"Bot Token：{'已保存' if has_bot_token else '未绑定'} ｜ 会话令牌：{'已保存' if has_context_token else '待刷新'}\n"
        f"接收用户：{mask_tail(user_id, 6) if user_id else '待认领'} ｜ 服务：{base_url}"
    )


def format_ai_summary(config_dict: dict[str, Any] | None) -> str:
    """Build a non-sensitive Chinese summary for the AI fault recovery fallback card."""
    cfg = dict(DEFAULT_AI_RECOVERY_CONFIG)
    if isinstance(config_dict, dict):
        cfg.update(config_dict)
    enabled = bool(cfg.get(KEY_AI_ENABLED, False))
    protocol = str(cfg.get(KEY_AI_PROTOCOL) or PROTOCOL_AUTO).strip() or PROTOCOL_AUTO
    model = str(cfg.get(KEY_AI_MODEL) or "").strip()
    api_url = sanitize_url_for_display(cfg.get(KEY_AI_API_URL))
    has_key = bool(str(cfg.get(KEY_AI_API_KEY) or "").strip())

    switch_text = "已开启（仅在常规恢复失败时兜底启用）" if enabled else "未开启（默认关闭，仅在需要时于设置中开启）"
    return (
        f"兜底开关：{switch_text}\n"
        f"协议：{protocol} ｜ 模型：{model or '未配置'}\n"
        f"接口：{api_url} ｜ API Key：{'已配置' if has_key else '未配置'}"
    )


def _create_button(text: str, variant: str = "secondary", parent: QWidget | None = None) -> QPushButton:
    if KitButton is not None:
        try:
            return KitButton(text, variant=variant, parent=parent)
        except Exception:
            pass
    return QPushButton(text, parent)


def _create_label(text: str = "", role: str = "body", *, word_wrap: bool = True, parent: QWidget | None = None) -> QLabel:
    if KitLabel is not None:
        try:
            return KitLabel(text, role=role, parent=parent, word_wrap=word_wrap)
        except Exception:
            pass
    label = QLabel(text, parent)
    label.setWordWrap(word_wrap)
    return label


def _resolve_exit_event() -> Any:
    try:
        from ok import og

        ok_obj = getattr(og, "ok", None)
        if ok_obj is not None and getattr(ok_obj, "exit_event", None) is not None:
            return ok_obj.exit_event
        return getattr(og, "exit_event", None)
    except Exception:
        return None


def _get_writable_qq_config() -> Any:
    """Resolve writable global config object for QQ/WeChat notification settings."""
    cfg = get_qq_ext_config()
    if cfg is not None:
        return cfg
    try:
        from ok import og

        gc = getattr(og, "global_config", None)
        if gc is not None:
            return gc.get_config(QQ_BOT_EXT_OPTION_NAME)
        ok_obj = getattr(og, "ok", None)
        ok_gc = getattr(ok_obj, "global_config", None)
        if ok_gc is not None:
            return ok_gc.get_config(QQ_BOT_EXT_OPTION_NAME)
    except Exception:
        return None
    return None


def _get_readable_ai_config() -> dict[str, Any] | None:
    cfg = get_ai_recovery_config()
    if cfg is not None:
        return cfg
    try:
        from ok import og

        for owner in (getattr(og, "global_config", None), getattr(getattr(og, "ok", None), "global_config", None)):
            if owner is not None:
                found = owner.get_config(AI_RECOVERY_OPTION_NAME)
                if isinstance(found, dict):
                    return dict(found)
    except Exception:
        return None
    return None


def _persist_config_if_supported(config_obj: Any) -> None:
    save_fn = getattr(config_obj, "save_file", None)
    if callable(save_fn):
        try:
            save_fn()
        except Exception:
            pass


def _make_qr_preview_label(parent: QWidget | None = None) -> QLabel:
    label = QLabel("点击「扫码绑定」生成二维码", parent)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setFixedSize(_QR_DISPLAY_SIZE, _QR_DISPLAY_SIZE)
    label.setFrameShape(QFrame.Shape.StyledPanel)
    label.setWordWrap(True)
    return label


class _TabStopper:
    """Lightweight exit_event / Qt destroyed cleanup handle without strongly retaining the QWidget."""

    def __init__(
        self,
        tab: ImBindTab,
        stop_event: threading.Event,
        exit_event: Any,
        qq_binder: Any,
        wechat_binder: Any,
    ) -> None:
        self._tab_ref = weakref.ref(tab)
        self._stop_event = stop_event
        self._exit_event = exit_event
        self._qq_binder = qq_binder
        self._wechat_binder = wechat_binder
        self._lock = threading.Lock()
        self._stopped = False

    def stop(self) -> None:
        with self._lock:
            already = self._stopped
            self._stopped = True
        self._stop_event.set()
        tab = self._tab_ref()
        if tab is not None:
            tab._closed = True
            guard = getattr(tab, "_touch_scroll_click_guard", None)
            app = QApplication.instance()
            if guard is not None and app is not None:
                try:
                    app.removeEventFilter(guard)
                except Exception:
                    pass
        if already:
            return
        if self._exit_event is not None and hasattr(self._exit_event, "unbind_stop"):
            try:
                self._exit_event.unbind_stop(self)
            except Exception:
                pass
        for binder in (self._qq_binder, self._wechat_binder):
            if binder is not None and hasattr(binder, "stop"):
                try:
                    binder.stop()
                except Exception:
                    pass


class ImBindTab(CustomTab):
    """Minimal native desktop tab for QQ/WeChat QR binding and AI recovery probe."""

    icon = getattr(Icon, "NOTIFICATION", Icon.APPLICATION)

    qq_state_received = Signal(object)
    wechat_state_received = Signal(object)
    qq_probe_finished = Signal(bool, str)
    wechat_probe_finished = Signal(bool, str)
    ai_probe_finished = Signal(bool, str)

    def __init__(
        self,
        *,
        qq_binder: QQBotQrBinder | None = None,
        wechat_binder: WechatIlinkQrBinder | None = None,
        qq_config_getter: Callable[[], Any] | None = None,
        ai_config_getter: Callable[[], dict[str, Any] | None] | None = None,
        test_notify_fn: Callable[..., tuple[bool, str]] = send_test_notification,
        test_ai_fn: Callable[..., tuple[bool, str]] = test_ai_recovery_connection,
        exit_event: Any = None,
    ) -> None:
        super().__init__()
        self._stop_event = threading.Event()
        self._closed = False
        self._exit_event = exit_event if exit_event is not None else _resolve_exit_event()
        self._qq_config_getter = qq_config_getter or _get_writable_qq_config
        self._ai_config_getter = ai_config_getter or _get_readable_ai_config
        self._test_notify_fn = test_notify_fn
        self._test_ai_fn = test_ai_fn

        self._qq_binder = qq_binder if qq_binder is not None else QQBotQrBinder(exit_event=self._exit_event)
        self._wechat_binder = (
            wechat_binder if wechat_binder is not None else WechatIlinkQrBinder(exit_event=self._exit_event)
        )

        self._qq_probing = False
        self._wechat_probing = False
        self._ai_probing = False

        self._stopper = _TabStopper(
            self,
            self._stop_event,
            self._exit_event,
            self._qq_binder,
            self._wechat_binder,
        )
        if self._exit_event is not None and hasattr(self._exit_event, "bind_stop"):
            try:
                self._exit_event.bind_stop(self._stopper)
            except Exception:
                pass

        self.qq_state_received.connect(self._on_qq_state)
        self.wechat_state_received.connect(self._on_wechat_state)
        self.qq_probe_finished.connect(self._on_qq_probe_finished)
        self.wechat_probe_finished.connect(self._on_wechat_probe_finished)
        self.ai_probe_finished.connect(self._on_ai_probe_finished)

        self._build_qq_card()
        self._build_wechat_card()
        self._build_ai_card()
        self.refresh_summaries()

        stopper = self._stopper
        self.destroyed.connect(lambda _obj=None: stopper.stop())

    @property
    def name(self) -> str:
        return "通知与自愈"

    @property
    def add_after_default_tabs(self) -> bool:
        return True

    def _build_qq_card(self) -> None:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.qq_scan_btn = _create_button("QQ 扫码绑定", variant="primary", parent=container)
        self.qq_claim_btn = _create_button("监听认领 OpenID", variant="secondary", parent=container)
        self.qq_test_btn = _create_button("检测 QQ 通知", variant="secondary", parent=container)
        self.qq_scan_btn.clicked.connect(self.start_qq_bind)
        self.qq_claim_btn.clicked.connect(self.start_qq_claim)
        self.qq_test_btn.clicked.connect(self.run_qq_test)
        btn_row.addWidget(self.qq_scan_btn)
        btn_row.addWidget(self.qq_claim_btn)
        btn_row.addWidget(self.qq_test_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        content_row = QHBoxLayout()
        content_row.setSpacing(16)
        self.qq_qr_label = _make_qr_preview_label(container)
        content_row.addWidget(self.qq_qr_label, 0, Qt.AlignmentFlag.AlignTop)

        info_col = QVBoxLayout()
        info_col.setSpacing(8)
        self.qq_summary_label = _create_label("", role="body", word_wrap=True, parent=container)
        self.qq_summary_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.qq_status_label = _create_label("就绪", role="secondary", word_wrap=True, parent=container)
        info_col.addWidget(self.qq_summary_label)
        info_col.addWidget(self.qq_status_label)
        info_col.addStretch(1)
        content_row.addLayout(info_col, 1)
        layout.addLayout(content_row)

        self.qq_card = self.add_card("QQ 机器人通知", container)

    def _build_wechat_card(self) -> None:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.wechat_scan_btn = _create_button("微信扫码绑定", variant="primary", parent=container)
        self.wechat_refresh_btn = _create_button("刷新微信会话", variant="secondary", parent=container)
        self.wechat_test_btn = _create_button("检测微信通知", variant="secondary", parent=container)
        self.wechat_scan_btn.clicked.connect(self.start_wechat_bind)
        self.wechat_refresh_btn.clicked.connect(self.start_wechat_claim)
        self.wechat_test_btn.clicked.connect(self.run_wechat_test)
        btn_row.addWidget(self.wechat_scan_btn)
        btn_row.addWidget(self.wechat_refresh_btn)
        btn_row.addWidget(self.wechat_test_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        content_row = QHBoxLayout()
        content_row.setSpacing(16)
        self.wechat_qr_label = _make_qr_preview_label(container)
        content_row.addWidget(self.wechat_qr_label, 0, Qt.AlignmentFlag.AlignTop)

        info_col = QVBoxLayout()
        info_col.setSpacing(8)
        self.wechat_summary_label = _create_label("", role="body", word_wrap=True, parent=container)
        self.wechat_summary_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.wechat_status_label = _create_label("就绪", role="secondary", word_wrap=True, parent=container)
        info_col.addWidget(self.wechat_summary_label)
        info_col.addWidget(self.wechat_status_label)
        info_col.addStretch(1)
        content_row.addLayout(info_col, 1)
        layout.addLayout(content_row)

        self.wechat_card = self.add_card("微信扫码通知", container)

    def _build_ai_card(self) -> None:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self.ai_hint_label = _create_label(
            "常规运行与 L1 自动切回不会调用 AI；仅在常规恢复无法解决时作为最终兜底启用。",
            role="secondary",
            word_wrap=True,
            parent=container,
        )
        self.ai_summary_label = _create_label("", role="body", word_wrap=True, parent=container)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.ai_test_btn = _create_button("检测 AI 恢复是否生效", variant="primary", parent=container)
        self.ai_test_btn.clicked.connect(self.run_ai_probe)
        btn_row.addWidget(self.ai_test_btn)
        btn_row.addStretch(1)

        self.ai_status_label = _create_label("未检测", role="secondary", word_wrap=True, parent=container)

        layout.addWidget(self.ai_hint_label)
        layout.addWidget(self.ai_summary_label)
        layout.addLayout(btn_row)
        layout.addWidget(self.ai_status_label)

        self.ai_card = self.add_card("AI 故障兜底", container)

    def _emit_qq_state(self, state: QrBindState) -> None:
        if self._closed or self._stop_event.is_set():
            return
        try:
            self.qq_state_received.emit(state)
        except RuntimeError:
            pass

    def _emit_wechat_state(self, state: QrBindState) -> None:
        if self._closed or self._stop_event.is_set():
            return
        try:
            self.wechat_state_received.emit(state)
        except RuntimeError:
            pass

    def refresh_summaries(self) -> None:
        qq_cfg = self._qq_config_getter()
        ai_cfg = self._ai_config_getter()
        self.qq_summary_label.setText(format_qq_summary(qq_cfg))
        self.wechat_summary_label.setText(format_wechat_summary(qq_cfg))
        self.ai_summary_label.setText(format_ai_summary(ai_cfg))

    def _set_qr_image(self, label: QLabel, png_bytes: bytes | None, placeholder: str) -> None:
        if png_bytes:
            pixmap = QPixmap()
            if pixmap.loadFromData(png_bytes):
                scaled = pixmap.scaled(
                    _QR_DISPLAY_SIZE - 8,
                    _QR_DISPLAY_SIZE - 8,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                )
                label.setPixmap(scaled)
                return
        label.setPixmap(QPixmap())
        label.setText(placeholder)

    def start_qq_bind(self) -> None:
        cfg = self._qq_config_getter()
        sandbox = bool(cfg.get(KEY_QQ_SANDBOX, False)) if isinstance(cfg, dict) else False
        self.qq_status_label.setText("正在获取 QQ 绑定二维码...")
        self._set_qr_image(self.qq_qr_label, None, "正在生成二维码...")
        self._qq_binder.start(self._emit_qq_state, sandbox=sandbox)

    def start_qq_claim(self) -> None:
        cfg = self._qq_config_getter()
        if not isinstance(cfg, dict):
            self.qq_status_label.setText("未读取到通知配置，无法监听认领 OpenID")
            return
        app_id = str(cfg.get(KEY_QQ_APP_ID) or "").strip()
        app_secret = str(cfg.get(KEY_QQ_CLIENT_SECRET) or "").strip()
        sandbox = bool(cfg.get(KEY_QQ_SANDBOX, False))
        if not app_id or not app_secret:
            self.qq_status_label.setText("请先完成「QQ 扫码绑定」或在设置中填写 AppID 与 ClientSecret")
            return
        self.qq_status_label.setText("正在监听 QQ 机器人消息，请在 QQ 给机器人发送任意消息...")
        self._set_qr_image(self.qq_qr_label, None, "等待发消息认领 OpenID")
        self._qq_binder.start_claim_openid(app_id, app_secret, self._emit_qq_state, sandbox=sandbox)

    def start_wechat_bind(self) -> None:
        cfg = self._qq_config_getter()
        base_url = (
            str(cfg.get(KEY_WECHAT_BASE_URL) or ILINK_DEFAULT_BASE_URL).strip()
            if isinstance(cfg, dict)
            else ILINK_DEFAULT_BASE_URL
        )
        self.wechat_status_label.setText("正在获取微信绑定二维码...")
        self._set_qr_image(self.wechat_qr_label, None, "正在生成二维码...")
        self._wechat_binder.start(self._emit_wechat_state, base_url=base_url)

    def start_wechat_claim(self) -> None:
        cfg = self._qq_config_getter()
        if not isinstance(cfg, dict):
            self.wechat_status_label.setText("未读取到通知配置，无法刷新微信会话")
            return
        bot_token = str(cfg.get(KEY_WECHAT_BOT_TOKEN) or "").strip()
        base_url = str(cfg.get(KEY_WECHAT_BASE_URL) or ILINK_DEFAULT_BASE_URL).strip()
        if not bot_token:
            self.wechat_status_label.setText("请先完成「微信扫码绑定」获取登录凭据")
            return
        self.wechat_status_label.setText("正在等待微信入站消息，请在微信给机器人发送任意消息...")
        self._set_qr_image(self.wechat_qr_label, None, "等待发消息刷新会话")
        self._wechat_binder.start_claim_session(bot_token, base_url, self._emit_wechat_state)

    def _on_qq_state(self, state: Any) -> None:
        if self._closed or not isinstance(state, QrBindState):
            return
        status = state.status
        if status == STATUS_QR_READY:
            self._set_qr_image(self.qq_qr_label, state.qr_png_bytes, "二维码加载失败")
            self.qq_status_label.setText(state.message or "请使用手机 QQ 扫描二维码")
            return
        if status == STATUS_SCANNED:
            self.qq_status_label.setText(state.message or "已扫码，请在手机 QQ 确认绑定")
            return
        if status == STATUS_WAITING_CLAIM:
            if isinstance(state.credentials, dict):
                cfg = self._qq_config_getter()
                if cfg is not None:
                    try:
                        prev_enabled = bool(cfg.get(KEY_ENABLED, False))
                        prev_mode = cfg.get(KEY_MODE)
                        apply_qq_bind_result(cfg, state.credentials, enable=False)
                        if prev_enabled and prev_mode and prev_mode != MODE_QQ_OAUTH:
                            cfg[KEY_MODE] = prev_mode
                        _persist_config_if_supported(cfg)
                    except Exception:
                        pass
            self._set_qr_image(self.qq_qr_label, None, "等待发消息认领 OpenID")
            self.qq_status_label.setText(state.message or "请在 QQ 给机器人发送任意消息以认领 OpenID")
            self.refresh_summaries()
            return
        if status == STATUS_BOUND:
            if isinstance(state.credentials, dict):
                cfg = self._qq_config_getter()
                if cfg is not None:
                    try:
                        apply_qq_bind_result(cfg, state.credentials, enable=True)
                        _persist_config_if_supported(cfg)
                    except Exception as exc:
                        self.qq_status_label.setText(f"QQ 绑定凭据保存失败 ({type(exc).__name__})")
                        return
            self._set_qr_image(self.qq_qr_label, None, "QQ 已绑定")
            self.qq_status_label.setText(state.message or "QQ 通知已绑定并启用")
            self.refresh_summaries()
            return
        if status == STATUS_EXPIRED:
            self._set_qr_image(self.qq_qr_label, None, "二维码已过期")
            self.qq_status_label.setText(state.error or state.message or "二维码已过期，请重新点击扫码绑定")
            return
        if status == STATUS_ERROR:
            self._set_qr_image(self.qq_qr_label, None, "绑定未完成")
            self.qq_status_label.setText(state.error or state.message or "QQ 绑定失败")
            return
        if status == STATUS_IDLE:
            self._set_qr_image(self.qq_qr_label, None, "点击「扫码绑定」生成二维码")
            self.qq_status_label.setText(state.message or "就绪")

    def _on_wechat_state(self, state: Any) -> None:
        if self._closed or not isinstance(state, QrBindState):
            return
        status = state.status
        if status == STATUS_QR_READY:
            self._set_qr_image(self.wechat_qr_label, state.qr_png_bytes, "二维码加载失败")
            self.wechat_status_label.setText(state.message or "请使用微信扫描二维码")
            return
        if status == STATUS_SCANNED:
            self.wechat_status_label.setText(state.message or "已扫码，请在微信确认登录")
            return
        if status == STATUS_WAITING_CLAIM:
            if isinstance(state.credentials, dict):
                cfg = self._qq_config_getter()
                if cfg is not None:
                    try:
                        prev_enabled = bool(cfg.get(KEY_ENABLED, False))
                        prev_mode = cfg.get(KEY_MODE)
                        apply_wechat_bind_result(cfg, state.credentials, enable=False)
                        if prev_enabled and prev_mode and prev_mode != MODE_WECHAT_ILINK:
                            cfg[KEY_MODE] = prev_mode
                        _persist_config_if_supported(cfg)
                    except Exception:
                        pass
            self._set_qr_image(self.wechat_qr_label, None, "等待发消息认领会话")
            self.wechat_status_label.setText(state.message or "请在微信给机器人发送任意消息以完成会话认领")
            self.refresh_summaries()
            return
        if status == STATUS_BOUND:
            if isinstance(state.credentials, dict):
                cfg = self._qq_config_getter()
                if cfg is not None:
                    try:
                        apply_wechat_bind_result(cfg, state.credentials, enable=True)
                        _persist_config_if_supported(cfg)
                    except Exception as exc:
                        self.wechat_status_label.setText(f"微信绑定凭据保存失败 ({type(exc).__name__})")
                        return
            self._set_qr_image(self.wechat_qr_label, None, "微信已绑定")
            self.wechat_status_label.setText(state.message or "微信通知已绑定并启用")
            self.refresh_summaries()
            return
        if status == STATUS_EXPIRED:
            self._set_qr_image(self.wechat_qr_label, None, "二维码已过期")
            self.wechat_status_label.setText(state.error or state.message or "二维码已过期，请重新点击扫码绑定")
            return
        if status == STATUS_ERROR:
            self._set_qr_image(self.wechat_qr_label, None, "绑定未完成")
            self.wechat_status_label.setText(state.error or state.message or "微信绑定失败")
            return
        if status == STATUS_IDLE:
            self._set_qr_image(self.wechat_qr_label, None, "点击「扫码绑定」生成二维码")
            self.wechat_status_label.setText(state.message or "就绪")

    def run_qq_test(self) -> None:
        if self._qq_probing or self._closed:
            return
        cfg = self._qq_config_getter()
        snapshot = dict(cfg) if isinstance(cfg, dict) else {}
        self._qq_probing = True
        self.qq_test_btn.setEnabled(False)
        self.qq_status_label.setText("正在发送 QQ 测试通知...")

        def _worker() -> None:
            try:
                ok, msg = self._test_notify_fn(snapshot, mode=MODE_QQ_OAUTH)
                if ok:
                    if not snapshot.get(KEY_ENABLED, False):
                        msg = f"{msg}（当前通知总开关未开启）"
                    elif snapshot.get(KEY_MODE) != MODE_QQ_OAUTH:
                        msg = f"{msg}（当前生效协议为 {snapshot.get(KEY_MODE) or '未设置'}）"
            except Exception as exc:
                ok, msg = False, f"QQ 测试通知异常 ({type(exc).__name__})"
            if not (self._closed or self._stop_event.is_set()):
                try:
                    self.qq_probe_finished.emit(bool(ok), str(msg))
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, name="ok-nsh-qq-probe", daemon=True).start()

    def _on_qq_probe_finished(self, ok: bool, message: str) -> None:
        self._qq_probing = False
        if self._closed:
            return
        self.qq_test_btn.setEnabled(True)
        prefix = "检测通过：" if ok else "检测失败："
        self.qq_status_label.setText(f"{prefix}{message}")
        self.refresh_summaries()

    def run_wechat_test(self) -> None:
        if self._wechat_probing or self._closed:
            return
        cfg = self._qq_config_getter()
        snapshot = dict(cfg) if isinstance(cfg, dict) else {}
        self._wechat_probing = True
        self.wechat_test_btn.setEnabled(False)
        self.wechat_status_label.setText("正在发送微信测试通知...")

        def _worker() -> None:
            try:
                ok, msg = self._test_notify_fn(snapshot, mode=MODE_WECHAT_ILINK)
                if ok:
                    if not snapshot.get(KEY_ENABLED, False):
                        msg = f"{msg}（当前通知总开关未开启）"
                    elif snapshot.get(KEY_MODE) != MODE_WECHAT_ILINK:
                        msg = f"{msg}（当前生效协议为 {snapshot.get(KEY_MODE) or '未设置'}）"
            except Exception as exc:
                ok, msg = False, f"微信测试通知异常 ({type(exc).__name__})"
            if not (self._closed or self._stop_event.is_set()):
                try:
                    self.wechat_probe_finished.emit(bool(ok), str(msg))
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, name="ok-nsh-wechat-probe", daemon=True).start()

    def _on_wechat_probe_finished(self, ok: bool, message: str) -> None:
        self._wechat_probing = False
        if self._closed:
            return
        self.wechat_test_btn.setEnabled(True)
        prefix = "检测通过：" if ok else "检测失败："
        self.wechat_status_label.setText(f"{prefix}{message}")
        self.refresh_summaries()

    def run_ai_probe(self) -> None:
        if self._ai_probing or self._closed:
            return
        cfg = self._ai_config_getter()
        snapshot = dict(cfg) if isinstance(cfg, dict) else {}
        self._ai_probing = True
        self.ai_test_btn.setEnabled(False)
        self.ai_status_label.setText("正在检测 AI 故障恢复接口连通性...")

        def _worker() -> None:
            try:
                ok, msg = self._test_ai_fn(snapshot)
            except Exception as exc:
                ok, msg = False, f"AI 连通性检测异常 ({type(exc).__name__})"
            if not (self._closed or self._stop_event.is_set()):
                try:
                    self.ai_probe_finished.emit(bool(ok), str(msg))
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, name="ok-nsh-ai-probe", daemon=True).start()

    def _on_ai_probe_finished(self, ok: bool, message: str) -> None:
        self._ai_probing = False
        if self._closed:
            return
        self.ai_test_btn.setEnabled(True)
        prefix = "检测通过：" if ok else "检测失败："
        self.ai_status_label.setText(f"{prefix}{message}")
        self.refresh_summaries()

    def stop(self) -> None:
        """Stop all active background binders and detach exit hooks."""
        self._stopper.stop()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._closed:
            self.refresh_summaries()

    def closeEvent(self, event) -> None:
        self.stop()
        super().closeEvent(event)
