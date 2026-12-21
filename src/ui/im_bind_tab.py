"""Unified native desktop tab for remote notifications, QR binding, and smart fault recovery."""
from __future__ import annotations

import threading
import urllib.parse
import weakref
from typing import Any, Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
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
    KEY_DELETE_LOCAL_AFTER_PUSH,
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
    qq_bot_ext_options,
    send_test_notification,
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
    NOTIFICATION_SECRET_KEYS,
    ONEBOT_GROUP,
    ONEBOT_PRIVATE,
    QQ_TARGET_CHANNEL,
    QQ_TARGET_GROUP,
    QQ_TARGET_USER,
)
from src.recovery import (
    AI_RECOVERY_OPTION_NAME,
    DEFAULT_AI_RECOVERY_CONFIG,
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
    get_ai_recovery_config,
    test_ai_recovery_connection,
)
from src.recovery.options import AI_RECOVERY_SECRET_KEYS
from src.security import (
    has_secret_value,
    migrate_plaintext_secrets,
    protect_secret,
    unprotect_secret,
)

_QR_DISPLAY_SIZE = 200

_NOTIFY_MODES: tuple[str, ...] = (
    MODE_QQ_OAUTH,
    MODE_WECHAT_ILINK,
    MODE_ONEBOT,
    MODE_WEBHOOK,
)
_QQ_TARGET_TYPES: tuple[str, ...] = (
    QQ_TARGET_CHANNEL,
    QQ_TARGET_GROUP,
    QQ_TARGET_USER,
)
_ONEBOT_TARGET_TYPES: tuple[str, ...] = (
    ONEBOT_PRIVATE,
    ONEBOT_GROUP,
)
_AI_PROTOCOLS: tuple[str, ...] = (
    PROTOCOL_AUTO,
    PROTOCOL_CHAT_COMPLETIONS,
    PROTOCOL_RESPONSES,
)

_NOTIFY_SECRET_SAVED_PLACEHOLDER = "已加密保存，留空不变"
_AI_KEY_SAVED_PLACEHOLDER = "已加密保存（留空不变，输入新值覆盖）"
_AI_KEY_EMPTY_PLACEHOLDER = "输入 AI API Key（本地加密保存）"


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
    """Build a non-sensitive Chinese summary for the QQ Bot notification section."""
    cfg = config_dict if isinstance(config_dict, dict) else {}
    enabled = bool(cfg.get(KEY_ENABLED, False))
    mode = str(cfg.get(KEY_MODE) or "").strip()
    app_id = str(cfg.get(KEY_QQ_APP_ID) or "").strip()
    has_secret = has_secret_value(cfg.get(KEY_QQ_CLIENT_SECRET))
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
        f"AppID：{app_id or '未绑定'} ｜ 密钥：{'已加密保存' if has_secret else '未配置'}\n"
        f"接收目标：{target_text}"
    )


def format_wechat_summary(config_dict: dict[str, Any] | None) -> str:
    """Build a non-sensitive Chinese summary for the WeChat iLink notification section."""
    cfg = config_dict if isinstance(config_dict, dict) else {}
    enabled = bool(cfg.get(KEY_ENABLED, False))
    mode = str(cfg.get(KEY_MODE) or "").strip()
    base_url = sanitize_url_for_display(cfg.get(KEY_WECHAT_BASE_URL) or ILINK_DEFAULT_BASE_URL)
    has_bot_token = has_secret_value(cfg.get(KEY_WECHAT_BOT_TOKEN))
    user_id = str(cfg.get(KEY_WECHAT_USER_ID) or "").strip()
    has_context_token = has_secret_value(cfg.get(KEY_WECHAT_CONTEXT_TOKEN))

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
        f"Bot Token：{'已加密保存' if has_bot_token else '未配置'} ｜ 会话令牌：{'已加密保存' if has_context_token else '未配置'}\n"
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
    has_key = has_secret_value(cfg.get(KEY_AI_API_KEY))

    switch_text = "已开启（仅在常规恢复失败时兜底启用）" if enabled else "未开启（默认关闭）"
    return (
        f"兜底开关：{switch_text}\n"
        f"协议：{protocol} ｜ 模型：{model or '未配置'}\n"
        f"接口：{api_url} ｜ API Key：{'已加密保存' if has_key else '未配置'}"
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


def _create_form_layout() -> QFormLayout:
    form = QFormLayout()
    form.setContentsMargins(0, 0, 0, 0)
    form.setHorizontalSpacing(12)
    form.setVerticalSpacing(8)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return form


def _set_combo_value(combo: QComboBox, value: Any, default: str) -> None:
    text = str(value or "").strip()
    idx = combo.findText(text)
    if idx < 0:
        idx = combo.findText(default)
    combo.setCurrentIndex(idx if idx >= 0 else 0)


def _clamp_float(value: Any, default: float, low: float, high: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = default
    return max(low, min(high, parsed))


def _clamp_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(low, min(high, parsed))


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


def _get_writable_ai_config() -> Any:
    """Resolve writable global config object for AI recovery settings."""
    try:
        from ok import og

        for owner in (
            getattr(getattr(og, "app", None), "global_config", None),
            getattr(og, "global_config", None),
            getattr(getattr(og, "ok", None), "global_config", None),
        ):
            if owner is not None:
                found = owner.get_config(AI_RECOVERY_OPTION_NAME)
                if found is not None:
                    return found
    except Exception:
        pass
    return get_ai_recovery_config()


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
    """Unified native desktop tab for remote notifications and smart fault recovery."""

    icon = getattr(Icon, "NOTIFICATION", Icon.APPLICATION)

    qq_state_received = Signal(object)
    wechat_state_received = Signal(object)
    notify_probe_finished = Signal(str, bool, str)
    ai_probe_finished = Signal(bool, str)

    def __init__(
        self,
        *,
        qq_binder: QQBotQrBinder | None = None,
        wechat_binder: WechatIlinkQrBinder | None = None,
        qq_config_getter: Callable[[], Any] | None = None,
        ai_config_getter: Callable[[], Any] | None = None,
        test_notify_fn: Callable[..., tuple[bool, str]] = send_test_notification,
        test_ai_fn: Callable[..., tuple[bool, str]] = test_ai_recovery_connection,
        exit_event: Any = None,
    ) -> None:
        super().__init__()
        self._stop_event = threading.Event()
        self._closed = False
        self._exit_event = exit_event if exit_event is not None else _resolve_exit_event()
        self._qq_config_getter = qq_config_getter or _get_writable_qq_config
        self._ai_config_getter = ai_config_getter or _get_writable_ai_config
        self._test_notify_fn = test_notify_fn
        self._test_ai_fn = test_ai_fn

        self._qq_binder = qq_binder if qq_binder is not None else QQBotQrBinder(exit_event=self._exit_event)
        self._wechat_binder = (
            wechat_binder if wechat_binder is not None else WechatIlinkQrBinder(exit_event=self._exit_event)
        )

        self._active_notify_probes: set[str] = set()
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
        self.notify_probe_finished.connect(self._on_notify_probe_finished)
        self.ai_probe_finished.connect(self._on_ai_probe_finished)

        self._build_notify_card()
        self._build_ai_card()
        self._load_forms_from_config()
        self.refresh_summaries()

        stopper = self._stopper
        self.destroyed.connect(lambda _obj=None: stopper.stop())

    @property
    def name(self) -> str:
        return "通知与自愈"

    @property
    def add_after_default_tabs(self) -> bool:
        return True

    def _make_password_field(
        self,
        parent: QWidget,
        placeholder: str,
        on_clear: Callable[[], None],
        on_return: Callable[[], Any],
    ) -> tuple[QHBoxLayout, QLineEdit, QPushButton]:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        line_edit = QLineEdit(parent)
        line_edit.setEchoMode(QLineEdit.EchoMode.Password)
        line_edit.setPlaceholderText(placeholder)
        line_edit.returnPressed.connect(lambda: on_return())
        clear_btn = _create_button("清除", variant="secondary", parent=parent)
        clear_btn.clicked.connect(lambda _checked=False: on_clear())
        row.addWidget(line_edit, 1)
        row.addWidget(clear_btn)
        return row, line_edit, clear_btn

    def _build_notify_card(self) -> None:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # 1) Top basic controls
        top_row = QHBoxLayout()
        top_row.setSpacing(12)
        self.notify_enabled_check = QCheckBox("启用远程通知", container)
        self.notify_mode_combo = QComboBox(container)
        for mode in _NOTIFY_MODES:
            self.notify_mode_combo.addItem(mode)
        self.notify_mode_combo.currentIndexChanged.connect(self._on_notify_mode_changed)
        top_row.addWidget(self.notify_enabled_check)
        top_row.addWidget(_create_label("通道协议", role="secondary", word_wrap=False, parent=container))
        top_row.addWidget(self.notify_mode_combo)
        top_row.addStretch(1)
        layout.addLayout(top_row)

        toggles_row = QHBoxLayout()
        toggles_row.setSpacing(16)
        self.notify_attach_img_check = QCheckBox("附带截图", container)
        self.notify_del_local_check = QCheckBox("推图后删本地图", container)
        self.notify_ignore_manual_check = QCheckBox("忽略手动停止", container)
        toggles_row.addWidget(self.notify_attach_img_check)
        toggles_row.addWidget(self.notify_del_local_check)
        toggles_row.addWidget(self.notify_ignore_manual_check)
        toggles_row.addStretch(1)
        layout.addLayout(toggles_row)

        # 2) Stacked protocol-specific sections
        self.notify_stack = QStackedWidget(container)
        self.notify_stack.addWidget(self._build_qq_page())
        self.notify_stack.addWidget(self._build_wechat_page())
        self.notify_stack.addWidget(self._build_onebot_page())
        self.notify_stack.addWidget(self._build_webhook_page())
        layout.addWidget(self.notify_stack)

        self._notify_secret_widgets: tuple[tuple[str, str, QLineEdit, str], ...] = (
            (KEY_QQ_CLIENT_SECRET, "QQ Bot ClientSecret", self.qq_secret_input, "输入 ClientSecret（本地加密保存）"),
            (KEY_WECHAT_BOT_TOKEN, "微信 iLink Bot Token", self.wechat_bot_token_input, "输入 Bot Token（本地加密保存）"),
            (KEY_WECHAT_CONTEXT_TOKEN, "微信 iLink 会话令牌", self.wechat_context_token_input, "输入会话令牌（本地加密保存）"),
            (KEY_ONEBOT_TOKEN, "OneBot Access Token", self.onebot_token_input, "可选，输入 Access Token（本地加密保存）"),
            (KEY_WEBHOOK_TOKEN, "Webhook Token", self.webhook_token_input, "可选，输入 Webhook Token（本地加密保存）"),
        )

        # 3) Bottom unified save & test bar
        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.notify_save_btn = _create_button("保存通知配置", variant="primary", parent=container)
        self.notify_test_btn = _create_button("检测当前通道通知", variant="secondary", parent=container)
        self.notify_save_btn.clicked.connect(lambda _checked=False: self.save_notify_config())
        self.notify_test_btn.clicked.connect(lambda _checked=False: self.run_notify_test())
        action_row.addWidget(self.notify_save_btn)
        action_row.addWidget(self.notify_test_btn)
        action_row.addStretch(1)
        layout.addLayout(action_row)

        self.notify_test_status_label = _create_label("就绪", role="secondary", word_wrap=True, parent=container)
        layout.addWidget(self.notify_test_status_label)

        self.notify_card = self.add_card("远程通知", container)

    def _build_qq_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(10)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.qq_scan_btn = _create_button("QQ 扫码绑定", variant="primary", parent=page)
        self.qq_claim_btn = _create_button("监听认领 OpenID", variant="secondary", parent=page)
        self.qq_scan_btn.clicked.connect(lambda _checked=False: self.start_qq_bind())
        self.qq_claim_btn.clicked.connect(lambda _checked=False: self.start_qq_claim())
        btn_row.addWidget(self.qq_scan_btn)
        btn_row.addWidget(self.qq_claim_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        qr_row = QHBoxLayout()
        qr_row.setSpacing(14)
        self.qq_qr_label = _make_qr_preview_label(page)
        qr_row.addWidget(self.qq_qr_label, 0, Qt.AlignmentFlag.AlignTop)

        info_col = QVBoxLayout()
        info_col.setSpacing(6)
        self.qq_summary_label = _create_label("", role="body", word_wrap=True, parent=page)
        self.qq_summary_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.qq_status_label = _create_label("就绪", role="secondary", word_wrap=True, parent=page)
        info_col.addWidget(self.qq_summary_label)
        info_col.addWidget(self.qq_status_label)
        info_col.addStretch(1)
        qr_row.addLayout(info_col, 1)
        layout.addLayout(qr_row)

        form = _create_form_layout()
        self.qq_app_id_input = QLineEdit(page)
        self.qq_app_id_input.setPlaceholderText("输入 QQ Bot AppID")

        secret_row, self.qq_secret_input, self.qq_secret_clear_btn = self._make_password_field(
            page,
            "输入 ClientSecret（本地加密保存）",
            lambda: self._clear_notify_secret(KEY_QQ_CLIENT_SECRET, "QQ Bot ClientSecret", self.qq_secret_input),
            self.save_notify_config,
        )

        self.qq_target_type_combo = QComboBox(page)
        for item in _QQ_TARGET_TYPES:
            self.qq_target_type_combo.addItem(item)

        self.qq_target_id_input = QLineEdit(page)
        self.qq_target_id_input.setPlaceholderText("channel_id / group_openid / openid")
        self.qq_sandbox_check = QCheckBox("使用沙箱环境", page)

        form.addRow("AppID", self.qq_app_id_input)
        form.addRow("ClientSecret", secret_row)
        form.addRow("目标类型", self.qq_target_type_combo)
        form.addRow("目标 ID", self.qq_target_id_input)
        form.addRow("", self.qq_sandbox_check)
        layout.addLayout(form)
        return page

    def _build_wechat_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(10)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.wechat_scan_btn = _create_button("微信扫码绑定", variant="primary", parent=page)
        self.wechat_refresh_btn = _create_button("刷新微信会话", variant="secondary", parent=page)
        self.wechat_scan_btn.clicked.connect(lambda _checked=False: self.start_wechat_bind())
        self.wechat_refresh_btn.clicked.connect(lambda _checked=False: self.start_wechat_claim())
        btn_row.addWidget(self.wechat_scan_btn)
        btn_row.addWidget(self.wechat_refresh_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        qr_row = QHBoxLayout()
        qr_row.setSpacing(14)
        self.wechat_qr_label = _make_qr_preview_label(page)
        qr_row.addWidget(self.wechat_qr_label, 0, Qt.AlignmentFlag.AlignTop)

        info_col = QVBoxLayout()
        info_col.setSpacing(6)
        self.wechat_summary_label = _create_label("", role="body", word_wrap=True, parent=page)
        self.wechat_summary_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.wechat_status_label = _create_label("就绪", role="secondary", word_wrap=True, parent=page)
        info_col.addWidget(self.wechat_summary_label)
        info_col.addWidget(self.wechat_status_label)
        info_col.addStretch(1)
        qr_row.addLayout(info_col, 1)
        layout.addLayout(qr_row)

        form = _create_form_layout()
        self.wechat_base_url_input = QLineEdit(page)
        self.wechat_base_url_input.setPlaceholderText(ILINK_DEFAULT_BASE_URL)
        self.wechat_user_id_input = QLineEdit(page)
        self.wechat_user_id_input.setPlaceholderText("扫码发消息自动认领或手动输入")

        bot_tok_row, self.wechat_bot_token_input, self.wechat_bot_token_clear_btn = self._make_password_field(
            page,
            "输入 Bot Token（本地加密保存）",
            lambda: self._clear_notify_secret(KEY_WECHAT_BOT_TOKEN, "微信 iLink Bot Token", self.wechat_bot_token_input),
            self.save_notify_config,
        )
        ctx_tok_row, self.wechat_context_token_input, self.wechat_context_token_clear_btn = self._make_password_field(
            page,
            "输入会话令牌（本地加密保存）",
            lambda: self._clear_notify_secret(
                KEY_WECHAT_CONTEXT_TOKEN,
                "微信 iLink 会话令牌",
                self.wechat_context_token_input,
            ),
            self.save_notify_config,
        )

        form.addRow("服务地址", self.wechat_base_url_input)
        form.addRow("接收用户 ID", self.wechat_user_id_input)
        form.addRow("Bot Token", bot_tok_row)
        form.addRow("会话令牌", ctx_tok_row)
        layout.addLayout(form)
        return page

    def _build_onebot_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(8)

        form = _create_form_layout()
        self.onebot_url_input = QLineEdit(page)
        self.onebot_url_input.setPlaceholderText("http://127.0.0.1:3000")

        self.onebot_target_type_combo = QComboBox(page)
        for item in _ONEBOT_TARGET_TYPES:
            self.onebot_target_type_combo.addItem(item)

        self.onebot_target_id_input = QLineEdit(page)
        self.onebot_target_id_input.setPlaceholderText("目标 QQ 号或群号")

        token_row, self.onebot_token_input, self.onebot_token_clear_btn = self._make_password_field(
            page,
            "可选，输入 Access Token（本地加密保存）",
            lambda: self._clear_notify_secret(KEY_ONEBOT_TOKEN, "OneBot Access Token", self.onebot_token_input),
            self.save_notify_config,
        )

        form.addRow("API 地址", self.onebot_url_input)
        form.addRow("目标类型", self.onebot_target_type_combo)
        form.addRow("目标号码", self.onebot_target_id_input)
        form.addRow("Access Token", token_row)
        layout.addLayout(form)
        return page

    def _build_webhook_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(8)

        form = _create_form_layout()
        self.webhook_url_input = QLineEdit(page)
        self.webhook_url_input.setPlaceholderText("https://example.com/webhook")

        token_row, self.webhook_token_input, self.webhook_token_clear_btn = self._make_password_field(
            page,
            "可选，输入 Webhook Token（本地加密保存）",
            lambda: self._clear_notify_secret(KEY_WEBHOOK_TOKEN, "Webhook Token", self.webhook_token_input),
            self.save_notify_config,
        )

        form.addRow("Webhook 地址", self.webhook_url_input)
        form.addRow("Webhook Token", token_row)
        layout.addLayout(form)
        return page

    def _build_ai_card(self) -> None:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # 1) L0/L1 Focus recovery section
        self.ai_refocus_check = QCheckBox("启用非人工失焦自动切回", container)
        layout.addWidget(self.ai_refocus_check)

        focus_form = _create_form_layout()
        self.ai_human_window_spin = QDoubleSpinBox(container)
        self.ai_human_window_spin.setRange(0.0, 60.0)
        self.ai_human_window_spin.setDecimals(1)
        self.ai_human_window_spin.setSingleStep(0.5)
        self.ai_human_window_spin.setSuffix(" 秒")

        self.ai_human_idle_spin = QDoubleSpinBox(container)
        self.ai_human_idle_spin.setRange(0.0, 3600.0)
        self.ai_human_idle_spin.setDecimals(1)
        self.ai_human_idle_spin.setSingleStep(1.0)
        self.ai_human_idle_spin.setSuffix(" 秒")

        focus_form.addRow("人工操作判定窗口", self.ai_human_window_spin)
        focus_form.addRow("人工切窗空闲自动切回", self.ai_human_idle_spin)
        layout.addLayout(focus_form)

        # 2) L2 AI visual fallback section (API URL and API Key directly adjacent)
        self.ai_enabled_check = QCheckBox("启用 AI 视觉故障接管（仅在常规恢复失败时兜底启用）", container)
        layout.addWidget(self.ai_enabled_check)

        self.ai_summary_label = _create_label("", role="body", word_wrap=True, parent=container)
        layout.addWidget(self.ai_summary_label)

        self.ai_form_layout = _create_form_layout()
        self.ai_protocol_combo = QComboBox(container)
        for proto in _AI_PROTOCOLS:
            self.ai_protocol_combo.addItem(proto)

        self.ai_url_input = QLineEdit(container)
        self.ai_url_input.setPlaceholderText("支持基地址或完整端点，如 https://api.openai.com/v1")

        ai_key_row, self.ai_key_input, self.ai_key_clear_btn = self._make_password_field(
            container,
            _AI_KEY_EMPTY_PLACEHOLDER,
            self.clear_ai_api_key,
            self.save_ai_config,
        )

        self.ai_model_input = QLineEdit(container)
        self.ai_model_input.setPlaceholderText("如 gpt-4o / gpt-4.1 / qwen-vl-max")

        self.ai_max_steps_spin = QSpinBox(container)
        self.ai_max_steps_spin.setRange(1, 20)

        self.ai_max_interventions_spin = QSpinBox(container)
        self.ai_max_interventions_spin.setRange(1, 20)

        self.ai_timeout_spin = QDoubleSpinBox(container)
        self.ai_timeout_spin.setRange(3.0, 120.0)
        self.ai_timeout_spin.setDecimals(1)
        self.ai_timeout_spin.setSingleStep(1.0)
        self.ai_timeout_spin.setSuffix(" 秒")

        self.ai_form_layout.addRow("接口协议", self.ai_protocol_combo)
        self.ai_form_layout.addRow("AI API 地址", self.ai_url_input)
        self.ai_form_layout.addRow("AI API Key", ai_key_row)
        self.ai_form_layout.addRow("AI 模型名称", self.ai_model_input)
        self.ai_form_layout.addRow("单次故障最大步数", self.ai_max_steps_spin)
        self.ai_form_layout.addRow("单次任务最大介入次数", self.ai_max_interventions_spin)
        self.ai_form_layout.addRow("单次请求超时", self.ai_timeout_spin)
        layout.addLayout(self.ai_form_layout)

        # 3) Bottom unified save & probe bar
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.ai_save_btn = _create_button("保存恢复配置", variant="primary", parent=container)
        self.ai_test_btn = _create_button("检测 AI 恢复是否生效", variant="secondary", parent=container)
        self.ai_save_btn.clicked.connect(lambda _checked=False: self.save_ai_config())
        self.ai_test_btn.clicked.connect(lambda _checked=False: self.run_ai_probe())
        btn_row.addWidget(self.ai_save_btn)
        btn_row.addWidget(self.ai_test_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self.ai_status_label = _create_label("未检测", role="secondary", word_wrap=True, parent=container)
        layout.addWidget(self.ai_status_label)

        self.ai_card = self.add_card("智能故障恢复与 AI 兜底", container)

    def _on_notify_mode_changed(self, index: int) -> None:
        if 0 <= index < self.notify_stack.count():
            self.notify_stack.setCurrentIndex(index)
            for i in range(self.notify_stack.count()):
                w = self.notify_stack.widget(i)
                if w is not None:
                    policy = (
                        QSizePolicy.Policy.Preferred
                        if i == index
                        else QSizePolicy.Policy.Ignored
                    )
                    w.setSizePolicy(QSizePolicy.Policy.Expanding, policy)
            self.notify_stack.adjustSize()

    def _sync_qq_bound_fields(self, cfg: dict[str, Any], *, sync_active_mode: bool) -> None:
        if sync_active_mode:
            self.notify_enabled_check.setChecked(bool(cfg.get(KEY_ENABLED, False)))
            _set_combo_value(self.notify_mode_combo, cfg.get(KEY_MODE), MODE_QQ_OAUTH)
            self._on_notify_mode_changed(self.notify_mode_combo.currentIndex())
        self.qq_app_id_input.setText(str(cfg.get(KEY_QQ_APP_ID) or "").strip())
        _set_combo_value(self.qq_target_type_combo, cfg.get(KEY_QQ_TARGET_TYPE), QQ_TARGET_CHANNEL)
        self.qq_target_id_input.setText(str(cfg.get(KEY_QQ_TARGET_ID) or "").strip())
        self.qq_sandbox_check.setChecked(bool(cfg.get(KEY_QQ_SANDBOX, False)))

    def _sync_wechat_bound_fields(self, cfg: dict[str, Any], *, sync_active_mode: bool) -> None:
        if sync_active_mode:
            self.notify_enabled_check.setChecked(bool(cfg.get(KEY_ENABLED, False)))
            _set_combo_value(self.notify_mode_combo, cfg.get(KEY_MODE), MODE_WECHAT_ILINK)
            self._on_notify_mode_changed(self.notify_mode_combo.currentIndex())
        self.wechat_base_url_input.setText(str(cfg.get(KEY_WECHAT_BASE_URL) or ILINK_DEFAULT_BASE_URL).strip())
        self.wechat_user_id_input.setText(str(cfg.get(KEY_WECHAT_USER_ID) or "").strip())

    def _sync_notify_form_from_config(self, qq_cfg: Any) -> None:
        defaults = qq_bot_ext_options.default_config
        cfg = dict(defaults)
        if isinstance(qq_cfg, dict):
            cfg.update(qq_cfg)

        self.notify_enabled_check.setChecked(bool(cfg.get(KEY_ENABLED, False)))
        _set_combo_value(self.notify_mode_combo, cfg.get(KEY_MODE), MODE_ONEBOT)
        self._on_notify_mode_changed(self.notify_mode_combo.currentIndex())

        self.notify_attach_img_check.setChecked(bool(cfg.get(KEY_ATTACH_SCREENSHOT, True)))
        self.notify_del_local_check.setChecked(bool(cfg.get(KEY_DELETE_LOCAL_AFTER_PUSH, True)))
        self.notify_ignore_manual_check.setChecked(bool(cfg.get(KEY_IGNORE_MANUAL_STOP, True)))

        self._sync_qq_bound_fields(cfg, sync_active_mode=False)
        self._sync_wechat_bound_fields(cfg, sync_active_mode=False)

        self.onebot_url_input.setText(str(cfg.get(KEY_ONEBOT_URL) or defaults[KEY_ONEBOT_URL]).strip())
        _set_combo_value(self.onebot_target_type_combo, cfg.get(KEY_ONEBOT_TARGET_TYPE), ONEBOT_PRIVATE)
        self.onebot_target_id_input.setText(str(cfg.get(KEY_ONEBOT_TARGET_ID) or "").strip())

        self.webhook_url_input.setText(str(cfg.get(KEY_WEBHOOK_URL) or "").strip())

    def _sync_ai_form_from_config(self, ai_cfg: Any) -> None:
        cfg = dict(DEFAULT_AI_RECOVERY_CONFIG)
        if isinstance(ai_cfg, dict):
            cfg.update(ai_cfg)

        self.ai_refocus_check.setChecked(bool(cfg.get(KEY_AUTO_REFOCUS, True)))
        self.ai_human_window_spin.setValue(
            _clamp_float(cfg.get(KEY_HUMAN_WINDOW_SEC), 3.0, 0.0, 60.0)
        )
        self.ai_human_idle_spin.setValue(
            _clamp_float(cfg.get(KEY_HUMAN_IDLE_RESUME_SEC), 15.0, 0.0, 3600.0)
        )
        self.ai_enabled_check.setChecked(bool(cfg.get(KEY_AI_ENABLED, False)))
        _set_combo_value(self.ai_protocol_combo, cfg.get(KEY_AI_PROTOCOL), PROTOCOL_AUTO)
        self.ai_url_input.setText(str(cfg.get(KEY_AI_API_URL) or "").strip())
        self.ai_model_input.setText(str(cfg.get(KEY_AI_MODEL) or "").strip())
        self.ai_max_steps_spin.setValue(_clamp_int(cfg.get(KEY_AI_MAX_STEPS), 5, 1, 20))
        self.ai_max_interventions_spin.setValue(_clamp_int(cfg.get(KEY_AI_MAX_INTERVENTIONS), 3, 1, 20))
        self.ai_timeout_spin.setValue(_clamp_float(cfg.get(KEY_AI_TIMEOUT_SEC), 20.0, 3.0, 120.0))

    def _load_forms_from_config(self) -> None:
        self._sync_notify_form_from_config(self._qq_config_getter())
        self._sync_ai_form_from_config(self._ai_config_getter())

    def _refresh_secret_placeholders(self, qq_cfg: Any, ai_cfg: Any) -> None:
        qcfg = qq_cfg if isinstance(qq_cfg, dict) else {}
        for key, _label, line_edit, empty_placeholder in self._notify_secret_widgets:
            configured = has_secret_value(qcfg.get(key))
            line_edit.setPlaceholderText(
                _NOTIFY_SECRET_SAVED_PLACEHOLDER if configured else empty_placeholder
            )

        acfg = ai_cfg if isinstance(ai_cfg, dict) else {}
        ai_configured = has_secret_value(acfg.get(KEY_AI_API_KEY))
        self.ai_key_input.setPlaceholderText(
            _AI_KEY_SAVED_PLACEHOLDER if ai_configured else _AI_KEY_EMPTY_PLACEHOLDER
        )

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

    def _clear_notify_secret(self, key: str, label: str, line_edit: QLineEdit) -> None:
        cfg = self._qq_config_getter()
        if not isinstance(cfg, dict):
            line_edit.clear()
            self.notify_test_status_label.setText("未读取到通知配置，无法清除凭据")
            return
        cfg[key] = ""
        _persist_config_if_supported(cfg)
        line_edit.clear()
        self.refresh_summaries()
        self.notify_test_status_label.setText(f"{label} 已清除")

    def save_notify_config(self, *, silent: bool = False) -> bool:
        cfg = self._qq_config_getter()
        if not isinstance(cfg, dict):
            for _key, _label, line_edit, _ph in self._notify_secret_widgets:
                line_edit.clear()
            self.notify_test_status_label.setText("未读取到通知配置，无法保存")
            return False

        # Validate & protect all non-empty password inputs before mutating config.
        protected_updates: dict[str, str] = {}
        for key, label, line_edit, _ph in self._notify_secret_widgets:
            raw = line_edit.text().strip()
            if not raw:
                continue
            try:
                protected_updates[key] = protect_secret(raw)
            except Exception as exc:
                line_edit.clear()
                self.notify_test_status_label.setText(f"{label} 加密保存失败 ({type(exc).__name__})")
                return False

        cfg[KEY_ENABLED] = self.notify_enabled_check.isChecked()
        cfg[KEY_MODE] = self.notify_mode_combo.currentText()
        cfg[KEY_ATTACH_SCREENSHOT] = self.notify_attach_img_check.isChecked()
        cfg[KEY_DELETE_LOCAL_AFTER_PUSH] = self.notify_del_local_check.isChecked()
        cfg[KEY_IGNORE_MANUAL_STOP] = self.notify_ignore_manual_check.isChecked()

        cfg[KEY_QQ_APP_ID] = self.qq_app_id_input.text().strip()
        cfg[KEY_QQ_TARGET_TYPE] = self.qq_target_type_combo.currentText()
        cfg[KEY_QQ_TARGET_ID] = self.qq_target_id_input.text().strip()
        cfg[KEY_QQ_SANDBOX] = self.qq_sandbox_check.isChecked()

        cfg[KEY_WECHAT_BASE_URL] = self.wechat_base_url_input.text().strip() or ILINK_DEFAULT_BASE_URL
        cfg[KEY_WECHAT_USER_ID] = self.wechat_user_id_input.text().strip()

        cfg[KEY_ONEBOT_URL] = self.onebot_url_input.text().strip()
        cfg[KEY_ONEBOT_TARGET_TYPE] = self.onebot_target_type_combo.currentText()
        cfg[KEY_ONEBOT_TARGET_ID] = self.onebot_target_id_input.text().strip()

        cfg[KEY_WEBHOOK_URL] = self.webhook_url_input.text().strip()

        for key, _label, line_edit, _ph in self._notify_secret_widgets:
            if key in protected_updates:
                cfg[key] = protected_updates[key]
                line_edit.clear()

        _persist_config_if_supported(cfg)
        self.refresh_summaries()
        if not silent:
            self.notify_test_status_label.setText("通知配置已保存")
        return True

    def save_ai_config(self, *, silent: bool = False) -> bool:
        cfg = self._ai_config_getter()
        if not isinstance(cfg, dict):
            self.ai_key_input.clear()
            self.ai_status_label.setText("未读取到 AI 恢复配置，无法保存")
            return False

        raw_key = self.ai_key_input.text().strip()
        protected_key: str | None = None
        if raw_key:
            try:
                protected_key = protect_secret(raw_key)
            except Exception as exc:
                self.ai_key_input.clear()
                self.ai_status_label.setText(f"AI API Key 加密保存失败 ({type(exc).__name__})")
                return False

        cfg[KEY_AUTO_REFOCUS] = self.ai_refocus_check.isChecked()
        cfg[KEY_HUMAN_WINDOW_SEC] = float(self.ai_human_window_spin.value())
        cfg[KEY_HUMAN_IDLE_RESUME_SEC] = float(self.ai_human_idle_spin.value())
        cfg[KEY_AI_ENABLED] = self.ai_enabled_check.isChecked()
        cfg[KEY_AI_PROTOCOL] = self.ai_protocol_combo.currentText()
        cfg[KEY_AI_API_URL] = self.ai_url_input.text().strip()
        cfg[KEY_AI_MODEL] = self.ai_model_input.text().strip()
        cfg[KEY_AI_MAX_STEPS] = int(self.ai_max_steps_spin.value())
        cfg[KEY_AI_MAX_INTERVENTIONS] = int(self.ai_max_interventions_spin.value())
        cfg[KEY_AI_TIMEOUT_SEC] = float(self.ai_timeout_spin.value())

        if protected_key is not None:
            cfg[KEY_AI_API_KEY] = protected_key
            self.ai_key_input.clear()

        _persist_config_if_supported(cfg)
        self.refresh_summaries()
        if not silent:
            self.ai_status_label.setText("恢复配置已保存")
        return True

    def save_ai_api_key(self) -> bool:
        if not self.ai_key_input.text().strip():
            self.ai_status_label.setText("请先输入 AI API Key")
            return False
        if not self.save_ai_config(silent=True):
            return False
        self.ai_status_label.setText("AI API Key 已加密保存")
        return True

    def clear_ai_api_key(self) -> None:
        cfg = self._ai_config_getter()
        if not isinstance(cfg, dict):
            self.ai_key_input.clear()
            self.ai_status_label.setText("未读取到 AI 恢复配置，无法清除密钥")
            return
        cfg[KEY_AI_API_KEY] = ""
        _persist_config_if_supported(cfg)
        self.ai_key_input.clear()
        self.refresh_summaries()
        self.ai_status_label.setText("AI API Key 已清除")

    def refresh_summaries(self) -> None:
        qq_cfg = self._qq_config_getter()
        ai_cfg = self._ai_config_getter()
        if isinstance(qq_cfg, dict):
            migrate_plaintext_secrets(qq_cfg, NOTIFICATION_SECRET_KEYS)
        if isinstance(ai_cfg, dict):
            migrate_plaintext_secrets(ai_cfg, AI_RECOVERY_SECRET_KEYS)
        self.qq_summary_label.setText(format_qq_summary(qq_cfg))
        self.wechat_summary_label.setText(format_wechat_summary(qq_cfg))
        self.ai_summary_label.setText(format_ai_summary(ai_cfg))
        self._refresh_secret_placeholders(qq_cfg, ai_cfg)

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
        sandbox = self.qq_sandbox_check.isChecked()
        self.qq_status_label.setText("正在获取 QQ 绑定二维码...")
        self._set_qr_image(self.qq_qr_label, None, "正在生成二维码...")
        self._qq_binder.start(self._emit_qq_state, sandbox=sandbox)

    def start_qq_claim(self) -> None:
        cfg = self._qq_config_getter()
        if not isinstance(cfg, dict):
            self.qq_secret_input.clear()
            self.qq_status_label.setText("未读取到通知配置，无法监听认领 OpenID")
            return
        raw_app_id = self.qq_app_id_input.text().strip()
        raw_secret = self.qq_secret_input.text().strip()
        if raw_secret:
            try:
                protected_secret = protect_secret(raw_secret)
            except Exception as exc:
                self.qq_secret_input.clear()
                self.qq_status_label.setText(f"QQ Bot ClientSecret 加密保存失败 ({type(exc).__name__})")
                return
            if raw_app_id:
                cfg[KEY_QQ_APP_ID] = raw_app_id
            cfg[KEY_QQ_CLIENT_SECRET] = protected_secret
            _persist_config_if_supported(cfg)
            self.qq_secret_input.clear()
            self.refresh_summaries()
        app_id = raw_app_id or str(cfg.get(KEY_QQ_APP_ID) or "").strip()
        app_secret = unprotect_secret(cfg.get(KEY_QQ_CLIENT_SECRET))
        sandbox = self.qq_sandbox_check.isChecked()
        if not app_id or not app_secret:
            self.qq_status_label.setText("请先完成「QQ 扫码绑定」或填写 AppID 与 ClientSecret")
            return
        self.qq_status_label.setText("正在监听 QQ 机器人消息，请在 QQ 给机器人发送任意消息...")
        self._set_qr_image(self.qq_qr_label, None, "等待发消息认领 OpenID")
        self._qq_binder.start_claim_openid(app_id, app_secret, self._emit_qq_state, sandbox=sandbox)

    def start_wechat_bind(self) -> None:
        base_url = self.wechat_base_url_input.text().strip() or ILINK_DEFAULT_BASE_URL
        try:
            validated_url = validate_ilink_base_url(base_url)
        except ValueError as exc:
            self._set_qr_image(self.wechat_qr_label, None, "服务地址无效")
            self.wechat_status_label.setText(f"微信服务地址无效：{exc}")
            return
        self.wechat_status_label.setText("正在获取微信绑定二维码...")
        self._set_qr_image(self.wechat_qr_label, None, "正在生成二维码...")
        try:
            self._wechat_binder.start(self._emit_wechat_state, base_url=validated_url)
        except ValueError as exc:
            self._set_qr_image(self.wechat_qr_label, None, "服务地址无效")
            self.wechat_status_label.setText(f"微信服务地址无效：{exc}")

    def start_wechat_claim(self) -> None:
        cfg = self._qq_config_getter()
        if not isinstance(cfg, dict):
            self.wechat_bot_token_input.clear()
            self.wechat_status_label.setText("未读取到通知配置，无法刷新微信会话")
            return
        raw_token = self.wechat_bot_token_input.text().strip()
        if raw_token:
            try:
                protected_token = protect_secret(raw_token)
            except Exception as exc:
                self.wechat_bot_token_input.clear()
                self.wechat_status_label.setText(f"微信 iLink Bot Token 加密保存失败 ({type(exc).__name__})")
                return
            cfg[KEY_WECHAT_BOT_TOKEN] = protected_token
            _persist_config_if_supported(cfg)
            self.wechat_bot_token_input.clear()
            self.refresh_summaries()
        bot_token = unprotect_secret(cfg.get(KEY_WECHAT_BOT_TOKEN))
        base_url = (
            self.wechat_base_url_input.text().strip()
            or str(cfg.get(KEY_WECHAT_BASE_URL) or ILINK_DEFAULT_BASE_URL).strip()
        )
        if not bot_token:
            self.wechat_status_label.setText("请先完成「微信扫码绑定」或填写 Bot Token")
            return
        try:
            validated_url = validate_ilink_base_url(base_url)
        except ValueError as exc:
            self._set_qr_image(self.wechat_qr_label, None, "服务地址无效")
            self.wechat_status_label.setText(f"微信服务地址无效：{exc}")
            return
        self.wechat_status_label.setText("正在等待微信入站消息，请在微信给机器人发送任意消息...")
        self._set_qr_image(self.wechat_qr_label, None, "等待发消息刷新会话")
        try:
            self._wechat_binder.start_claim_session(bot_token, validated_url, self._emit_wechat_state)
        except ValueError as exc:
            self._set_qr_image(self.wechat_qr_label, None, "服务地址无效")
            self.wechat_status_label.setText(f"微信服务地址无效：{exc}")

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
            cfg = self._qq_config_getter()
            if isinstance(state.credentials, dict) and cfg is not None:
                try:
                    prev_enabled = bool(cfg.get(KEY_ENABLED, False))
                    prev_mode = cfg.get(KEY_MODE)
                    apply_qq_bind_result(cfg, state.credentials, enable=False)
                    if prev_enabled and prev_mode and prev_mode != MODE_QQ_OAUTH:
                        cfg[KEY_MODE] = prev_mode
                    _persist_config_if_supported(cfg)
                    self._sync_qq_bound_fields(cfg, sync_active_mode=False)
                except Exception:
                    pass
            self._set_qr_image(self.qq_qr_label, None, "等待发消息认领 OpenID")
            self.qq_status_label.setText(state.message or "请在 QQ 给机器人发送任意消息以认领 OpenID")
            self.refresh_summaries()
            return
        if status == STATUS_BOUND:
            cfg = self._qq_config_getter()
            if isinstance(state.credentials, dict) and cfg is not None:
                try:
                    apply_qq_bind_result(cfg, state.credentials, enable=True)
                    _persist_config_if_supported(cfg)
                    self._sync_qq_bound_fields(cfg, sync_active_mode=True)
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
            cfg = self._qq_config_getter()
            if isinstance(state.credentials, dict) and cfg is not None:
                try:
                    prev_enabled = bool(cfg.get(KEY_ENABLED, False))
                    prev_mode = cfg.get(KEY_MODE)
                    apply_wechat_bind_result(cfg, state.credentials, enable=False)
                    if prev_enabled and prev_mode and prev_mode != MODE_WECHAT_ILINK:
                        cfg[KEY_MODE] = prev_mode
                    _persist_config_if_supported(cfg)
                    self._sync_wechat_bound_fields(cfg, sync_active_mode=False)
                except Exception:
                    pass
            self._set_qr_image(self.wechat_qr_label, None, "等待发消息认领会话")
            self.wechat_status_label.setText(state.message or "请在微信给机器人发送任意消息以完成会话认领")
            self.refresh_summaries()
            return
        if status == STATUS_BOUND:
            cfg = self._qq_config_getter()
            if isinstance(state.credentials, dict) and cfg is not None:
                try:
                    apply_wechat_bind_result(cfg, state.credentials, enable=True)
                    _persist_config_if_supported(cfg)
                    self._sync_wechat_bound_fields(cfg, sync_active_mode=True)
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

    def _start_notify_probe(self, target_mode: str, *, status_target: str = "unified") -> None:
        if self._closed or status_target in self._active_notify_probes:
            return
        if not self.save_notify_config(silent=True):
            return
        cfg = self._qq_config_getter()
        snapshot = dict(cfg) if isinstance(cfg, dict) else {}
        self._active_notify_probes.add(status_target)
        self.notify_test_btn.setEnabled(False)
        pending_text = f"正在发送 {target_mode} 测试通知..."
        self.notify_test_status_label.setText(pending_text)
        if status_target == "qq":
            self.qq_status_label.setText(pending_text)
        elif status_target == "wechat":
            self.wechat_status_label.setText(pending_text)

        def _worker() -> None:
            try:
                ok, msg = self._test_notify_fn(snapshot, mode=target_mode)
                if ok:
                    if not snapshot.get(KEY_ENABLED, False):
                        msg = f"{msg}（当前通知总开关未开启）"
                    elif snapshot.get(KEY_MODE) != target_mode:
                        msg = f"{msg}（当前生效协议为 {snapshot.get(KEY_MODE) or '未设置'}）"
            except Exception as exc:
                ok, msg = False, f"{target_mode} 测试通知异常 ({type(exc).__name__})"
            if not (self._closed or self._stop_event.is_set()):
                try:
                    self.notify_probe_finished.emit(status_target, bool(ok), str(msg))
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, name="ok-nsh-notify-probe", daemon=True).start()

    def run_notify_test(self) -> None:
        target_mode = self.notify_mode_combo.currentText() or MODE_ONEBOT
        self._start_notify_probe(target_mode, status_target="unified")

    def run_qq_test(self) -> None:
        self._start_notify_probe(MODE_QQ_OAUTH, status_target="qq")

    def run_wechat_test(self) -> None:
        self._start_notify_probe(MODE_WECHAT_ILINK, status_target="wechat")

    def _on_notify_probe_finished(self, status_target: str, ok: bool, message: str) -> None:
        self._active_notify_probes.discard(status_target)
        if self._closed:
            return
        if not self._active_notify_probes:
            self.notify_test_btn.setEnabled(True)
        prefix = "检测通过：" if ok else "检测失败："
        rendered = f"{prefix}{message}"
        self.notify_test_status_label.setText(rendered)
        if status_target == "qq":
            self.qq_status_label.setText(rendered)
        elif status_target == "wechat":
            self.wechat_status_label.setText(rendered)
        self.refresh_summaries()

    def run_ai_probe(self) -> None:
        if self._ai_probing or self._closed:
            return
        if not self.save_ai_config(silent=True):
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
