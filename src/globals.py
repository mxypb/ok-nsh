try:
    from PySide6.QtCore import QObject as _GlobalsBase
except Exception:
    _GlobalsBase = object

from ok import Logger
from ok.core.events import communicate

from src.notifications import QQExtNotificationBridge, get_qq_ext_config
from src.notifications.options import NOTIFICATION_SECRET_KEYS, QQ_BOT_EXT_OPTION_NAME
from src.recovery.options import AI_RECOVERY_OPTION_NAME, AI_RECOVERY_SECRET_KEYS
from src.security import migrate_plaintext_secrets

logger = Logger.get_logger(__name__)


def _migrate_local_secrets() -> None:
    """Silently upgrade any legacy plaintext local secrets to Windows DPAPI ciphertext on startup."""
    try:
        from ok import og

        app = getattr(og, "app", None)
        gc = getattr(app, "global_config", None) or getattr(og, "global_config", None)
        if gc is None:
            return
        qq_cfg = gc.get_config(QQ_BOT_EXT_OPTION_NAME)
        migrate_plaintext_secrets(qq_cfg, NOTIFICATION_SECRET_KEYS)
        ai_cfg = gc.get_config(AI_RECOVERY_OPTION_NAME)
        migrate_plaintext_secrets(ai_cfg, AI_RECOVERY_SECRET_KEYS)
    except Exception as error:
        logger.warning(f"启动自动迁移本地敏感凭据跳过 ({type(error).__name__})")


class Globals(_GlobalsBase):

    def __init__(self, exit_event=None):
        super().__init__()
        self.exit_event = exit_event
        self.qq_notification_bridge = QQExtNotificationBridge(
            get_qq_ext_config,
            exit_event=exit_event,
        )
        self.qq_notification_bridge.attach(communicate)
        if exit_event is not None and hasattr(exit_event, "bind_stop"):
            try:
                exit_event.bind_stop(self)
            except Exception as error:
                logger.warning(f"Globals 绑定退出清理失败 ({type(error).__name__})")
        _migrate_local_secrets()

    def stop(self):
        if self.exit_event is not None and hasattr(self.exit_event, "unbind_stop"):
            try:
                self.exit_event.unbind_stop(self)
            except Exception:
                pass
        bridge = getattr(self, "qq_notification_bridge", None)
        if bridge is not None:
            bridge.stop()
