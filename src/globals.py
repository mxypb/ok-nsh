try:
    from PySide6.QtCore import QObject as _GlobalsBase
except Exception:
    _GlobalsBase = object

from ok import Logger
from ok.core.events import communicate

from src.notifications import QQExtNotificationBridge, get_qq_ext_config

logger = Logger.get_logger(__name__)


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

    def stop(self):
        if self.exit_event is not None and hasattr(self.exit_event, "unbind_stop"):
            try:
                self.exit_event.unbind_stop(self)
            except Exception:
                pass
        bridge = getattr(self, "qq_notification_bridge", None)
        if bridge is not None:
            bridge.stop()
