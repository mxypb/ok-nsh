"""Small, cancellable world-chat loop; no application or capture modifications."""
from dataclasses import dataclass
import math


class ChatStopped(RuntimeError):
    pass


class ChatError(RuntimeError):
    pass


@dataclass(frozen=True)
class ChatSettings:
    text: str
    interval: float = 30.0
    continuous: bool = False
    count: int = 1

    def __post_init__(self):
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("请先设置发言文字")
        if "\n" in self.text or "\r" in self.text:
            raise ValueError("发言文字需为一行，请勿包含换行")
        if isinstance(self.interval, bool) or not isinstance(self.interval, (int, float)):
            raise ValueError("发送间隔必须是大于零的秒数")
        if not math.isfinite(self.interval) or self.interval <= 0:
            raise ValueError("发送间隔必须是大于零的有限秒数")
        if type(self.continuous) is not bool:
            raise ValueError("持续发送必须是开关值")
        if type(self.count) is not int or self.count < 1:
            raise ValueError("发送次数必须是大于零的整数")


class WorldChatFlow:
    """The backend must validate a new world-chat frame inside paste and send."""
    def __init__(self, backend, settings):
        self.backend = backend
        self.settings = settings
        self.sent = 0

    def run(self):
        self.sent = 0
        self.backend.prepare_chat()
        monitor = getattr(self.backend, "monitor_world", self.backend.require_world)
        while self.settings.continuous or self.sent < self.settings.count:
            self.backend.paste_verified(self.settings.text.strip())
            self.backend.submit_once()
            submitted_at = self.backend.now()
            # An uncertain send is never retried: preserve evidence and stop.
            self.backend.verify_submission()
            self.sent += 1
            self.backend.sent_status(self.sent)
            if not self.settings.continuous and self.sent >= self.settings.count:
                return self.sent
            deadline = submitted_at + self.settings.interval
            while self.backend.now() < deadline:
                monitor()
                self.backend.wait(min(.2, max(0, deadline - self.backend.now())))
        return self.sent
