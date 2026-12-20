"""Retry transient interruptions without restarting the workflow or its count."""
import random

from .farm_flow import FarmError, FarmInterrupted, RecoveryExhausted


class Recovery:
    def __init__(self, wait, cancelled, report, release, restore=lambda: None, rng=None, *, ai_fallback=None):
        self.wait = wait
        self.cancelled = cancelled
        self.report = report
        self.release = release
        self.restore = restore
        self.rng = rng or random.Random()
        self.ai_fallback = ai_fallback

    def execute(self, operation):
        for attempt in range(4):  # Initial attempt, then exactly three retries.
            self.cancelled()
            try:
                if attempt:
                    self.restore()
                result = operation()
            except FarmInterrupted as error:
                self.release()
                self.cancelled()
                if attempt == 3:
                    if callable(self.ai_fallback):
                        outcome = self.ai_fallback(error)
                        if outcome is not None and getattr(outcome, "recovered", False):
                            self.report("ai_recovered", reason=getattr(outcome, "reason", ""))
                            self.cancelled()
                            try:
                                return operation()
                            except FarmInterrupted as retry_error:
                                self.release()
                                self.cancelled()
                                raise RecoveryExhausted(
                                    "recovery",
                                    f"已停止运行：AI 视觉自愈后重试仍未恢复。{retry_error.description}",
                                ) from retry_error
                        if outcome is not None and getattr(outcome, "manual", False):
                            raise FarmError("input", getattr(outcome, "reason", "") or "检测到人工操作，任务已停止") from error
                        extra = getattr(outcome, "reason", "") if outcome is not None else ""
                        suffix = f"（{extra}）" if extra else ""
                        raise RecoveryExhausted(
                            "recovery",
                            f"已停止运行：重试 3 次仍未恢复。{error.description}{suffix}",
                        ) from error
                    raise RecoveryExhausted("recovery", f"已停止运行：重试 3 次仍未恢复。{error.description}") from error
                delay = self.rng.uniform(2.0, 3.0)
                self.report("retry", attempt=attempt + 1, limit=3, delay=delay,
                            message=str(error))
                self.wait(delay)
            else:
                if attempt:
                    self.report("recovered", attempt=attempt)
                return result
