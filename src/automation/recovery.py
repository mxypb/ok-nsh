"""Retry transient interruptions without restarting the workflow or its count."""
import random

from .farm_flow import FarmInterrupted, RecoveryExhausted


class Recovery:
    def __init__(self, wait, cancelled, report, release, restore=lambda: None, rng=None):
        self.wait = wait
        self.cancelled = cancelled
        self.report = report
        self.release = release
        self.restore = restore
        self.rng = rng or random.Random()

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
                    raise RecoveryExhausted("recovery", f"已停止运行：重试 3 次仍未恢复。{error.description}") from error
                delay = self.rng.uniform(2.0, 3.0)
                self.report("retry", attempt=attempt + 1, limit=3, delay=delay,
                            message=str(error))
                self.wait(delay)
            else:
                if attempt:
                    self.report("recovered", attempt=attempt)
                return result
