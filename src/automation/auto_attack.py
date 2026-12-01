"""Reusable automatic-attack action and combat-start verification."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Protocol, TypeVar


ObservationT = TypeVar("ObservationT")


class AutoAttackBackend(Protocol):
    def hold(self, key: str, seconds: float, *, restart_on_interrupt: bool = False) -> None: ...
    def sleep(self, seconds: float) -> None: ...
    def now(self) -> float: ...


@dataclass(frozen=True, slots=True)
class AutoAttackSettings:
    key: str = "e"
    hold_seconds: float = 5.0
    observe_seconds: float = 10.0
    poll_interval: float = 0.25
    damage_threshold: float = 99.95

    def __post_init__(self) -> None:
        for name in ("hold_seconds", "observe_seconds", "poll_interval"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive")


class AutoAttackNotStarted(RuntimeError):
    pass


def hold_auto_attack(backend: AutoAttackBackend, settings: AutoAttackSettings,
                     *, status: Callable[[str], None] | None = None) -> None:
    """Trigger the configured automatic attack after entry or revival."""
    if status is not None:
        status("auto_attack")
    backend.hold(settings.key, settings.hold_seconds, restart_on_interrupt=True)


def execute_auto_attack(
    backend: AutoAttackBackend,
    settings: AutoAttackSettings,
    *,
    observe: Callable[[float], ObservationT],
    health: Callable[[ObservationT], float | None],
    finished: Callable[[ObservationT], bool],
    status: Callable[[str], None] | None = None,
    observation_epoch: Callable[[], int] | None = None,
) -> ObservationT:
    """Hold the configured key once, then observe for delayed damage.

    ``observe`` owns domain-specific concerns such as revive handling.  The
    action itself never calls itself recursively, which keeps one invocation
    equal to one key hold. Increment ``observation_epoch`` after an external
    recovery action to grant a fresh observation window for its result.
    """
    hold_auto_attack(backend, settings, status=status)
    deadline = backend.now() + settings.observe_seconds
    epoch = observation_epoch() if observation_epoch is not None else 0
    if status is not None:
        status("combat_check")
    while True:
        current = observe(deadline)
        if observation_epoch is not None:
            current_epoch = observation_epoch()
            if current_epoch != epoch:
                epoch = current_epoch
                deadline = backend.now() + settings.observe_seconds
        value = health(current)
        if finished(current) or (value is not None and value < settings.damage_threshold):
            return current
        remaining = deadline - backend.now()
        if remaining <= 0:
            break
        backend.sleep(min(settings.poll_interval, remaining))
    raise AutoAttackNotStarted("automatic attack did not reduce target health")


__all__ = [
    "AutoAttackBackend",
    "AutoAttackNotStarted",
    "AutoAttackSettings",
    "execute_auto_attack",
    "hold_auto_attack",
]
