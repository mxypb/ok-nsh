"""Unified structured notification reporter shared by all ok-nsh tasks."""
from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
from ok.util.logger import Logger

from .qq_notifier import MANUAL_STOP_KEY

logger = Logger.get_logger(__name__)

MANUAL_STOP_PARAM = MANUAL_STOP_KEY


def format_task_notification(
    task_name: str,
    *,
    status: str,
    detail: str,
    progress: str | None = None,
    now: datetime | None = None,
) -> str:
    timestamp = (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"【{status}】{task_name}",
        f"详情：{detail}",
    ]
    if progress:
        lines.append(f"进度：{progress}")
    lines.append(f"时间：{timestamp}")
    return "\n".join(lines)


def notify_task_event(
    task: Any,
    *,
    status: str,
    detail: str,
    title: str | None = None,
    progress: str | None = None,
    frame: Any = None,
    error: bool = False,
    manual_stop: bool = False,
    tray: bool = True,
) -> str:
    """Emit a structured notification through BaseTask.notification without modifying ok-script."""
    task_name = str(getattr(task, "name", "") or "ok-nsh 任务")
    body = format_task_notification(task_name, status=status, detail=detail, progress=progress)
    resolved_title = title or f"{task_name} - {status}"
    params = {MANUAL_STOP_PARAM: True} if manual_stop else None
    images = [frame] if isinstance(frame, np.ndarray) and frame.size > 0 else None

    notifier = getattr(task, "notification", None)
    if callable(notifier):
        # MainWindow / HeadlessApp execute `translated_message.format(**params)` when params is truthy.
        # Escape literal braces so details containing `{...}` never crash upstream formatting.
        emit_body = body.replace("{", "{{").replace("}", "}}") if params is not None else body
        kwargs: dict[str, Any] = {
            "title": resolved_title,
            "error": error,
            "tray": tray,
            "screenshot": False,
        }
        if params is not None:
            kwargs["params"] = params
        if images is not None:
            kwargs["images"] = images
        try:
            notifier(emit_body, **kwargs)
        except TypeError:
            # Compatibility fallback for simplified mock task.notification signatures in tests.
            try:
                notifier(body, title=resolved_title, error=error, tray=tray)
            except Exception as exc:
                logger.warning(f"任务通知回退发送异常 ({type(exc).__name__})")
        except Exception as exc:
            logger.warning(f"任务通知发送异常 ({type(exc).__name__})")
    return body
