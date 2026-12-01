"""Native-only capture retries and focus-independent input cleanup."""
import numpy as np


class FrameUnavailable(Exception):
    pass


def normalize_frame(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] not in (3, 4)
            or frame.shape[0] == 0 or frame.shape[1] == 0):
        raise FrameUnavailable("未取得有效的原生 BGR/BGRA 游戏截图")
    # Native backends can return BGRA or a strided array. Keep BGR pixels and
    # dimensions exactly; do not replace capture, resize, or reuse an old frame.
    return np.ascontiguousarray(frame[:, :, :3])


def read_native_frame(task, check, wait, report, *, attempts=3):
    from ok.task import exceptions
    transient = (OSError,) + tuple(
        cls for name in ("CaptureException", "CaptureBusyException")
        if isinstance(cls := getattr(exceptions, name, None), type))
    for index in range(attempts):
        check()
        try:
            frame = task.next_frame()
            check()
            frame = normalize_frame(frame)
        except transient + (FrameUnavailable,) as error:
            check()  # Pause, focus loss and wrong targets must prevent recovery.
            if index + 1 == attempts:
                raise FrameUnavailable(
                    f"原生截图连续 {attempts} 次不可用；{error}") from error
            report(attempt=index+1, limit=attempts-1, reason=str(error))
            wait(.15*(index+1))
        else:
            check()
            return frame


def release_key(interaction, key):
    """Only release input through the selected native interaction's backend."""
    for attempt in range(2):
        try:
            _release_key_once(interaction, key)
        except OSError:
            if attempt:
                raise
        else:
            return


def _release_key_once(interaction, key):
    controller_for = getattr(interaction, "_key_controller", None)
    if callable(controller_for):
        controller, parsed = controller_for(key)
        controller.release(parsed)
    elif any(cls.__name__ == "PyDirectInteraction" for cls in type(interaction).__mro__):
        import pydirectinput
        pydirectinput.keyUp(key)
    else:
        interaction.send_key_up(key)


def release_left_button(interaction):
    if callable(getattr(interaction, "_key_controller", None)):
        from pynput import mouse
        mouse.Controller().release(mouse.Button.left)
    elif any(cls.__name__ == "PyDirectInteraction" for cls in type(interaction).__mro__):
        import pydirectinput
        pydirectinput.mouseUp(button="left")
    else:
        mouse_up = getattr(interaction, "mouse_up", None)
        if callable(mouse_up):
            mouse_up(key="left")
