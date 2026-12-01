"""Small bridge to the host application's existing capture and screenshot APIs."""
import time


def verify_game_target(task):
    """A task may only operate on the selected native Windows game window."""
    import psutil
    import win32process

    interaction = task.executor.interaction
    window = getattr(interaction, "hwnd_window", None)
    hwnd = getattr(window, "hwnd", 0)
    if not hwnd:
        raise ValueError("请在 ok-nsh 的运行目标中选择逆水寒手游桌面版（nshm.exe）")
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        name = psutil.Process(pid).name()
    except (OSError, psutil.Error) as error:
        raise ValueError("逆水寒目标窗口已失效，请重新选择运行目标") from error
    if name.casefold() != "nshm.exe":
        raise ValueError(f"当前运行目标是 {name}，请选择逆水寒手游桌面版（nshm.exe）")


def save_frame(task, label):
    """Use the native saver, including its processor, queue and naming rules."""
    if task._last_frame is not None and task._run_dir is not None:
        name = f"nshm/{task._run_dir.name}/{time.time_ns()}_{label}"
        task.screenshot(name=name, frame=task._last_frame)
        task._event("screenshot", name=name, saver="ok-script")
