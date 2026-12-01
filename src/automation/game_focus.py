"""Activate the selected game window without sending unrelated keyboard input."""


def activate_game(interaction):
    activate = getattr(interaction, "on_run", None)
    if callable(activate):
        try:
            activate()
        except Exception:
            pass  # Try the normal Win32 activation path below.
    clickable = getattr(interaction, "clickable", None)
    if not callable(clickable) or clickable():
        return
    window = getattr(interaction, "hwnd_window", None)
    hwnd = getattr(window, "hwnd", 0)
    if not hwnd:
        return
    import ctypes
    import win32con
    import win32gui
    import win32process
    if not win32gui.IsWindow(hwnd):
        return
    current = ctypes.windll.kernel32.GetCurrentThreadId()
    foreground = win32gui.GetForegroundWindow()
    threads = {win32process.GetWindowThreadProcessId(hwnd)[0]}
    if foreground:
        threads.add(win32process.GetWindowThreadProcessId(foreground)[0])
    attached = []
    try:
        for thread in threads - {current}:
            if ctypes.windll.user32.AttachThreadInput(current, thread, True):
                attached.append(thread)
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        for action in (win32gui.BringWindowToTop, win32gui.SetForegroundWindow):
            try:
                action(hwnd)
            except Exception:
                pass
    except Exception:
        # The caller verifies actual foreground focus and reports failure.
        pass
    finally:
        for thread in reversed(attached):
            ctypes.windll.user32.AttachThreadInput(current, thread, False)
