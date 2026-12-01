"""Activate only the selected game HWND; retain the native input/capture backend."""


def activate_game(interaction):
    try:
        interaction.on_run()
    except Exception:
        pass
    if interaction.clickable():
        return True
    import ctypes
    import win32con
    import win32gui
    import win32process
    hwnd = getattr(getattr(interaction, 'hwnd_window', None), 'hwnd', 0)
    if not hwnd or not win32gui.IsWindow(hwnd):
        return False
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
    finally:
        for thread in reversed(attached):
            ctypes.windll.user32.AttachThreadInput(current, thread, False)
    return interaction.clickable()
