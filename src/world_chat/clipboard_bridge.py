"""Temporarily paste text while retaining the desktop clipboard MIME formats."""
from contextlib import contextmanager


def on_ui(task, fn):
    from ok import og
    dispatcher = getattr(og.task_manager, "_reload_dispatcher", None)
    if dispatcher is None:
        raise RuntimeError("剪贴板粘贴需要在 ok-script 桌面应用中运行")
    return dispatcher.call(fn, task.executor.exit_event)


def read_clipboard(task):
    def read():
        import win32clipboard
        from PySide6.QtWidgets import QApplication
        return QApplication.clipboard().text(), win32clipboard.GetClipboardSequenceNumber()
    return on_ui(task, read)


def set_clipboard_text(task, text):
    def put():
        import win32clipboard
        from PySide6.QtWidgets import QApplication
        QApplication.clipboard().setText(text)
        return win32clipboard.GetClipboardSequenceNumber()
    return on_ui(task, put)


def replace_owned_text(task, sequence, expected, replacement):
    """Only begin the copy probe while our pasted clipboard text is still owned."""
    def replace():
        import win32clipboard
        from PySide6.QtWidgets import QApplication
        clipboard = QApplication.clipboard()
        if win32clipboard.GetClipboardSequenceNumber() != sequence or clipboard.text() != expected:
            return None
        clipboard.setText(replacement)
        return win32clipboard.GetClipboardSequenceNumber()
    return on_ui(task, replace)


@contextmanager
def preserved_clipboard(task):
    def snapshot():
        from PySide6.QtCore import QMimeData
        from PySide6.QtWidgets import QApplication
        source = QApplication.clipboard().mimeData()
        result = QMimeData()
        if source is not None:
            for name in source.formats():
                result.setData(name, source.data(name))
            if source.hasImage():
                result.setImageData(source.imageData())
            if source.hasUrls():
                result.setUrls(source.urls())
        return result
    saved = on_ui(task, snapshot)
    state = {"owned_sequence": None}
    try:
        yield state
    finally:
        def restore():
            import win32clipboard
            from PySide6.QtWidgets import QApplication
            if win32clipboard.GetClipboardSequenceNumber() == state["owned_sequence"]:
                QApplication.clipboard().setMimeData(saved)
        on_ui(task, restore)
