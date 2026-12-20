"""Temporarily paste text while retaining the desktop clipboard MIME formats."""
from contextlib import contextmanager

# Standard Windows clipboard formats asking clipboard history / cloud sync /
# third-party monitors to ignore transient automation writes.
_CLIPBOARD_SUPPRESS_FORMATS = (
    "ExcludeClipboardContentFromMonitorProcessing",
    "CanIncludeInClipboardHistory",
    "CanUploadToCloudClipboard",
)
_DWORD_ZERO = b"\x00\x00\x00\x00"
_SENTINEL_PREFIX = "ok-script-clipboard-check-"


def _attach_suppress_flags(mime_data):
    for fmt in _CLIPBOARD_SUPPRESS_FORMATS:
        mime_data.setData(fmt, _DWORD_ZERO)
    return mime_data


def _build_private_text_mime(text):
    from PySide6.QtCore import QMimeData
    mime = QMimeData()
    mime.setText(text)
    return _attach_suppress_flags(mime)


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
        QApplication.clipboard().setMimeData(_build_private_text_mime(text))
        return win32clipboard.GetClipboardSequenceNumber()
    return on_ui(task, put)


def replace_owned_text(task, sequence, expected, replacement):
    """Only begin the copy probe while our pasted clipboard text is still present.

    Third-party clipboard managers (e.g. uTools / Ditto / Windows history) may
    inspect or normalize clipboard formats and bump the Win32 sequence number
    without altering the text itself; rely on the text match so harmless
    monitor activity does not abort sending.
    """
    def replace():
        import win32clipboard
        from PySide6.QtWidgets import QApplication
        clipboard = QApplication.clipboard()
        if clipboard.text() != expected:
            return None
        clipboard.setMimeData(_build_private_text_mime(replacement))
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
    state = {"owned_sequence": None, "owned_texts": set()}
    try:
        yield state
    finally:
        def restore():
            import win32clipboard
            from PySide6.QtWidgets import QApplication
            clipboard = QApplication.clipboard()
            current_seq = win32clipboard.GetClipboardSequenceNumber()
            current_text = clipboard.text()
            owned_texts = state.get("owned_texts") or ()
            still_owned = (
                current_seq == state.get("owned_sequence")
                or current_text.startswith(_SENTINEL_PREFIX)
                or current_text in owned_texts
            )
            if still_owned:
                _attach_suppress_flags(saved)
                clipboard.setMimeData(saved)
        on_ui(task, restore)
