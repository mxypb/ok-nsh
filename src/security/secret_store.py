"""Local Windows DPAPI secret storage helpers (zero third-party dependencies)."""
from __future__ import annotations

import base64
import binascii
from collections.abc import Iterable, Mapping
import ctypes
from ctypes import wintypes
import sys
from typing import Any

from ok.util.logger import Logger

logger = Logger.get_logger(__name__)

SECRET_PREFIX = "dpapi:v1:"
_ENTROPY = b"ok-nsh-local-secret-v1"
_CRYPTPROTECT_UI_FORBIDDEN = 0x1


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
    ]


_DPAPI_DLLS: tuple[Any, Any] | None = None


def _get_dpapi_dlls() -> tuple[Any, Any]:
    """Lazily load dedicated crypt32/kernel32 WinDLL handles with explicit x64-safe signatures."""
    global _DPAPI_DLLS
    if _DPAPI_DLLS is not None:
        return _DPAPI_DLLS
    if sys.platform != "win32":
        raise RuntimeError("Windows DPAPI 仅支持在 Windows 平台上运行")
    try:
        crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    except OSError as exc:
        raise RuntimeError(f"无法加载 Windows DPAPI 系统库 ({type(exc).__name__})") from exc

    crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        wintypes.LPCWSTR,
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    crypt32.CryptProtectData.restype = wintypes.BOOL

    crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    crypt32.CryptUnprotectData.restype = wintypes.BOOL

    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    kernel32.LocalFree.restype = wintypes.HLOCAL

    _DPAPI_DLLS = (crypt32, kernel32)
    return _DPAPI_DLLS


def _make_blob(data: bytes) -> tuple[_DATA_BLOB, Any]:
    """Build a _DATA_BLOB paired with a ctypes buffer keeping memory alive during the Win32 call."""
    if not data:
        return _DATA_BLOB(0, None), None
    buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    return _DATA_BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte))), buf


def _dpapi_protect(plaintext: bytes) -> bytes:
    """Encrypt bytes via Windows DPAPI (current user scope, UI forbidden)."""
    crypt32, kernel32 = _get_dpapi_dlls()
    in_blob, _in_buf = _make_blob(plaintext)
    entropy_blob, _entropy_buf = _make_blob(_ENTROPY)
    out_blob = _DATA_BLOB()
    try:
        ok = crypt32.CryptProtectData(
            ctypes.byref(in_blob),
            None,
            ctypes.byref(entropy_blob),
            None,
            None,
            _CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(out_blob),
        )
        if not ok:
            err_code = ctypes.get_last_error()
            raise RuntimeError(f"Windows DPAPI 加密失败 (Win32 error={err_code})")
        if not out_blob.pbData or out_blob.cbData <= 0:
            raise RuntimeError("Windows DPAPI 加密返回空缓冲区")
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(ctypes.cast(out_blob.pbData, ctypes.c_void_p))


def _dpapi_unprotect(ciphertext: bytes) -> bytes:
    """Decrypt bytes via Windows DPAPI (current user scope, UI forbidden)."""
    crypt32, kernel32 = _get_dpapi_dlls()
    in_blob, _in_buf = _make_blob(ciphertext)
    entropy_blob, _entropy_buf = _make_blob(_ENTROPY)
    out_blob = _DATA_BLOB()
    try:
        ok = crypt32.CryptUnprotectData(
            ctypes.byref(in_blob),
            None,
            ctypes.byref(entropy_blob),
            None,
            None,
            _CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(out_blob),
        )
        if not ok:
            err_code = ctypes.get_last_error()
            raise RuntimeError(f"Windows DPAPI 解密失败 (Win32 error={err_code})")
        if out_blob.cbData == 0:
            return b""
        if not out_blob.pbData:
            raise RuntimeError("Windows DPAPI 解密返回空指针")
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(ctypes.cast(out_blob.pbData, ctypes.c_void_p))


def is_protected_secret(value: Any) -> bool:
    """Return True if value is a string prefixed with SECRET_PREFIX after stripping whitespace."""
    return isinstance(value, str) and value.strip().startswith(SECRET_PREFIX)


def _decode_protected_secret(text: str, *, log_failure: bool) -> str | None:
    """Decode and decrypt a SECRET_PREFIX-prefixed value; return None on any error."""
    payload = text[len(SECRET_PREFIX) :]
    if not payload:
        if log_failure:
            logger.warning("本地加密凭据内容为空，已按失效处理")
        return None
    try:
        cipher_bytes = base64.b64decode(payload.encode("ascii"), validate=True)
    except (UnicodeEncodeError, ValueError, binascii.Error):
        if log_failure:
            logger.warning("本地加密凭据格式损坏（Base64 无效），已忽略该凭据")
        return None
    if not cipher_bytes:
        if log_failure:
            logger.warning("本地加密凭据密文为空，已忽略该凭据")
        return None
    try:
        plain_bytes = _dpapi_unprotect(cipher_bytes)
    except Exception as exc:
        if log_failure:
            logger.warning(f"本地加密凭据无法在本机解密（可能跨机或已损坏: {type(exc).__name__}）")
        return None
    try:
        decoded = plain_bytes.decode("utf-8").strip()
    except UnicodeDecodeError:
        if log_failure:
            logger.warning("本地加密凭据解码失败（UTF-8 无效），已忽略该凭据")
        return None
    if decoded.startswith(SECRET_PREFIX):
        if log_failure:
            logger.warning("本地加密凭据包含非法嵌套前缀，已按失效处理")
        return None
    return decoded


def protect_secret(value: Any) -> str:
    """Encrypt a non-empty secret string with Windows DPAPI (idempotent for valid ciphertext)."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if is_protected_secret(text):
        existing = _decode_protected_secret(text, log_failure=False)
        if existing:
            return text
        raise ValueError("无效或跨机的本地加密凭据，请重新输入原始明文凭据")
    cipher_bytes = _dpapi_protect(text.encode("utf-8"))
    encoded = base64.b64encode(cipher_bytes).decode("ascii")
    return f"{SECRET_PREFIX}{encoded}"


def unprotect_secret(value: Any) -> str:
    """Decrypt a DPAPI-protected secret or return legacy plaintext stripped; fail-closed to ''."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if not text.startswith(SECRET_PREFIX):
        return text
    decoded = _decode_protected_secret(text, log_failure=True)
    return decoded if decoded is not None else ""


def has_secret_value(value: Any) -> bool:
    """Return True iff the secret resolves to a non-empty plaintext value on this machine."""
    return bool(unprotect_secret(value))


def migrate_plaintext_secrets(config_obj: Any, secret_keys: Iterable[str]) -> bool:
    """Upgrade any plaintext secrets in config_obj in-place to DPAPI ciphertext and persist."""
    if config_obj is None:
        return False
    if not (isinstance(config_obj, Mapping) or (hasattr(config_obj, "get") and hasattr(config_obj, "__setitem__"))):
        return False

    changed = False
    try:
        keys = tuple(secret_keys)
    except Exception:
        return False

    for key in keys:
        try:
            raw = config_obj.get(key)
        except Exception:
            continue
        if not isinstance(raw, str):
            continue
        if not raw.strip() or is_protected_secret(raw):
            continue
        try:
            protected = protect_secret(raw)
        except Exception as exc:
            logger.warning(f"本地敏感凭据自动加密迁移失败 ({type(exc).__name__})")
            continue
        if protected and protected != raw:
            try:
                config_obj[key] = protected
                changed = True
            except Exception as exc:
                logger.warning(f"本地敏感凭据写回配置失败 ({type(exc).__name__})")

    if changed:
        save_fn = getattr(config_obj, "save_file", None)
        if callable(save_fn):
            try:
                save_fn()
            except Exception as exc:
                logger.warning(f"本地敏感凭据迁移后落盘失败 ({type(exc).__name__})")
    return changed
