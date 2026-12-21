"""Offline unit tests for pure-Python QR rendering, QQ/WeChat QR binding, and WeChat iLink notifications."""
from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from ok.util.handler import ExitEvent

from src.notifications import (
    ILINK_DEFAULT_BASE_URL,
    KEY_WECHAT_BASE_URL,
    KEY_WECHAT_BOT_TOKEN,
    KEY_WECHAT_CONTEXT_TOKEN,
    KEY_WECHAT_USER_ID,
    MODE_WECHAT_ILINK,
    QQBotQrBinder,
    QQExtNotificationBridge,
    QQOfficialOAuthSender,
    QrBindState,
    STATUS_BOUND,
    STATUS_ERROR,
    STATUS_EXPIRED,
    STATUS_QR_READY,
    STATUS_SCANNED,
    STATUS_WAITING_CLAIM,
    WechatIlinkQrBinder,
    WechatIlinkSender,
    apply_qq_bind_result,
    apply_wechat_bind_result,
    build_ilink_headers,
    decode_data_image_bytes,
    decrypt_qqbot_secret,
    encrypt_qqbot_secret,
    make_qr_matrix,
    qq_bot_ext_options,
    render_qr_png_bytes,
    send_test_notification,
    validate_ilink_base_url,
    validate_qq_gateway_url,
)
from src.notifications.options import (
    KEY_ENABLED,
    KEY_MODE,
    KEY_ONEBOT_TARGET_ID,
    KEY_ONEBOT_TARGET_TYPE,
    KEY_ONEBOT_URL,
    KEY_QQ_APP_ID,
    KEY_QQ_CLIENT_SECRET,
    KEY_QQ_SANDBOX,
    KEY_QQ_TARGET_ID,
    KEY_QQ_TARGET_TYPE,
    KEY_WEBHOOK_URL,
    MODE_ONEBOT,
    MODE_QQ_OAUTH,
    MODE_WEBHOOK,
    ONEBOT_PRIVATE,
    QQ_TARGET_GROUP,
    QQ_TARGET_USER,
)


class _FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        data=None,
        *,
        text: str | None = None,
        json_error: Exception | None = None,
    ):
        self.status_code = status_code
        self._data = data if data is not None else {}
        self._json_error = json_error
        self.text = text if text is not None else json.dumps(self._data)

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._data


class _FakeWebSocket:
    """Thread-safe fake sync WebSocket client matching websockets.sync.client.ClientConnection."""

    def __init__(self, incoming_packets: list[dict | BaseException]):
        self._incoming = list(incoming_packets)
        self.sent: list[dict] = []
        self.closed = False
        self._lock = threading.Lock()

    def send(self, payload: str) -> None:
        with self._lock:
            if self.closed:
                raise RuntimeError("socket closed")
            self.sent.append(json.loads(payload))

    def recv(self, timeout: float | None = None) -> str:
        with self._lock:
            if self.closed:
                raise RuntimeError("socket closed")
            if not self._incoming:
                raise TimeoutError("no more packets")
            nxt = self._incoming.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return json.dumps(nxt)

    def close(self) -> None:
        with self._lock:
            self.closed = True


# ---------------------------------------------------------------------------
# Independent ISO/IEC 18004 PNG Pixel-to-Text Decoder (Zero Shared Encoder Code)
# ---------------------------------------------------------------------------

_INDEP_ALIGN = {
    1: (),
    2: (6, 18),
    3: (6, 22),
    4: (6, 26),
    5: (6, 30),
    6: (6, 34),
    7: (6, 22, 38),
    8: (6, 24, 42),
    9: (6, 26, 46),
    10: (6, 28, 50),
}
_INDEP_RS = {
    (1, "L"): (7, ((1, 19),)),
    (1, "M"): (10, ((1, 16),)),
    (2, "L"): (10, ((1, 34),)),
    (2, "M"): (16, ((1, 28),)),
    (3, "L"): (15, ((1, 55),)),
    (3, "M"): (26, ((1, 44),)),
    (4, "L"): (20, ((1, 80),)),
    (4, "M"): (18, ((2, 32),)),
    (5, "L"): (26, ((1, 108),)),
    (5, "M"): (24, ((2, 43),)),
    (6, "L"): (18, ((2, 68),)),
    (6, "M"): (16, ((4, 27),)),
    (7, "L"): (20, ((2, 78),)),
    (7, "M"): (18, ((4, 31),)),
    (8, "L"): (24, ((2, 97),)),
    (8, "M"): (22, ((2, 38), (2, 39))),
    (9, "L"): (30, ((2, 116),)),
    (9, "M"): (22, ((3, 36), (2, 37))),
    (10, "L"): (18, ((2, 68), (2, 69))),
    (10, "M"): (26, ((4, 43), (1, 44))),
}


def _indep_gf_pow(exp_val: int) -> int:
    v = 1
    for _ in range(exp_val % 255):
        v <<= 1
        if v & 0x100:
            v ^= 0x11D
    return v


def _indep_gf_mul(a: int, b: int) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & 0x100:
            a ^= 0x11D
        b >>= 1
    return res


def _indep_rs_verify_syndrome_zero(codeword: list[int], ec_count: int) -> None:
    """Evaluate codeword polynomial at alpha^0 .. alpha^(ec_count-1) in GF(256); all must be 0."""
    for j in range(ec_count):
        root = _indep_gf_pow(j)
        val = 0
        for coef in codeword:
            val = _indep_gf_mul(val, root) ^ coef
        if val != 0:
            raise AssertionError(f"RS syndrome S_{j} != 0 (got {val})")


def _indep_bch_remainder(val: int, poly: int, poly_deg: int) -> int:
    width = val.bit_length()
    for bit in range(width - 1, poly_deg - 1, -1):
        if (val >> bit) & 1:
            val ^= poly << (bit - poly_deg)
    return val


def _decode_qr_png_independent(png_bytes: bytes) -> dict:
    """Independently sample PNG pixels and verify ISO/IEC 18004 structure, BCH, RS syndromes, and text."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        assert img.format == "PNG"
        gray = np.asarray(img.convert("L"))

    dark_mask = gray < 128
    ys, xs = np.where(dark_mask)
    assert len(ys) > 0, "QR PNG contains no dark pixels"
    top, bottom = int(ys.min()), int(ys.max())
    left, right = int(xs.min()), int(xs.max())
    # Symmetric quiet zone check.
    assert top == left and (gray.shape[0] - 1 - bottom) == top and (gray.shape[1] - 1 - right) == left

    # Measure finder pattern outer bar width (7 modules) on the top row of the QR.
    run_pixels = 0
    while left + run_pixels <= right and dark_mask[top, left + run_pixels]:
        run_pixels += 1
    assert run_pixels % 7 == 0 and run_pixels > 0, f"Invalid finder pixel width: {run_pixels}"
    box_size = run_pixels // 7
    qr_pixel_span = right - left + 1
    assert qr_pixel_span % box_size == 0
    size = qr_pixel_span // box_size
    assert (size - 17) % 4 == 0
    version = (size - 17) // 4
    assert 1 <= version <= 10

    # Sample center pixel of every module.
    mat = [
        [bool(dark_mask[top + r * box_size + box_size // 2, left + c * box_size + box_size // 2]) for c in range(size)]
        for r in range(size)
    ]

    # Verify 3 finder patterns + dark module + timing patterns.
    for fr, fc in ((0, 0), (0, size - 7), (size - 7, 0)):
        for dr in range(7):
            for dc in range(7):
                expected = max(abs(dr - 3), abs(dc - 3)) != 2
                assert mat[fr + dr][fc + dc] == expected, f"Finder mismatch at ({fr+dr},{fc+dc})"
    assert mat[4 * version + 9][8] is True, "Dark module must be True"
    for i in range(8, size - 8):
        assert mat[6][i] == (i % 2 == 0), f"Horizontal timing mismatch at col {i}"
        assert mat[i][6] == (i % 2 == 0), f"Vertical timing mismatch at row {i}"

    # Verify both 15-bit format information copies via BCH(15, 5).
    fmt1_coords = (
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    )
    fmt2_coords = (
        (size - 1, 8), (size - 2, 8), (size - 3, 8), (size - 4, 8),
        (size - 5, 8), (size - 6, 8), (size - 7, 8),
        (8, size - 8), (8, size - 7), (8, size - 6), (8, size - 5),
        (8, size - 4), (8, size - 3), (8, size - 2), (8, size - 1),
    )
    fmt1 = 0
    fmt2 = 0
    for (r1, c1), (r2, c2) in zip(fmt1_coords, fmt2_coords):
        fmt1 = (fmt1 << 1) | int(mat[r1][c1])
        fmt2 = (fmt2 << 1) | int(mat[r2][c2])
    assert fmt1 == fmt2, f"Format info copies disagree: {fmt1:#x} vs {fmt2:#x}"
    unmasked_fmt = fmt1 ^ 0x5412
    assert _indep_bch_remainder(unmasked_fmt, 0x537, 10) == 0, "Format BCH(15,5) check failed"
    ec_bits = (unmasked_fmt >> 13) & 0b11
    mask_id = (unmasked_fmt >> 10) & 0b111
    ec_map = {0b01: "L", 0b00: "M"}
    assert ec_bits in ec_map
    ec_level = ec_map[ec_bits]

    # Verify both 18-bit version info blocks for Version >= 7 via BCH(18, 6).
    if version >= 7:
        v_bl = 0
        v_tr = 0
        for i in range(17, -1, -1):
            a, b = i // 3, i % 3
            v_bl = (v_bl << 1) | int(mat[size - 11 + b][a])
            v_tr = (v_tr << 1) | int(mat[a][size - 11 + b])
        assert v_bl == v_tr, f"Version info copies disagree: {v_bl:#x} vs {v_tr:#x}"
        assert _indep_bch_remainder(v_bl, 0x1F25, 12) == 0, "Version BCH(18,6) check failed"
        assert (v_bl >> 12) == version, f"Decoded version {v_bl >> 12} != {version}"

    # Build function-pattern mask independently.
    is_func = [[False] * size for _ in range(size)]
    for fr, fc in ((0, 0), (0, size - 7), (size - 7, 0)):
        for r in range(max(0, fr - 1), min(size, fr + 8)):
            for c in range(max(0, fc - 1), min(size, fc + 8)):
                is_func[r][c] = True
    for cr in _INDEP_ALIGN[version]:
        for cc in _INDEP_ALIGN[version]:
            if (cr < 9 and cc < 9) or (cr < 9 and cc >= size - 8) or (cr >= size - 8 and cc < 9):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    expected = max(abs(dr), abs(dc)) != 1
                    assert mat[cr + dr][cc + dc] == expected
                    is_func[cr + dr][cc + dc] = True
    for i in range(size):
        is_func[6][i] = True
        is_func[i][6] = True
    for r, c in fmt1_coords + fmt2_coords:
        is_func[r][c] = True
    is_func[4 * version + 9][8] = True
    if version >= 7:
        for i in range(18):
            a, b = i // 3, i % 3
            is_func[size - 11 + b][a] = True
            is_func[a][size - 11 + b] = True

    mask_fns = [
        lambda r, c: (r + c) % 2 == 0,
        lambda r, c: r % 2 == 0,
        lambda r, c: c % 3 == 0,
        lambda r, c: (r + c) % 3 == 0,
        lambda r, c: ((r // 2) + (c // 3)) % 2 == 0,
        lambda r, c: ((r * c) % 2) + ((r * c) % 3) == 0,
        lambda r, c: (((r * c) % 2) + ((r * c) % 3)) % 2 == 0,
        lambda r, c: (((r + c) % 2) + ((r * c) % 3)) % 2 == 0,
    ]
    mask_fn = mask_fns[mask_id]

    bits: list[int] = []
    upward = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for row in rows:
            for dc in (0, -1):
                c = col + dc
                if not is_func[row][c]:
                    bit = mat[row][c] ^ mask_fn(row, c)
                    bits.append(int(bit))
        upward = not upward
        col -= 2

    ec_per_block, groups = _INDEP_RS[(version, ec_level)]
    block_data_lens = [dlen for cnt, dlen in groups for _ in range(cnt)]
    total_data_cw = sum(block_data_lens)
    total_cw = total_data_cw + ec_per_block * len(block_data_lens)
    raw_cw = [
        int("".join(str(b) for b in bits[i * 8 : (i + 1) * 8]), 2)
        for i in range(total_cw)
    ]

    # De-interleave data & EC blocks and verify RS syndrome == 0 for every block.
    data_blocks: list[list[int]] = [[] for _ in block_data_lens]
    pos = 0
    for col_idx in range(max(block_data_lens)):
        for b_idx, blen in enumerate(block_data_lens):
            if col_idx < blen:
                data_blocks[b_idx].append(raw_cw[pos])
                pos += 1
    ec_blocks: list[list[int]] = [[] for _ in block_data_lens]
    for _ in range(ec_per_block):
        for b_idx in range(len(block_data_lens)):
            ec_blocks[b_idx].append(raw_cw[pos])
            pos += 1

    for d_blk, e_blk in zip(data_blocks, ec_blocks):
        _indep_rs_verify_syndrome_zero(d_blk + e_blk, ec_per_block)

    data_bytes_all = [cw for blk in data_blocks for cw in blk]
    data_bits = "".join(f"{cw:08b}" for cw in data_bytes_all)
    mode = int(data_bits[:4], 2)
    assert mode == 0b0100, f"Expected byte mode 0100, got {mode:04b}"
    count_w = 8 if version <= 9 else 16
    byte_len = int(data_bits[4 : 4 + count_w], 2)
    payload_start = 4 + count_w
    payload = bytes(
        int(data_bits[payload_start + i * 8 : payload_start + (i + 1) * 8], 2)
        for i in range(byte_len)
    )
    return {
        "text": payload.decode("utf-8"),
        "version": version,
        "ec_level": ec_level,
        "mask_id": mask_id,
    }


class QrRenderTests(unittest.TestCase):
    def test_iso_format_and_version_bch_constants(self):
        from src.notifications.qr_render import _format_info_bits, _version_info_bits

        # ISO/IEC 18004 Annex C & Annex D known exact constants.
        self.assertEqual(_format_info_bits("L", 0), 0x77C4)
        self.assertEqual(_format_info_bits("M", 0), 0x5412)
        self.assertEqual(_version_info_bits(7), 0x07C94)
        self.assertEqual(_version_info_bits(10), 0x0A4D3)

    def test_real_qq_and_wechat_urls_roundtrip_decode_from_png(self):
        qq_url = (
            "https://q.qq.com/qqbot/openclaw/connect.html"
            "?task_id=task_20261221_abcdef0123456789_0123456789abcdef0123456789&source=ok-nsh&_wv=2"
        )
        wx_url = (
            "https://ilinkai.weixin.qq.com/ilink/bot/qrcode"
            "?bot_type=3&qrcode=wx_qr_token_0123456789abcdef0123456789abcdef0123456789abcdef"
        )
        self.assertGreaterEqual(len(qq_url), 120)
        self.assertGreaterEqual(len(wx_url), 120)

        for url in (qq_url, wx_url):
            png = render_qr_png_bytes(url, box_size=6, border=4)
            decoded = _decode_qr_png_independent(png)
            self.assertEqual(decoded["text"], url)
            self.assertGreaterEqual(decoded["version"], 6)

    def test_versions_1_through_10_and_240_plus_utf8_bytes(self):
        # Cover exact Versions 1..10 across both M and L (including V7+ BCH version info & V10 16-bit length).
        samples = [
            ("HELLO WORLD", "M", 1, "M"),
            ("https://q.qq.com/v2/test", "M", 2, "M"),
            ("https://q.qq.com/lite/ok-nsh?ver=3&k=123", "M", 3, "M"),
            ("https://q.qq.com/v4?" + "a" * 30, "M", 4, "M"),
            ("https://q.qq.com/v5?" + "b" * 50, "M", 5, "M"),
            ("https://q.qq.com/v6?" + "c" * 70, "M", 6, "M"),
            ("https://q.qq.com/v7?" + "d" * 90, "M", 7, "M"),
            ("https://q.qq.com/v8?" + "e" * 115, "M", 8, "M"),
            ("https://q.qq.com/v9?" + "f" * 145, "M", 9, "M"),
            ("https://q.qq.com/v10m?" + "g" * 175, "M", 10, "M"),
            ("https://ilinkai.weixin.qq.com/path?" + "x" * 185 + "&标签=逆水寒", None, 10, "L"),
        ]
        for text, ec, expected_ver, expected_ec in samples:
            png = render_qr_png_bytes(text, box_size=4, border=4, ec_level=ec)
            decoded = _decode_qr_png_independent(png)
            self.assertEqual(decoded["text"], text)
            self.assertEqual(decoded["version"], expected_ver)
            self.assertEqual(decoded["ec_level"], expected_ec)

        # Verify explicit 250+ UTF-8 bytes succeeds with default ec_level=None (auto fallback M->L).
        long_url = "https://ilinkai.weixin.qq.com/s?" + "k=" + ("0123456789" * 22)
        self.assertGreaterEqual(len(long_url.encode("utf-8")), 250)
        decoded_long = _decode_qr_png_independent(render_qr_png_bytes(long_url, box_size=4))
        self.assertEqual(decoded_long["text"], long_url)
        self.assertEqual(decoded_long["version"], 10)
        self.assertEqual(decoded_long["ec_level"], "L")

    def test_qr_render_invalid_inputs_and_data_uri_allowlist(self):
        with self.assertRaises(ValueError):
            make_qr_matrix("")
        with self.assertRaises(ValueError):
            make_qr_matrix("x" * 280)
        with self.assertRaises(ValueError):
            make_qr_matrix("ok", ec_level="Z")
        with self.assertRaises(ValueError):
            render_qr_png_bytes("ok", box_size=0)

        # Valid PNG and JPEG data URIs decode cleanly.
        for fmt, mime in (("PNG", "image/png"), ("JPEG", "image/jpeg")):
            buf = io.BytesIO()
            Image.new("RGB", (8, 8), color=(10, 20, 30)).save(buf, format=fmt)
            raw = buf.getvalue()
            uri = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
            self.assertEqual(decode_data_image_bytes(uri), raw)

        # Reject SVG, mismatched MIME, non-data URI, and corrupt base64.
        svg_b64 = base64.b64encode(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>").decode("ascii")
        self.assertIsNone(decode_data_image_bytes(f"data:image/svg+xml;base64,{svg_b64}"))
        self.assertIsNone(decode_data_image_bytes(f"data:image/png;base64,{svg_b64}"))
        self.assertIsNone(decode_data_image_bytes("https://ilinkai.weixin.qq.com/a.png"))
        self.assertIsNone(decode_data_image_bytes("data:image/png;base64,!!!invalid!!!"))


class QQBotCryptoTests(unittest.TestCase):
    def test_aes_256_gcm_roundtrip_and_tamper_detection(self):
        key_b64 = base64.b64encode(os.urandom(32)).decode("ascii")
        iv = b"0123456789ab"
        secret = "QQ_BOT_SECRET_12345_中文"

        enc = encrypt_qqbot_secret(secret, key_b64, iv=iv)
        raw = base64.b64decode(enc)
        self.assertEqual(raw[:12], iv)
        self.assertGreaterEqual(len(raw), 28)
        self.assertEqual(decrypt_qqbot_secret(enc, key_b64), secret)

        # Random IV roundtrip.
        enc_rand = encrypt_qqbot_secret(secret, key_b64)
        self.assertEqual(decrypt_qqbot_secret(enc_rand, key_b64), secret)

        # Tampered ciphertext fails tag verification.
        tampered = bytearray(raw)
        tampered[-1] ^= 0xFF
        with self.assertRaises(ValueError):
            decrypt_qqbot_secret(base64.b64encode(bytes(tampered)).decode("ascii"), key_b64)

        # Wrong key fails.
        other_key = base64.b64encode(os.urandom(32)).decode("ascii")
        with self.assertRaises(ValueError):
            decrypt_qqbot_secret(enc, other_key)

        # Short payload or wrong key size fails.
        with self.assertRaises(ValueError):
            decrypt_qqbot_secret(base64.b64encode(b"short").decode("ascii"), key_b64)
        with self.assertRaises(ValueError):
            encrypt_qqbot_secret(secret, base64.b64encode(b"short-key").decode("ascii"))


class UrlValidationTests(unittest.TestCase):
    def test_validate_ilink_base_url_ssrf_defense(self):
        self.assertEqual(validate_ilink_base_url(""), ILINK_DEFAULT_BASE_URL)
        self.assertEqual(
            validate_ilink_base_url("https://ilinkai.weixin.qq.com/"),
            "https://ilinkai.weixin.qq.com",
        )
        self.assertEqual(
            validate_ilink_base_url("https://sub.weixin.qq.com"),
            "https://sub.weixin.qq.com",
        )

        bad_urls = [
            "http://ilinkai.weixin.qq.com",
            "https://evil.com",
            "https://weixin.qq.com.evil.com",
            "https://evil.com@ilinkai.weixin.qq.com",
            "https://ilinkai.weixin.qq.com:8443",
            "https://ilinkai.weixin.qq.com?redirect=1",
            "https://127.0.0.1",
            "ftp://ilinkai.weixin.qq.com",
        ]
        for bad in bad_urls:
            with self.assertRaises(ValueError, msg=f"Should reject {bad}"):
                validate_ilink_base_url(bad)

    def test_validate_qq_gateway_url_ssrf_defense(self):
        self.assertEqual(
            validate_qq_gateway_url("wss://api.sgroup.qq.com/websocket"),
            "wss://api.sgroup.qq.com/websocket",
        )
        self.assertEqual(
            validate_qq_gateway_url("wss://sandbox.api.sgroup.qq.com/websocket/"),
            "wss://sandbox.api.sgroup.qq.com/websocket/",
        )
        for bad in (
            "",
            "ws://api.sgroup.qq.com/websocket",
            "https://api.sgroup.qq.com/websocket",
            "wss://qq.com.evil.com/websocket",
            "wss://evil.com@api.sgroup.qq.com/websocket",
            "wss://127.0.0.1/websocket",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad}"):
                validate_qq_gateway_url(bad)


class QQBotQrBinderTests(unittest.TestCase):
    def test_qr_bind_direct_bound_when_user_openid_returned(self):
        captured_key: list[str] = []
        poll_count = [0]
        secret_plain = "QQ_SECRET_DIRECT_888"

        def fake_post(url, *, json=None, headers=None, timeout=None):
            if url.endswith("/lite/create_bind_task"):
                captured_key.append(json["key"])
                return _FakeResponse(200, {"retcode": 0, "data": {"task_id": "tid_direct_001"}})
            if url.endswith("/lite/poll_bind_result"):
                poll_count[0] += 1
                if poll_count[0] == 1:
                    return _FakeResponse(200, {"retcode": 0, "data": {"status": 1}})
                enc = encrypt_qqbot_secret(secret_plain, captured_key[0])
                return _FakeResponse(
                    200,
                    {
                        "retcode": 0,
                        "data": {
                            "status": 2,
                            "bot_appid": "10203040",
                            "bot_encrypt_secret": enc,
                            "user_openid": "openid_direct_999",
                        },
                    },
                )
            raise AssertionError(f"Unexpected POST: {url}")

        states: list[QrBindState] = []
        binder = QQBotQrBinder(http_post=fake_post, poll_interval=0.0, qr_timeout=5.0)
        binder.start(states.append)
        self.assertTrue(binder.wait(timeout=3.0))

        self.assertEqual([s.status for s in states], [STATUS_QR_READY, STATUS_SCANNED, STATUS_BOUND])
        decoded = _decode_qr_png_independent(states[0].qr_png_bytes)
        self.assertIn("task_id=tid_direct_001", decoded["text"])
        self.assertIn("source=ok-nsh", decoded["text"])
        creds = states[-1].credentials
        self.assertEqual(creds["app_id"], "10203040")
        self.assertEqual(creds["app_secret"], secret_plain)
        self.assertEqual(creds["target_type"], QQ_TARGET_USER)
        self.assertEqual(creds["target_id"], "openid_direct_999")

    def test_qr_bind_auto_transitions_to_ws_c2c_claim_and_passive_reply(self):
        captured_key: list[str] = []
        post_calls: list[tuple[str, dict, dict]] = []
        secret_plain = "QQ_SECRET_WS_CLAIM_777"

        def fake_post(url, *, json=None, headers=None, timeout=None):
            post_calls.append((url, json or {}, headers or {}))
            if url.endswith("/lite/create_bind_task"):
                captured_key.append(json["key"])
                return _FakeResponse(200, {"retcode": 0, "data": {"task_id": "tid_ws_002"}})
            if url.endswith("/lite/poll_bind_result"):
                enc = encrypt_qqbot_secret(secret_plain, captured_key[0])
                return _FakeResponse(
                    200,
                    {
                        "retcode": 0,
                        "data": {
                            "status": 2,
                            "bot_appid": "10998877",
                            "bot_encrypt_secret": enc,
                        },
                    },
                )
            if url == QQBotQrBinder.TOKEN_URL:
                return _FakeResponse(200, {"access_token": "qq_access_tok_abc", "expires_in": 7200})
            if "/v2/users/u_openid_c2c/messages" in url:
                return _FakeResponse(200, {"id": "reply-1"})
            raise AssertionError(f"Unexpected POST: {url}")

        def fake_get(url, *, headers=None, timeout=None):
            self.assertEqual(url, f"{QQBotQrBinder.PROD_API_BASE}/gateway")
            self.assertEqual(headers, {"Authorization": "QQBot qq_access_tok_abc"})
            return _FakeResponse(200, {"url": "wss://api.sgroup.qq.com/websocket"})

        fake_ws = _FakeWebSocket(
            [
                {"op": 10, "d": {"heartbeat_interval": 41250}},
                {"op": 1, "s": 2},
                {
                    "op": 0,
                    "s": 3,
                    "t": "C2C_MESSAGE_CREATE",
                    "d": {
                        "id": "msg_c2c_01",
                        "content": "绑定",
                        "author": {"user_openid": "u_openid_c2c"},
                    },
                },
            ]
        )

        states: list[QrBindState] = []
        binder = QQBotQrBinder(
            http_get=fake_get,
            http_post=fake_post,
            ws_connect=lambda url: fake_ws,
            poll_interval=0.0,
            qr_timeout=5.0,
            claim_timeout=5.0,
        )
        binder.start(states.append)
        self.assertTrue(binder.wait(timeout=3.0))

        self.assertEqual([s.status for s in states], [STATUS_QR_READY, STATUS_WAITING_CLAIM, STATUS_BOUND])
        self.assertTrue(fake_ws.closed)
        # Verify Identify op=2 with intents=1<<25 and heartbeat op=1 reply.
        self.assertEqual(fake_ws.sent[0]["op"], 2)
        self.assertEqual(fake_ws.sent[0]["d"]["intents"], 1 << 25)
        self.assertEqual(fake_ws.sent[1]["op"], 1)
        # Verify passive reply sent to C2C endpoint.
        reply_calls = [c for c in post_calls if "/v2/users/u_openid_c2c/messages" in c[0]]
        self.assertEqual(len(reply_calls), 1)
        self.assertEqual(reply_calls[0][1]["content"], QQBotQrBinder.BIND_SUCCESS_REPLY)
        self.assertEqual(reply_calls[0][1]["msg_id"], "msg_c2c_01")
        self.assertEqual(states[-1].credentials["target_type"], QQ_TARGET_USER)
        self.assertEqual(states[-1].credentials["target_id"], "u_openid_c2c")

    def test_start_claim_openid_group_event_and_sandbox_endpoint(self):
        reply_calls: list[tuple[str, dict]] = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            if url == QQBotQrBinder.TOKEN_URL:
                return _FakeResponse(200, {"access_token": "tok_grp"})
            reply_calls.append((url, json or {}))
            return _FakeResponse(200, {"id": "ok"})

        def fake_get(url, *, headers=None, timeout=None):
            self.assertEqual(url, f"{QQBotQrBinder.SANDBOX_API_BASE}/gateway")
            return _FakeResponse(200, {"url": "wss://sandbox.api.sgroup.qq.com/websocket"})

        fake_ws = _FakeWebSocket(
            [
                {"op": 10, "d": {"heartbeat_interval": 30000}},
                {
                    "op": 0,
                    "s": 1,
                    "t": "GROUP_AT_MESSAGE_CREATE",
                    "d": {
                        "id": "msg_grp_99",
                        "group_openid": "grp_openid_555",
                        "author": {"member_openid": "mem_1"},
                    },
                },
            ]
        )

        states: list[QrBindState] = []
        binder = QQBotQrBinder(
            http_get=fake_get,
            http_post=fake_post,
            ws_connect=lambda url: fake_ws,
            claim_timeout=5.0,
        )
        binder.start_claim_openid("app_g", "sec_g", states.append, sandbox=True)
        self.assertTrue(binder.wait(timeout=3.0))

        self.assertEqual([s.status for s in states], [STATUS_WAITING_CLAIM, STATUS_BOUND])
        self.assertEqual(states[-1].credentials["target_type"], QQ_TARGET_GROUP)
        self.assertEqual(states[-1].credentials["target_id"], "grp_openid_555")
        self.assertEqual(reply_calls[0][0], f"{QQBotQrBinder.SANDBOX_API_BASE}/v2/groups/grp_openid_555/messages")

    def test_qq_gateway_ssrf_blocked_and_logs_never_leak_secrets(self):
        secret = "QQ_TOP_SECRET_VALUE_999"
        token = "QQ_ACCESS_TOKEN_SECRET_888"

        def fake_post(url, *, json=None, headers=None, timeout=None):
            return _FakeResponse(200, {"access_token": token})

        def fake_get(url, *, headers=None, timeout=None):
            return _FakeResponse(200, {"url": "wss://evil.example.com/ws"})

        states: list[QrBindState] = []
        binder = QQBotQrBinder(http_get=fake_get, http_post=fake_post, claim_timeout=5.0)
        with patch("src.notifications.im_qr_bind.logger") as mock_logger:
            binder.start_claim_openid("app_bad", secret, states.append)
            self.assertTrue(binder.wait(timeout=3.0))
            logged = " ".join(str(c) for c in mock_logger.warning.call_args_list)
            self.assertNotIn(secret, logged)
            self.assertNotIn(token, logged)

        self.assertEqual(states[-1].status, STATUS_ERROR)
        self.assertIn("qq.com", states[-1].error)

    def test_qq_binder_expired_and_exit_event_stop(self):
        def fake_post(url, *, json=None, headers=None, timeout=None):
            if url.endswith("/lite/create_bind_task"):
                return _FakeResponse(200, {"retcode": 0, "data": {"task_id": "tid_exp"}})
            return _FakeResponse(200, {"retcode": 0, "data": {"status": 3}})

        states: list[QrBindState] = []
        exit_event = ExitEvent()
        binder = QQBotQrBinder(exit_event=exit_event, http_post=fake_post, poll_interval=0.0)
        binder.start(states.append)
        self.assertTrue(binder.wait(timeout=3.0))
        self.assertEqual(states[-1].status, STATUS_EXPIRED)
        exit_event.set()
        binder.stop()
        self.assertFalse(binder.is_running)


class WechatIlinkQrBinderTests(unittest.TestCase):
    def test_wechat_qr_scan_and_getupdates_claim_full_flow(self):
        poll_calls = [0]
        getupdates_calls = [0]
        sent_messages: list[tuple[str, dict, dict]] = []
        wx_qr_url = "https://ilinkai.weixin.qq.com/qr/login?code=" + "a" * 80

        def fake_get(url, *, params=None, headers=None, timeout=None):
            if url.endswith("/ilink/bot/get_bot_qrcode"):
                self.assertEqual(params, {"bot_type": 3})
                return _FakeResponse(200, {"qrcode": "qr_tok_1", "qrcode_img_content": wx_qr_url})
            if url.endswith("/ilink/bot/get_qrcode_status"):
                self.assertEqual(headers.get("iLink-App-ClientVersion"), "1")
                poll_calls[0] += 1
                if poll_calls[0] == 1:
                    return _FakeResponse(200, {"status": "wait"})
                if poll_calls[0] == 2:
                    return _FakeResponse(200, {"status": "scaned"})
                return _FakeResponse(
                    200,
                    {
                        "status": "confirmed",
                        "bot_token": "wx_bot_tok_live",
                        "baseurl": "https://ilinkai.weixin.qq.com",
                        "ilink_bot_id": "bot_1",
                        "ilink_user_id": "u_meta_1",
                    },
                )
            raise AssertionError(f"Unexpected GET: {url}")

        def fake_post(url, *, json=None, headers=None, timeout=None):
            if url.endswith("/ilink/bot/getupdates"):
                self.assertEqual(headers["Authorization"], "Bearer wx_bot_tok_live")
                self.assertEqual(headers["AuthorizationType"], "ilink_bot_token")
                getupdates_calls[0] += 1
                if getupdates_calls[0] == 1:
                    # Outbound message_type=2 must be ignored.
                    return _FakeResponse(
                        200,
                        {
                            "ret": 0,
                            "get_updates_buf": "cur_1",
                            "msgs": [{"message_type": 2, "from_user_id": "bot", "context_token": "ignore"}],
                        },
                    )
                self.assertEqual(json["get_updates_buf"], "cur_1")
                return _FakeResponse(
                    200,
                    {
                        "ret": 0,
                        "get_updates_buf": "cur_2",
                        "msgs": [
                            {
                                "message_type": 1,
                                "from_user_id": "wx_user_9527",
                                "context_token": "wx_ctx_tok_5566",
                            }
                        ],
                    },
                )
            if url.endswith("/ilink/bot/sendmessage"):
                sent_messages.append((url, json or {}, headers or {}))
                return _FakeResponse(200, {"ret": 0})
            raise AssertionError(f"Unexpected POST: {url}")

        states: list[QrBindState] = []
        binder = WechatIlinkQrBinder(
            http_get=fake_get,
            http_post=fake_post,
            poll_interval=0.0,
            qr_timeout=5.0,
            claim_timeout=5.0,
        )
        binder.start(states.append)
        self.assertTrue(binder.wait(timeout=3.0))

        self.assertEqual(
            [s.status for s in states],
            [STATUS_QR_READY, STATUS_SCANNED, STATUS_WAITING_CLAIM, STATUS_BOUND],
        )
        decoded = _decode_qr_png_independent(states[0].qr_png_bytes)
        self.assertEqual(decoded["text"], wx_qr_url)
        self.assertEqual(len(sent_messages), 1)
        self.assertEqual(sent_messages[0][1]["msg"]["to_user_id"], "wx_user_9527")
        self.assertEqual(
            sent_messages[0][1]["msg"]["item_list"][0]["text_item"]["text"],
            WechatIlinkQrBinder.BIND_SUCCESS_REPLY,
        )
        creds = states[-1].credentials
        self.assertEqual(creds["bot_token"], "wx_bot_tok_live")
        self.assertEqual(creds["to_user_id"], "wx_user_9527")
        self.assertEqual(creds["context_token"], "wx_ctx_tok_5566")

    def test_wechat_data_uri_image_reused_directly(self):
        buf = io.BytesIO()
        Image.new("RGB", (12, 12), color=(255, 255, 255)).save(buf, format="PNG")
        raw_png = buf.getvalue()
        data_uri = "data:image/png;base64," + base64.b64encode(raw_png).decode("ascii")

        def fake_get(url, *, params=None, headers=None, timeout=None):
            if url.endswith("/ilink/bot/get_bot_qrcode"):
                return _FakeResponse(200, {"qrcode": "q1", "qrcode_img_content": data_uri})
            return _FakeResponse(200, {"status": "expired"})

        states: list[QrBindState] = []
        binder = WechatIlinkQrBinder(http_get=fake_get, poll_interval=0.0)
        binder.start(states.append)
        self.assertTrue(binder.wait(timeout=3.0))
        self.assertEqual(states[0].status, STATUS_QR_READY)
        self.assertEqual(states[0].qr_png_bytes, raw_png)
        self.assertEqual(states[-1].status, STATUS_EXPIRED)

    def test_wechat_claim_ret_minus_14_and_ssrf_and_redacted_logs(self):
        binder = WechatIlinkQrBinder()
        with self.assertRaises(ValueError):
            binder.start(lambda s: None, base_url="http://ilinkai.weixin.qq.com")
        with self.assertRaises(ValueError):
            binder.start_claim_session("tok", "https://evil.com", lambda s: None)

        secret_bot_token = "WX_BOT_SECRET_TOKEN_XYZ"
        states: list[QrBindState] = []
        binder_err = WechatIlinkQrBinder(
            http_post=lambda *a, **k: _FakeResponse(200, {"ret": -14, "errmsg": secret_bot_token}),
            claim_timeout=5.0,
        )
        with patch("src.notifications.im_qr_bind.logger") as mock_logger:
            binder_err.start_claim_session(secret_bot_token, ILINK_DEFAULT_BASE_URL, states.append)
            self.assertTrue(binder_err.wait(timeout=3.0))
            logged = " ".join(str(c) for c in mock_logger.warning.call_args_list)
            self.assertNotIn(secret_bot_token, logged)

        self.assertEqual(states[-1].status, STATUS_ERROR)
        self.assertIn("-14", states[-1].error)
        self.assertNotIn(secret_bot_token, states[-1].error)

        # Confirmed response returning malicious baseurl must be rejected.
        def fake_get_bad_redirect(url, *, params=None, headers=None, timeout=None):
            if url.endswith("/ilink/bot/get_bot_qrcode"):
                return _FakeResponse(200, {"qrcode": "q2", "qrcode_img_content": "https://weixin.qq.com/q"})
            return _FakeResponse(
                200,
                {"status": "confirmed", "bot_token": secret_bot_token, "baseurl": "https://evil.example.com"},
            )

        states_bad: list[QrBindState] = []
        binder_bad = WechatIlinkQrBinder(http_get=fake_get_bad_redirect, poll_interval=0.0)
        binder_bad.start(states_bad.append)
        self.assertTrue(binder_bad.wait(timeout=3.0))
        self.assertEqual(states_bad[-1].status, STATUS_ERROR)
        self.assertIn("weixin.qq.com", states_bad[-1].error)


class WechatSenderAndHelpersTests(unittest.TestCase):
    def test_options_include_wechat_ilink_mode_and_keys(self):
        self.assertIn(MODE_WECHAT_ILINK, qq_bot_ext_options.config_type[KEY_MODE]["options"])
        self.assertEqual(qq_bot_ext_options.default_config[KEY_WECHAT_BASE_URL], ILINK_DEFAULT_BASE_URL)
        self.assertEqual(qq_bot_ext_options.default_config[KEY_WECHAT_BOT_TOKEN], "")
        self.assertEqual(qq_bot_ext_options.default_config[KEY_WECHAT_USER_ID], "")
        self.assertEqual(qq_bot_ext_options.default_config[KEY_WECHAT_CONTEXT_TOKEN], "")
        for key in (
            KEY_MODE,
            KEY_WECHAT_BASE_URL,
            KEY_WECHAT_BOT_TOKEN,
            KEY_WECHAT_USER_ID,
            KEY_WECHAT_CONTEXT_TOKEN,
        ):
            meta = qq_bot_ext_options.config_type[key]
            self.assertEqual(meta.get("group"), "_ok_nsh_managed")
            self.assertTrue(meta.get("hidden"))
            self.assertNotIn("sub_configs", meta)

    def test_build_ilink_headers_and_wechat_sender(self):
        headers = build_ilink_headers("tok_abc")
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(headers["AuthorizationType"], "ilink_bot_token")
        self.assertEqual(headers["Authorization"], "Bearer tok_abc")
        decoded_uin = base64.b64decode(headers["X-WECHAT-UIN"]).decode("utf-8")
        self.assertTrue(decoded_uin.isdigit())

        calls = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            calls.append((url, json, headers))
            return _FakeResponse(200, {"ret": 0})

        sender = WechatIlinkSender(http_post=fake_post)
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        ok = sender.send(
            "https://ilinkai.weixin.qq.com/",
            "wx_tok",
            "wx_uid",
            "wx_ctx",
            "异常中断",
            "游戏失焦",
            images=[frame],
        )
        self.assertTrue(ok)
        self.assertEqual(calls[0][0], "https://ilinkai.weixin.qq.com/ilink/bot/getuploadurl")
        self.assertEqual(calls[1][0], "https://ilinkai.weixin.qq.com/ilink/bot/sendmessage")
        text_sent = calls[1][1]["msg"]["item_list"][0]["text_item"]["text"]
        self.assertIn("异常中断", text_sent)
        self.assertIn("1 张故障截图", text_sent)

        # ret == -14 returns clear Chinese expiration message and never logs secrets.
        secret_tok = "WX_BOT_SECRET_111"
        secret_ctx = "WX_CTX_SECRET_222"
        sender_exp = WechatIlinkSender(
            http_post=lambda *a, **k: _FakeResponse(200, {"ret": -14, "debug": f"{secret_tok}:{secret_ctx}"})
        )
        with patch("src.notifications.qq_notifier.logger") as mock_logger:
            ok2, reason = sender_exp.send_with_reason(
                ILINK_DEFAULT_BASE_URL, secret_tok, "uid", secret_ctx, "t", "m"
            )
            self.assertFalse(ok2)
            self.assertIn("-14", reason)
            logged = " ".join(str(c) for c in mock_logger.warning.call_args_list)
            self.assertNotIn(secret_tok, logged)
            self.assertNotIn(secret_ctx, logged)

        # SSRF rejected in sender.
        ok3, reason3 = sender.send_with_reason("http://evil.com", "t", "u", "c", "title", "msg")
        self.assertFalse(ok3)
        self.assertIn("https://", reason3)

    def test_bridge_dispatches_wechat_ilink_mode(self):
        sent = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            sent.append((url, json, headers))
            return _FakeResponse(200, {"ret": 0})

        cfg = {
            KEY_ENABLED: True,
            KEY_MODE: MODE_WECHAT_ILINK,
            KEY_WECHAT_BASE_URL: ILINK_DEFAULT_BASE_URL,
            KEY_WECHAT_BOT_TOKEN: "wx_bridge_tok",
            KEY_WECHAT_USER_ID: "wx_bridge_uid",
            KEY_WECHAT_CONTEXT_TOKEN: "wx_bridge_ctx",
        }
        bridge = QQExtNotificationBridge(lambda: cfg, http_post=fake_post, min_interval=0.0)
        try:
            bridge.on_notification("刷本完成", "逆水寒", error=False, tray=True)
            self.assertTrue(bridge.wait_until_idle(timeout=3.0))
            self.assertEqual(len(sent), 1)
            self.assertEqual(sent[0][0], f"{ILINK_DEFAULT_BASE_URL}/ilink/bot/sendmessage")
            self.assertEqual(sent[0][2]["Authorization"], "Bearer wx_bridge_tok")
        finally:
            bridge.stop()

    def test_apply_bind_result_and_send_test_notification(self):
        from src.security import is_protected_secret, unprotect_secret

        class _ConfigLike(dict):
            def __init__(self):
                super().__init__()
                self.writes: list[str] = []

            def __setitem__(self, key, value):
                self.writes.append(key)
                super().__setitem__(key, value)

        cfg = _ConfigLike()
        qq_summary = apply_qq_bind_result(
            cfg,
            {
                "app_id": "10293847",
                "app_secret": "QQ_PLAIN_SECRET_NEVER_IN_SUMMARY",
                "user_openid": "OPENID_ABCDEF123456",
                "sandbox": False,
            },
        )
        self.assertTrue(cfg[KEY_ENABLED])
        self.assertEqual(cfg[KEY_MODE], MODE_QQ_OAUTH)
        self.assertEqual(cfg[KEY_QQ_TARGET_TYPE], QQ_TARGET_USER)
        self.assertEqual(cfg[KEY_QQ_TARGET_ID], "OPENID_ABCDEF123456")
        self.assertTrue(is_protected_secret(cfg[KEY_QQ_CLIENT_SECRET]))
        self.assertNotEqual(cfg[KEY_QQ_CLIENT_SECRET], "QQ_PLAIN_SECRET_NEVER_IN_SUMMARY")
        self.assertEqual(unprotect_secret(cfg[KEY_QQ_CLIENT_SECRET]), "QQ_PLAIN_SECRET_NEVER_IN_SUMMARY")
        self.assertNotIn("QQ_PLAIN_SECRET_NEVER_IN_SUMMARY", json.dumps(qq_summary))
        self.assertNotIn(cfg[KEY_QQ_CLIENT_SECRET], json.dumps(qq_summary))
        self.assertTrue(qq_summary["has_secret"])
        self.assertGreaterEqual(len(cfg.writes), 5)

        wx_summary = apply_wechat_bind_result(
            cfg,
            {
                "base_url": "https://ilinkai.weixin.qq.com/",
                "bot_token": "WX_SECRET_BOT_TOK",
                "from_user_id": "wx_user_001122",
                "context_token": "WX_SECRET_CTX_TOK",
            },
        )
        self.assertEqual(cfg[KEY_MODE], MODE_WECHAT_ILINK)
        self.assertEqual(cfg[KEY_WECHAT_USER_ID], "wx_user_001122")
        self.assertTrue(is_protected_secret(cfg[KEY_WECHAT_BOT_TOKEN]))
        self.assertNotEqual(cfg[KEY_WECHAT_BOT_TOKEN], "WX_SECRET_BOT_TOK")
        self.assertEqual(unprotect_secret(cfg[KEY_WECHAT_BOT_TOKEN]), "WX_SECRET_BOT_TOK")
        self.assertTrue(is_protected_secret(cfg[KEY_WECHAT_CONTEXT_TOKEN]))
        self.assertNotEqual(cfg[KEY_WECHAT_CONTEXT_TOKEN], "WX_SECRET_CTX_TOK")
        self.assertEqual(unprotect_secret(cfg[KEY_WECHAT_CONTEXT_TOKEN]), "WX_SECRET_CTX_TOK")
        self.assertNotIn("WX_SECRET_BOT_TOK", json.dumps(wx_summary))
        self.assertNotIn("WX_SECRET_CTX_TOK", json.dumps(wx_summary))
        self.assertNotIn(cfg[KEY_WECHAT_BOT_TOKEN], json.dumps(wx_summary))
        self.assertNotIn(cfg[KEY_WECHAT_CONTEXT_TOKEN], json.dumps(wx_summary))
        self.assertTrue(wx_summary["has_bot_token"])
        self.assertTrue(wx_summary["has_context_token"])

        # send_test_notification for both WeChat and explicit QQ mode override decrypts stored secrets.
        posted_calls: list[tuple[str, dict, dict]] = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            posted_calls.append((url, json or {}, headers or {}))
            if url == QQOfficialOAuthSender.TOKEN_URL:
                return _FakeResponse(200, {"access_token": "t1", "expires_in": 3600})
            return _FakeResponse(200, {"ret": 0, "status": "ok", "retcode": 0})

        ok_wx, msg_wx = send_test_notification(cfg, http_post=fake_post)
        self.assertTrue(ok_wx)
        self.assertIn("成功", msg_wx)
        self.assertEqual(posted_calls[-1][2].get("Authorization"), "Bearer WX_SECRET_BOT_TOK")
        self.assertEqual(posted_calls[-1][1]["msg"]["context_token"], "WX_SECRET_CTX_TOK")

        ok_qq, msg_qq = send_test_notification(cfg, mode=MODE_QQ_OAUTH, http_post=fake_post)
        self.assertTrue(ok_qq)
        self.assertIn("成功", msg_qq)
        token_reqs = [c for c in posted_calls if c[0] == QQOfficialOAuthSender.TOKEN_URL]
        self.assertEqual(len(token_reqs), 1)
        self.assertEqual(token_reqs[0][1].get("clientSecret"), "QQ_PLAIN_SECRET_NEVER_IN_SUMMARY")

        # Missing fields produce clear Chinese errors without throwing.
        ok_missing, msg_missing = send_test_notification({KEY_MODE: MODE_QQ_OAUTH}, http_post=fake_post)
        self.assertFalse(ok_missing)
        self.assertIn("AppID", msg_missing)

        ok_ob, msg_ob = send_test_notification(
            {
                KEY_MODE: MODE_ONEBOT,
                KEY_ONEBOT_URL: "http://127.0.0.1:3000",
                KEY_ONEBOT_TARGET_TYPE: ONEBOT_PRIVATE,
                KEY_ONEBOT_TARGET_ID: "12345",
            },
            http_post=fake_post,
        )
        self.assertTrue(ok_ob)
        self.assertIn("成功", msg_ob)

        ok_wh, msg_wh = send_test_notification(
            {KEY_MODE: MODE_WEBHOOK, KEY_WEBHOOK_URL: "https://relay.example.com/hook"},
            http_post=fake_post,
        )
        self.assertTrue(ok_wh)
        self.assertIn("成功", msg_wh)


if __name__ == "__main__":
    unittest.main(verbosity=2)
