"""Zero-dependency pure Python ISO/IEC 18004 QR code encoder and PNG renderer.

Supports byte mode for Versions 1-10 at error correction levels L and M,
Reed-Solomon error correction over GF(256), 8-mask penalty evaluation,
BCH(15, 5) format information, BCH(18, 6) version information (V7+),
and safe data-URI image decoding for WeChat iLink QR responses.
"""
from __future__ import annotations

import base64
import binascii
import io
import re
from typing import Final

from PIL import Image

# ISO/IEC 18004 Version 1-10 alignment pattern center coordinates.
_ALIGNMENT_CENTERS: Final[dict[int, tuple[int, ...]]] = {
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

# Remainder zero bits appended after interleaved codewords (ISO/IEC 18004 Table 1).
_REMAINDER_BITS: Final[dict[int, int]] = {
    1: 0,
    2: 7,
    3: 7,
    4: 7,
    5: 7,
    6: 7,
    7: 0,
    8: 0,
    9: 0,
    10: 0,
}

# EC level format indicator bits (ISO/IEC 18004 Table 12).
_EC_FORMAT_BITS: Final[dict[str, int]] = {
    "L": 0b01,
    "M": 0b00,
}

# RS block definitions per (version, ec_level):
# (ec_codewords_per_block, ((num_blocks_g1, data_cw_g1), ...))
# Verified against ISO/IEC 18004 Table 9.
_RS_BLOCKS: Final[dict[tuple[int, str], tuple[int, tuple[tuple[int, int], ...]]]] = {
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

# GF(256) lookup tables with primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D).
_GF_EXP: list[int] = [0] * 512
_GF_LOG: list[int] = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]

_RS_POLY_CACHE: dict[int, list[int]] = {}

_ALLOWED_DATA_URI_MIME: Final[dict[str, str]] = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/webp": "WEBP",
}
_DATA_URI_RE: Final[re.Pattern[str]] = re.compile(
    r"^data:(image/[a-z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)$",
    re.IGNORECASE,
)
_MAX_DECODED_IMAGE_BYTES: Final[int] = 4 * 1024 * 1024


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator_poly(degree: int) -> list[int]:
    cached = _RS_POLY_CACHE.get(degree)
    if cached is not None:
        return cached
    poly = [1]
    for i in range(degree):
        factor = [1, _GF_EXP[i]]
        nxt = [0] * (len(poly) + 1)
        for p_idx, p_val in enumerate(poly):
            if p_val == 0:
                continue
            nxt[p_idx] ^= p_val
            nxt[p_idx + 1] ^= _gf_mul(p_val, factor[1])
        poly = nxt
    _RS_POLY_CACHE[degree] = poly
    return poly


def _rs_remainder(data: list[int], ec_count: int) -> list[int]:
    gen = _rs_generator_poly(ec_count)
    reg = [0] * ec_count
    for byte in data:
        factor = byte ^ reg[0]
        reg = reg[1:] + [0]
        if factor != 0:
            for idx in range(ec_count):
                reg[idx] ^= _gf_mul(gen[idx + 1], factor)
    return reg


def _count_bits_for_byte_mode(version: int) -> int:
    return 8 if version <= 9 else 16


def _total_data_codewords(version: int, ec_level: str) -> int:
    _, groups = _RS_BLOCKS[(version, ec_level)]
    return sum(count * data_cw for count, data_cw in groups)


def _max_byte_capacity(version: int, ec_level: str) -> int:
    total_bits = _total_data_codewords(version, ec_level) * 8
    header_bits = 4 + _count_bits_for_byte_mode(version)
    return (total_bits - header_bits) // 8


def _select_version_and_ec(payload_len: int, ec_level: str | None) -> tuple[int, str]:
    if ec_level is not None:
        lvl = str(ec_level).strip().upper()
        if lvl not in _EC_FORMAT_BITS:
            raise ValueError(f"不支持的 QR 纠错等级: {ec_level}（仅支持 L / M）")
        levels_to_try = (lvl,)
    else:
        # Prefer M for stronger error tolerance; fall back to L above 213 bytes (up to 271 bytes).
        levels_to_try = ("M", "L")

    for lvl in levels_to_try:
        for version in range(1, 11):
            if payload_len <= _max_byte_capacity(version, lvl):
                return version, lvl

    max_cap = _max_byte_capacity(10, levels_to_try[-1])
    raise ValueError(f"QR 数据长度超出支持上限（当前 {payload_len} 字节，最大 {max_cap} 字节）")


def _encode_data_codewords(payload: bytes, version: int, ec_level: str) -> list[int]:
    total_data_cw = _total_data_codewords(version, ec_level)
    total_bits = total_data_cw * 8
    count_bits = _count_bits_for_byte_mode(version)

    bits: list[int] = []

    def _append_bits(value: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            bits.append((value >> shift) & 1)

    # Byte mode indicator (0100) + byte length + raw bytes.
    _append_bits(0b0100, 4)
    _append_bits(len(payload), count_bits)
    for byte in payload:
        _append_bits(byte, 8)

    # Terminator: up to 4 zero bits.
    terminator = min(4, total_bits - len(bits))
    bits.extend([0] * terminator)

    # Pad to byte boundary.
    pad_to_byte = (8 - (len(bits) % 8)) % 8
    bits.extend([0] * pad_to_byte)

    codewords: list[int] = []
    for i in range(0, len(bits), 8):
        val = 0
        for b in bits[i : i + 8]:
            val = (val << 1) | b
        codewords.append(val)

    # Alternating pad codewords 0xEC, 0x11.
    pad_bytes = (0xEC, 0x11)
    pad_idx = 0
    while len(codewords) < total_data_cw:
        codewords.append(pad_bytes[pad_idx])
        pad_idx ^= 1
    return codewords


def _interleave_and_build_bits(data_cw: list[int], version: int, ec_level: str) -> list[int]:
    ec_per_block, groups = _RS_BLOCKS[(version, ec_level)]
    data_blocks: list[list[int]] = []
    ec_blocks: list[list[int]] = []
    offset = 0
    for block_count, block_data_len in groups:
        for _ in range(block_count):
            block = data_cw[offset : offset + block_data_len]
            offset += block_data_len
            data_blocks.append(block)
            ec_blocks.append(_rs_remainder(block, ec_per_block))

    interleaved: list[int] = []
    max_data_len = max(len(b) for b in data_blocks)
    for col in range(max_data_len):
        for block in data_blocks:
            if col < len(block):
                interleaved.append(block[col])
    for col in range(ec_per_block):
        for ec_block in ec_blocks:
            interleaved.append(ec_block[col])

    bitstream: list[int] = []
    for cw in interleaved:
        for shift in range(7, -1, -1):
            bitstream.append((cw >> shift) & 1)
    bitstream.extend([0] * _REMAINDER_BITS[version])
    return bitstream


def _format_info_bits(ec_level: str, mask_id: int) -> int:
    data5 = (_EC_FORMAT_BITS[ec_level] << 3) | (mask_id & 0b111)
    rem = data5 << 10
    for bit in range(14, 9, -1):
        if (rem >> bit) & 1:
            rem ^= 0x537 << (bit - 10)
    return ((data5 << 10) | rem) ^ 0x5412


def _version_info_bits(version: int) -> int:
    rem = version << 12
    for bit in range(17, 11, -1):
        if (rem >> bit) & 1:
            rem ^= 0x1F25 << (bit - 12)
    return (version << 12) | rem


def _init_function_patterns(version: int) -> tuple[list[list[bool]], list[list[bool]]]:
    size = 17 + 4 * version
    modules = [[False] * size for _ in range(size)]
    is_func = [[False] * size for _ in range(size)]

    def _set_func(r: int, c: int, dark: bool) -> None:
        modules[r][c] = dark
        is_func[r][c] = True

    # 1. Three 7x7 finder patterns + 1-module white separators.
    for top, left in ((0, 0), (0, size - 7), (size - 7, 0)):
        for dr in range(-1, 8):
            r = top + dr
            if not (0 <= r < size):
                continue
            for dc in range(-1, 8):
                c = left + dc
                if not (0 <= c < size):
                    continue
                if dr in (-1, 7) or dc in (-1, 7):
                    _set_func(r, c, False)
                else:
                    dist = max(abs(dr - 3), abs(dc - 3))
                    _set_func(r, c, dist != 2)

    # 2. Alignment patterns (5x5) for Version >= 2.
    centers = _ALIGNMENT_CENTERS[version]
    for cr in centers:
        for cc in centers:
            if (cr < 9 and cc < 9) or (cr < 9 and cc >= size - 8) or (cr >= size - 8 and cc < 9):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    dist = max(abs(dr), abs(dc))
                    _set_func(cr + dr, cc + dc, dist != 1)

    # 3. Timing patterns along row 6 and column 6.
    for idx in range(8, size - 8):
        dark = (idx % 2) == 0
        if not is_func[6][idx]:
            _set_func(6, idx, dark)
        if not is_func[idx][6]:
            _set_func(idx, 6, dark)

    # 4. Dark module (fixed at row 4*version + 9, col 8).
    _set_func(4 * version + 9, 8, True)

    # 5. Reserve format information modules (populated per mask).
    for c in range(9):
        if c != 6:
            is_func[8][c] = True
    for r in range(8):
        if r != 6:
            is_func[r][8] = True
    for c in range(size - 8, size):
        is_func[8][c] = True
    for r in range(size - 7, size):
        is_func[r][8] = True

    # 6. Version information (Version >= 7).
    if version >= 7:
        ver_bits = _version_info_bits(version)
        for i in range(18):
            bit = bool((ver_bits >> i) & 1)
            a = i // 3
            b = i % 3
            _set_func(size - 11 + b, a, bit)
            _set_func(a, size - 11 + b, bit)

    return modules, is_func


def _write_format_info(modules: list[list[bool]], ec_level: str, mask_id: int) -> None:
    size = len(modules)
    fmt = _format_info_bits(ec_level, mask_id)

    # Copy 1 around top-left finder (bit 14 -> bit 0).
    coords_1 = (
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    )
    # Copy 2 along bottom-left and top-right (bit 14 -> bit 0).
    coords_2 = (
        (size - 1, 8), (size - 2, 8), (size - 3, 8), (size - 4, 8),
        (size - 5, 8), (size - 6, 8), (size - 7, 8),
        (8, size - 8), (8, size - 7), (8, size - 6), (8, size - 5),
        (8, size - 4), (8, size - 3), (8, size - 2), (8, size - 1),
    )
    for idx in range(15):
        bit = bool((fmt >> (14 - idx)) & 1)
        r1, c1 = coords_1[idx]
        r2, c2 = coords_2[idx]
        modules[r1][c1] = bit
        modules[r2][c2] = bit


def _place_data_bits(
    modules: list[list[bool]],
    is_func: list[list[bool]],
    bitstream: list[int],
) -> None:
    size = len(modules)
    bit_idx = 0
    total_bits = len(bitstream)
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
                    modules[row][c] = bool(bitstream[bit_idx]) if bit_idx < total_bits else False
                    bit_idx += 1
        upward = not upward
        col -= 2


def _mask_condition(mask_id: int, r: int, c: int) -> bool:
    if mask_id == 0:
        return (r + c) % 2 == 0
    if mask_id == 1:
        return r % 2 == 0
    if mask_id == 2:
        return c % 3 == 0
    if mask_id == 3:
        return (r + c) % 3 == 0
    if mask_id == 4:
        return ((r // 2) + (c // 3)) % 2 == 0
    if mask_id == 5:
        return ((r * c) % 2) + ((r * c) % 3) == 0
    if mask_id == 6:
        return (((r * c) % 2) + ((r * c) % 3)) % 2 == 0
    return (((r + c) % 2) + ((r * c) % 3)) % 2 == 0


def _apply_mask(
    base_modules: list[list[bool]],
    is_func: list[list[bool]],
    ec_level: str,
    mask_id: int,
) -> list[list[bool]]:
    size = len(base_modules)
    masked = [row[:] for row in base_modules]
    for r in range(size):
        func_row = is_func[r]
        mod_row = masked[r]
        for c in range(size):
            if not func_row[c] and _mask_condition(mask_id, r, c):
                mod_row[c] = not mod_row[c]
    _write_format_info(masked, ec_level, mask_id)
    return masked


def _line_penalty(line: list[bool]) -> int:
    penalty = 0
    # Rule 1: 5+ consecutive same-color modules.
    run_len = 1
    prev = line[0]
    for cur in line[1:]:
        if cur == prev:
            run_len += 1
        else:
            if run_len >= 5:
                penalty += 3 + (run_len - 5)
            prev = cur
            run_len = 1
    if run_len >= 5:
        penalty += 3 + (run_len - 5)

    # Rule 3: Finder-like 1:1:3:1:1 patterns with 4 light modules on either side.
    pat_a = (True, False, True, True, True, False, True, False, False, False, False)
    pat_b = (False, False, False, False, True, False, True, True, True, False, True)
    n = len(line)
    for i in range(n - 10):
        window = tuple(line[i : i + 11])
        if window == pat_a or window == pat_b:
            penalty += 40
    return penalty


def _evaluate_penalty(modules: list[list[bool]]) -> int:
    size = len(modules)
    penalty = 0

    # Rules 1 & 3 on rows and columns.
    for r in range(size):
        penalty += _line_penalty(modules[r])
    for c in range(size):
        col_line = [modules[r][c] for r in range(size)]
        penalty += _line_penalty(col_line)

    # Rule 2: 2x2 blocks of identical color.
    for r in range(size - 1):
        row0 = modules[r]
        row1 = modules[r + 1]
        for c in range(size - 1):
            v = row0[c]
            if v == row0[c + 1] == row1[c] == row1[c + 1]:
                penalty += 3

    # Rule 4: Dark/light ratio deviation from 50%.
    dark_count = sum(1 for row in modules for cell in row if cell)
    total = size * size
    ratio_pct = (dark_count * 100.0) / float(total)
    k = int(abs(ratio_pct - 50.0) // 5.0)
    penalty += k * 10
    return penalty


def make_qr_matrix(data: str, *, ec_level: str | None = None) -> list[list[bool]]:
    """Encode UTF-8 text into an ISO/IEC 18004 QR boolean matrix (True=dark, False=light)."""
    if not isinstance(data, str) or not data:
        raise ValueError("QR 码内容不能为空")
    payload = data.encode("utf-8")
    version, selected_ec = _select_version_and_ec(len(payload), ec_level)
    data_cw = _encode_data_codewords(payload, version, selected_ec)
    bitstream = _interleave_and_build_bits(data_cw, version, selected_ec)
    base_modules, is_func = _init_function_patterns(version)
    _place_data_bits(base_modules, is_func, bitstream)

    best_matrix: list[list[bool]] | None = None
    best_penalty = 1 << 30
    for mask_id in range(8):
        candidate = _apply_mask(base_modules, is_func, selected_ec, mask_id)
        score = _evaluate_penalty(candidate)
        if score < best_penalty:
            best_penalty = score
            best_matrix = candidate
    assert best_matrix is not None
    return best_matrix


def render_qr_png_bytes(
    data: str,
    *,
    box_size: int = 8,
    border: int = 4,
    ec_level: str | None = None,
) -> bytes:
    """Render an ISO/IEC 18004 QR code for UTF-8 data into PNG image bytes."""
    if box_size < 1:
        raise ValueError("box_size 必须大于等于 1")
    if border < 0:
        raise ValueError("border 不能为负数")

    matrix = make_qr_matrix(data, ec_level=ec_level)
    n = len(matrix)
    img_modules = n + 2 * border
    img_pixels = img_modules * box_size

    img = Image.new("L", (img_pixels, img_pixels), color=255)
    pixels = img.load()
    for r, row in enumerate(matrix):
        y0 = (r + border) * box_size
        for c, is_dark in enumerate(row):
            if not is_dark:
                continue
            x0 = (c + border) * box_size
            for dy in range(box_size):
                py = y0 + dy
                for dx in range(box_size):
                    pixels[x0 + dx, py] = 0

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def decode_data_image_bytes(data_uri: str) -> bytes | None:
    """Safely decode an allowlisted data:image/(png|jpeg|webp);base64,... URI to raw image bytes."""
    if not isinstance(data_uri, str):
        return None
    text = data_uri.strip()
    match = _DATA_URI_RE.match(text)
    if not match:
        return None
    mime = match.group(1).lower()
    expected_fmt = _ALLOWED_DATA_URI_MIME.get(mime)
    if expected_fmt is None:
        return None

    b64_payload = re.sub(r"\s+", "", match.group(2))
    if not b64_payload:
        return None
    # Reject oversized payload before decoding.
    if (len(b64_payload) * 3) // 4 > _MAX_DECODED_IMAGE_BYTES:
        return None

    try:
        raw = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError):
        return None
    if not raw or len(raw) > _MAX_DECODED_IMAGE_BYTES:
        return None

    try:
        with Image.open(io.BytesIO(raw)) as img:
            fmt = (img.format or "").upper()
            img.verify()
        if fmt != expected_fmt:
            return None
    except Exception:
        return None
    return raw
