"""Conservative Qingyashu recognition; coordinates refer to the supplied frame."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Callable

import cv2
import numpy as np

from .farm_vision import read_image

_TITLE_NOISE_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]+")


class DailyVision:
    """Recognize client captures, or reference screenshots with a 23px title bar.

    Slots are zero based. OCR receives a normalized box in the input frame.
    Both independent page anchors must match before OCR or refresh detection.
    """

    TITLES = frozenset(("扮演派对", "朋友圈", "好感度", "拍照", "小镇"))
    # A refreshed title can be wider than the title originally shown in a slot.
    TITLE_BOXES = ((481, 498, 642, 555), (665, 498, 830, 555),
                   (850, 498, 1020, 555), (1035, 498, 1210, 555),
                   (1219, 498, 1400, 555))
    REFRESH_X = (626, 810, 995, 1180, 1365)

    def __init__(self, asset_root: Path):
        self.templates = {
            name: cv2.cvtColor(read_image(Path(asset_root) / f"daily_{name}.png"), cv2.COLOR_BGR2GRAY)
            for name in ("title", "recommended", "refresh", "obstruction_clear")
        }

    @staticmethod
    def _gray(frame):
        if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.dtype != np.uint8:
            return None
        if frame.ndim == 2:
            return frame
        if frame.ndim == 3 and frame.shape[2] in (3, 4):
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY if frame.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
        return None

    def _match(self, gray, name, box, layout, threshold):
        sx, sy, top = layout
        x1, y1, x2, y2 = box
        x1, x2 = round(x1 * sx), round(x2 * sx)
        y1, y2 = round((y1 - 23) * sy + top), round((y2 - 23) * sy + top)
        x1, y1 = max(0, x1), max(0, y1)
        search = gray[y1:min(gray.shape[0], y2), x1:min(gray.shape[1], x2)]
        source = self.templates[name]
        best = None
        for factor in (1.0, .98, 1.02):
            width = max(1, round(source.shape[1] * sx * factor))
            height = max(1, round(source.shape[0] * sy * factor))
            if height > search.shape[0] or width > search.shape[1]:
                continue
            template = cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)
            score = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, confidence, _, point = cv2.minMaxLoc(score)
            if np.isfinite(confidence) and confidence >= threshold and (best is None or confidence > best[0]):
                best = confidence, (x1 + point[0] + width // 2, y1 + point[1] + height // 2)
        return best

    def _layout(self, gray):
        if gray is None:
            return None
        height, width = gray.shape
        if height < 300 or not 1.65 <= width / height <= 1.95:
            return None
        # Client coordinates subtract the reference window's 23px title bar.
        layouts = ((width / 1517, height / 830, 0),
                   (width / 1517, height / 853, 23 * height / 853))
        candidates = []
        for layout in layouts:
            # Real native 1440p captures with today's HUD/font rasterization score
            # .8295 here. Keep the independent recommended anchor at .84.
            title = self._match(gray, "title", (100, 43, 230, 98), layout, .82)
            recommended = self._match(gray, "recommended", (464, 370, 563, 424), layout, .84)
            if title is not None and recommended is not None:
                candidates.append((title[0] + recommended[0], layout))
        return max(candidates, key=lambda item: item[0])[1] if candidates else None

    def is_daily(self, frame: np.ndarray) -> bool:
        return self._layout(self._gray(frame)) is not None

    def obstruction_clear_target(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Locate the user-designated 经验/大量 area without guessing a point."""
        gray = self._gray(frame)
        if gray is None:
            return None
        height, width = gray.shape
        if height < 300 or not 1.65 <= width / height <= 1.95:
            return None
        x1, x2 = round(width * .83), round(width * .96)
        y1, y2 = round(height * .40), round(height * .49)
        search = gray[y1:y2, x1:x2]
        source = self.templates["obstruction_clear"]
        best = None
        for factor in (1, .98, 1.02):
            tw = max(1, round(source.shape[1] * width / 2560 * factor))
            th = max(1, round(source.shape[0] * height / 1440 * factor))
            if tw > search.shape[1] or th > search.shape[0]:
                continue
            template = cv2.resize(source, (tw, th), interpolation=cv2.INTER_AREA)
            _, confidence, _, point = cv2.minMaxLoc(
                cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED))
            if confidence >= .88 and (best is None or confidence > best[0]):
                best = confidence, (x1 + point[0] + tw // 2, y1 + point[1] + th // 2)
        return best[1] if best else None

    def is_main(self, frame: np.ndarray, ocr_text_callable: Callable) -> bool:
        """Confirm the visible F1 日课 HUD before opening Qingya Book."""
        gray = self._gray(frame)
        if gray is None or not 1.65 <= gray.shape[1] / gray.shape[0] <= 1.95:
            return False
        label = ocr_text_callable([.93, .145, .995, .25])
        text = "".join(label.split()).upper() if isinstance(label, str) else ""
        # The small F1 badge and progress counter are intermittently omitted
        # by the runtime OCR. 日课 stays visible on the main HUD; daily-page
        # recognition is checked first by the caller.
        return "日" in text and "课" in text

    def main_daily_target(self, frame: np.ndarray, ocr_text_callable: Callable) -> tuple[int, int] | None:
        """Return the visible 日课 icon position on a freshly confirmed main HUD."""
        if not self.is_main(frame, ocr_text_callable):
            return None
        height, width = frame.shape[:2]
        return round(width * .966), round(height * .198)

    @staticmethod
    def _normalize_title(text: object) -> str | None:
        if not isinstance(text, str):
            return None
        normalized = _TITLE_NOISE_RE.sub("", text)
        return normalized or None

    def read_titles(self, frame: np.ndarray, ocr_text_callable: Callable) -> tuple[str | None, ...]:
        layout = self._layout(self._gray(frame))
        if layout is None:
            return (None,) * 5
        sx, sy, top = layout
        height, width = frame.shape[:2]
        result = []
        for x1, y1, x2, y2 in self.TITLE_BOXES:
            roi = [x1 * sx / width, ((y1 - 23) * sy + top) / height,
                   x2 * sx / width, ((y2 - 23) * sy + top) / height]
            text = ocr_text_callable(roi)
            # Strip punctuation/whitespace OCR noise (e.g. "拍！照" -> "拍照")
            # while keeping readable non-target titles so refresh changes stay verifiable.
            result.append(self._normalize_title(text))
        return tuple(result)

    def refresh_target(self, frame: np.ndarray, slot: int) -> tuple[int, int] | None:
        if type(slot) is not int or not 0 <= slot < 5:
            return None
        gray = self._gray(frame)
        layout = self._layout(gray)
        if layout is None:
            return None
        x = self.REFRESH_X[slot]
        # Card tint varies; the fifth supplied icon scores .846 against slot 1.
        # At 2560x1440 the card spacing grows slightly faster than the
        # screenshot's horizontal scale; later icons drift to the right.
        match = self._match(gray, "refresh", (x - 45, 425, x + 45, 478), layout, .82)
        return match[1] if match else None
