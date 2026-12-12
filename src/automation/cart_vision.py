"""Read battlefield markers and the selected name from one native frame."""
from dataclasses import dataclass
import re
import unicodedata


CART_NAME = "辎重车"
SIMPLIFIED_CART = str.maketrans("輜車", "辎车")


@dataclass(frozen=True, slots=True)
class CartView:
    in_battle: bool = False
    respawning: bool = False
    points: int | None = None
    target: str = ""
    selection_uncertain: bool = False


def _text(boxes):
    text = "".join(box.name for box in sorted(boxes, key=lambda box: box.x))
    return "".join(unicodedata.normalize("NFKC", text).split())


def _points(text):
    if re.fullmatch(r"[0-9]{1,9}|[0-9]{1,3}(?:,[0-9]{3}){1,2}", text):
        return int(text.replace(",", ""))
    return None


def _partial_cart_name(name):
    return 2 <= len(name) <= 3 and name.endswith("重车")


def _has_target_bar_context(boxes):
    for box in boxes:
        text = "".join(unicodedata.normalize("NFKC", box.name).split())
        if re.fullmatch(r"[0-9]+级", text) or re.fullmatch(r"[0-9]+(?:\.[0-9]+)?%", text):
            return True
    return False


class CartVision:
    def __init__(self, find, ocr):
        self.find = find
        self.ocr = ocr

    def observe(self, frame):
        height, width = frame.shape[:2]
        if self.find(frame, "cart_respawn_choice", .87, .025) or self.find(
                frame, "cart_respawn_prompt", .87, .025):
            return CartView(respawning=True)

        # Enemy and friendly cart rows may each change position or disappear.
        marker = self.find(frame, "cart_points_label", .76, .095)
        if marker is None:
            return CartView()
        value_left = (marker.x + marker.width) / width
        # Limit the scan to the point digits, before the neighboring details icon.
        points_roi = (value_left + .004, marker.y / height - .004,
                      value_left + .045, (marker.y + marker.height) / height + .005)
        score_boxes = self.ocr(frame, points_roi, 1440)
        points = _points(_text(score_boxes)) if len(score_boxes) == 1 else None
        target, uncertain = self._selected_name(frame, height)
        return CartView(in_battle=True, points=points, target=target, selection_uncertain=uncertain)

    def _selected_name(self, frame, height):
        left = self.find(frame, "cart_target_left", .58, .063)
        right = self.find(frame, "cart_target_right", .60, .063)
        bar = max((edge for edge in (left, right) if edge is not None),
                  key=lambda edge: edge.confidence, default=None)
        if bar is None:
            if any(self._cart_glyphs(frame, None, suffix) for suffix in ("", "_snow")):
                return CART_NAME, False
            return self._top_band_target(frame)
        # Only the top selected-target bar authorizes an attack. World-space
        # nameplates and the sidebar are outside this region.
        bar_top = bar.y / height
        roi = (.4375, max(0., bar_top - .028), .5625, bar_top + .002)
        name = _text(self.ocr(frame, roi, 2880)).translate(SIMPLIFIED_CART)
        if name == CART_NAME or (name and not _partial_cart_name(name)):
            return name, False
        alternate, boxes = self._header_name(frame, bar_top)
        if alternate == CART_NAME or (alternate and not _partial_cart_name(alternate)):
            return alternate, False
        if _partial_cart_name(alternate) and _has_target_bar_context(boxes):
            return CART_NAME, False
        # Fall back to glyph matching even when OCR returns empty under HDR or skill effects.
        if any(self._cart_glyphs(frame, bar_top, suffix) for suffix in ("", "_snow")):
            return CART_NAME, False
        return "", True

    def _header_name(self, frame, bar_top):
        height, width = frame.shape[:2]
        roi = (.3359375, max(0., bar_top - .02917), .66796875, bar_top + .00555)
        resized_width = (roi[2] - roi[0]) * width * max(1., 4320 / height)
        boxes = self.ocr(frame, roi, 4320)
        center = [box for box in boxes
                  if .25 * resized_width <= box.x + box.width / 2 <= .75 * resized_width]
        return _text(center).translate(SIMPLIFIED_CART), boxes

    def _top_band_target(self, frame):
        height, width = frame.shape[:2]
        roi = (.30, .08, .70, .19)
        crop_width = (roi[2] - roi[0]) * width * max(1., 1440 / height)
        boxes = self.ocr(frame, roi, 1440)
        if not boxes:
            return "", False
        center = [box for box in boxes
                  if .35 * crop_width <= box.x + getattr(box, "width", 0) / 2 <= .65 * crop_width]
        name = _text(center).translate(SIMPLIFIED_CART)
        has_bar = _has_target_bar_context(boxes)
        if name == CART_NAME or (_partial_cart_name(name) and has_bar):
            return CART_NAME, False
        if has_bar and name:
            return name, False
        if has_bar:
            return "", True
        return "", False

    def _cart_glyphs(self, frame, bar_top, suffix):
        height, width = frame.shape[:2]
        label = self.find(frame, f"cart_target_name{suffix}", .75, .063, horizontal=.006)
        if label is None:
            return False
        if bar_top is None:
            if not (.05 <= label.y / height <= .14 and .40 <= label.x / width <= .60):
                return False
        elif not .018 <= bar_top - label.y / height <= .033:
            return False
        glyph = self.find(frame, f"cart_target_first_glyph{suffix}", .72, .063, horizontal=.006)
        return (glyph is not None and abs(label.x - glyph.x) <= .006 * width
                and abs(label.y - glyph.y) <= .008 * height)
