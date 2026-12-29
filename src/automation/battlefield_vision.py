"""ROI-based fast perception for the NSHM Passion Battlefield (激情战场) workflow."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .farm_flow import Target
from .farm_vision import FarmVision, pixel_box, read_image


BATTLEFIELD_PAGES = frozenset({
    "revive_invite",
    "downed",
    "reviving",
    "match_ready",
    "ready_accepted",
    "post_match_matching",
    "post_match_summary",
    "match_finish",
    "battle_countdown",
    "battle_active",
    "lobby_matching",
    "match_lobby",
    "arena_select",
    "main_menu",
    "main",
    "unknown",
})


@dataclass(frozen=True, slots=True)
class MinimapNavState:
    player_pos: tuple[float, float] | None
    target_pos: tuple[float, float]
    heading_deg: float | None = None
    target_deg: float | None = None
    turn_deg: float | None = None
    distance: float | None = None
    red_count: int = 0


@dataclass(frozen=True, slots=True)
class BattlefieldObservation:
    page: str
    targets: dict[str, Target]
    enemy_locked: bool = False
    arrow_offset: float | None = None
    minimap: MinimapNavState | None = None
    barrier_offset: float | None = None

    def __post_init__(self) -> None:
        if self.page not in BATTLEFIELD_PAGES:
            raise ValueError(f"Unrecognized battlefield page: {self.page}")


def _wrap_angle_deg(angle: float) -> float:
    wrapped = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


class BattlefieldVision:
    """Fast 3-tier recognition for Passion Battlefield menus, match states, target lock bar, and revives."""

    def __init__(
        self,
        battlefield_asset_root: Path,
        nshm_feature_root: Path | None = None,
        spec_path: Path | None = None,
    ) -> None:
        self.asset_root = Path(battlefield_asset_root)
        resolved_spec = spec_path or (self.asset_root / "battlefield_vision.json")
        self.spec = json.loads(resolved_spec.read_text(encoding="utf-8"))
        if self.spec.get("schema_version") != 1:
            raise ValueError("Unsupported battlefield vision schema")
        self.reference_width, self.reference_height = self.spec["reference_size"]
        self.templates: dict[str, np.ndarray] = {}
        for name, feature in self.spec["features"].items():
            source = read_image(self.asset_root / feature["file"])
            self.templates[name] = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
        self._scaled: dict[tuple[str, int, int], np.ndarray] = {}
        self.last_scores: dict[str, float] = {}

        feature_root = Path(nshm_feature_root) if nshm_feature_root is not None else self.asset_root.parent / "nshm_features"
        farm_cfg = feature_root / "farm_vision.json"
        self.farm_vision: FarmVision | None = (
            FarmVision(feature_root, farm_cfg) if farm_cfg.is_file() else None
        )

    @staticmethod
    def _to_gray(frame: np.ndarray | None) -> np.ndarray | None:
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            return None
        if frame.ndim == 2:
            return frame
        if frame.ndim == 3 and frame.shape[2] in (3, 4):
            return cv2.cvtColor(
                frame,
                cv2.COLOR_BGRA2GRAY if frame.shape[2] == 4 else cv2.COLOR_BGR2GRAY,
            )
        return None

    @staticmethod
    def frame_motion_score(prev_frame: np.ndarray | None, curr_frame: np.ndarray | None) -> float | None:
        """Compute lightweight center-viewport motion delta (0..255) to detect wall stuck states."""
        if prev_frame is None or curr_frame is None:
            return None
        try:
            ph, pw = prev_frame.shape[:2]
            ch, cw = curr_frame.shape[:2]
            if ph != ch or pw != cw or ph < 120:
                return None
            p_roi = prev_frame[round(ph * 0.22):round(ph * 0.72), round(pw * 0.22):round(pw * 0.78)]
            c_roi = curr_frame[round(ch * 0.22):round(ch * 0.72), round(cw * 0.22):round(cw * 0.78)]
            p_g = cv2.cvtColor(p_roi[:, :, :3], cv2.COLOR_BGR2GRAY) if p_roi.ndim == 3 else p_roi
            c_g = cv2.cvtColor(c_roi[:, :, :3], cv2.COLOR_BGR2GRAY) if c_roi.ndim == 3 else c_roi
            p_s = cv2.resize(p_g, (96, 54), interpolation=cv2.INTER_AREA)
            c_s = cv2.resize(c_g, (96, 54), interpolation=cv2.INTER_AREA)
            return float(np.abs(p_s.astype(np.float32) - c_s.astype(np.float32)).mean())
        except Exception:
            return None

    @staticmethod
    def detect_floor_arrow_offset(frame: np.ndarray) -> float | None:
        """Detect glowing orange directional guidance arrow offset in [-1.0, 1.0] if clearly visible."""
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
            return None
        height, width = frame.shape[:2]
        y1, y2 = round(height * 0.28), round(height * 0.66)
        x1, x2 = round(width * 0.20), round(width * 0.80)
        band = frame[y1:y2, x1:x2, :3]
        if band.size == 0:
            return None
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        # Warm glowing orange/amber chevron marker on dark ground.
        orange = (
            (hsv[:, :, 0] >= 4)
            & (hsv[:, :, 0] <= 22)
            & (hsv[:, :, 1] >= 120)
            & (hsv[:, :, 2] >= 165)
        )
        ys, xs = np.where(orange)
        if len(xs) < 18 or len(xs) > band.shape[0] * band.shape[1] * 0.05:
            return None
        # Require a reasonably compact marker rather than scattered autumn foliage.
        if float(np.std(xs)) > band.shape[1] * 0.14 or float(np.std(ys)) > band.shape[0] * 0.14:
            return None
        cx = (float(xs.mean()) + x1) / width
        return max(-1.0, min(1.0, (cx - 0.5) * 2.0))

    @staticmethod
    def detect_barrier_offset(frame: np.ndarray) -> float | None:
        """Detect fiery red/orange spawn barrier wall horizontal offset in [-1.0, 1.0]."""
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
            return None
        height, width = frame.shape[:2]
        x1, y1 = round(width * 0.14), round(height * 0.20)
        x2, y2 = round(width * 0.86), round(height * 0.60)
        band = frame[y1:y2, x1:x2, :3]
        if band.size == 0:
            return None
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        fire = (
            ((hsv[:, :, 0] <= 15) | (hsv[:, :, 0] >= 170))
            & (hsv[:, :, 1] >= 145)
            & (hsv[:, :, 2] >= 155)
        ).astype(np.uint8)
        k_size = max(3, round(5 * height / 1440) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        cleaned = cv2.morphologyEx(fire, cv2.MORPH_OPEN, kernel)
        ys, xs = np.where(cleaned > 0)
        ratio = len(xs) / float(band.shape[0] * band.shape[1])
        if ratio < 0.003:
            return None
        med_x = (float(np.median(xs)) + x1) / width
        return max(-1.0, min(1.0, (med_x - 0.5) * 2.0))

    @staticmethod
    def analyze_minimap(frame: np.ndarray) -> MinimapNavState | None:
        """Extract player position, enemy cluster target, distance, and FOV cone heading from minimap."""
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
            return None
        height, width = frame.shape[:2]
        x1, y1 = round(width * 0.790), round(height * 0.014)
        x2, y2 = round(width * 0.942), round(height * 0.212)
        crop = frame[y1:y2, x1:x2, :3]
        if crop.size == 0 or crop.shape[0] < 40 or crop.shape[1] < 40:
            return None
        nmw, nmh = 320, 236
        mm = cv2.resize(crop, (nmw, nmh), interpolation=cv2.INTER_AREA)

        yy, xx = np.ogrid[:nmh, :nmw]
        oval_red = (((xx - nmw * 0.5) / (nmw * 0.43)) ** 2 + ((yy - nmh * 0.5) / (nmh * 0.42)) ** 2) <= 1.0
        hsv = cv2.cvtColor(mm, cv2.COLOR_BGR2HSV)
        red_mask = (
            ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 168))
            & (hsv[:, :, 1] >= 130)
            & (hsv[:, :, 2] >= 130)
            & oval_red
        )
        ry, rx = np.where(red_mask)
        red_count = int(len(rx))
        if red_count >= 10:
            target_pos = (float(np.median(rx)) / nmw, float(np.median(ry)) / nmh)
        else:
            target_pos = (0.5, 0.5)

        b = mm[:, :, 0].astype(np.int16)
        g = mm[:, :, 1].astype(np.int16)
        r = mm[:, :, 2].astype(np.int16)
        # Match actual battlefield minimap geometry: central oval + 4 cardinal spawn corridors,
        # excluding diagonal corner HUD icons such as static highlights around (0.112, 0.743).
        main_oval = (((xx - nmw * 0.5) / (nmw * 0.405)) ** 2 + ((yy - nmh * 0.5) / (nmh * 0.385)) ** 2) <= 1.0
        ew_arm = (xx >= nmw * 0.03) & (xx <= nmw * 0.97) & (yy >= nmh * 0.41) & (yy <= nmh * 0.59)
        ns_arm = (xx >= nmw * 0.43) & (xx <= nmw * 0.57) & (yy >= nmh * 0.08) & (yy <= nmh * 0.92)
        playable_white = main_oval | ew_arm | ns_arm
        chroma_span = np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)
        white_mask = (
            (b >= 190)
            & (g >= 190)
            & (r >= 190)
            & (chroma_span <= 32)
            & (np.abs(b - r) <= 24)
            & playable_white
        ).astype(np.uint8)
        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(white_mask, connectivity=8)
        best_score = -1.0
        best_cx = 0.0
        best_cy = 0.0
        for idx in range(1, n_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            if not (48 <= area <= 800) or bw > 42 or bh > 42:
                continue
            if max(bw, bh) / max(1, min(bw, bh)) > 2.6:
                continue
            cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
            nx, ny = cx / nmw, cy / nmh
            if not (0.03 <= nx <= 0.97 and 0.14 <= ny <= 0.86):
                continue
            comp = (labels == idx).astype(np.uint8)
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            hull_area = float(cv2.contourArea(cv2.convexHull(contours[0])))
            solidity = area / hull_area if hull_area > 1.0 else 0.0
            if solidity < 0.60:
                continue
            score = area * min(solidity, 1.0)
            if score > best_score:
                best_score = score
                best_cx = cx
                best_cy = cy

        if best_score < 0.0:
            return MinimapNavState(
                player_pos=None,
                target_pos=target_pos,
                red_count=red_count,
            )

        player_pos = (best_cx / nmw, best_cy / nmh)
        distance = math.hypot(target_pos[0] - player_pos[0], target_pos[1] - player_pos[1])
        target_deg = math.degrees(math.atan2(target_pos[1] - player_pos[1], target_pos[0] - player_pos[0]))

        # Estimate translucent white FOV cone heading around player_pos when contrast is strong.
        interior = (((xx - nmw * 0.5) / (nmw * 0.45)) ** 2 + ((yy - nmh * 0.5) / (nmh * 0.45)) ** 2) <= 1.0
        dy = (yy - best_cy).astype(np.float32)
        dx = (xx - best_cx).astype(np.float32)
        rr = np.sqrt(dx * dx + dy * dy)
        valid = (rr >= 16.0) & (rr <= 66.0) & interior & (hsv[:, :, 1] < 85) & (hsv[:, :, 2] < 220)
        heading_deg: float | None = None
        turn_deg: float | None = None
        if np.any(valid):
            ang = np.degrees(np.arctan2(dy, dx))[valid]
            min_rgb = np.minimum(np.minimum(mm[:, :, 0], mm[:, :, 1]), mm[:, :, 2]).astype(np.float32)
            fog = (min_rgb - 0.8 * hsv[:, :, 1].astype(np.float32))[valid]
            sector_scores: list[tuple[float, int]] = []
            for deg in range(-180, 180, 5):
                diff = np.abs((ang - deg + 180.0) % 360.0 - 180.0)
                mask = diff <= 22.0
                if np.count_nonzero(mask) >= 18:
                    sector_scores.append((float(fog[mask].mean()), deg))
            if len(sector_scores) >= 2:
                sector_scores.sort(reverse=True)
                if (sector_scores[0][0] - sector_scores[-1][0]) >= 18.0:
                    top = sector_scores[:4]
                    heading_deg = math.degrees(
                        math.atan2(
                            sum(math.sin(math.radians(d)) for _, d in top),
                            sum(math.cos(math.radians(d)) for _, d in top),
                        )
                    )
                    turn_deg = _wrap_angle_deg(target_deg - heading_deg)

        return MinimapNavState(
            player_pos=player_pos,
            target_pos=target_pos,
            heading_deg=heading_deg,
            target_deg=target_deg,
            turn_deg=turn_deg,
            distance=distance,
            red_count=red_count,
        )

    def match(self, gray: np.ndarray, name: str, threshold_override: float | None = None) -> Target | None:
        feature = self.spec["features"][name]
        height, width = gray.shape[:2]
        x1, y1, x2, y2 = pixel_box(feature["roi"], width, height)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            self.last_scores[name] = 0.0
            return None
        search = gray[y1:y2, x1:x2]
        source = self.templates[name]
        base_scale = height / self.reference_height * float(feature.get("scale", 1.0))
        best: Target | None = None
        for factor in (1.0, 0.98, 1.02):
            scale = base_scale * factor
            tw = max(1, round(source.shape[1] * scale))
            th = max(1, round(source.shape[0] * scale))
            if tw > search.shape[1] or th > search.shape[0]:
                continue
            cache_key = (name, tw, th)
            if cache_key not in self._scaled:
                if len(self._scaled) > 200:
                    self._scaled.clear()
                self._scaled[cache_key] = cv2.resize(
                    source,
                    (tw, th),
                    interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
                )
            scores = cv2.matchTemplate(search, self._scaled[cache_key], cv2.TM_CCOEFF_NORMED)
            _, confidence, _, point = cv2.minMaxLoc(scores)
            if not np.isfinite(confidence):
                continue
            if best is None or confidence > best.confidence:
                best = Target(point[0] + x1, point[1] + y1, tw, th, float(confidence))
        self.last_scores[name] = 0.0 if best is None else round(best.confidence, 4)
        threshold = float(feature["threshold"] if threshold_override is None else threshold_override)
        return best if best is not None and best.confidence >= threshold else None

    @staticmethod
    def _has_red_health_bar(frame: np.ndarray) -> bool:
        """Detect the horizontal crimson/red target health bar in the top-center HUD band."""
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
            return False
        height, width = frame.shape[:2]
        x1, x2 = round(width * 0.43), round(width * 0.58)
        y1, y2 = round(height * 0.098), round(height * 0.125)
        band = frame[y1:y2, x1:x2, :3]
        if band.size == 0:
            return False
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        red_mask = (
            ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 165))
            & (hsv[:, :, 1] >= 70)
            & (hsv[:, :, 2] >= 65)
        )
        col_hits = red_mask.any(axis=0)
        return float(col_hits.mean()) >= 0.22 and float(red_mask.mean()) >= 0.04

    def detect_enemy_locked(
        self,
        frame: np.ndarray,
        gray: np.ndarray,
        ocr: Callable[[str, tuple[float, float, float, float]], Target | None] | None = None,
    ) -> bool:
        """Return True when the top-center enemy target bar is visible; uses templates/color first."""
        cancel_hit = self.match(gray, "target_bar_cancel") is not None
        left_hit = self.match(gray, "target_bar_left") is not None
        right_hit = self.match(gray, "target_bar_right") is not None
        red_bar = self._has_red_health_bar(frame)

        # Fast-path: pure visual confirmation avoids OCR overhead during active combat.
        if cancel_hit and (left_hit or right_hit or red_bar):
            return True
        if left_hit and red_bar:
            return True

        # Only invoke OCR when a single visual cue needs percentage confirmation.
        if ocr is not None and (cancel_hit or left_hit or red_bar):
            hp_text = ocr(r"\d{1,3}(?:[.,]\d+)?\s*[%％]", (0.43, 0.085, 0.57, 0.145))
            if hp_text is not None:
                return True
        return False

    @staticmethod
    def _ocr_box(
        ocr: Callable[[str, tuple[float, float, float, float]], Target | None] | None,
        pattern: str,
        roi: tuple[float, float, float, float],
        min_conf: float = 0.65,
    ) -> Target | None:
        if ocr is None:
            return None
        hit = ocr(pattern, roi)
        if hit is not None and hit.confidence >= min_conf:
            return hit
        return None

    def observe(
        self,
        frame: np.ndarray,
        ocr: Callable[[str, tuple[float, float, float, float]], Target | None] | None = None,
    ) -> BattlefieldObservation:
        """Classify screen state using fast template-first channels before OCR fallbacks."""
        gray = self._to_gray(frame)
        if gray is None:
            return BattlefieldObservation("unknown", {})
        height, width = gray.shape[:2]
        if height < 300 or not 1.65 <= width / height <= 1.95:
            return BattlefieldObservation("unknown", {})

        self.last_scores = {}

        # ------------------------------------------------------------------
        # Layer 1: Fast pure-template matches for menus, queue, and countdown.
        # ------------------------------------------------------------------
        ready_btn = self.match(gray, "ready_accept")
        if ready_btn is not None:
            return BattlefieldObservation("match_ready", {"accept": ready_btn})

        countdown_hit = self.match(gray, "countdown_title")
        if countdown_hit is not None:
            return BattlefieldObservation(
                "battle_countdown",
                {},
                barrier_offset=self.detect_barrier_offset(frame),
            )

        lobby_cancel = self.match(gray, "lobby_matching_cancel")
        if lobby_cancel is not None:
            return BattlefieldObservation("lobby_matching", {"matching": lobby_cancel})

        match_btn = self.match(gray, "match_button")
        if match_btn is not None:
            if ocr is not None:
                # Single regional OCR verifies "匹配" vs animated "匹配中 ... | 取消".
                br_state = self._ocr_box(ocr, r"(?:取消|匹配中|\d{2}:\d{2}|^匹配$)", (0.71, 0.85, 0.995, 0.98))
                if br_state is not None:
                    txt = (br_state.text or "").strip()
                    if txt == "匹配":
                        return BattlefieldObservation("match_lobby", {"match": match_btn})
                    return BattlefieldObservation("lobby_matching", {"matching": br_state})
            else:
                return BattlefieldObservation("match_lobby", {"match": match_btn})

        passion_btn = self.match(gray, "passion_card_footer")
        if passion_btn is not None:
            return BattlefieldObservation("arena_select", {"passion": passion_btn})

        arena_btn = self.match(gray, "arena_button")
        if arena_btn is not None:
            return BattlefieldObservation("main_menu", {"arena": arena_btn})

        matching_badge = self.match(gray, "matching_badge")
        if matching_badge is not None:
            lobby_nav = self._ocr_box(ocr, r"(?:巅峰赛|战绩|队伍推荐|切换战场)", (0.0, 0.12, 0.56, 0.92))
            if lobby_nav is not None:
                return BattlefieldObservation("lobby_matching", {"matching": matching_badge})
            return BattlefieldObservation("post_match_matching", {"matching": matching_badge})

        # ------------------------------------------------------------------
        # Layer 2: Fast template-only revive/downed + combat HUD check.
        # ------------------------------------------------------------------
        farm_obs = None
        if self.farm_vision is not None:
            try:
                # Template-only first so we do not pay multi-ROI OCR on every combat poll.
                farm_obs = self.farm_vision.observe(frame, None)
            except Exception:
                farm_obs = None
        if farm_obs is not None:
            if "revive" in farm_obs.signals and "revive" in farm_obs.targets:
                return BattlefieldObservation("revive_invite", {"accept": farm_obs.targets["revive"]})
            if "reviving" in farm_obs.signals:
                return BattlefieldObservation("reviving", {})
            if "downed" in farm_obs.signals:
                return BattlefieldObservation("downed", dict(farm_obs.targets))

        score_bar = self._ocr_box(ocr, r"(?:我方|敌方)", (0.34, 0.0, 0.66, 0.08))
        if score_bar is not None:
            # Quick check for teammate revive prompt popup before normal combat lock check.
            accept_btn = self._ocr_box(ocr, r"^(?:接受|确认|确定)$", (0.48, 0.55, 0.76, 0.72))
            if accept_btn is not None:
                invite_prompt = self._ocr_box(ocr, r"(?:再起|复活)", (0.33, 0.42, 0.67, 0.58))
                if invite_prompt is not None:
                    return BattlefieldObservation("revive_invite", {"accept": accept_btn})
            locked = self.detect_enemy_locked(frame, gray, ocr)
            minimap = None if locked else self.analyze_minimap(frame)
            return BattlefieldObservation(
                "battle_active",
                {},
                enemy_locked=locked,
                minimap=minimap,
            )

        # ------------------------------------------------------------------
        # Layer 3: OCR fallbacks for end-screens, popups, and main HUD.
        # ------------------------------------------------------------------
        invite_accept = self._ocr_box(ocr, r"^(?:接受|确认|确定)$", (0.48, 0.55, 0.76, 0.72))
        if invite_accept is not None:
            invite_prompt = self._ocr_box(ocr, r"(?:再起|复活)", (0.33, 0.42, 0.67, 0.58))
            if invite_prompt is not None:
                return BattlefieldObservation("revive_invite", {"accept": invite_accept})

        if self._ocr_box(ocr, r"再起保护", (0.38, 0.70, 0.62, 0.85)) is not None:
            return BattlefieldObservation("reviving", {})
        if self._ocr_box(ocr, r"(?:选择您的再起方式|复活倒计时|自动再起|复活点再起)", (0.30, 0.70, 0.97, 0.96)) is not None:
            ground = self._ocr_box(ocr, r"^(?:原地再起|复活点再起|安全区再起|免费再起)$", (0.65, 0.62, 0.95, 0.90))
            return BattlefieldObservation("downed", {"revive_ground": ground} if ground is not None else {})

        ocr_ready = self._ocr_box(ocr, r"^就位$", (0.73, 0.70, 0.88, 0.91))
        if ocr_ready is not None:
            return BattlefieldObservation("match_ready", {"accept": ocr_ready})
        if (
            self._ocr_box(ocr, r"已就位", (0.70, 0.68, 0.90, 0.92)) is not None
            and self._ocr_box(ocr, r"(?:放弃|取消)", (0.12, 0.70, 0.30, 0.92)) is not None
        ):
            return BattlefieldObservation("ready_accepted", {})

        matching_ocr = self._ocr_box(ocr, r"匹配中", (0.70, 0.86, 0.92, 0.98))
        summary_anchor = self._ocr_box(ocr, r"(?:我的战绩|对局结果|点赞全部|本场得分)", (0.10, 0.25, 0.65, 0.97))
        if matching_ocr is not None and summary_anchor is not None:
            return BattlefieldObservation("post_match_matching", {"matching": matching_ocr})

        finish_banner = self._ocr_box(
            ocr,
            r"(?:完胜|惜败|胜利|失败|平局|恭喜获得|点击空白处关闭)",
            (0.32, 0.28, 0.68, 0.96),
        )
        if finish_banner is not None:
            return BattlefieldObservation("match_finish", {"finish": finish_banner})

        if summary_anchor is not None:
            return BattlefieldObservation("post_match_summary", {})

        if self._ocr_box(ocr, r"开战倒计时", (0.37, 0.0, 0.63, 0.09)) is not None:
            return BattlefieldObservation(
                "battle_countdown",
                {},
                barrier_offset=self.detect_barrier_offset(frame),
            )

        lobby_cancel_ocr = self._ocr_box(ocr, r"取消", (0.86, 0.85, 0.995, 0.98))
        lobby_matching_ocr = self._ocr_box(ocr, r"(?:匹配中|\d{2}:\d{2})", (0.71, 0.85, 0.96, 0.98))
        queue_toast = self._ocr_box(ocr, r"匹配队列成功", (0.35, 0.08, 0.65, 0.20))
        if lobby_cancel_ocr is not None or lobby_matching_ocr is not None or queue_toast is not None:
            marker = lobby_matching_ocr or lobby_cancel_ocr or queue_toast
            return BattlefieldObservation("lobby_matching", {"matching": marker})

        ocr_match = self._ocr_box(ocr, r"^匹配$", (0.71, 0.84, 0.99, 0.98))
        if ocr_match is not None and self._ocr_box(ocr, r"(?:巅峰赛|战绩|切换战场|队伍推荐)", (0.0, 0.12, 0.60, 0.92)) is not None:
            return BattlefieldObservation("match_lobby", {"match": ocr_match})

        ocr_passion = self._ocr_box(ocr, r"(?:激情战场|多人激战)", (0.33, 0.22, 0.60, 0.86))
        if ocr_passion is not None and self._ocr_box(ocr, r"(?:竞技|江湖段位|公平论武)", (0.0, 0.02, 0.22, 0.55)) is not None:
            return BattlefieldObservation("arena_select", {"passion": ocr_passion})

        ocr_arena = self._ocr_box(ocr, r"^竞技$", (0.73, 0.46, 0.88, 0.67))
        if ocr_arena is not None and self._ocr_box(ocr, r"(?:副本|任务|武功|外观)", (0.72, 0.10, 0.99, 0.72)) is not None:
            return BattlefieldObservation("main_menu", {"arena": ocr_arena})

        in_battle_hud = self._ocr_box(ocr, r"(?:1-2|3-5|全部)", (0.04, 0.0, 0.22, 0.06)) is not None
        if not in_battle_hud and (
            (farm_obs is not None and "main" in farm_obs.signals)
            or (self._ocr_box(ocr, r"日\s*课", (0.92, 0.13, 0.995, 0.26)) is not None)
            or (
                self.farm_vision is not None
                and self.farm_vision.match(gray, "main_menu") is not None
                and (
                    self._ocr_box(ocr, r"(?:跳跃|冲刺)", (0.80, 0.75, 1.0, 0.99)) is not None
                    or self._ocr_box(ocr, r"\d{2,4}\s*[,，]\s*\d{2,4}", (0.82, 0.14, 0.96, 0.24)) is not None
                )
            )
        ):
            return BattlefieldObservation("main", {})

        if self.detect_enemy_locked(frame, gray, ocr):
            return BattlefieldObservation("battle_active", {}, enemy_locked=True)

        return BattlefieldObservation("unknown", {})


__all__ = ["BATTLEFIELD_PAGES", "BattlefieldObservation", "BattlefieldVision", "MinimapNavState"]
