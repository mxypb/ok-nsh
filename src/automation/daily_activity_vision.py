"""Current-frame, ROI-bound recognition for the five Qingya Book activities.

Reference crops contain stable labels/buttons, never a party name or gift item.
All coordinates are in the 2560x1440 reference client; outputs use input pixels.
"""
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import re

import cv2
import numpy as np

from .daily_activities import ActivityObservation, WEEKLY_MILESTONES
from .daily_vision import DailyVision
from .farm_flow import Target
from .farm_vision import read_image


@dataclass(frozen=True)
class DailyCardState:
    completed: bool = False
    claim_target: Target | None = None


# name: (reference file, crop pixels, search ROI in reference client pixels)
FEATURES = {
    "daily_done": ("28_daily_done.png", (0, 0, 240, 139), (780, 910, 2395, 1110)),
    "daily_claim": ("27_daily_claim.png", (0, 0, 240, 139), (780, 910, 2395, 1110)),
    "main_daily": ("01_moments.png", (2423, 230, 2513, 315), (2370, 190, 2555, 355)),
    "main_daily_live": ("31_main_hud.png", (2430, 252, 2508, 310), (2390, 210, 2550, 350)),
    "main_menu_closed": ("31_main_hud.png", (2430, 32, 2525, 110), (2390, 0, 2560, 145)),
    "main_menu_close": ("29_main_menu.png", (2461, 29, 2532, 100), (2420, 0, 2560, 130)),
    "main_menu_party": ("29_main_menu.png", (1850, 263, 1940, 347), (1810, 230, 1980, 380)),
    "main_menu_affection": ("29_main_menu.png", (1852, 426, 1940, 470), (1810, 395, 1980, 500)),
    "main_menu_town": ("29_main_menu.png", (1780, 764, 1875, 850), (1740, 730, 1915, 880)),
    "moments_tabs": ("01_moments.png", (393, 27, 990, 92), (340, 0, 1030, 120)),
    "moments_nav": ("01_moments.png", (148, 243, 300, 283), (120, 205, 330, 310)),
    "like_off": ("02_like.png", (20, 42, 65, 88), (500, 300, 690, 1300)),
    "like_on": ("03_liked.png", (10, 6, 56, 53), (500, 300, 690, 1300)),
    "affection_title": ("04_affection.png", (213, 47, 344, 110), (180, 20, 390, 140)),
    "affection_nav": ("04_affection.png", (44, 526, 248, 575), (15, 490, 275, 610)),
    "meet": ("04_affection.png", (2015, 932, 2191, 1109), (1860, 850, 2310, 1210)),
    "gift": ("07_meeting.png", (2369, 278, 2460, 387), (2310, 230, 2520, 420)),
    "meeting_chat": ("07_meeting.png", (2370, 453, 2457, 557), (2310, 420, 2520, 600)),
    "gift_header": ("09_gift_grid.png", (80, 36, 320, 101), (1280, 0, 2560, 700)),
    "gift_hint": ("09_gift_grid.png", (387, 116, 689, 158), (1280, 50, 2560, 800)),
    "send_gift": ("11_send.png", (292, 40, 402, 90), (1280, 700, 2560, 1400)),
    "gift_question": ("12_send_confirm.png", (1328, 705, 1645, 763), (1260, 650, 1700, 820)),
    "confirm": ("12_send_confirm.png", (2250, 680, 2380, 747), (2180, 620, 2460, 830)),
    "exit_question": ("19_exit_confirm.png", (1034, 677, 1502, 732), (970, 610, 1570, 800)),
    "party_title": ("13_party_list.png", (208, 48, 464, 113), (170, 10, 510, 150)),
    "party_nav": ("13_party_list.png", (50, 232, 246, 283), (10, 185, 280, 320)),
    "party_join": ("15_party_join.png", (43, 53, 281, 98), (800, 650, 2560, 1440)),
    "party_welcome": ("16_party_intro.png", (1031, 145, 1573, 292), (950, 90, 1650, 330)),
    "party_dismiss": ("16_party_intro.png", (1142, 1358, 1466, 1402), (1070, 1310, 1530, 1440)),
    "party_estate": ("17_party_scene.png", (1918, 26, 2114, 85), (1860, 0, 2170, 125)),
    "party_exit": ("17_party_scene.png", (2035, 253, 2104, 321), (1650, 200, 2160, 370)),
    "flying": ("20_flying.png", (202, 283, 343, 335), (0, 0, 2560, 1440)),
    "camera_move": ("21_camera.png", (300, 58, 434, 99), (240, 20, 480, 140)),
    "camera_shutter": ("21_camera.png", (2323, 1382, 2409, 1416), (2260, 1330, 2460, 1440)),
    "preview_info": ("22_photo_preview.png", (277, 1322, 450, 1373), (210, 1270, 510, 1420)),
    "photo_close": ("22_photo_preview.png", (2254, 100, 2356, 202), (2200, 50, 2410, 255)),
    "town_title": ("24_town_intro.png", (980, 187, 1584, 306), (900, 140, 1660, 340)),
    "town_intro_dismiss": ("24_town_intro.png", (1122, 1349, 1446, 1397), (1040, 1310, 1530, 1440)),
    "town_overview": ("26_town_scene.png", (2350, 100, 2460, 156), (2290, 55, 2520, 195)),
    "town_efficiency": ("26_town_scene.png", (1912, 88, 2154, 131), (1840, 35, 2230, 180)),
    # These supplied crops retain actual 1:1 client pixels. Their own image
    # dimensions are not a full-screen reference size for template scaling.
    "daily_progress_title": ("32_daily_progress.png", (30, 30, 287, 85), (190, 1130, 550, 1250)),
    "daily_progress_reward": ("33_daily_100_reward.png", (0, 0, 199, 215), (1080, 1160, 1360, 1425)),
    "weekly_progress_reward": ("34_weekly_reward.png", (0, 0, 291, 223), (1360, 1130, 1710, 1435)),
    "reward_popup_hint": ("35_reward_popup.png", (1060, 830, 1450, 890), (1000, 780, 1510, 940)),
    "reward_popup_title": ("35_reward_popup.png", (560, 580, 935, 760), (450, 530, 1100, 810)),
    "weekly_expanded_title": ("36_weekly_expanded.png", (590, 1172, 855, 1224), (550, 1130, 910, 1260)),
    "weekly_progress_expanded": ("36_weekly_expanded.png", (1390, 1130, 1610, 1405), (1340, 1100, 1660, 1440)),
    "weekly_claimable_label": ("36_weekly_expanded.png", (1450, 1155, 1580, 1200), (850, 1135, 1800, 1215)),
}

# Icon boxes are relative to their supplied crops, excluding progress text.
# Returning these boxes makes the adapter click the diamond's actual center.
PROGRESS_ICONS = {"daily_progress_reward": (49, 45, 175, 171),
                  "weekly_progress_reward": (74, 78, 202, 206),
                  "weekly_progress_expanded": (45, 85, 185, 185)}
PROGRESS_DETAILS = {"daily_progress_reward": ((72, 164, 150, 204),),
                    "weekly_progress_reward": ((5, 7, 280, 52), (70, 58, 208, 96)),
                    "weekly_progress_expanded": ((60, 25, 190, 70),)}

# Exclude the item itself: all five expanded milestones share this gold halo.
_HALO_Y, _HALO_X = np.ogrid[-85:85, -85:85]
_WEEKLY_HALO_RING = ((_HALO_X**2 + _HALO_Y**2 >= 65**2)
                     & (_HALO_X**2 + _HALO_Y**2 <= 85**2))

CHARACTERS = ("叶问舟", "叶雪青", "姬蜜儿", "无情", "阿初", "方承意", "燕无归")
CHARACTER_BOXES = ((330, 1337, 499, 1398), (649, 1337, 822, 1398),
                   (970, 1337, 1142, 1398), (1320, 1337, 1444, 1398),
                   (1632, 1337, 1750, 1398), (1925, 1337, 2101, 1398),
                   (2250, 1337, 2310, 1398))


class DailyActivityVision:
    def __init__(self, asset_root: Path, character: str = "自动"):
        root = Path(asset_root)
        # Accept assets/, assets/daily_steps/ or the existing nshm_features root.
        self.asset_root = root if (root / "01_moments.png").is_file() else (
            root / "daily_steps" if (root / "daily_steps").is_dir() else root.parent / "daily_steps")
        self.daily = DailyVision(self.asset_root.parent / "nshm_features")
        if character not in ("自动", "", *CHARACTERS, "燕"):
            raise ValueError(f"Unsupported visible affection character: {character}")
        self.character = "叶问舟" if character in ("自动", "") else "燕无归" if character == "燕" else character
        self.templates = {}
        self.colors = {}
        sources = {}
        for name, (filename, box, _) in FEATURES.items():
            if filename not in sources:
                sources[filename] = read_image(self.asset_root / filename)
            x1, y1, x2, y2 = box
            crop = sources[filename][y1:y2, x1:x2].copy()
            self.colors[name] = crop
            self.templates[name] = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        for name, box in zip(CHARACTERS, CHARACTER_BOXES):
            x1, y1, x2, y2 = box
            self.templates[name] = cv2.cvtColor(sources["04_affection.png"][y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        self.last_scores = {}
        self._scaled = {}

    def _match(self, gray, name, roi=None, threshold=.86):
        h, w = gray.shape
        roi = roi or FEATURES[name][2]
        x1, y1, x2, y2 = self._box(roi, w, h)
        search = gray[y1:y2, x1:x2]
        source = self.templates[name]
        best = None
        # Join/flying references lack a full-screen reference: account for the
        # supplied crop's display scale, with exact label geometry still required.
        factors = (.98, 1., 1.02) if name not in ("party_join", "flying") else (.5, .75, 1., 1.5, 2., 2.5, 2.6)
        scaled = []
        for factor in factors:
            tw, th = max(2, round(source.shape[1] * w / 2560 * factor)), max(2, round(source.shape[0] * h / 1440 * factor))
            if tw > search.shape[1] or th > search.shape[0]:
                continue
            key = name, tw, th
            if key not in self._scaled:
                self._scaled[key] = cv2.resize(source, (tw, th), interpolation=cv2.INTER_AREA)
            scaled.append((tw, th, self._scaled[key]))

        def match(item):
            tw, th, template = item
            _, confidence, _, point = cv2.minMaxLoc(
                cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED))
            return tw, th, confidence, point

        # These two legacy crop references need seven full-size searches. Run
        # the same searches on immutable pixels in a bounded pool, preserving
        # factor order (including ties), coverage, thresholds and coordinates.
        # The context joins all workers before returning, including on errors.
        if name in ("party_join", "flying") and len(scaled) > 1:
            with ThreadPoolExecutor(max_workers=3) as pool:
                matches = list(pool.map(match, scaled))
        else:
            matches = map(match, scaled)
        for tw, th, confidence, point in matches:
            if np.isfinite(confidence) and (best is None or confidence > best.confidence):
                best = Target(x1 + point[0], y1 + point[1], tw, th, float(confidence))
        self.last_scores[name] = best.confidence if best else 0.
        return best if best and best.confidence >= threshold else None

    def _party_exit_target(self, frame, gray):
        target = self._match(gray, "party_exit")
        if target is not None or frame.ndim != 3 or frame.shape[2] < 3:
            return target
        # The HUD shifts this icon when neighbouring controls change. Match its
        # near-white arrow shape as well as its original appearance so scenery,
        # nameplates and character effects do not become part of the template.
        h, w = gray.shape
        x1, y1, x2, y2 = self._box(FEATURES["party_exit"][2], w, h)
        search = cv2.inRange(frame[y1:y2, x1:x2, :3], (230, 230, 230), (255, 255, 255))
        # Smooth subpixel edges so a downscaled HUD retains the same shape.
        search = cv2.GaussianBlur(search, (5, 5), 0)
        source = self.colors["party_exit"]
        best = None
        for factor in (.98, 1., 1.02):
            tw = max(2, round(source.shape[1] * w / 2560 * factor))
            th = max(2, round(source.shape[0] * h / 1440 * factor))
            if tw > search.shape[1] or th > search.shape[0]:
                continue
            key = "party_exit_shape", tw, th
            if key not in self._scaled:
                scaled = cv2.resize(source, (tw, th), interpolation=cv2.INTER_AREA)
                mask = cv2.inRange(scaled, (230, 230, 230), (255, 255, 255))
                self._scaled[key] = cv2.GaussianBlur(mask, (5, 5), 0)
            _, confidence, _, point = cv2.minMaxLoc(
                cv2.matchTemplate(search, self._scaled[key], cv2.TM_CCOEFF_NORMED))
            if np.isfinite(confidence) and (best is None or confidence > best.confidence):
                best = Target(x1 + point[0], y1 + point[1], tw, th, float(confidence))
        self.last_scores["party_exit_shape"] = best.confidence if best else 0.
        return best if best and best.confidence >= .90 else None

    @staticmethod
    def _box(box, width, height):
        return tuple(round(v * (width / 2560 if i % 2 == 0 else height / 1440)) for i, v in enumerate(box))

    @classmethod
    def _target(cls, box, frame):
        x1, y1, x2, y2 = cls._box(box, frame.shape[1], frame.shape[0])
        return Target(x1, y1, x2 - x1, y2 - y1)

    @staticmethod
    def _ocr(ocr, pattern, roi):
        target = ocr(pattern, tuple(roi)) if ocr else None
        if target and target.confidence >= .85 and re.search(pattern, "".join(target.text.split())):
            return target
        return None

    def _progress(self, ocr):
        target = self._ocr(ocr, r"(?<!\d)([0-5])[/／]5(?!\d)", (.94, .205, .995, .248))
        match = re.search(r"([0-5])[/／]5", "".join(target.text.split())) if target else None
        return int(match[1]) if match else None

    def _camera_sidebar(self, ocr):
        if ocr is None:
            return False
        hits = sum(
            self._ocr(ocr, pattern, roi) is not None
            for pattern, roi in (
                (r"^环境$", (0., .12, .10, .24)),
                (r"^滤镜$", (0., .25, .10, .38)),
                (r"^相机$", (0., .40, .10, .54)),
                (r"^灯光$", (0., .55, .10, .68)),
            )
        )
        return hits >= 2

    def _progress_reward(self, frame, gray, name):
        """Require the correct panel, label, icon and its current golden light."""
        if frame.ndim != 3 or frame.shape[2] not in (3, 4):
            return None
        match = self._match(gray, name, threshold=.90)
        if match is None:
            return None
        reference = self.colors[name]
        sample = frame[match.y:match.y+match.height, match.x:match.x+match.width, :3]
        sample = cv2.resize(sample, (reference.shape[1], reference.shape[0]), interpolation=cv2.INTER_AREA)
        sample_gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
        # Independently verify 100 or 可领取. Whole-panel correlation can stay
        # high when only a small status label changes to 已领取 or disappears.
        for x1, y1, x2, y2 in PROGRESS_DETAILS[name]:
            detail = self.templates[name][y1:y2, x1:x2]
            confidence = cv2.matchTemplate(sample_gray[y1:y2, x1:x2], detail, cv2.TM_CCOEFF_NORMED)[0, 0]
            detail_threshold = .88 if name.startswith("weekly_progress_expanded") else .90
            if not np.isfinite(confidence) or confidence < detail_threshold:
                return None
        x1, y1, x2, y2 = PROGRESS_ICONS[name]
        reference_icon = reference[y1:y2, x1:x2]
        current_icon = sample[y1:y2, x1:x2]
        reference_gray = cv2.cvtColor(reference_icon, cv2.COLOR_BGR2GRAY)
        current_gray = cv2.cvtColor(current_icon, cv2.COLOR_BGR2GRAY)
        icon_score = cv2.matchTemplate(current_gray, reference_gray, cv2.TM_CCOEFF_NORMED)[0, 0]
        if not np.isfinite(icon_score) or icon_score < .90:
            return None
        hsv = cv2.cvtColor(reference_icon, cv2.COLOR_BGR2HSV)
        gold = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 45) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 190)
        reference_light = reference_gray[gold].mean()
        current_light = current_gray[gold].mean()
        color_error = np.abs(current_icon.astype(float)-reference_icon.astype(float))[gold].mean()
        # Normalized correlation deliberately ignores dimming, so it cannot
        # authorize a reward without this separate absolute color/light check.
        if current_light < reference_light * .86 or color_error > 35:
            return None
        sx, sy = match.width/reference.shape[1], match.height/reference.shape[0]
        return Target(match.x+round(x1*sx), match.y+round(y1*sy),
                      round((x2-x1)*sx), round((y2-y1)*sy), match.confidence)

    def read_card_statuses(self, frame, ocr=None):
        """Read physical slots, including completed non-target/untitled cards."""
        gray = self.daily._gray(frame)
        layout = self.daily._layout(gray)
        if layout is None:
            return None
        sx, sy, top = layout
        h, w = frame.shape[:2]
        states = []
        for x1, _, x2, _ in self.daily.TITLE_BOXES:
            roi = (max(0, x1*sx/w-.004), ((555-23)*sy+top)/h,
                   min(1, x2*sx/w+.012), ((660-23)*sy+top)/h)
            marker = self._ocr(ocr, r"^(?:已\s*(?:完\s*成|领(?:\s*取)?)|领\s*取)$", roi)
            if marker is not None:
                cx, cy = marker.x + marker.width/2, marker.y + marker.height/2
                if not (roi[0]*w <= cx <= roi[2]*w and roi[1]*h <= cy <= roi[3]*h):
                    marker = None
            done_text = marker if marker and "".join(marker.text.split()).startswith("已") else None
            claim_text = marker if marker and "".join(marker.text.split()) == "领取" else None
            region = (round(roi[0]*2560), 910, round(roi[2]*2560), 1110)
            claim = self._match(gray, "daily_claim", region)
            done = self._match(gray, "daily_done", region)
            # Exact claimed text takes priority over a similar-looking claim crop.
            if done_text:
                states.append(DailyCardState(True))
            elif claim_text:
                states.append(DailyCardState(True, claim_text))
            elif claim and (done is None or claim.confidence > done.confidence + .02):
                states.append(DailyCardState(True, claim))
            elif done:
                states.append(DailyCardState(True))
            else:
                states.append(DailyCardState())
        return tuple(states)

    def _daily_observation(self, frame, ocr, ocr_text=None):
        targets, completed = {}, set()
        if ocr_text is None:
            def text(roi):
                t = self._ocr(ocr, r".+", roi)
                return t.text if t else ""
            title_reader = text
        else:
            title_reader = ocr_text
        titles = self.daily.read_titles(frame, title_reader)
        layout = self.daily._layout(self.daily._gray(frame))
        sx, sy, top = layout
        h, w = frame.shape[:2]
        states = self.read_card_statuses(frame, ocr)
        completed_slots = set()
        for slot, title in enumerate(titles):
            state = states[slot]
            if state.completed:
                completed_slots.add(slot)
                if title:
                    completed.add(title)
            if state.claim_target is not None:
                targets[f"claim_slot_{slot}"] = state.claim_target
            if title not in self.daily.TITLES:
                continue
            x1, y1, x2, y2 = self.daily.TITLE_BOXES[slot]
            targets[f"task_{title}"] = Target(round(x1*sx), round((y1-23)*sy+top), round((x2-x1)*sx), round((y2-y1)*sy))
            if state.claim_target is not None:
                targets[f"claim_{title}"] = state.claim_target
        gray = self.daily._gray(frame)
        if self._match(gray, "daily_progress_title"):
            reward = self._progress_reward(frame, gray, "daily_progress_reward")
            if reward:
                targets["daily_progress_reward"] = reward
        if self._match(gray, "weekly_expanded_title"):
            weekly = self._expanded_weekly_rewards(frame, gray, ocr)
            targets.update(weekly)
            reward = next(iter(weekly.values()), None)
        else:
            reward = self._progress_reward(frame, gray, "weekly_progress_reward")
        if reward:
            targets["weekly_progress_reward"] = reward
        return ActivityObservation("daily", targets, completed=frozenset(completed),
                                   completed_slots=frozenset(completed_slots))

    def _expanded_weekly_rewards(self, frame, gray, ocr=None):
        targets = {}
        if frame.ndim != 3 or frame.shape[2] not in (3, 4):
            return targets
        h, w = frame.shape[:2]
        for tier, center in zip(WEEKLY_MILESTONES, (950, 1135, 1320, 1505, 1690)):
            label = self._match(gray, "weekly_claimable_label",
                                (center-110, 1135, center+110, 1215), threshold=.88)
            if label is None:
                # The claim bubble changes size during its pulse. Confirm its
                # exact text with the existing regional OCR before checking gold.
                label = self._ocr(ocr, r"^可领取$",
                                  ((center-110)/2560, 1135/1440,
                                   (center+110)/2560, 1215/1440))
            self.last_scores[f"weekly_claimable_{tier}"] = label.confidence if label else 0.
            if label is None:
                continue
            x1, y1, x2, y2 = self._box((center-85, 1195, center+85, 1365), w, h)
            halo = cv2.resize(frame[y1:y2, x1:x2, :3], (170, 170), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(halo, cv2.COLOR_BGR2HSV)
            gold = ((hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 45)
                    & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 190))
            gold_ratio = float(gold[_WEEKLY_HALO_RING].mean())
            light = float(cv2.cvtColor(halo, cv2.COLOR_BGR2GRAY)[_WEEKLY_HALO_RING].mean())
            # The native 400-point halo pulses down to ~9.6% gold pixels.
            # Keep the independent claim-label and luminance checks as well.
            if gold_ratio < .095 or light < 130:
                continue
            x1, y1, x2, y2 = self._box((center-70, 1215, center+70, 1315), w, h)
            targets[f"weekly_progress_reward_{tier}"] = Target(
                x1, y1, x2-x1, y2-y1, label.confidence)
        return targets

    def observe(self, frame, ocr=None, native_find=None, ocr_text=None) -> ActivityObservation:
        gray = self.daily._gray(frame)
        if gray is None or gray.shape[0] < 300 or not 1.65 <= gray.shape[1]/gray.shape[0] <= 1.95:
            return ActivityObservation("unknown", {})
        self.last_scores = {}
        memo = {}
        def find(name):
            if name not in memo:
                memo[name] = (self._party_exit_target(frame, gray) if name == "party_exit"
                              else self._match(gray, name))
            return memo[name]
        def obs(page, **targets):
            return ActivityObservation(page, {k: v for k, v in targets.items() if v is not None}, progress=self._progress(ocr))

        # Blocking overlays precede their background pages. Unknown/loading
        # frames never inherit targets from the previous observation.
        if find("reward_popup_hint") and find("reward_popup_title"):
            return obs("unknown", reward_popup_dismiss=self._target((1180, 1160, 1380, 1260), frame))
        # The menu toggle also exists on the HUD. Three independent expanded
        # menu labels must agree before authorizing its dismissal; it is never
        # a main HUD observation and cannot authorize F1 on its own.
        if (find("main_menu_party") and find("main_menu_affection")
                and find("main_menu_town") and find("main_menu_close")):
            return obs("unknown", close_main_menu=find("main_menu_close"))
        if find("flying"):
            return obs("flying")
        if find("confirm"):
            if find("gift_question"):
                return obs("gift_confirm", confirm_gift=find("confirm"))
            if find("exit_question"):
                return obs("party_exit_confirm", confirm_exit=find("confirm"))
            return obs("unknown")
        if find("town_title") and find("town_intro_dismiss"):
            return obs("town_intro", town_intro_dismiss=find("town_intro_dismiss"))
        dismiss = find("party_dismiss")
        if dismiss and (find("party_welcome") or (
                native_find is not None and native_find("party_host_stream_label", frame))):
            # The animated welcome title can lose contrast under spotlights.
            # The fixed stream label plus the separate close hint confirm the
            # same modal without depending on the party name or artwork.
            return obs("party_intro", party_intro_dismiss=dismiss)
        if find("preview_info") and find("photo_close"):
            return obs("photo_preview", photo_close=find("photo_close"))
        header = find("gift_header")
        if header and find("gift_hint"):
            sx, sy = frame.shape[1]/2560, frame.shape[0]/1440
            # Relative to 喜好笔记 crop (80,36); item artwork is variable.
            first = Target(round(header.x+9*sx), round(header.y+141*sy), round(130*sx), round(130*sy))
            cell = gray[first.y:first.y+first.height, first.x:first.x+first.width]
            first = first if cell.size and cell.std() > 12 else None
            return obs("gift_grid", first_gift=first, send_gift=find("send_gift"))
        if self.daily.is_daily(frame):
            return self._daily_observation(frame, ocr, ocr_text=ocr_text)
        moments_nav = find("moments_nav")
        moments_header = bool(find("moments_tabs")) if moments_nav else False
        if moments_nav and not moments_header and native_find is not None:
            # A selected tab changes the large painted background. Two of three
            # independent fixed tab labels remain unchanged for every selection.
            moments_header = sum(bool(native_find(name, frame)) for name in (
                "moments_all_servers", "moments_this_server", "moments_same_city")) >= 2
        if moments_header and moments_nav:
            candidates = [t for t in (find("like_off"), find("like_on")) if t]
            # Multiple posts can be visible; operate on the uppermost matched like.
            target = min(candidates, key=lambda t: t.y) if candidates else None
            liked = None
            if target and frame.ndim == 3:
                crop = frame[target.y:target.y+target.height, target.x:target.x+target.width, :3]
                # Foreground thumb pixels differ by luminance, unlike normalized
                # correlation which deliberately ignores brightness.
                means = []
                for name in ("like_off", "like_on"):
                    sample = cv2.resize(self.colors[name], (target.width, target.height))
                    mask = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY) > np.percentile(cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY), 65)
                    means.append(float(np.abs(crop.astype(float)-sample.astype(float))[mask].mean()))
                if min(means) < 40 and abs(means[0]-means[1]) > 12:
                    liked = means[1] < means[0]
            return ActivityObservation("moments", {"moments_like": target} if target and liked is not None else {}, liked=liked, progress=self._progress(ocr))
        if moments_nav:
            # HUD icons remain behind the social pane; they cannot make it main.
            return ActivityObservation("unknown", {})
        if find("affection_title") and find("affection_nav"):
            character = self._ocr(ocr, r"^(?:燕|燕无归)$" if self.character == "燕无归" else "^"+self.character+"$", (.10, .915, .96, .985))
            if character is None:
                character = self._match(gray, self.character, (250, 1300, 2390, 1435), threshold=.87)
            return obs("affection", affection_character=character, meet=find("meet"))
        if find("gift") and find("meeting_chat"):
            return obs("meeting", gift=find("gift"))
        if find("party_join"):
            return obs("party_join", party_join=find("party_join"))
        if find("party_title") and find("party_nav"):
            # Verify the first card contains a current title before emitting its
            # geometry; the title itself is deliberately not a fixed template.
            title = self._ocr(ocr, r".+", (.15, .416, .335, .457))
            box = self._box((380, 595, 864, 700), frame.shape[1], frame.shape[0])
            cell = gray[box[1]:box[3], box[0]:box[2]]
            first = self._target((390, 601, 850, 695), frame) if title or (cell.size and cell.std() > 20) else None
            return obs("party_list", party_first=first)
        party_exit = find("party_exit")
        if party_exit and (find("party_estate")
                           or self._ocr(ocr, r"^他人庄园$", (1860 / 2560, 0., 2170 / 2560, 125 / 1440))):
            return obs("party_scene", party_exit=party_exit)
        if (find("camera_move") and find("camera_shutter")) or self._camera_sidebar(ocr):
            return obs("camera")
        if find("town_overview") and find("town_efficiency"):
            claim = native_find("town_claim_prompt", frame) if native_find is not None else None
            target = Target(claim.x, claim.y, claim.width, claim.height, claim.confidence) if claim else None
            return obs("town_scene", town_claim=target)
        if (find("main_daily") or (find("main_daily_live") and find("main_menu_closed"))
                or self._ocr(ocr, r"日\s*课", (.93, .145, .995, .25))):
            return obs("main")
        return obs("unknown")
