"""ROI-based image perception, independent of OK-Script and actual input."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .farm_flow import Observation, Target


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def pixel_box(roi, width: int, height: int):
    x1, y1, x2, y2 = roi
    return round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height)


class FarmVision:
    def __init__(self, asset_root: Path, spec_path: Path, *, team_index: int = 0):
        if type(team_index) is not int or team_index < 0:
            raise ValueError("team_index must be a non-negative integer")
        self.team_index = team_index
        self.asset_root = asset_root
        self.spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if self.spec["schema_version"] != 1:
            raise ValueError("Unsupported farm vision schema")
        self.reference_width, self.reference_height = self.spec["reference_size"]
        self.templates = {}
        self.color_templates = {}
        for name, feature in self.spec["features"].items():
            source = read_image(asset_root / feature["file"])
            if "crop" in feature:
                x1, y1, x2, y2 = pixel_box(feature["crop"], source.shape[1], source.shape[0])
                source = source[y1:y2, x1:x2]
            self.color_templates[name] = source
            self.templates[name] = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
        self.last_scores = {}
        self.ocr_queries = {}
        self._scaled = {}
        self._edge_scaled = {}
        self._shape_scaled = {}

    def match_ui_edges(self, gray: np.ndarray, name: str) -> bool:
        """Match translucent HUD outlines across different world backgrounds."""
        feature = self.spec["features"][name]
        if "edge_threshold" not in feature:
            return False
        height, width = gray.shape
        x1, y1, x2, y2 = pixel_box(feature["roi"], width, height)
        search = cv2.Canny(gray[y1:y2, x1:x2], 50, 150)
        source = self.templates[name]
        best = 0.0
        for factor in (1.0, .98, 1.02):
            scale = height / self.reference_height * feature.get("scale", 1.0) * factor
            tw, th = round(source.shape[1] * scale), round(source.shape[0] * scale)
            if tw > search.shape[1] or th > search.shape[0]:
                continue
            key = (name, tw, th)
            if key not in self._edge_scaled:
                template = cv2.resize(source, (tw, th), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                self._edge_scaled[key] = cv2.Canny(template, 50, 150)
            score = cv2.minMaxLoc(cv2.matchTemplate(search, self._edge_scaled[key], cv2.TM_CCORR_NORMED))[1]
            if np.isfinite(score):
                best = max(best, score)
        self.last_scores[name + "_edges"] = round(best, 4)
        return best >= feature["edge_threshold"]

    def match(self, frame_gray: np.ndarray, name: str) -> Target | None:
        feature = self.spec["features"][name]
        height, width = frame_gray.shape
        x1, y1, x2, y2 = pixel_box(feature["roi"], width, height)
        search = frame_gray[y1:y2, x1:x2]
        source = self.templates[name]
        base_scale = height / self.reference_height * feature.get("scale", 1.0)
        best = None
        for factor in (1.0, 0.98, 1.02):
            scale = base_scale * factor
            tw, th = max(1, round(source.shape[1] * scale)), max(1, round(source.shape[0] * scale))
            if tw > search.shape[1] or th > search.shape[0]:
                continue
            cache_key = (name, tw, th)
            if cache_key not in self._scaled:
                if len(self._scaled) > 200:
                    self._scaled.clear()
                self._scaled[cache_key] = cv2.resize(source, (tw, th), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            scores = cv2.matchTemplate(search, self._scaled[cache_key], cv2.TM_CCOEFF_NORMED)
            _, confidence, _, point = cv2.minMaxLoc(scores)
            if not np.isfinite(confidence):
                continue
            if best is None or confidence > best.confidence:
                best = Target(point[0] + x1, point[1] + y1, tw, th, float(confidence))
        self.last_scores[name] = 0.0 if best is None else round(best.confidence, 4)
        return best if best and best.confidence >= feature["threshold"] else None

    def match_white_shape(self, frame: np.ndarray, name: str, threshold: float = 0.86) -> Target | None:
        """Match near-white HUD icon silhouettes independently of scene background colors."""
        if frame is None or frame.ndim != 3 or frame.shape[2] < 3 or name not in self.color_templates:
            return None
        feature = self.spec["features"][name]
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = pixel_box(feature["roi"], width, height)
        search = cv2.inRange(frame[y1:y2, x1:x2, :3], (215, 215, 215), (255, 255, 255))
        search = cv2.GaussianBlur(search, (5, 5), 0)
        source = self.color_templates[name]
        base_scale = height / self.reference_height * feature.get("scale", 1.0)
        best = None
        for factor in (1.0, 0.98, 1.02):
            scale = base_scale * factor
            tw, th = max(1, round(source.shape[1] * scale)), max(1, round(source.shape[0] * scale))
            if tw > search.shape[1] or th > search.shape[0]:
                continue
            cache_key = (name, tw, th)
            if cache_key not in self._shape_scaled:
                if len(self._shape_scaled) > 100:
                    self._shape_scaled.clear()
                scaled = cv2.resize(source, (tw, th), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                mask = cv2.inRange(scaled, (215, 215, 215), (255, 255, 255))
                self._shape_scaled[cache_key] = cv2.GaussianBlur(mask, (5, 5), 0)
            scores = cv2.matchTemplate(search, self._shape_scaled[cache_key], cv2.TM_CCOEFF_NORMED)
            _, confidence, _, point = cv2.minMaxLoc(scores)
            if not np.isfinite(confidence):
                continue
            if best is None or confidence > best.confidence:
                best = Target(point[0] + x1, point[1] + y1, tw, th, float(confidence))
        self.last_scores[name + "_shape"] = 0.0 if best is None else round(best.confidence, 4)
        return best if best and best.confidence >= threshold else None

    def observe(self, frame: np.ndarray, ocr: Callable | None = None) -> Observation:
        context = {}
        result = self._classify(frame, ocr, _context=context)
        if frame is None or frame.size == 0:
            return result
        gray = context.get("gray")
        if ("skill_tooltip" in self.templates and (
                "instance" in result.signals or not result.signals or result.signals == {"main"})):
            if gray is None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            tooltip = self.match(gray, "skill_tooltip")
        else:
            tooltip = None
        scene_or_hover = result.signals & {"instance", "finished"} or (tooltip and (not result.signals or result.signals == {"main"}))
        if scene_or_hover and "leave" in self.templates:
            if gray is None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            leave = self.match(gray, "leave") or self.match_white_shape(frame, "leave", threshold=0.86)
            if leave:
                targets = dict(result.targets)
                if "finished" in result.signals:
                    targets["leave"] = leave
                # This point is below the detected exit icon, outside its hitbox.
                # Moving here clears skill hovers without clicking any control.
                x = leave.x + leave.width // 2
                y = leave.y + leave.height // 2 + round(frame.shape[0] * .07)
                if 2 <= x < frame.shape[1] - 2 and 2 <= y < frame.shape[0] - 2:
                    targets["pointer_rest"] = Target(x - 2, y - 2, 4, 4, leave.confidence)
                signals = result.signals
                if tooltip and "finished" not in signals:
                    # Expanded toolbar can look like the world screen. The exit
                    # anchor plus the skill tooltip identify the instance here.
                    signals = frozenset({"instance", "skill_tooltip"})
                result = Observation(signals, targets)
        if "instance" in result.signals and ocr and "boss_lock" in self.templates:
            result = Observation(result.signals, result.targets, self.read_boss_health(frame, ocr))
        return result

    def read_boss_health(self, frame, ocr):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        anchor = self.match(gray, "boss_bar_left")
        right = self.match(gray, "boss_bar_right")
        height, width = frame.shape[:2]
        if right is None:
            return None
        if anchor is not None:
            if right.x - anchor.x < width * .20 or abs(right.y - anchor.y) > height * .025:
                return None
        else:
            # Mechanic effects (e.g. glowing blade under the left bar tip) can
            # wash out boss_bar_left. Confirm the aligned level label instead.
            level = ocr(r"^\d{1,3}\s*级$", (0.26, 0.005, 0.44, 0.095))
            if (level is None or level.confidence < .85
                    or right.x - level.x < width * .20
                    or not (-height * .01 <= right.y - level.y <= height * .045)):
                return None
        feature = self.spec["features"]["boss_percentage"]
        target = ocr(feature["text"], feature["roi"])
        if target is None or target.confidence < .85:
            return None
        match = re.search(r"(?<![\d.])(\d{1,3}(?:[.,]\d+)?)\s*[%％]", target.text)
        if not match:
            return None
        percentage = float(match.group(1).replace(",", "."))
        return percentage if 0 <= percentage <= 100 else None

    def _classify(self, frame: np.ndarray, ocr: Callable | None = None, *, _context=None, _defer_detail: bool = False) -> Observation:
        if frame is None or frame.size == 0:
            return Observation(frozenset(), {})
        context = {} if _context is None else _context
        if "gray" not in context:
            height, width = frame.shape[:2]
            if abs(width / height - self.reference_width / self.reference_height) > 0.025:
                raise ValueError(f"Unsupported client ratio: {width}x{height}; expected 16:9")
            context["gray"] = frame if frame.ndim == 2 else cv2.cvtColor(
                frame, cv2.COLOR_BGRA2GRAY if frame.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
            context["matches"], context["edges"], context["shapes"] = {}, {}, {}
            self.last_scores, self.ocr_queries = {}, {}
        gray = context["gray"]
        height, width = gray.shape

        def template(name):
            # This dictionary belongs to one observation only. Preserve misses
            # too: the OCR fallback pass must not repeat the pure image search.
            if name not in context["matches"]:
                context["matches"][name] = self.match(gray, name)
            return context["matches"][name]

        def edges(name):
            if name not in context["edges"]:
                context["edges"][name] = self.match_ui_edges(gray, name)
            return context["edges"][name]

        def white_shape(name, threshold=0.86):
            if name not in context["shapes"]:
                context["shapes"][name] = self.match_white_shape(frame, name, threshold=threshold)
            return context["shapes"][name]
        if ocr is not None:
            # Most frames can be classified from templates. Avoid running
            # multiple OCR inferences for unrelated buttons on every poll.
            template_observation = self._classify(frame, _context=context, _defer_detail=True)
            if template_observation.signals:
                if template_observation.signals & {"instance", "finished"}:
                    if "instance" in template_observation.signals and "revive_protection" in self.templates:
                        feature = self.spec["features"]["revive_protection"]
                        protection = ocr(feature["text"], feature["roi"])
                        if protection and protection.confidence >= .85 and re.search(feature["text"], protection.text):
                            self.last_scores["revive_protection_ocr"] = protection.confidence
                            return Observation(frozenset({"reviving"}), {})
                    # Popups can leave the scene HUD visible behind them.
                    for signal, question, button in (
                        ("leave_confirm", "leave_question", "leave_confirm"),
                        ("revive", "revive_question", "revive"),
                        ("restart_confirm", "restart_question", "restart_confirm"),
                    ):
                        if question not in self.templates:
                            continue
                        feature = self.spec["features"][question]
                        question_target = ocr(feature["text"], feature["roi"])
                        if question_target:
                            target = template(button)
                            if target is None:
                                feature = self.spec["features"][button]
                                target = ocr(feature["text"], feature["roi"])
                            if target:
                                return Observation(frozenset({signal}), {signal: target})
                    return template_observation
                if not any(self.last_scores.get(button, 0) >= self.spec["features"][button]["threshold"]
                           for button in ("revive", "restart_confirm")):
                    return template_observation
        memo = {}
        ocr_results = {}

        def text(name):
            if name not in ocr_results:
                feature = self.spec["features"][name]
                ocr_results[name] = ocr(feature["text"], feature["roi"]) if ocr and feature.get("text") else None
                self.ocr_queries[name] = ocr_results[name]
            return ocr_results[name]

        def find(name, allow_ocr=True):
            if name not in memo:
                match = template(name)
                feature = self.spec["features"][name]
                if match is None and ocr and allow_ocr and feature.get("text"):
                    match = text(name)
                memo[name] = match
            return memo[name]

        revive = find("revive")
        if revive and find("revive_question"):
            return Observation(frozenset({"revive"}), {"revive": revive})
        if "leave_question" in self.templates and find("leave_question"):
            leave_confirm = find("leave_confirm")
            if leave_confirm:
                return Observation(frozenset({"leave_confirm"}), {"leave_confirm": leave_confirm})
        confirm = find("restart_confirm")
        if confirm and find("restart_question"):
            return Observation(frozenset({"restart_confirm"}), {"restart_confirm": confirm})

        # The modal can disappear while the character is still downed or in
        # the five-second revival transition. Scene HUD and Boss HP remain
        # visible throughout, so these blockers take priority over instance.
        if any(name in self.templates and find(name, False) for name in ("revive_protection", "revive_protection_bright")):
            return Observation(frozenset({"reviving"}), {})
        if "revive_choice" in self.templates and find("revive_choice", False):
            ground = find("revive_ground")
            if ground:
                ground = Target(ground.x, ground.y - round(height * .075), ground.width, ground.height, ground.confidence)
            return Observation(frozenset({"downed"}), {"revive_ground": ground} if ground else {})

        ready, ready_done = find("ready", False), find("ready_done", False)
        if ready or ready_done:
            # Compare the two image scores together. OCR certainty and image
            # correlation measure different things and must not be ranked.
            if ready and ready_done and abs(ready.confidence - ready_done.confidence) < 0.025:
                done_text, ready_text = text("ready_done"), text("ready")
                if done_text and not ready_text:
                    return Observation(frozenset({"ready_done"}), {})
                if ready_text and not done_text:
                    return Observation(frozenset({"ready"}), {"ready": ready_text})
                return Observation(frozenset(), {})
            if ready_done and (not ready or ready_done.confidence > ready.confidence):
                return Observation(frozenset({"ready_done"}), {})
            return Observation(frozenset({"ready"}), {"ready": ready})
        done_text, ready_text = text("ready_done"), text("ready")
        if done_text and not ready_text:
            return Observation(frozenset({"ready_done"}), {})
        if ready_text and not done_text:
            return Observation(frozenset({"ready"}), {"ready": ready_text})

        restart = find("restart", False) or white_shape("restart")
        if restart and (find("finish_objective") or ("battle_clock" in self.templates and find("battle_clock") and find("scene_hud"))):
            return Observation(frozenset({"finished"}), {"restart": restart})
        if find("instance_objective") and find("scene_hud"):
            return Observation(frozenset({"instance"}), {})
        if "battle_clock" in self.templates and find("battle_clock") and find("scene_hud"):
            return Observation(frozenset({"instance"}), {})
        start = find("start")
        if start:
            return Observation(frozenset({"start_popup"}), {"start": start})
        if "quick_locate" in self.templates:
            wuling = None
            if find("quick_locate"):
                if _defer_detail:
                    return Observation(frozenset(), {})
                if ocr:
                    wuling = text("team_first")
                    if wuling is None:
                        # Only fall back to templates when both team slots are
                        # visibly matched so a missed left slot cannot misclick.
                        wuling = self.match_team(
                            gray,
                            "team_first",
                            self.team_index,
                            min_matches=max(2, self.team_index + 1),
                        )
                else:
                    wuling = self.match_team(gray, "team_first", self.team_index)
        else:
            wuling = find("wuling")
        if wuling:
            if "quick_locate" in self.templates:
                # The label is a visual anchor; the portrait above it is clickable.
                extra = round(height * 0.07)
                top = max(0, wuling.y - extra)
                wuling = Target(wuling.x, top, wuling.width,
                                wuling.y + wuling.height - top, wuling.confidence)
            return Observation(frozenset({"detail"}), {"wuling": wuling})
        qiangu = find("qiangu") or (find("qiangu_card") if "qiangu_card" in self.templates else None)
        if qiangu:
            return Observation(frozenset({"dungeons"}), {"qiangu": qiangu})
        dungeon = find("dungeon")
        if dungeon:
            return Observation(frozenset({"menu"}), {"dungeon": dungeon})
        menu = find("main_menu", False) or edges("main_menu")
        toolbar = find("main_toolbar", False) or edges("main_toolbar")
        if menu and toolbar:
            return Observation(frozenset({"main"}), {})
        return Observation(frozenset(), {})

    def match_team(self, gray: np.ndarray, name: str, team_index: int = 0, *, min_matches: int = 1) -> Target | None:
        """Find all distinct label instances left-to-right and return the requested slot."""
        if type(team_index) is not int or team_index < 0:
            raise ValueError("team_index must be a non-negative integer")
        self.match(gray, name)  # Populate cached template scales.
        feature = self.spec["features"][name]
        height, width = gray.shape[:2]
        x1, y1, x2, y2 = pixel_box(feature["roi"], width, height)
        search = gray[y1:y2, x1:x2]
        candidates = []
        for (key_name, tw, th), template in self._scaled.items():
            if key_name != name or tw > search.shape[1] or th > search.shape[0]:
                continue
            expected = self.templates[name].shape[1] * height / self.reference_height * feature.get("scale", 1)
            if abs(tw / expected - 1) > 0.04:
                continue
            scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            for _ in range(12):
                _, confidence, _, (x, y) = cv2.minMaxLoc(scores)
                if not np.isfinite(confidence) or confidence < feature["threshold"]:
                    break
                candidates.append(Target(x + x1, y + y1, tw, th, float(confidence)))
                scores[max(0, y - th//2):y + th//2 + 1, max(0, x - tw//2):x + tw//2 + 1] = -1
        if not candidates:
            return None
        # Deduplicate overlapping detections across scale factors before indexing.
        distinct: list[Target] = []
        for cand in sorted(candidates, key=lambda target: target.confidence, reverse=True):
            cx = cand.x + cand.width / 2
            merge_gap = max(cand.width, width * 0.03)
            if any(abs(cx - (kept.x + kept.width / 2)) < merge_gap for kept in distinct):
                continue
            distinct.append(cand)
        ordered = sorted(distinct, key=lambda target: target.x + target.width / 2)
        if len(ordered) < max(min_matches, team_index + 1):
            return None
        return ordered[team_index]

    def match_leftmost(self, gray: np.ndarray, name: str) -> Target | None:
        """Find every label instance and choose the leftmost, regardless of score."""
        return self.match_team(gray, name, 0)
