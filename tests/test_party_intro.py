"""Replay the recorded welcome-page failure and its click preflight."""
from pathlib import Path
import unittest

import cv2
from ok.feature.FeatureSet import FeatureSet

from src.automation.daily_activities import (
    ActivityObservation, ActivityTargetChanged, DailyActivitiesFlow,
    DailyActivitiesSettings, DailyActivityError,
)
from src.automation.daily_activity_vision import DailyActivityVision
from src.automation.farm_flow import Target
from src.automation.farm_vision import read_image


ROOT = Path(__file__).resolve().parents[1]


class PartyIntroVisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = read_image(ROOT / "tests/fixtures/party_intro_glow.png")
        cls.vision = DailyActivityVision(ROOT / "assets/daily_steps")
        cls.features = FeatureSet(False, None, .01, .01, template_folder=str(ROOT / "assets/templates"))

    def find(self, name, frame):
        boxes = self.features.find_feature(frame, name, threshold=.86,
                                           horizontal_variance=.01, vertical_variance=.01, limit=1)
        return boxes[0] if boxes else None

    def test_failing_frame_recognized_at_three_resolutions(self):
        self.assertEqual(self.vision.observe(self.frame).page, "unknown")
        for scale in (1., .75, .5):
            with self.subTest(scale=scale):
                frame = cv2.resize(self.frame, None, fx=scale, fy=scale)
                observed = self.vision.observe(frame, native_find=self.find)
                self.assertEqual(observed.page, "party_intro")
                target = observed.targets["party_intro_dismiss"]
                self.assertAlmostEqual((target.x + target.width / 2) / scale, 1304, delta=8)
                self.assertAlmostEqual((target.y + target.height / 2) / scale, 1380, delta=8)

    def test_fallback_requires_the_fixed_stream_label_and_close_hint(self):
        # The failure image already lacks a reliable legacy welcome match.
        for y, x in ((slice(35, 129), slice(1760, 2115)),
                     (slice(1325, 1435), slice(1050, 1550))):
            with self.subTest(top=y.start):
                partial = self.frame.copy()
                partial[y, x] = 0
                observed = self.vision.observe(partial, native_find=self.find)
                self.assertNotEqual(observed.page, "party_intro")
                self.assertNotIn("party_intro_dismiss", observed.targets)

    def test_other_pages_do_not_offer_the_party_dismiss_target(self):
        for filename, page in (("24_town_intro.png", "town_intro"), ("17_party_scene.png", "party_scene")):
            with self.subTest(page=page):
                observed = self.vision.observe(read_image(ROOT / "assets/daily_steps" / filename),
                                               native_find=self.find)
                self.assertEqual(observed.page, page)
                self.assertNotIn("party_intro_dismiss", observed.targets)

    def test_party_scene_falls_back_to_estate_ocr_when_banner_template_is_dimmed(self):
        scene = read_image(ROOT / "assets/daily_steps/17_party_scene.png").copy()
        # Simulate a bright party theme overlay washing out the translucent banner template.
        scene[20:95, 1900:2130] = 255
        self.assertEqual(self.vision.observe(scene).page, "unknown")
        def fake_ocr(pattern, roi):
            if pattern == r"^他人庄园$":
                return Target(1920, 30, 180, 50, 0.99, text="他人庄园")
            return None
        observed = self.vision.observe(scene, ocr=fake_ocr)
        self.assertEqual(observed.page, "party_scene")
        self.assertIn("party_exit", observed.targets)


class PartyBackend:
    targets = {
        "party_list": "party_first", "party_join": "party_join",
        "party_intro": "party_intro_dismiss", "party_scene": "party_exit",
        "party_exit_confirm": "confirm_exit",
    }
    next_page = {
        "party_first": "party_join", "party_join": "party_intro",
        "party_intro_dismiss": "party_scene", "party_exit": "party_exit_confirm",
        "confirm_exit": "main",
    }

    def __init__(self, *, intro_returns, intro_delay=None, intro_at_exit=False):
        self.page = "party_list"
        self.clock = 0.
        self.intro_returns = intro_returns
        self.intro_rejections = 0
        self.hidden_until = 0.
        self.clicked = []
        self.intro_delay = intro_delay
        self.intro_at_exit = intro_at_exit
        self.intro_at = None

    def observe_activity(self):
        if self.intro_at is not None and self.clock >= self.intro_at:
            self.page = "party_intro"
            self.intro_at = None
        if self.page == "unknown" and self.clock >= self.hidden_until and self.intro_returns:
            self.page = "party_intro"
        key = self.targets.get(self.page)
        targets = {key: Target(10, 10, 20, 20)} if key else {}
        return ActivityObservation(self.page, targets)

    def click_activity(self, key):
        if key == "party_exit" and self.intro_at_exit:
            self.intro_at_exit = False
            self.page = "party_intro"
            raise ActivityTargetChanged()
        if key == "party_intro_dismiss" and self.intro_rejections == 0:
            self.intro_rejections += 1
            self.page = "unknown"
            self.hidden_until = self.clock + .4
            raise ActivityTargetChanged()
        assert self.targets.get(self.page) == key
        self.clicked.append(key)
        self.page = self.next_page[key]
        if key == "party_join" and (self.intro_delay is not None or self.intro_at_exit):
            self.page = "party_scene"
            if self.intro_delay is not None:
                self.intro_at = self.clock + self.intro_delay

    def press_key(self, key):
        assert self.page == "main" and key == "f1"
        self.page = "daily"

    def now(self):
        return self.clock

    def sleep(self, seconds):
        self.clock += seconds

    def stopped(self):
        return False


class PartyIntroFlowTests(unittest.TestCase):
    def test_click_preflight_rejection_recovers_without_rejoining(self):
        backend = PartyBackend(intro_returns=True)
        result = DailyActivitiesFlow(backend)._party()
        self.assertEqual(result.page, "daily")
        self.assertEqual(backend.intro_rejections, 1)
        self.assertEqual(backend.clicked, ["party_first", "party_join", "party_intro_dismiss",
                                          "party_exit", "confirm_exit"])

    def test_persistent_unrecognized_welcome_does_not_click(self):
        backend = PartyBackend(intro_returns=False)
        settings = DailyActivitiesSettings(state_timeout=1.)
        with self.assertRaises(DailyActivityError) as error:
            DailyActivitiesFlow(backend, settings)._party()
        self.assertEqual(error.exception.state, "party_intro_dismiss")
        self.assertEqual(backend.clicked, ["party_first", "party_join"])
        self.assertLessEqual(backend.clock, settings.state_timeout)

    def test_delayed_welcome_is_closed_while_waiting_to_exit(self):
        backend = PartyBackend(intro_returns=True, intro_delay=3.)
        self.assertEqual(DailyActivitiesFlow(backend)._party().page, "daily")
        self.assertEqual(backend.clicked, ["party_first", "party_join", "party_intro_dismiss",
                                          "party_exit", "confirm_exit"])

    def test_welcome_during_exit_preflight_recovers_without_rejoining(self):
        backend = PartyBackend(intro_returns=True, intro_at_exit=True)
        self.assertEqual(DailyActivitiesFlow(backend)._party().page, "daily")
        self.assertEqual(backend.clicked, ["party_first", "party_join", "party_intro_dismiss",
                                          "party_exit", "confirm_exit"])

    def test_delayed_exit_confirm_during_retry_clicks_confirm_immediately(self):
        backend = PartyBackend(intro_returns=False)
        backend.page = "party_scene"
        dropped_first_exit = [True]
        orig_click = backend.click_activity
        def click_with_drop(key):
            if key == "party_exit" and dropped_first_exit[0]:
                dropped_first_exit[0] = False
                backend.clicked.append(key)
                return  # First click does not open modal immediately.
            orig_click(key)
        backend.click_activity = click_with_drop
        orig_observe = backend.observe_activity
        def observe_with_late_confirm():
            # Modal finally appears once retry begins waiting on party_exit.
            if not dropped_first_exit[0] and backend.page == "party_scene" and backend.clock >= 2.5:
                backend.page = "party_exit_confirm"
            return orig_observe()
        backend.observe_activity = observe_with_late_confirm
        settings = DailyActivitiesSettings(state_timeout=1.0, party_ready_seconds=1.0)
        DailyActivitiesFlow(backend, settings)._party_steps(ActivityObservation("party_scene", {"party_exit": Target(10, 10, 20, 20)}))
        self.assertEqual(backend.page, "main")
        self.assertEqual(backend.clicked, ["party_exit", "confirm_exit"])
