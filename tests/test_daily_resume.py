"""Start daily activities from observed intermediate pages without OS input."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
from ok.feature.FeatureSet import FeatureSet

from src.automation.daily_activities import (
    ACTIVITY_ORDER, ActivityObservation, ActivityTargetChanged,
    DailyActivitiesFlow, DailyActivitiesSettings, DailyActivityError,
)
from src.automation.daily_activity_vision import DailyActivityVision
from src.automation.daily_flow import DailyObservation
from src.automation.daily_task import NshmDailyTask
from src.automation.farm_flow import Target
from src.automation.farm_vision import read_image


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = DailyActivitiesSettings(state_timeout=2, loading_timeout=6, party_ready_seconds=1)
TARGET = Target(10, 10, 20, 20)


class ResumeBackend:
    targets = {
        "moments": "moments_like", "party_list": "party_first", "party_join": "party_join",
        "party_intro": "party_intro_dismiss", "party_scene": "party_exit",
        "party_exit_confirm": "confirm_exit", "photo_preview": "photo_close",
        "town_intro": "town_intro_dismiss",
    }
    next_page = {
        "party_first": "party_join", "party_join": "party_intro", "party_intro_dismiss": "party_scene",
        "party_exit": "party_exit_confirm", "confirm_exit": "main",
        "photo_close": "camera", "town_intro_dismiss": "town_scene", "task_小镇": "town_intro",
        "close_main_menu": "main", "reward_popup_dismiss": "daily",
    }
    key_pages = {
        ("main", "f1"): "daily", ("moments", "f1"): "daily",
        ("camera", "esc"): "main", ("town_scene", "esc"): "main", ("town_scene", "f2"): "town_scene",
        ("party_join", "esc"): "party_list", ("party_list", "esc"): "main",
        ("gift_confirm", "esc"): "gift_grid", ("gift_grid", "esc"): "meeting",
        ("meeting", "esc"): "affection", ("affection", "esc"): "main", ("main", "esc"): "main",
    }

    def __init__(self, page, *, liked=None, town_claim=False, popup=None):
        self.page = page
        self.liked = liked
        self.town_claim = town_claim
        self.popup = popup
        self.actions = []
        self.completed = set()
        self.clock = 0.
        self.cancelled = False
        self.transition = None

    def observe_activity(self):
        if self.transition is not None and self.clock >= self.transition[0]:
            _, self.page = self.transition
            self.transition = None
        control = self.targets.get(self.page)
        targets = {control: TARGET} if control else {}
        if self.page == "town_scene" and self.town_claim:
            targets["town_claim"] = TARGET
        if self.page == "unknown" and self.popup:
            targets[self.popup] = TARGET
        if self.page == "daily":
            targets.update({f"task_{name}": TARGET for name in set(ACTIVITY_ORDER) - self.completed})
        return ActivityObservation(self.page, targets, liked=self.liked if self.page == "moments" else None,
                                   completed=frozenset(self.completed) if self.page == "daily" else frozenset())

    def click_activity(self, key):
        assert key in self.observe_activity().targets, (self.page, key)
        self.actions.append(key)
        if key == "moments_like":
            self.liked = not self.liked
            self.completed.add("朋友圈")
        elif key == "town_claim":
            self.town_claim = False
            self.completed.add("小镇")
        else:
            self.page = self.next_page[key]

    def press_key(self, key):
        self.actions.append(key)
        if self.page == "town_scene" and key == "f2":
            self.completed.add("小镇")
        self.page = self.key_pages[self.page, key]

    def now(self):
        return self.clock

    def sleep(self, seconds):
        self.clock += seconds

    def stopped(self):
        return self.cancelled

    def status(self, label, count):
        pass

    def activate_game(self):
        pass

    def observe(self):
        if self.page == "main":
            return DailyObservation("main")
        assert self.page == "daily", self.page
        completed_slots = frozenset(i for i, name in enumerate(ACTIVITY_ORDER) if name in self.completed)
        return DailyObservation("daily", ACTIVITY_ORDER, completed_slots)

    def press_f1(self):
        self.press_key("f1")


class DailyResumeTests(unittest.TestCase):
    def test_each_party_step_resumes_without_repeating_prior_clicks(self):
        sequence = ["party_first", "party_join", "party_intro_dismiss", "party_exit", "confirm_exit"]
        for i, page in enumerate(("party_list", "party_join", "party_intro", "party_scene", "party_exit_confirm")):
            with self.subTest(page=page):
                backend = ResumeBackend(page)
                self.assertTrue(DailyActivitiesFlow(backend, SETTINGS).resume_from_current())
                self.assertEqual(backend.actions, sequence[i:])
                self.assertEqual(backend.page, "main")

    def test_join_dialog_disappearing_as_entry_starts_does_not_repeat_join(self):
        backend = ResumeBackend("party_join")
        backend.transition = (.4, "party_intro")
        self.assertTrue(DailyActivitiesFlow(backend, SETTINGS).resume_from_current())
        self.assertEqual(backend.actions, ["party_intro_dismiss", "party_exit", "confirm_exit"])

    def test_flying_waits_for_visible_destination(self):
        backend = ResumeBackend("flying")
        backend.transition = (3., "party_intro")
        self.assertTrue(DailyActivitiesFlow(backend, SETTINGS).resume_from_current())
        self.assertGreaterEqual(backend.clock, 3.)
        self.assertEqual(backend.actions, ["party_intro_dismiss", "party_exit", "confirm_exit"])

    def test_done_or_uncertain_like_returns_to_board_without_toggling(self):
        for liked in (True, None, False):
            with self.subTest(liked=liked):
                backend = ResumeBackend("moments", liked=liked)
                self.assertTrue(DailyActivitiesFlow(backend, SETTINGS).resume_from_current())
                expected = ["moments_like", "f1"] if liked is False else ["f1"]
                self.assertEqual(backend.actions, expected)
                self.assertEqual(backend.page, "daily")

    def test_each_gift_screen_returns_for_card_check_without_sending(self):
        for page in ("affection", "meeting", "gift_grid", "gift_confirm"):
            with self.subTest(page=page):
                backend = ResumeBackend(page)
                self.assertTrue(DailyActivitiesFlow(backend, SETTINGS).resume_from_current())
                self.assertEqual(backend.page, "main")
                self.assertTrue(backend.actions)
                self.assertTrue(all(action == "esc" for action in backend.actions))

    def test_photo_preview_closes_and_plain_camera_does_not_take_another_photo(self):
        for page, expected in (("photo_preview", ["photo_close", "esc"]), ("camera", ["esc"])):
            with self.subTest(page=page):
                backend = ResumeBackend(page)
                self.assertTrue(DailyActivitiesFlow(backend, SETTINGS).resume_from_current())
                self.assertEqual(backend.actions, expected)

    def test_preview_already_closed_during_fresh_guard_advances_to_camera(self):
        backend = ResumeBackend("photo_preview")
        original = backend.click_activity

        def disappeared(key):
            if key == "photo_close":
                backend.page = "camera"
                raise ActivityTargetChanged()
            original(key)

        backend.click_activity = disappeared
        self.assertTrue(DailyActivitiesFlow(backend, SETTINGS).resume_from_current())
        self.assertEqual(backend.actions, ["esc"])

    def test_town_recovers_from_both_pages_and_needs_visible_reward_button(self):
        for page in ("town_intro", "town_scene"):
            for available in (True, False):
                with self.subTest(page=page, available=available):
                    backend = ResumeBackend(page, town_claim=available)
                    self.assertTrue(DailyActivitiesFlow(backend, SETTINGS).resume_from_current())
                    expected = ["town_intro_dismiss"] if page == "town_intro" else []
                    if available:
                        expected.append("town_claim")
                    self.assertEqual(backend.actions, expected + ["esc"])

    def test_delayed_town_report_is_dismissed_before_claiming_or_leaving(self):
        for after_claim in (False, True):
            with self.subTest(after_claim=after_claim):
                backend = ResumeBackend("town_scene")
                press_key = backend.press_key

                def press_and_open_report(key):
                    press_key(key)
                    if key == "f2":
                        backend.transition = (backend.clock + .2, "town_intro")

                if after_claim:
                    backend.press_key = press_and_open_report
                    expected = ["f2", "town_intro_dismiss", "esc", "f1"]
                else:
                    backend.transition = (.4, "town_intro")
                    expected = ["town_intro_dismiss", "f2", "esc", "f1"]
                self.assertEqual(DailyActivitiesFlow(backend, SETTINGS)._town().page, "daily")
                self.assertEqual(backend.actions, expected)

    def test_known_overlays_close_and_board_or_main_does_not_send_input(self):
        cases = (("unknown", "close_main_menu"), ("unknown", "reward_popup_dismiss"), ("daily", None), ("main", None))
        for page, popup in cases:
            with self.subTest(page=page, popup=popup):
                backend = ResumeBackend(page, popup=popup)
                self.assertTrue(DailyActivitiesFlow(backend, SETTINGS).resume_from_current())
                self.assertEqual(backend.actions, [popup] if popup else [])

    def test_unrecognized_page_and_loading_timeout_do_not_send_input(self):
        for page, state in (("unknown", "resume_page"), ("flying", "resume_loading")):
            with self.subTest(page=page):
                backend = ResumeBackend(page)
                with self.assertRaises(DailyActivityError) as error:
                    DailyActivitiesFlow(backend, SETTINGS).resume_from_current()
                self.assertEqual(error.exception.state, state)
                self.assertEqual(backend.actions, [])

    def test_only_filter_does_not_start_a_new_activity_or_claim_town_reward(self):
        cases = (("party_join", ["esc", "esc"]), ("moments", ["f1"]), ("town_scene", ["esc"]))
        for page, expected in cases:
            with self.subTest(page=page):
                backend = ResumeBackend(page, liked=False, town_claim=True)
                self.assertTrue(DailyActivitiesFlow(backend, SETTINGS).resume_from_current(selection_only=True))
                self.assertEqual(backend.actions, expected)

    def test_start_entry_finishes_preview_and_runs_only_incomplete_card(self):
        backend = ResumeBackend("photo_preview")
        backend.completed = set(ACTIVITY_ORDER) - {"小镇"}
        task = SimpleNamespace(project_root=ROOT, config={}, _event=Mock(), _save_frame=Mock(),
                               info_set=Mock(), notification=Mock(), disable=Mock())
        with patch("src.automation.daily_task.OkDailyActivityBackend", return_value=backend), patch.object(Path, "mkdir"):
            self.assertTrue(NshmDailyTask.run(task, activity_settings=SETTINGS))
        self.assertEqual(backend.actions,
                         ["photo_close", "esc", "f1", "task_小镇", "town_intro_dismiss", "f2", "esc", "f1"])
        self.assertEqual(backend.completed, set(ACTIVITY_ORDER))


class TownResumeVisionTests(unittest.TestCase):
    def test_native_reward_prompt_distinguishes_claimable_town_from_same_town_without_prompt(self):
        vision = DailyActivityVision(ROOT / "assets/daily_steps")
        features = FeatureSet(False, None, .01, .01, template_folder=str(ROOT / "assets/templates"))

        def find(name, frame):
            boxes = features.find_feature(frame, name, threshold=.86, limit=1)
            return boxes[0] if boxes else None

        source = read_image(ROOT / "tests/fixtures/town_claim_reference.png")
        missing = source.copy()
        missing[240:350, 2160:2559] = 0
        for scale in (1., .75, .5):
            with self.subTest(scale=scale):
                available = vision.observe(cv2.resize(source, None, fx=scale, fy=scale), native_find=find)
                absent = vision.observe(cv2.resize(missing, None, fx=scale, fy=scale), native_find=find)
                self.assertEqual(available.page, "town_scene")
                self.assertEqual(absent.page, "town_scene")
                self.assertIn("town_claim", available.targets)
                self.assertNotIn("town_claim", absent.targets)
