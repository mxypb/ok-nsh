"""Fewer preliminary scans must retain fresh-frame input and completion guards."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import cv2
import numpy as np

from src.automation.daily_activities import (
    ActivityObservation, ActivityTargetChanged, DailyActivitiesFlow,
    DailyActivitiesSettings, DailyActivityError, _Stopped,
)
from src.automation.daily_task import OkDailyActivityBackend
from src.automation.daily_flow import DailyError, DailyFlow, DailyObservation, DailySettings
from src.automation.daily_activity_vision import DailyActivityVision, FEATURES
from src.automation.daily_vision import DailyVision
from src.automation.farm_flow import Target
from src.automation.farm_vision import read_image

ROOT = Path(__file__).resolve().parents[1]

class FreshClickTests(unittest.TestCase):
    def setUp(self):
        self.previous = ActivityObservation('moments', {'moments_like': Target(10, 20, 20, 20)}, liked=False)
        self.fresh = replace(self.previous, targets={'moments_like': Target(100, 50, 20, 20)})
        self.task = SimpleNamespace(
            enabled=True, paused=False, exit_is_set=lambda: False,
            executor=SimpleNamespace(paused=False, interaction=SimpleNamespace(clickable=lambda: True)),
            next_frame=Mock(return_value=np.zeros((200, 300, 3), np.uint8)),
            _last_frame=None, _event=Mock(), click=Mock(),
            _activity_vision=SimpleNamespace(observe=Mock(side_effect=lambda *a, **k: self.fresh)),
        )
        self.backend = OkDailyActivityBackend(self.task)
        self.backend._activity_observation = self.previous
        self.backend.now = lambda: 0.
        self.flow = DailyActivitiesFlow(self.backend)
        guard = patch('src.automation.daily_task.verify_game_target')
        guard.start()
        self.addCleanup(guard.stop)

    def test_preliminary_observation_still_captures_once_and_uses_moved_target(self):
        self.flow._click('moments', 'moments_like', observed=self.previous)
        self.task.next_frame.assert_called_once()
        self.task.click.assert_called_once_with(110, 60)

    def test_changed_page_or_missing_target_sends_no_click(self):
        for state in [ActivityObservation('main', {}), ActivityObservation('moments', {})]:
            with self.subTest(page=state.page):
                self.fresh = state
                self.backend._activity_observation = self.previous
                with self.assertRaises(ActivityTargetChanged):
                    self.flow._click('moments', 'moments_like', observed=self.previous)
                self.task.click.assert_not_called()

    def test_like_state_change_on_fresh_frame_does_not_toggle_existing_like(self):
        self.fresh = replace(self.fresh, liked=True)
        with self.assertRaises(ActivityTargetChanged):
            self.flow._click('moments', 'moments_like', observed=self.previous)
        self.task.next_frame.assert_called_once()
        self.task.click.assert_not_called()

    def test_absent_or_mismatching_preliminary_target_requires_observation(self):
        for state in [None, ActivityObservation('main', {}), ActivityObservation('moments', {})]:
            with self.subTest(state=state):
                self.task.next_frame.reset_mock()
                self.flow._click('moments', 'moments_like', observed=state)
                self.assertEqual(self.task.next_frame.call_count, 2)

    def test_focus_lost_during_new_capture_prevents_click(self):
        def lose_focus():
            self.task.executor.interaction.clickable = lambda: False
            return np.zeros((200, 300, 3), np.uint8)
        self.task.next_frame.side_effect = lose_focus
        with self.assertRaises(DailyError):
            self.flow._click('moments', 'moments_like', observed=self.previous)
        self.task.click.assert_not_called()

    def test_pause_before_preliminary_reuse_prevents_input(self):
        self.task.executor.paused = True
        # Public run handles cancellation; direct _click propagates its sentinel.
        with self.assertRaises(_Stopped):
            self.flow._click('moments', 'moments_like', observed=self.previous)
        self.task.next_frame.assert_not_called()
        self.task.click.assert_not_called()

    def test_retry_discards_rejected_observation_and_obeys_deadline(self):
        clock = [0.]
        self.backend.now = lambda: clock[0]
        self.backend.sleep = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
        self.flow.settings = DailyActivitiesSettings(state_timeout=.4, poll_interval=.1)
        with patch.object(self.backend, 'click_activity', side_effect=ActivityTargetChanged()) as click:
            with self.assertRaises(DailyActivityError):
                self.flow._click('moments', 'moments_like', observed=self.previous, retry_target_change=True)
        self.assertGreaterEqual(click.call_count, 2)
        self.assertEqual(self.task.next_frame.call_count, click.call_count - 1)
        self.assertLessEqual(clock[0], .40001)
        self.task.click.assert_not_called()

class CompletionReuseTests(unittest.TestCase):
    def setUp(self):
        self.backend = SimpleNamespace(stopped=lambda: False, now=lambda: 0., observe_activity=Mock())
        self.flow = DailyActivitiesFlow(self.backend)
        self.flow._claim = Mock()

    def test_returned_board_with_completion_needs_no_duplicate_scan(self):
        state = ActivityObservation('daily', {}, completed=frozenset({'朋友圈'}))
        self.flow._verify('朋友圈', None, observed=state)
        self.backend.observe_activity.assert_not_called()
        self.flow._claim.assert_called_once_with('朋友圈', state)

    def test_missing_completion_waits_for_independent_evidence(self):
        before = ActivityObservation('daily', {})
        after = replace(before, completed=frozenset({'朋友圈'}))
        self.backend.observe_activity.return_value = after
        self.flow._verify('朋友圈', None, observed=before)
        self.backend.observe_activity.assert_called_once()
        self.flow._claim.assert_called_once_with('朋友圈', after)

    def test_increased_counter_can_verify_but_equal_counter_cannot(self):
        for current in [2, 3]:
            with self.subTest(current=current):
                self.backend.observe_activity.reset_mock()
                after = ActivityObservation('daily', {}, progress=3)
                self.backend.observe_activity.return_value = after
                self.flow._verify('朋友圈', 2, observed=replace(after, progress=current))
                self.assertEqual(self.backend.observe_activity.call_count, int(current == 2))

class ParallelRecognitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vision = DailyActivityVision(ROOT / 'assets/daily_steps')

    def sequential_match(self, gray, name, threshold=.86):
        h, w = gray.shape
        x1, y1, x2, y2 = self.vision._box(FEATURES[name][2], w, h)
        source = self.vision.templates[name]
        best = None
        for factor in (.5, .75, 1., 1.5, 2., 2.5, 2.6):
            tw = max(2, round(source.shape[1] * w / 2560 * factor))
            th = max(2, round(source.shape[0] * h / 1440 * factor))
            if tw > x2-x1 or th > y2-y1:
                continue
            template = cv2.resize(source, (tw, th), interpolation=cv2.INTER_AREA)
            _, score, _, point = cv2.minMaxLoc(cv2.matchTemplate(gray[y1:y2, x1:x2], template, cv2.TM_CCOEFF_NORMED))
            if np.isfinite(score) and (best is None or score > best.confidence):
                best = Target(x1 + point[0], y1 + point[1], tw, th, float(score))
        return best if best and best.confidence >= threshold else None

    def test_parallel_matches_original_search_for_real_negative_pages(self):
        for filename in ['31_main_hud.png', '17_party_scene.png']:
            original = read_image(ROOT / 'assets/daily_steps' / filename)
            for scale in [.5, .75, 1.]:
                gray = self.vision.daily._gray(cv2.resize(original, None, fx=scale, fy=scale))
                for name in ['flying', 'party_join']:
                    with self.subTest(file=filename, scale=scale, name=name):
                        self.assertEqual(self.vision._match(gray, name), self.sequential_match(gray, name))

    def test_parallel_retains_all_seven_positive_scales_and_exact_coordinates(self):
        for name in ['flying', 'party_join']:
            source = self.vision.templates[name]
            for factor in [.5, .75, 1., 1.5, 2., 2.5, 2.6]:
                with self.subTest(name=name, factor=factor):
                    gray = np.random.default_rng(4).integers(0, 100, (720, 1280), dtype=np.uint8)
                    template = cv2.resize(source, (round(source.shape[1]*.5*factor), round(source.shape[0]*.5*factor)), interpolation=cv2.INTER_AREA)
                    gray[400:400+template.shape[0], 550:550+template.shape[1]] = template
                    actual = self.vision._match(gray, name)
                    self.assertIsNotNone(actual)
                    self.assertEqual(actual, self.sequential_match(gray, name))
                    self.assertEqual((actual.x, actual.y), (550, 400))


class DailyVisionTitleNormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vision = DailyVision(ROOT / "assets/nshm_features")

    def test_read_titles_strips_punctuation_noise_and_keeps_non_target_titles(self):
        frame = np.zeros((830, 1517, 3), dtype=np.uint8)
        raw_target_noisy = iter(["拍！照", "好·感·度", "「朋友圈」!", " 扮 演·派 对 ", "小，镇..."])
        with patch.object(self.vision, "_layout", return_value=(1.0, 1.0, 0.0)):
            normalized_targets = self.vision.read_titles(frame, lambda _roi: next(raw_target_noisy))
        self.assertEqual(normalized_targets, ("拍照", "好感度", "朋友圈", "扮演派对", "小镇"))

        raw_mixed = iter(["游历江湖", "缉盗·一阶", "副本123", "PK切磋", "！！！   "])
        with patch.object(self.vision, "_layout", return_value=(1.0, 1.0, 0.0)):
            normalized_mixed = self.vision.read_titles(frame, lambda _roi: next(raw_mixed))
        self.assertEqual(normalized_mixed, ("游历江湖", "缉盗一阶", "副本123", "PK切磋", None))
        for title in normalized_mixed[:4]:
            self.assertNotIn(title, DailyVision.TITLES)

    def test_noisy_target_title_does_not_trigger_locked_changed_in_daily_flow(self):
        frame = np.zeros((830, 1517, 3), dtype=np.uint8)
        boards = [
            ["拍照", "好感度", "朋友圈", "扮演派对", "游历"],
            ["拍！照", "好·感·度", "朋友圈!", "扮演派对", "小镇"],
            ["拍！照", "好感度", "朋友圈", "扮演派对", "小，镇"],
        ]
        index = [0]

        class NoisyBoardBackend:
            def __init__(self, vision):
                self.vision = vision
                self.clock = 0.0

            def observe(self):
                row = iter(boards[min(index[0], len(boards) - 1)])
                with patch.object(self.vision, "_layout", return_value=(1.0, 1.0, 0.0)):
                    titles = self.vision.read_titles(frame, lambda _roi: next(row))
                return DailyObservation("daily", titles)

            def observe_full(self):
                return self.observe()

            def refresh(self, slot):
                index[0] = min(index[0] + 1, len(boards) - 1)

            def sleep(self, seconds):
                self.clock += seconds

            def now(self):
                return self.clock

            def stopped(self):
                return False

            def status(self, label, completed):
                pass

        flow = DailyFlow(
            NoisyBoardBackend(self.vision),
            DailySettings(poll_interval=0.05, settle_seconds=0.05, refresh_interval=0.05),
        )
        self.assertTrue(flow.run())
        self.assertEqual(set(flow.locked_slots.values()), {"拍照", "好感度", "朋友圈", "扮演派对", "小镇"})


class SplitCompletedTitleOcrTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vision = DailyActivityVision(ROOT / "assets/daily_steps")
        cls.board_frame = read_image(ROOT / "tests/fixtures/completed_mixed.png")

    def test_split_town_title_boxes_join_into_completed_and_pass_verify(self):
        # Slot 0 in completed_mixed.png is completed & claimable; simulate PP-OCRv6
        # splitting 「小镇」 into two boxes ('镇' on the right, higher-confidence '小' on the left).
        slot_boxes = [
            [
                SimpleNamespace(x=930, y=505, width=26, height=34, confidence=0.91, name="镇"),
                SimpleNamespace(x=900, y=505, width=26, height=34, confidence=0.97, name="小"),
            ],
            [SimpleNamespace(x=1150, y=505, width=60, height=34, confidence=0.96, name="拍照")],
            [SimpleNamespace(x=1450, y=505, width=70, height=34, confidence=0.95, name="朋友圈")],
            [SimpleNamespace(x=1760, y=505, width=80, height=34, confidence=0.94, name="扮演派对")],
            [SimpleNamespace(x=2080, y=505, width=70, height=34, confidence=0.96, name="好感度")],
        ]

        def fake_ocr(*, x, y, to_x, to_y, match=None, threshold=0.65, frame=None):
            if y > 0.635:
                return []
            center_x = (x + to_x) / 2
            slot_centers = [((b[0] + b[2]) / 2) / 1517 for b in DailyVision.TITLE_BOXES]
            slot = min(range(5), key=lambda idx: abs(slot_centers[idx] - center_x))
            boxes = slot_boxes[slot]
            if match is not None:
                return [box for box in boxes if match.search(box.name)]
            return list(boxes)

        task = SimpleNamespace(
            enabled=True, paused=False, exit_is_set=lambda: False,
            executor=SimpleNamespace(paused=False, interaction=SimpleNamespace(clickable=lambda: True)),
            next_frame=Mock(return_value=self.board_frame),
            _last_frame=None, _event=Mock(), click=Mock(),
            ocr=Mock(side_effect=fake_ocr),
            _activity_vision=self.vision,
        )
        backend = OkDailyActivityBackend(task)
        backend.now = lambda: 0.0
        with patch("src.automation.daily_task.verify_game_target"):
            observed = backend.observe_activity()

        self.assertEqual(observed.page, "daily")
        self.assertIn("小镇", observed.completed)
        self.assertNotIn("小", observed.completed)
        self.assertIn("task_小镇", observed.targets)
        self.assertIn("claim_小镇", observed.targets)

        flow = DailyActivitiesFlow(backend)
        flow._claim = Mock()
        with patch.object(backend, "observe_activity") as reobserve:
            flow._verify("小镇", None, observed=observed)
        reobserve.assert_not_called()
        flow._claim.assert_called_once_with("小镇", observed)

    def test_observe_keeps_single_box_fallback_when_ocr_text_omitted(self):
        def single_box_ocr(pattern, roi):
            if roi[1] > 0.635:
                return None
            center_x = (roi[0] + roi[2]) / 2
            slot_centers = [((b[0] + b[2]) / 2) / 1517 for b in DailyVision.TITLE_BOXES]
            slot = min(range(5), key=lambda idx: abs(slot_centers[idx] - center_x))
            text = ("小", "拍照", "朋友圈", "扮演派对", "好感度")[slot]
            return Target(900, 505, 26, 34, 0.97, text=text)

        legacy = self.vision.observe(self.board_frame, ocr=single_box_ocr)
        self.assertEqual(legacy.page, "daily")
        self.assertIn("小", legacy.completed)
        self.assertNotIn("小镇", legacy.completed)

        joined = self.vision.observe(
            self.board_frame,
            ocr=single_box_ocr,
            ocr_text=lambda roi: (
                "小镇" if min(
                    range(5),
                    key=lambda idx: abs(((DailyVision.TITLE_BOXES[idx][0] + DailyVision.TITLE_BOXES[idx][2]) / 2) / 1517 - (roi[0] + roi[2]) / 2),
                ) == 0 else "拍照"
            ),
        )
        self.assertEqual(joined.page, "daily")
        self.assertIn("小镇", joined.completed)
        self.assertNotIn("小", joined.completed)

    def test_dismiss_claim_reward_passes_multi_box_ocr_text_callback(self):
        captured = {}

        def fake_observe(frame, ocr=None, native_find=None, ocr_text=None):
            captured["ocr_text"] = ocr_text
            return ActivityObservation("daily", {})

        task = SimpleNamespace(
            enabled=True, paused=False, exit_is_set=lambda: False,
            executor=SimpleNamespace(paused=False, interaction=SimpleNamespace(clickable=lambda: True)),
            next_frame=Mock(return_value=self.board_frame),
            _last_frame=None, _event=Mock(), click=Mock(),
            ocr=Mock(return_value=[
                SimpleNamespace(x=930, y=505, width=26, height=34, confidence=0.91, name="镇"),
                SimpleNamespace(x=900, y=505, width=26, height=34, confidence=0.97, name="小"),
            ]),
            _activity_vision=SimpleNamespace(observe=Mock(side_effect=fake_observe)),
        )
        backend = OkDailyActivityBackend(task)
        with patch("src.automation.daily_task.verify_game_target"):
            self.assertFalse(backend.dismiss_claim_reward())
        self.assertTrue(callable(captured.get("ocr_text")))
        self.assertEqual(captured["ocr_text"]((0.3, 0.55, 0.42, 0.63)), "小镇")


if __name__ == '__main__':
    unittest.main(verbosity=2)
