"""Frame-scoped reuse must never carry stale game observations into input."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np

from src.automation.daily_task import OkDailyBackend
from src.automation.daily_flow import DailyError
from src.automation.farm_vision import FarmVision
from src.automation.farm_flow import Observation, Target
from src.automation.task_adapter import OkFarmBackend

ROOT = Path(__file__).resolve().parents[1]

def box(text='已领取', confidence=.99, x=30):
    return SimpleNamespace(name=text, confidence=confidence, x=x, y=30, width=25, height=20)

class DailyOcrCacheTests(unittest.TestCase):
    def setUp(self):
        self.task = SimpleNamespace(enabled=True, paused=False, exit_is_set=lambda: False,
            executor=SimpleNamespace(paused=False, interaction=SimpleNamespace(clickable=lambda: True)),
            _last_frame=np.zeros((100, 200, 3), np.uint8), ocr=Mock(return_value=[box()]))
        self.backend = OkDailyBackend(self.task)
        self.roi = (.1, .2, .4, .6)
        guard = patch('src.automation.daily_task.verify_game_target')
        guard.start()
        self.addCleanup(guard.stop)

    def read(self, pattern='已领取', roi=None):
        return self.backend._status_ocr(pattern, roi or self.roi)

    def test_identical_new_frame_reuses_only_exact_region(self):
        before = self.read()
        self.task._last_frame = self.task._last_frame.copy()
        self.task._last_frame[90, 190] = 255
        self.assertEqual(self.read(), before)
        self.task.ocr.assert_called_once()

    def test_one_changed_pixel_invalidates_prior_completion(self):
        self.read()
        self.task._last_frame[40, 50, 0] = 1
        self.task.ocr.return_value = []
        self.assertIsNone(self.read())
        self.assertEqual(self.task.ocr.call_count, 2)
        self.assertFalse(self.backend._status_ocr_cache)

    def test_missing_or_low_confidence_result_is_never_cached(self):
        for result in [[], [box(confidence=.8)]]:
            with self.subTest(result=result):
                self.task.ocr.reset_mock()
                self.task.ocr.return_value = result
                self.read(); self.read()
                self.assertEqual(self.task.ocr.call_count, 2)

    def test_pattern_region_and_resolution_are_part_of_identity(self):
        self.read()
        self.read('领取')
        self.read(roi=(.2, .2, .4, .6))
        self.task._last_frame = np.zeros((200, 400, 3), np.uint8)
        self.read()
        self.assertEqual(self.task.ocr.call_count, 4)

    def test_full_observation_forces_independent_ocr(self):
        self.read()
        with patch.object(self.backend, 'observe', side_effect=self.read):
            self.backend.observe_full()
        self.assertEqual(self.task.ocr.call_count, 2)

    def test_cached_result_cannot_bypass_pause_or_focus_checks(self):
        self.read()
        self.task.executor.paused = True
        with self.assertRaises(DailyError): self.read()
        self.task.executor.paused = False
        self.task.executor.interaction.clickable = lambda: False
        with self.assertRaises(DailyError): self.read()

    def test_cache_memory_is_bounded(self):
        for i in range(45): self.read(str(i))
        self.assertLessEqual(len(self.backend._status_ocr_cache), 32)

class FarmTemplateReuseTests(unittest.TestCase):
    def test_fallback_matches_each_template_once_but_next_frame_rechecks(self):
        vision = FarmVision(ROOT/'assets/nshm_features', ROOT/'assets/nshm_features/farm_vision.json')
        frame = np.zeros((720, 1280, 3), np.uint8)
        with patch.object(vision, 'match', wraps=vision.match) as match:
            vision.observe(frame, ocr=lambda p, r: None)
            counts = Counter(call.args[1] for call in match.call_args_list)
            self.assertTrue(counts)
            self.assertTrue(all(value == 1 for value in counts.values()), counts)
            match.reset_mock()
            vision.observe(frame.copy(), ocr=lambda p, r: None)
            self.assertGreater(match.call_count, 0)

    def test_modal_does_not_search_irrelevant_tooltip(self):
        vision = FarmVision(ROOT/'assets/nshm_features', ROOT/'assets/nshm_features/farm_vision.json')
        for signal in ['revive', 'leave_confirm', 'restart_confirm', 'ready']:
            result = Observation(frozenset({signal}), {})
            with patch.object(vision, '_classify', return_value=result), patch.object(vision, 'match') as match:
                self.assertEqual(vision.observe(np.zeros((720,1280,3),np.uint8)), result)
                match.assert_not_called()

class FarmOcrReuseTests(unittest.TestCase):
    def setUp(self):
        from ok.feature.Box import find_boxes_by_name, sort_boxes
        self.task = SimpleNamespace(_release_w=Mock(), _event=Mock(), _last_frame=np.zeros((100,200,3),np.uint8),
            ocr=Mock(side_effect=lambda **kw:sort_boxes(find_boxes_by_name(
                [box('已就位'), box('就位', .95)],kw['match']))))
        self.backend = OkFarmBackend(self.task)
        self.roi = (.2, .2, .4, .4)

    def test_same_frame_only_identical_pattern_and_roi_share_native_results(self):
        self.backend._frame_ocr_cache = {}
        self.assertEqual(self.backend._ocr('已就位', self.roi).text, '已就位')
        self.assertEqual(self.backend._ocr('^就位$', self.roi).text, '就位')
        self.assertEqual(self.backend._ocr('已就位', self.roi).text, '已就位')
        self.assertEqual(self.task.ocr.call_count,2)
        self.assertEqual(self.task.ocr.call_args.kwargs['match'].pattern,'^就位$')

    def test_team_still_chooses_leftmost_matching_box(self):
        from ok.feature.Box import find_boxes_by_name, sort_boxes
        self.task.ocr.side_effect=lambda **kw:sort_boxes(find_boxes_by_name(
            [box('团队', .99, 80), box('团队', .90, 20), box('其他', 1., 1)],kw['match']))
        self.assertEqual(self.backend._ocr('^团队$', self.roi).x, 20)

    def test_overlapping_rows_keep_original_native_equal_confidence_winner(self):
        import re
        from ok.feature.Box import Box, find_boxes_by_name, sort_boxes
        raw=[Box(20,0,10,10,.99,'target'),Box(10,5,10,10,.98,'other'),Box(0,12,10,10,.99,'target')]
        self.task.ocr.side_effect=lambda **kw:sort_boxes(find_boxes_by_name(raw,kw['match']))
        self.backend._frame_ocr_cache={}
        expected=max(sort_boxes(find_boxes_by_name(raw,re.compile('target'))),key=lambda b:b.confidence)
        self.assertEqual(self.backend._ocr('target',self.roi).x,expected.x)
        self.assertEqual(self.backend._ocr('target',self.roi).x,expected.x)
        self.task.ocr.assert_called_once()

    def test_unscoped_ocr_and_new_frame_do_not_reuse_old_boxes(self):
        self.backend._ocr('已就位', self.roi)
        self.backend._ocr('已就位', self.roi)
        self.assertEqual(self.task.ocr.call_count, 2)

    def test_frame_scope_is_discarded_on_success_and_recognition_failure(self):
        self.task.enabled=True; self.task.paused=False; self.task.config={}
        self.task.exit_is_set=lambda:False
        self.task.next_frame=Mock(return_value=np.zeros((100,200,3),np.uint8))
        with patch.object(self.backend, '_check_input'):
            with patch.object(self.backend, '_observe_frame', return_value='ok'):
                self.assertEqual(self.backend._observe_once(), 'ok')
            self.assertIsNone(self.backend._frame_ocr_cache)
            with patch.object(self.backend, '_observe_frame', side_effect=RuntimeError('recognition')):
                with self.assertRaises(RuntimeError): self.backend._observe_once()
            self.assertIsNone(self.backend._frame_ocr_cache)

if __name__=='__main__': unittest.main(verbosity=2)
