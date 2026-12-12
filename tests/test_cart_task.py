from itertools import chain, repeat
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.automation.cart_flow import TARGET_LOSS_SECONDS, run_cart_attack
from src.automation.cart_task import OkCartBackend
from src.automation.cart_vision import CART_NAME, CartView, CartVision


FREE = CartView(in_battle=True, points=13409)
CART = CartView(in_battle=True, points=13409, target=CART_NAME)
OTHER = CartView(in_battle=True, points=13409, target="演武首领")
UNCERTAIN = CartView(in_battle=True, points=13409, selection_uncertain=True)


class Backend:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.time = 0.
        self.held = False
        self.release_at = 0.
        self.events = []

    def observe(self):
        return next(self.frames)

    def now(self):
        return self.time

    def sleep(self, seconds):
        self.time += seconds

    def tab(self):
        assert not self.held
        self.events.append(("tab", self.time))

    def start_combo(self):
        assert not self.held
        self.held = True
        self.release_at = self.time + 5.
        self.events.append(("down", self.time))

    def refresh_combo_hold(self):
        if self.held and self.time >= self.release_at:
            self.release_attack()
        return self.held

    def release_attack(self):
        if self.held:
            self.held = False
            self.events.append(("up", self.time))

    def report(self, state, points):
        pass


class CartFlowTests(unittest.TestCase):
    def test_search_holds_only_confirmed_cart_and_resumes_when_target_changes(self):
        frames = [FREE, OTHER, CART, FREE, CART, CART, CART, *repeat(OTHER, 7),
                  CART, CART, CartView(respawning=True)]
        backend = Backend(frames)
        result = run_cart_attack(backend, 20000)
        self.assertEqual(result.reason, "respawn")
        self.assertEqual([kind for kind, _ in backend.events], ["tab", "down", "up", "tab", "down", "up"])

    def test_five_minutes_of_other_targets_times_out_without_pressing_e(self):
        backend = Backend(repeat(OTHER))
        result = run_cart_attack(backend, 20000)
        self.assertEqual(result.reason, "no_cart")
        self.assertGreaterEqual(backend.time, 300)
        self.assertLess(backend.time, 300.2)
        self.assertGreater(result.tabs, 1)
        self.assertEqual(result.attacks, 0)

    def test_one_combo_per_cart_then_tab_only_after_its_bar_is_gone(self):
        frames = chain(repeat(CART, 50), repeat(FREE, 7), (CART, CART, CartView(respawning=True)))
        backend = Backend(frames)
        result = run_cart_attack(backend, 20000)
        self.assertEqual(result.attacks, 2)
        self.assertEqual([kind for kind, _ in backend.events], ["down", "up", "tab", "down", "up"])
        self.assertGreaterEqual(backend.events[1][1] - backend.events[0][1], 5)
        self.assertGreaterEqual(backend.events[2][1], 8. + TARGET_LOSS_SECONDS)

    def test_single_other_read_does_not_change_selection_or_restart_combo(self):
        backend = Backend([CART, CART, OTHER, CART, CART, CartView(respawning=True)])
        result = run_cart_attack(backend, 20000)
        self.assertEqual(result.attacks, 1)
        self.assertEqual([kind for kind, _ in backend.events], ["down", "up"])

    def test_cart_lock_ignores_brief_misses_without_tabbing_or_releasing(self):
        backend = Backend([CART, CART, FREE, UNCERTAIN, FREE, CART, CartView(respawning=True)])
        result = run_cart_attack(backend, 20000)
        self.assertEqual(result.reason, "respawn")
        self.assertEqual([kind for kind, _ in backend.events], ["down", "up"])

    def test_unreadable_selected_name_releases_e_without_changing_target(self):
        backend = Backend(chain((CART, CART), repeat(UNCERTAIN)))
        result = run_cart_attack(backend, 20000, max_seconds=2)
        self.assertEqual(result.tabs, 0)
        self.assertEqual([kind for kind, _ in backend.events], ["down", "up"])
        self.assertLess(backend.events[-1][1], 2)

    def test_search_resumes_after_the_selected_bar_has_remained_absent(self):
        backend = Backend(chain((CART, CART), repeat(FREE)))
        run_cart_attack(backend, 20000, max_seconds=1.3)
        self.assertEqual([kind for kind, _ in backend.events], ["down", "up", "tab"])
        first_absence = .32
        self.assertGreaterEqual(backend.events[-1][1], first_absence + TARGET_LOSS_SECONDS)

    def test_goal_releases_attack_without_more_tab(self):
        met_goal = CartView(in_battle=True, points=20000, target=CART_NAME)
        backend = Backend([CART, CART, met_goal, met_goal])
        result = run_cart_attack(backend, 20000)
        self.assertEqual((result.reason, result.points), ("goal", 20000))
        self.assertEqual([kind for kind, _ in backend.events], ["down", "up"])

    def test_extra_digit_in_one_frame_does_not_stop_below_goal(self):
        stable = CartView(in_battle=True, points=19454, target=CART_NAME)
        extra_digit = CartView(in_battle=True, points=194541, target=CART_NAME)
        met_goal = CartView(in_battle=True, points=20000, target=CART_NAME)
        backend = Backend([stable, stable, extra_digit, stable, met_goal, met_goal])
        result = run_cart_attack(backend, 20000)
        self.assertEqual((result.reason, result.points), ("goal", 20000))
        self.assertEqual([kind for kind, _ in backend.events], ["down", "up"])

    def test_respawn_has_priority_even_with_cart_and_points_visible(self):
        backend = Backend([CartView(True, True, 20000, CART_NAME)])
        self.assertEqual(run_cart_attack(backend, 20000).reason, "respawn")
        self.assertEqual(backend.events, [])

    def test_lost_battle_or_unreadable_points_releases_e(self):
        for lost, expected in ((CartView(), "outside"), (CartView(in_battle=True), "unreadable")):
            with self.subTest(expected=expected):
                backend = Backend(chain((CART, CART), repeat(lost)))
                self.assertEqual(run_cart_attack(backend, 20000).reason, expected)
                self.assertEqual([kind for kind, _ in backend.events], ["down", "up"])

    def test_capture_failure_releases_attack(self):
        backend = Backend([])
        backend.observe = Mock(side_effect=[CART, CART, OSError("lost frame")])
        with self.assertRaises(OSError):
            run_cart_attack(backend, 20000)
        self.assertFalse(backend.held)
        self.assertEqual([kind for kind, _ in backend.events], ["down", "up"])


class CartKeyHoldTests(unittest.TestCase):
    def setUp(self):
        window = SimpleNamespace(hwnd=42, is_foreground=lambda: True)
        interaction = SimpleNamespace(hwnd_window=window)
        executor = SimpleNamespace(interaction=interaction, current_job=None, paused=False, check_enabled=Mock())
        self.task = SimpleNamespace(executor=executor, paused=False, enabled=True,
                                    exit_is_set=lambda: False, send_key_down=Mock())
        self.clock = 0.
        self.backend = OkCartBackend(self.task)
        self.backend.now = lambda: self.clock

    def test_e_releases_at_five_seconds_without_another_key_down(self):
        with patch("src.automation.cart_task.release_key") as release:
            try:
                self.backend.start_combo()
                self.clock = 4.99
                self.assertTrue(self.backend.refresh_combo_hold())
                release.assert_not_called()
                self.clock = 5.
                self.assertFalse(self.backend.refresh_combo_hold())
                release.assert_called_once_with(self.backend.interaction, "e")
                self.clock = 9.
                self.assertFalse(self.backend.refresh_combo_hold())
                self.task.send_key_down.assert_called_once_with("e")
            finally:
                self.backend.release_attack()

    def test_watchdog_releases_at_five_seconds_even_during_capture(self):
        released = Event()
        with patch("src.automation.cart_task.release_key", side_effect=lambda *args: released.set()):
            self.backend.start_combo()
            self.clock = 4.9
            self.assertTrue(self.backend.refresh_combo_hold())
            with self.backend:
                self.clock = 5.
                self.assertTrue(released.wait(.5))
                self.assertIsNone(self.backend._failure)
                self.task.send_key_down.assert_called_once_with("e")


class CartVisionTests(unittest.TestCase):
    def test_missing_right_edge_still_uses_centered_target_name(self):
        frame = SimpleNamespace(shape=(1440, 2560, 3))
        features = {
            "cart_points_label": SimpleNamespace(x=253, y=405, width=113, height=48),
            "cart_target_left": SimpleNamespace(y=145, confidence=.907),
        }
        text = [
            [SimpleNamespace(name="18210", x=0)],
            [SimpleNamespace(name="稻重车", x=0)],
            [SimpleNamespace(name="79级", x=60, width=136),
             SimpleNamespace(name=CART_NAME, x=1110, width=297),
             SimpleNamespace(name="100.0%", x=2200, width=222)],
        ]
        vision = CartVision(lambda frame, name, *args, **kwargs: features.get(name),
                            Mock(side_effect=text))
        self.assertEqual(vision.observe(frame), CartView(in_battle=True, points=18210, target=CART_NAME))

    def test_score_scan_excludes_detail_icon_and_rejects_multiple_boxes(self):
        frame = SimpleNamespace(shape=(1440, 2560, 3))
        marker = SimpleNamespace(x=253, y=405, width=113, height=48)

        def find(frame, name, *args, **kwargs):
            return marker if name == "cart_points_label" else None

        number = SimpleNamespace(name="19454", x=6)
        clutter = SimpleNamespace(name="1", x=97)

        def read_digits(frame, roi, target_height):
            if roi[0] < .2:
                self.assertLessEqual(round(roi[2] * frame.shape[1]), 482)
                return [number]
            return []

        self.assertEqual(CartVision(find, read_digits).observe(frame).points, 19454)
        self.assertIsNone(CartVision(find, Mock(return_value=[number, clutter])).observe(frame).points)

    def test_missing_bar_edges_falls_back_to_centered_glyphs(self):
        frame = SimpleNamespace(shape=(1440, 2560, 3))
        features = {
            "cart_points_label": SimpleNamespace(x=253, y=405, width=113, height=48),
            "cart_target_name": SimpleNamespace(x=1220, y=108),
            "cart_target_first_glyph": SimpleNamespace(x=1220, y=108),
        }
        vision = CartVision(lambda frame, name, *args, **kwargs: features.get(name),
                            Mock(return_value=[SimpleNamespace(name="18210", x=0)]))
        self.assertEqual(vision.observe(frame), CartView(in_battle=True, points=18210, target=CART_NAME))

    def test_empty_ocr_with_bar_edge_still_matches_glyphs(self):
        frame = SimpleNamespace(shape=(1440, 2560, 3))
        features = {
            "cart_points_label": SimpleNamespace(x=253, y=405, width=113, height=48),
            "cart_target_left": SimpleNamespace(y=145, confidence=.9),
            "cart_target_name_snow": SimpleNamespace(x=1220, y=108),
            "cart_target_first_glyph_snow": SimpleNamespace(x=1220, y=108),
        }
        vision = CartVision(lambda frame, name, *args, **kwargs: features.get(name),
                            Mock(side_effect=[[SimpleNamespace(name="18210", x=0)], [], []]))
        self.assertEqual(vision.observe(frame), CartView(in_battle=True, points=18210, target=CART_NAME))

    def test_top_band_fallback_recognizes_shifted_cart_bar_with_misread_first_char(self):
        frame = SimpleNamespace(shape=(1440, 2560, 3))
        features = {
            "cart_points_label": SimpleNamespace(x=253, y=405, width=113, height=48),
        }
        top_boxes = [
            SimpleNamespace(name="敌方稻重车已出发", x=563, width=259),
            SimpleNamespace(name="79级", x=93, width=78),
            SimpleNamespace(name="输重车", x=458, width=106),
            SimpleNamespace(name="81.3%", x=838, width=91),
        ]
        vision = CartVision(lambda frame, name, *args, **kwargs: features.get(name),
                            Mock(side_effect=[[SimpleNamespace(name="4200", x=0)], top_boxes]))
        self.assertEqual(vision.observe(frame), CartView(in_battle=True, points=4200, target=CART_NAME))


class CartSlowFrameTests(unittest.TestCase):
    def test_slow_frame_does_not_tab_away_after_first_cart_frame(self):
        backend = Backend([FREE, CART, FREE, CART, CART, CartView(respawning=True)])
        orig_observe = backend.observe

        def slow_observe():
            backend.time += .85
            return orig_observe()

        backend.observe = slow_observe
        result = run_cart_attack(backend, 20000)
        self.assertEqual(result.reason, "respawn")
        self.assertEqual([kind for kind, _ in backend.events], ["tab", "down", "up"])
