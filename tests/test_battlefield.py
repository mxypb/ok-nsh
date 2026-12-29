"""Offline vision and state-machine tests for Passion Battlefield (自动激情战场)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.automation.battlefield_flow import (
    BattlefieldError,
    BattlefieldFlow,
    BattlefieldSettings,
    CAMERA_DRAG_SIGN,
)
from src.automation.battlefield_task import NshmBattlefieldTask, OkBattlefieldBackend
from src.automation.battlefield_vision import BattlefieldObservation, BattlefieldVision, MinimapNavState
from src.automation.farm_flow import Target


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "battlefield"


def _mock_ocr_for_rules(rules):
    """Build deterministic regional OCR mock from list of (pattern_substring, roi_center_predicate, text, box)."""
    def ocr(pattern, roi):
        for pat_key, text, box in rules:
            if pat_key in pattern:
                cx = (box.x + box.width / 2) / 1280.0
                cy = (box.y + box.height / 2) / 720.0
                if roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]:
                    return box
        return None
    return ocr


class BattlefieldVisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vision = BattlefieldVision(
            ROOT / "assets" / "battlefield",
            ROOT / "assets" / "nshm_features",
        )

    def _load(self, name: str) -> np.ndarray:
        img = cv2.imread(str(FIXTURES / name))
        self.assertIsNotNone(img, f"Missing fixture: {name}")
        return img

    def test_recognizes_real_battlefield_screens_and_lock_state(self):
        # 图1：主菜单 -> 竞技按钮
        obs1 = self.vision.observe(self._load("01_main_menu.jpg"))
        self.assertEqual(obs1.page, "main_menu")
        self.assertIn("arena", obs1.targets)

        # 图3：竞技页 -> 激情战场
        obs3 = self.vision.observe(self._load("03_arena_select.jpg"))
        self.assertEqual(obs3.page, "arena_select")
        self.assertIn("passion", obs3.targets)

        # 图5：匹配页 -> 匹配按钮
        obs5 = self.vision.observe(self._load("05_match_lobby.jpg"))
        self.assertEqual(obs5.page, "match_lobby")
        self.assertIn("match", obs5.targets)

        # 图5匹配中（带取消按钮和流光）-> 必须识别为 lobby_matching，绝不误判成 match_lobby
        obs5_matching_no_ocr = self.vision.observe(self._load("05_lobby_matching.jpg"))
        self.assertEqual(obs5_matching_no_ocr.page, "lobby_matching")
        ocr_lobby_matching = _mock_ocr_for_rules([
            ("取消", "取消", Target(1140, 640, 70, 35, 0.99, text="取消")),
            ("匹配中", "匹配中 00:01", Target(950, 640, 120, 35, 0.95, text="匹配中 00:01")),
        ])
        obs5_matching_ocr = self.vision.observe(self._load("05_lobby_matching.jpg"), ocr=ocr_lobby_matching)
        self.assertEqual(obs5_matching_ocr.page, "lobby_matching")

        # 图6：就位确认页 -> 空格就位
        obs6 = self.vision.observe(self._load("06_match_ready.jpg"))
        self.assertEqual(obs6.page, "match_ready")
        self.assertIn("accept", obs6.targets)

        # 图7：开战倒计时 -> enemy_locked=False
        obs7 = self.vision.observe(self._load("07_battle_countdown.jpg"))
        self.assertEqual(obs7.page, "battle_countdown")
        self.assertFalse(obs7.enemy_locked)

        # 图9：开战且锁定敌人 -> battle_active + enemy_locked=True
        ocr_combat = _mock_ocr_for_rules([
            ("我方|敌方", "我方", Target(500, 10, 40, 20, 0.95, text="我方")),
            ("\\d{1,3}", "88.1%", Target(610, 74, 50, 20, 0.95, text="88.1%")),
        ])
        obs9 = self.vision.observe(self._load("09_battle_locked.jpg"), ocr=ocr_combat)
        self.assertEqual(obs9.page, "battle_active")
        self.assertTrue(obs9.enemy_locked)

        # 图11：结算完胜页 -> match_finish
        ocr_finish = _mock_ocr_for_rules([
            ("完胜", "完胜", Target(560, 290, 160, 90, 0.95, text="完胜")),
        ])
        obs11 = self.vision.observe(self._load("11_match_finish.jpg"), ocr=ocr_finish)
        self.assertEqual(obs11.page, "match_finish")

        # 图12：战绩+右下匹配中 -> post_match_matching
        ocr_summary = _mock_ocr_for_rules([
            ("我的战绩", "我的战绩", Target(230, 220, 90, 25, 0.95, text="我的战绩")),
        ])
        obs12 = self.vision.observe(self._load("12_post_match_matching.jpg"), ocr=ocr_summary)
        self.assertEqual(obs12.page, "post_match_matching")

        # 队友再起弹窗 -> revive_invite
        ocr_revive_invite = _mock_ocr_for_rules([
            ("再起|复活", "队友请求将你再起", Target(540, 340, 200, 30, 0.95, text="是否接受再起")),
            ("接受|确认|确定", "接受", Target(740, 440, 90, 35, 0.95, text="接受")),
        ])
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        obs_inv = self.vision.observe(blank, ocr=ocr_revive_invite)
        self.assertEqual(obs_inv.page, "revive_invite")
        self.assertIn("accept", obs_inv.targets)

        # 简洁 HUD 主界面（右上角展开菜单按钮匹配成功 + 右下角跳跃/坐标 OCR）-> main
        compact_hud = np.zeros((720, 1280, 3), dtype=np.uint8)
        ocr_compact_main = _mock_ocr_for_rules([
            ("跳跃|冲刺", "跳跃空格", Target(1180, 575, 80, 24, 0.99, text="跳跃空格")),
        ])
        with patch.object(self.vision.farm_vision, "observe", return_value=SimpleNamespace(signals=frozenset(), targets={})), patch.object(
            self.vision.farm_vision,
            "match",
            side_effect=lambda _g, name: Target(1210, 8, 40, 40, 0.92) if name == "main_menu" else None,
        ):
            obs_main = self.vision.observe(compact_hud, ocr=ocr_compact_main)
        self.assertEqual(obs_main.page, "main")

        # 战中左上角存在 1-2/3-5 团队栏时，绝不能把简洁 HUD 误判为大世界 main
        ocr_in_battle_team = _mock_ocr_for_rules([
            ("1-2|3-5|全部", "1-2", Target(110, 12, 36, 18, 0.98, text="1-2")),
            ("跳跃|冲刺", "跳跃空格", Target(1180, 575, 80, 24, 0.99, text="跳跃空格")),
        ])
        with patch.object(self.vision.farm_vision, "observe", return_value=SimpleNamespace(signals=frozenset(), targets={})), patch.object(
            self.vision.farm_vision,
            "match",
            side_effect=lambda _g, name: Target(1210, 8, 40, 40, 0.92) if name == "main_menu" else None,
        ):
            obs_not_main = self.vision.observe(compact_hud, ocr=ocr_in_battle_team)
        self.assertNotEqual(obs_not_main.page, "main")

    def test_minimap_ignores_diagonal_corner_artifacts_and_accepts_cardinal_spawns(self):
        # 合成 1280x720 帧并在小地图左下角 (0.112, 0.743) 放置纯白静态干扰块 -> 必须忽略
        frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
        x1, y1 = round(1280 * 0.790), round(720 * 0.014)
        mw = round(1280 * 0.942) - x1
        mh = round(720 * 0.212) - y1
        ax = x1 + round(mw * 0.112)
        ay = y1 + round(mh * 0.743)
        cv2.rectangle(frame, (ax - 5, ay - 5), (ax + 5, ay + 5), (245, 245, 245), -1)
        mm_corner = self.vision.analyze_minimap(frame)
        self.assertIsNotNone(mm_corner)
        self.assertIsNone(mm_corner.player_pos)

        # 在东西复活口 (0.065, 0.50) 和南北复活口 (0.50, 0.80) 放置白箭头 -> 必须准确检出
        for px, py in ((0.065, 0.50), (0.50, 0.80)):
            spawn_frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
            sx = x1 + round(mw * px)
            sy = y1 + round(mh * py)
            cv2.circle(spawn_frame, (sx, sy), 6, (245, 245, 245), -1)
            mm_spawn = self.vision.analyze_minimap(spawn_frame)
            self.assertIsNotNone(mm_spawn)
            self.assertIsNotNone(mm_spawn.player_pos)
            self.assertAlmostEqual(mm_spawn.player_pos[0], px, delta=0.03)
            self.assertAlmostEqual(mm_spawn.player_pos[1], py, delta=0.03)

    def test_video_barrier_and_minimap_perception(self):
        # 倒计时：红色屏障火墙在右侧时准确给出正偏移，对准后回到 ±0.22 死区内
        ocr_countdown = _mock_ocr_for_rules([
            ("开战倒计时", "开战倒计时", Target(540, 18, 180, 32, 0.95, text="开战倒计时")),
        ])
        obs_bar_r = self.vision.observe(self._load("14_countdown_barrier_right.jpg"), ocr=ocr_countdown)
        self.assertEqual(obs_bar_r.page, "battle_countdown")
        self.assertIsNotNone(obs_bar_r.barrier_offset)
        self.assertGreater(obs_bar_r.barrier_offset, 0.3)

        obs_bar_c = self.vision.observe(self._load("15_countdown_barrier_center.jpg"), ocr=ocr_countdown)
        self.assertEqual(obs_bar_c.page, "battle_countdown")
        self.assertIsNotNone(obs_bar_c.barrier_offset)
        self.assertLessEqual(abs(obs_bar_c.barrier_offset), 0.22)

        # 卡住样本：玩家白箭头在左通道，敌方红点簇在中央
        mm_stuck = self.vision.analyze_minimap(self._load("09_battle_arrow_stuck.jpg"))
        self.assertIsNotNone(mm_stuck)
        self.assertIsNotNone(mm_stuck.player_pos)
        self.assertLess(mm_stuck.player_pos[0], 0.15)
        self.assertTrue(0.42 <= mm_stuck.target_pos[0] <= 0.60)
        self.assertGreater(mm_stuck.distance, 0.35)

        # 视频连续奔跑序列：玩家 x 严格递增，distance 严格递减，始终沿水平通道直奔中央
        mm1 = self.vision.analyze_minimap(self._load("16_run_path_1.jpg"))
        mm2 = self.vision.analyze_minimap(self._load("17_run_path_2.jpg"))
        mm3 = self.vision.analyze_minimap(self._load("18_run_path_center.jpg"))
        for mm in (mm1, mm2, mm3):
            self.assertIsNotNone(mm)
            self.assertIsNotNone(mm.player_pos)
        self.assertLess(mm1.player_pos[0], mm2.player_pos[0])
        self.assertLess(mm2.player_pos[0], mm3.player_pos[0])
        self.assertGreater(mm1.distance, mm2.distance)
        self.assertGreater(mm2.distance, mm3.distance)
        self.assertLessEqual(mm3.distance, 0.16)


class BattlefieldFlowTests(unittest.TestCase):
    def test_full_cycle_navigation_lock_hold_e_wander_revive_and_requeue(self):
        clock = [0.0]
        target = Target(100, 100, 40, 40, 0.99)
        events = []

        # Build sequence matching the user's exact workflow:
        # main -> main_menu -> arena_select -> match_lobby -> match_ready -> ready_accepted
        # -> battle_countdown -> battle_active (unlocked charge -> locked hold E -> unlocked wander -> revive_invite -> finish -> post_match_matching -> next match)
        scripted = [
            BattlefieldObservation("main", {}),
            BattlefieldObservation("main_menu", {"arena": target}),
            BattlefieldObservation("arena_select", {"passion": target}),
            BattlefieldObservation("match_lobby", {"match": target}),
            BattlefieldObservation("lobby_matching", {}),
            BattlefieldObservation("match_ready", {"accept": target}),
            BattlefieldObservation("ready_accepted", {}),
            BattlefieldObservation("battle_countdown", {}),
            BattlefieldObservation("battle_countdown", {}),
            # 开战：初始冲锋 W+Tab
            BattlefieldObservation("battle_active", {}, enemy_locked=False),
            BattlefieldObservation("battle_active", {}, enemy_locked=False),
            # 锁定到敌人：松 W 停 Tab 并持续按 E
            BattlefieldObservation("battle_active", {}, enemy_locked=True),
            BattlefieldObservation("battle_active", {}, enemy_locked=True),
            # 单帧抖动失锁（<0.6s）保持 E 不松
            BattlefieldObservation("battle_active", {}, enemy_locked=False),
            BattlefieldObservation("battle_active", {}, enemy_locked=True),
            # 真正失锁超过 0.6s -> 已到中央交战区时松 E，WASD+Tab 晃悠找人（覆盖 >2.0s 切换到 a）
            *(
                [
                    BattlefieldObservation(
                        "battle_active",
                        {},
                        enemy_locked=False,
                        minimap=MinimapNavState(player_pos=(0.48, 0.50), target_pos=(0.50, 0.50), distance=0.02),
                    )
                ]
                * 11
            ),
            # 死亡倒地 & 再起接受
            BattlefieldObservation("downed", {"revive_ground": target}),
            BattlefieldObservation("revive_invite", {"accept": target}),
            BattlefieldObservation("battle_active", {}, enemy_locked=True),
            # 图11完胜 -> 停止搜索 -> 图12匹配中 -> 第2场直接打完达标停止
            BattlefieldObservation("match_finish", {"finish": target}),
            BattlefieldObservation("post_match_summary", {}),
            BattlefieldObservation("post_match_matching", {"matching": target}),
            BattlefieldObservation("match_ready", {"accept": target}),
            BattlefieldObservation("battle_countdown", {}),
            BattlefieldObservation("battle_active", {}, enemy_locked=True),
            BattlefieldObservation("match_finish", {"finish": target}),
        ]
        idx = [0]

        class _MockBackend:
            def __init__(self):
                self.holding_attack = False
                self.move_key = None

            def observe(self):
                i = min(idx[0], len(scripted) - 1)
                idx[0] += 1
                return scripted[i]

            def click(self, t):
                events.append(("click", t.x, t.y))

            def press(self, key):
                events.append(("press", key, clock[0]))
                if key == "tab":
                    self.tab_pressed_while_attacking = self.holding_attack

            def hold_attack_start(self):
                self.holding_attack = True
                events.append(("attack_start", clock[0]))

            def hold_attack_refresh(self):
                events.append(("attack_refresh", clock[0]))

            def release_attack(self):
                if self.holding_attack:
                    self.holding_attack = False
                    events.append(("attack_release", clock[0]))

            def set_move_key(self, key):
                if key != self.move_key:
                    self.move_key = key
                    events.append(("move", key, clock[0]))

            def release_all(self):
                if self.holding_attack or self.move_key is not None:
                    self.holding_attack = False
                    self.move_key = None
                    events.append(("release_all", clock[0]))

            def try_ai_recover(self, expected_state, reason):
                return False

            def sleep(self, seconds):
                clock[0] += seconds

            def now(self):
                return clock[0]

            def stopped(self):
                return False

            def status(self, label, completed):
                events.append(("status", label, completed))

        backend = _MockBackend()
        settings = BattlefieldSettings(
            target_matches=2,
            tab_interval=0.5,
            initial_charge_seconds=0.8,
            target_loss_confirm_seconds=0.5,
            poll_interval=0.3,
        )
        flow = BattlefieldFlow(backend, settings)
        self.assertTrue(flow.run())
        self.assertEqual(flow.completed_matches, 2)
        self.assertFalse(backend.holding_attack)
        self.assertIsNone(backend.move_key)

        # Verify key steps occurred in order
        press_keys = [e[1] for e in events if e[0] == "press"]
        self.assertIn("esc", press_keys)
        self.assertIn("space", press_keys)
        self.assertIn("tab", press_keys)

        # Confirm E was held when locked and released on real unlock/end, and no Tab happened while attacking
        self.assertTrue(any(e[0] == "attack_start" for e in events))
        self.assertTrue(any(e[0] == "attack_release" or e[0] == "release_all" for e in events))
        # Confirm move wandered after initial charge & unlock
        move_keys = [e[1] for e in events if e[0] == "move" and e[1] is not None]
        self.assertIn("w", move_keys)
        self.assertIn("a", move_keys)

        # Ensure attack was not held without Tab suppression: check no tab between attack_start and unlock
        attack_start_idx = next(i for i, e in enumerate(events) if e[0] == "attack_start")
        first_attack_end_idx = next(
            i for i in range(attack_start_idx + 1, len(events))
            if events[i][0] in ("attack_release", "release_all")
        )
        tabs_during_attack = [
            e for e in events[attack_start_idx:first_attack_end_idx]
            if e[0] == "press" and e[1] == "tab"
        ]
        self.assertEqual(tabs_during_attack, [])

    def test_lobby_matching_jitter_does_not_cancel_and_camera_drag_runs_when_unlocked(self):
        clock = [0.0]
        target = Target(100, 100, 40, 40, 0.99)
        clicks = []
        drags = []
        attack_starts = []
        scripted = [
            BattlefieldObservation("match_lobby", {"match": target}),
            BattlefieldObservation("lobby_matching", {"matching": target}),
            # Transient 2-frame glow glitch returning match_lobby must NOT re-click Match/Cancel.
            BattlefieldObservation("match_lobby", {"match": target}),
            BattlefieldObservation("match_lobby", {"match": target}),
            BattlefieldObservation("lobby_matching", {"matching": target}),
            BattlefieldObservation("match_ready", {"accept": target}),
            # 小地图显示向正北偏航（y 减小）而目标在东（x 增大），应顺时针纠偏（dx > 0）
            BattlefieldObservation(
                "battle_active",
                {},
                enemy_locked=False,
                minimap=MinimapNavState(player_pos=(0.15, 0.48), target_pos=(0.50, 0.48), distance=0.35),
            ),
            BattlefieldObservation(
                "battle_active",
                {},
                enemy_locked=False,
                minimap=MinimapNavState(player_pos=(0.15, 0.45), target_pos=(0.50, 0.48), distance=0.351),
            ),
            BattlefieldObservation("battle_active", {}, enemy_locked=True),
            BattlefieldObservation("match_finish", {"finish": target}),
        ]
        idx = [0]

        class _DragBackend:
            def observe(self):
                i = min(idx[0], len(scripted) - 1)
                idx[0] += 1
                return scripted[i]

            def click(self, t):
                clicks.append((t.x, t.y))

            def press(self, _k):
                pass

            def hold_attack_start(self):
                attack_starts.append(clock[0])

            def hold_attack_refresh(self):
                pass

            def release_attack(self):
                pass

            def set_move_key(self, _k):
                pass

            def release_all(self):
                pass

            def drag_camera(self, dx, dy=0):
                drags.append((dx, dy))

            def try_ai_recover(self, _e, _r):
                return False

            def sleep(self, sec):
                clock[0] += sec

            def now(self):
                return clock[0]

            def stopped(self):
                return False

            def status(self, _l, _c):
                pass

        flow = BattlefieldFlow(_DragBackend(), BattlefieldSettings(target_matches=1, poll_interval=0.5))
        self.assertTrue(flow.run())
        self.assertEqual(len(clicks), 1)
        self.assertTrue(any(dx > 0 for dx, _ in drags))
        self.assertTrue(attack_starts)

    def test_countdown_barrier_alignment_and_straight_path_no_jitter(self):
        clock = [0.0]
        target = Target(100, 100, 40, 40, 0.99)
        drags = []
        moves = []
        jumps = []
        cur_move = [None]

        # Sequence: countdown aligns right barrier then locks; blind exit holds W only (<3.5s);
        # minimap straight run along channel (no drag, no A/D/S); stuck triggers jump + sidestep;
        # downed/revive resets nav back to blind W exit.
        scripted = [
            BattlefieldObservation("battle_countdown", {}, barrier_offset=0.60),   # t=0.0 (settle wait <0.4s)
            BattlefieldObservation("battle_countdown", {}, barrier_offset=0.60),   # t=0.4 -> drag once
            BattlefieldObservation("battle_countdown", {}, barrier_offset=0.10),   # t=0.8 -> aligned
            BattlefieldObservation("battle_countdown", {}, barrier_offset=0.60),   # t=1.2 -> locked, no drag
            # Blind spawn exit for 4.8s (12 * 0.4s, < 5.8s threshold) -> pure W, zero drag
            *([BattlefieldObservation("battle_active", {}, enemy_locked=False, minimap=MinimapNavState(None, (0.5, 0.5)))] * 12),
            # Straight run along horizontal channel within ±18 deg deadzone -> zero drag, pure W
            BattlefieldObservation("battle_active", {}, enemy_locked=False, minimap=MinimapNavState((0.12, 0.48), (0.55, 0.49), distance=0.43)),
            BattlefieldObservation("battle_active", {}, enemy_locked=False, minimap=MinimapNavState((0.20, 0.48), (0.55, 0.49), distance=0.35)),
            BattlefieldObservation("battle_active", {}, enemy_locked=False, minimap=MinimapNavState((0.30, 0.48), (0.55, 0.49), distance=0.25)),
            # Stuck at (0.30, 0.48) for >= 1.8s (5 * 0.4s = 2.0s) -> triggers space + sidestep
            *([BattlefieldObservation("battle_active", {}, enemy_locked=False, minimap=MinimapNavState((0.30, 0.48), (0.55, 0.49), distance=0.25))] * 6),
            # Revive resets nav state
            BattlefieldObservation("reviving", {}),
            BattlefieldObservation("battle_active", {}, enemy_locked=False, minimap=MinimapNavState(None, (0.5, 0.5))),
            BattlefieldObservation("battle_active", {}, enemy_locked=True),
            BattlefieldObservation("match_finish", {"finish": target}),
        ]
        idx = [0]

        class _NavBackend:
            def observe(self):
                i = min(idx[0], len(scripted) - 1)
                idx[0] += 1
                return scripted[i]

            def click(self, _t):
                pass

            def press(self, key):
                if key == "space":
                    jumps.append(clock[0])

            def hold_attack_start(self):
                pass

            def hold_attack_refresh(self):
                pass

            def release_attack(self):
                pass

            def set_move_key(self, key):
                if key != cur_move[0]:
                    cur_move[0] = key
                    moves.append((key, round(clock[0], 2)))

            def release_all(self):
                cur_move[0] = None

            def drag_camera(self, dx, dy=0):
                drags.append((dx, round(clock[0], 2)))

            def try_ai_recover(self, _e, _r):
                return False

            def sleep(self, sec):
                clock[0] += sec

            def now(self):
                return clock[0]

            def stopped(self):
                return False

            def status(self, _l, _c):
                pass

        flow = BattlefieldFlow(_NavBackend(), BattlefieldSettings(target_matches=1, poll_interval=0.4))
        self.assertTrue(flow.run())
        # Countdown aligned right barrier once with CAMERA_DRAG_SIGN > 0
        countdown_drags = [dx for dx, t in drags if t < 1.6]
        self.assertEqual(len(countdown_drags), 1)
        self.assertGreater(countdown_drags[0] * CAMERA_DRAG_SIGN, 0)
        # No drags occurred during 4.8s blind exit (1.6..6.4) or straight run (6.4..7.6)
        straight_drags = [dx for dx, t in drags if 1.6 <= t <= 7.6]
        self.assertEqual(straight_drags, [])
        # Stuck triggered space jump + sidestep ("a")
        self.assertTrue(jumps)
        self.assertIn("a", [k for k, _ in moves])
        # After reviving reset, straight W resumed on blind spawn frame
        revive_moves = [k for k, t in moves if t >= 10.0 and k is not None]
        self.assertEqual(revive_moves[0], "w")

    def test_countdown_spins_until_barrier_found_and_never_requeues_mid_battle(self):
        clock = [0.0]
        target = Target(100, 100, 40, 40, 0.99)
        drags = []
        clicks = []
        escs = []

        # 12 frames of missing barrier (0.0..5.5s) -> must keep spinning (>6 scans) until barrier appears;
        # then after battle starts, transient main/arena_select/match_lobby must NEVER re-click Match or press Esc on main!
        scripted = [
            *([BattlefieldObservation("battle_countdown", {}, barrier_offset=None)] * 12),
            BattlefieldObservation("battle_countdown", {}, barrier_offset=0.50),
            BattlefieldObservation("battle_countdown", {}, barrier_offset=0.05),
            # Transient transition glitches mid-battle
            BattlefieldObservation("main", {}),
            BattlefieldObservation("arena_select", {"passion": target}),
            BattlefieldObservation("match_lobby", {"match": target}),
            BattlefieldObservation("battle_active", {}, enemy_locked=True),
            BattlefieldObservation("match_finish", {"finish": target}),
        ]
        idx = [0]

        class _SpinBackend:
            def observe(self):
                i = min(idx[0], len(scripted) - 1)
                idx[0] += 1
                return scripted[i]

            def click(self, t):
                clicks.append((t.x, t.y))

            def press(self, key):
                if key == "esc":
                    escs.append(round(clock[0], 2))

            def hold_attack_start(self):
                pass

            def hold_attack_refresh(self):
                pass

            def release_attack(self):
                pass

            def set_move_key(self, _k):
                pass

            def release_all(self):
                pass

            def drag_camera(self, dx, dy=0):
                drags.append((dx, round(clock[0], 2)))

            def try_ai_recover(self, _e, _r):
                return False

            def sleep(self, sec):
                clock[0] += sec

            def now(self):
                return clock[0]

            def stopped(self):
                return False

            def status(self, _l, _c):
                pass

        flow = BattlefieldFlow(_SpinBackend(), BattlefieldSettings(target_matches=1, poll_interval=0.5))
        self.assertTrue(flow.run())
        # Must have rotated more than 6 times while barrier was missing, then aligned once
        self.assertGreaterEqual(len(drags), 6)
        # Mid-battle transient main/arena/match_lobby must NEVER trigger click (re-queue)
        self.assertEqual(clicks, [])
        # Esc was only used to close accidental menu/lobby (at most 1-2 times), never on "main" (t=7.0)
        self.assertNotIn(7.0, escs)


class BattlefieldTaskSafetyTests(unittest.TestCase):
    def test_focus_loss_releases_attack_and_move_keys(self):
        focus = [True]
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        window = SimpleNamespace(hwnd=88, is_foreground=lambda: focus[0])
        interaction = SimpleNamespace(hwnd_window=window, send_key_up=Mock())
        executor = SimpleNamespace(
            interaction=interaction,
            current_job=None,
            paused=False,
            check_enabled=Mock(),
            next_frame=Mock(return_value=frame),
        )
        task = SimpleNamespace(
            name="自动激情战场",
            executor=executor,
            paused=False,
            enabled=True,
            exit_is_set=lambda: False,
            send_key_down=Mock(),
            send_key=Mock(),
            click=Mock(),
            info_set=Mock(),
            notification=Mock(),
            _event=Mock(),
            _last_frame=None,
            _last_interruption_manual=False,
            _recent_events=[],
            _run_dir=None,
        )
        backend = OkBattlefieldBackend(task, attack_key="e")
        released = []
        with patch("src.automation.battlefield_task.release_key", side_effect=lambda _i, k: released.append(k)):
            backend.set_move_key("w")
            backend.hold_attack_start()
            focus[0] = False
            with self.assertRaises(RuntimeError):
                backend._check()
        self.assertIn("e", released)
        self.assertIn("w", released)
        self.assertFalse(backend._attack_held)
        self.assertIsNone(backend._move_key)
        task.disable = Mock()
        self.assertEqual(NshmBattlefieldTask.project_root.fget(task), ROOT)

    def test_drag_camera_always_releases_left_mouse_button(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        window = SimpleNamespace(hwnd=88, is_foreground=lambda: True)
        interaction = SimpleNamespace(
            hwnd_window=window,
            send_key_up=Mock(),
            move=Mock(side_effect=[None, RuntimeError("move failed")]),
            mouse_down=Mock(),
            mouse_up=Mock(),
        )
        executor = SimpleNamespace(
            interaction=interaction,
            current_job=None,
            paused=False,
            check_enabled=Mock(),
            next_frame=Mock(return_value=frame),
        )
        task = SimpleNamespace(
            name="自动激情战场",
            executor=executor,
            paused=False,
            enabled=True,
            exit_is_set=lambda: False,
            send_key_down=Mock(),
            send_key=Mock(),
            click=Mock(),
            info_set=Mock(),
            notification=Mock(),
            _event=Mock(),
            _last_frame=frame,
            _last_interruption_manual=False,
            _recent_events=[],
            _run_dir=None,
        )
        backend = OkBattlefieldBackend(task, attack_key="e")
        backend.last_frame = frame
        with patch("src.automation.battlefield_task.release_left_button") as rel_left:
            with self.assertRaises(RuntimeError):
                backend.drag_camera(220, 0)
        rel_left.assert_called_once_with(interaction)

    def test_drag_camera_scales_dx_by_client_width(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        window = SimpleNamespace(hwnd=88, is_foreground=lambda: True)
        moved = []
        interaction = SimpleNamespace(
            hwnd_window=window,
            send_key_up=Mock(),
            move=Mock(side_effect=lambda x, y: moved.append((x, y))),
            mouse_down=Mock(),
            mouse_up=Mock(),
        )
        executor = SimpleNamespace(
            interaction=interaction,
            current_job=None,
            paused=False,
            check_enabled=Mock(),
            next_frame=Mock(return_value=frame),
        )
        task = SimpleNamespace(
            name="自动激情战场",
            executor=executor,
            paused=False,
            enabled=True,
            exit_is_set=lambda: False,
            send_key_down=Mock(),
            send_key=Mock(),
            click=Mock(),
            info_set=Mock(),
            notification=Mock(),
            _event=Mock(),
            _last_frame=frame,
            _last_interruption_manual=False,
            _recent_events=[],
            _run_dir=None,
        )
        backend = OkBattlefieldBackend(task, attack_key="e")
        backend.last_frame = frame
        with patch("src.automation.battlefield_task.release_left_button"):
            backend.drag_camera(100, 0)
        # 100 at 2560px scales to 50px at 1280px (start_x=640 -> end_x=690)
        self.assertEqual(moved[0][0], 640)
        self.assertEqual(moved[-1][0], 690)


if __name__ == "__main__":
    unittest.main()
