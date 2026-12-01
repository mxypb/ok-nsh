"""Physical-slot completion regressions; no OS input or network calls."""
from collections import deque
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch
from unittest.mock import Mock
from types import SimpleNamespace
import cv2
import numpy as np
from src.automation.daily_flow import DailyFlow,DailyObservation,DailySettings,DailyError
from src.automation.daily_activities import DailyActivitiesFlow,ActivityObservation
from src.automation.daily_activity_vision import DailyActivityVision

ROOT=Path(__file__).resolve().parents[1]

class Backend:
    def __init__(self,current,replacements=(),claim_clears=True):
        self.current=current; self.replacements=deque(replacements); self.events=[]
        self.time=0.; self.cancelled=False; self.claim_clears=claim_clears; self.on_sleep=None
    def observe(self): return self.current
    def refresh(self,slot):
        assert slot not in self.current.completed_slots
        self.events.append(('refresh',slot))
        titles=list(self.current.titles); titles[slot]=self.replacements.popleft()
        self.current=replace(self.current,titles=tuple(titles))
    def claim_slot(self,slot):
        self.events.append(('claim',slot))
        if self.claim_clears: self.current=replace(self.current,claimable_slots=self.current.claimable_slots-{slot})
    def now(self): return self.time
    def stopped(self): return self.cancelled
    def sleep(self,seconds):
        self.time+=seconds
        if self.on_sleep: self.on_sleep(self)
    def status(self,label,count): self.events.append(('status',label,count))

def settings():
    return DailySettings(total_timeout=5,title_timeout=.3,poll_interval=.05,settle_seconds=.05,
                         refresh_timeout=.2,claim_timeout=.3)

class CompletedFlowTests(unittest.TestCase):
    def mixed(self):
        return DailyObservation('daily',('竞技','游历','朋友圈','副本','扮演派对'),frozenset({0,3}),frozenset({0}))
    def test_mixed_nontarget_cards_claim_once_and_refresh_only_available(self):
        backend=Backend(self.mixed(),['拍照']); flow=DailyFlow(backend,settings())
        self.assertTrue(flow.run())
        self.assertEqual([e for e in backend.events if e[0]=='claim'],[('claim',0)])
        self.assertEqual([e for e in backend.events if e[0]=='refresh'],[('refresh',1)])
        self.assertEqual(flow.completed_slots,{0:'竞技',3:'副本'})
        self.assertEqual(set(flow.locked_slots.values()),{'拍照','朋友圈','扮演派对'})
    def test_all_claimed_with_unreadable_titles_needs_no_refresh(self):
        backend=Backend(DailyObservation('daily',(None,)*5,frozenset(range(5))))
        flow=DailyFlow(backend,settings()); self.assertTrue(flow.run())
        self.assertEqual(flow.locked_slots,{})
        self.assertFalse(any(e[0] in {'refresh','claim'} for e in backend.events))
    def test_all_claimable_are_each_claimed_once(self):
        backend=Backend(DailyObservation('daily',('竞技','副本','游历','庄园','探索'),frozenset(range(5)),frozenset(range(5))))
        flow=DailyFlow(backend,settings()); self.assertTrue(flow.run())
        self.assertEqual([e[1] for e in backend.events if e[0]=='claim'],list(range(5)))
        self.assertEqual(flow.total_refreshes,0)
    def test_completed_target_is_not_selected_again_in_another_slot(self):
        backend=Backend(DailyObservation('daily',('朋友圈','扮演派对','朋友圈','副本','拍照'),frozenset({0,3})),['小镇'])
        flow=DailyFlow(backend,settings()); self.assertTrue(flow.run())
        self.assertNotIn('朋友圈',flow.locked_slots.values())
        self.assertEqual([e for e in backend.events if e[0]=='refresh'],[('refresh',2)])
    def test_uncertain_claim_is_never_clicked_twice(self):
        backend=Backend(self.mixed(),claim_clears=False)
        with self.assertRaises(DailyError) as error: DailyFlow(backend,settings()).run()
        self.assertEqual(error.exception.state,'claim_unverified')
        self.assertEqual([e for e in backend.events if e[0]=='claim'],[('claim',0)])
        self.assertFalse(any(e[0]=='refresh' for e in backend.events))
    def test_cancel_while_claim_wait_prevents_other_actions(self):
        backend=Backend(self.mixed(),claim_clears=False)
        backend.on_sleep=lambda b:setattr(b,'cancelled',True)
        self.assertFalse(DailyFlow(backend,settings()).run())
        self.assertEqual([e for e in backend.events if e[0]=='claim'],[('claim',0)])
    def test_completed_slot_disappearing_prevents_refresh(self):
        backend=Backend(DailyObservation('daily',('竞技','扮演派对','朋友圈','拍照','小镇'),frozenset({0})))
        backend.observe_full=lambda:replace(backend.current,completed_slots=frozenset())
        def remove(_): backend.current=replace(backend.current,completed_slots=frozenset())
        backend.on_sleep=remove
        with self.assertRaises(DailyError) as error: DailyFlow(backend,settings()).run()
        self.assertEqual(error.exception.state,'completed_changed')
        self.assertFalse(any(e[0]=='refresh' for e in backend.events))
    def test_late_completed_title_releases_duplicate_lock_and_rechecks_coverage(self):
        backend=Backend(DailyObservation('daily',(None,'扮演派对','朋友圈','好感度','拍照'),frozenset({0})),['小镇'])
        def reveal():
            backend.current=replace(backend.current,titles=('朋友圈',)+backend.current.titles[1:])
            return backend.current
        backend.observe_full=reveal
        flow=DailyFlow(backend,settings())
        self.assertTrue(flow.run())
        self.assertEqual([e for e in backend.events if e[0]=='refresh'],[('refresh',2)])
        self.assertFalse(set(flow.completed_slots.values()) & set(flow.locked_slots.values()))
        self.assertEqual(len(flow.completed_slots)+len(flow.locked_slots),5)

class PlannedActivitiesTests(unittest.TestCase):
    def test_partial_plan_executes_only_three_remaining_activities(self):
        class ActivityBackend:
            def stopped(self): return False
            def status(self,label,count): counts.append(count)
        calls=[]; counts=[]
        flow=DailyActivitiesFlow(ActivityBackend(),already_completed=2)
        flow._page=lambda page:ActivityObservation('daily',{})
        flow._click=lambda page,key,**kwargs:calls.append(key)
        for name in ['_moments','_affection','_party','_photo','_town']:
            setattr(flow,name,lambda:None)
        flow._verify=lambda task,progress,**kwargs:None
        flow._progress_reward=lambda key:calls.append(key)
        self.assertTrue(flow.run(tasks=('朋友圈','扮演派对','拍照')))
        self.assertEqual([c for c in calls if c.startswith('task_')],['task_朋友圈','task_扮演派对','task_拍照'])
        self.assertEqual(counts[-1],5)
    def test_empty_plan_does_not_enter_any_activity(self):
        class ActivityBackend:
            def stopped(self): return False
            def status(self,*args): pass
        rewards=[]; flow=DailyActivitiesFlow(ActivityBackend(),already_completed=5)
        flow._progress_reward=rewards.append
        self.assertTrue(flow.run(tasks=()))
        self.assertEqual(rewards,['daily_progress_reward','weekly_progress_reward'])

class CardVisionTests(unittest.TestCase):
    def test_user_mixed_board_detects_physical_slots_without_target_titles(self):
        path=ROOT/'tests/fixtures/completed_mixed.png'
        frame=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        vision=DailyActivityVision(ROOT/'assets/daily_steps')
        states=vision.read_card_statuses(frame)
        self.assertIsNotNone(states)
        self.assertTrue(states[0].completed)
        self.assertIsNotNone(states[0].claim_target)
        self.assertTrue(states[3].completed)
        self.assertIsNone(states[3].claim_target)
        self.assertEqual([i for i,s in enumerate(states) if s.completed],[0,3])
        for scale in [.75,.5]:
            with self.subTest(scale=scale):
                small=vision.read_card_statuses(cv2.resize(frame,None,fx=scale,fy=scale))
                self.assertIsNotNone(small)
                self.assertEqual([i for i,s in enumerate(small) if s.completed],[0,3])

    def test_ocr_marker_cannot_be_reused_in_a_neighbor_card(self):
        from src.automation.farm_flow import Target
        frame=cv2.imdecode(np.frombuffer((ROOT/'tests/fixtures/completed_mixed.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        vision=DailyActivityVision(ROOT/'assets/daily_steps')
        with patch.object(vision,'_match',return_value=None):
            states=vision.read_card_statuses(frame,ocr=lambda pattern,roi:Target(900,990,120,90,.99,text='领取'))
        self.assertEqual([i for i,s in enumerate(states) if s.claim_target is not None],[0])

    def test_unreadable_completed_titles_still_have_physical_claim_target(self):
        frame=cv2.imdecode(np.frombuffer((ROOT/'tests/fixtures/completed_mixed.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        vision=DailyActivityVision(ROOT/'assets/daily_steps')
        with patch.object(vision.daily,'read_titles',return_value=(None,'游历','朋友圈',None,'扮演派对')):
            observed=vision._daily_observation(frame,None)
        self.assertEqual(observed.completed_slots,frozenset({0,3}))
        self.assertIn('claim_slot_0',observed.targets)
        self.assertNotIn('claim_slot_3',observed.targets)

    def test_active_descriptions_do_not_count_as_completion(self):
        from src.automation.farm_flow import Target
        frame=cv2.imdecode(np.frombuffer((ROOT/'tests/fixtures/completed_mixed.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        vision=DailyActivityVision(ROOT/'assets/daily_steps')
        states=vision.read_card_statuses(frame,ocr=lambda pattern,roi:Target(0,0,20,20,.99,text='完成任意游历事件'))
        self.assertEqual([i for i,s in enumerate(states) if s.completed],[0,3])

class FreshAdapterTests(unittest.TestCase):
    def setUp(self):
        from src.automation.daily_task import OkDailyBackend
        from src.automation.daily_activity_vision import DailyCardState
        self.card_type=DailyCardState
        self.states=[DailyCardState() for _ in range(5)]
        self.frame=np.zeros((100,200,3),np.uint8)
        self.titles=('竞技','游历','朋友圈','副本','扮演派对')
        self.task=SimpleNamespace(enabled=True,paused=False,exit_is_set=lambda:False,
            executor=SimpleNamespace(paused=False,interaction=SimpleNamespace(clickable=lambda:True)),
            next_frame=lambda:self.frame,_last_titles=self.titles,_last_frame=None,_event=Mock(),click=Mock(),
            _vision=SimpleNamespace(is_daily=lambda f:True,read_titles=lambda f,reader:self.titles,refresh_target=Mock(return_value=(20,20))),
            _activity_vision=SimpleNamespace(read_card_statuses=lambda f,ocr:tuple(self.states)),_main_vision=Mock())
        self.backend=OkDailyBackend(self.task)
        stub=patch('src.automation.daily_task.verify_game_target')
        stub.start(); self.addCleanup(stub.stop)
    def test_fresh_completed_status_blocks_a_stale_refresh(self):
        self.states[0]=self.card_type(True)
        self.assertIs(self.backend.refresh(0),False)
        self.task._vision.refresh_target.assert_not_called()
        self.task.click.assert_not_called()
    def test_already_claimed_never_clicks(self):
        self.states[3]=self.card_type(True)
        self.assertIs(self.backend.claim_slot(3),False)
        self.task.click.assert_not_called()
    def test_completed_state_disappearing_prevents_claim(self):
        with self.assertRaises(DailyError): self.backend.claim_slot(0)
        self.task.click.assert_not_called()
    def test_claim_target_outside_frame_is_rejected(self):
        from src.automation.farm_flow import Target
        self.states[0]=self.card_type(True,Target(199,90,20,20,.99))
        with self.assertRaises(DailyError): self.backend.claim_slot(0)
        self.task.click.assert_not_called()
    def test_observation_keeps_completed_state_when_title_missing(self):
        from src.automation.farm_flow import Target
        self.titles=(None,)+self.titles[1:]
        self.states[0]=self.card_type(True,Target(20,20,30,30,.99))
        self.states[3]=self.card_type(True)
        observed=self.backend.observe()
        self.assertEqual(observed.completed_slots,frozenset({0,3}))
        self.assertEqual(observed.claimable_slots,frozenset({0}))
        self.assertIsNone(observed.titles[0])
    def test_other_completed_slot_disappears_before_refresh(self):
        self.states[0]=self.card_type(True); self.states[3]=self.card_type(True)
        self.backend.observe()
        self.states[0]=self.card_type(); self.states[3]=self.card_type()
        self.assertIs(self.backend.refresh(1),False)
        self.task.click.assert_not_called()
    def test_card_identity_change_prevents_claim(self):
        from src.automation.farm_flow import Target
        self.states[0]=self.card_type(True,Target(20,20,30,30,.99))
        self.backend.observe()
        self.titles=('探索',)+self.titles[1:]
        with self.assertRaises(DailyError): self.backend.claim_slot(0)
        self.task.click.assert_not_called()
    def test_other_completed_slot_disappears_before_claim(self):
        from src.automation.farm_flow import Target
        self.states[0]=self.card_type(True,Target(20,20,30,30,.99)); self.states[3]=self.card_type(True)
        self.backend.observe()
        self.states[3]=self.card_type()
        with self.assertRaises(DailyError): self.backend.claim_slot(0)
        self.task.click.assert_not_called()

if __name__=='__main__': unittest.main(verbosity=2)
