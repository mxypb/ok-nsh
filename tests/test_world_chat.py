"""No game input or clipboard access: test native task methods with fakes."""
from contextlib import contextmanager
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
from ok.task.exceptions import CaptureException, CaptureBusyException

from src.world_chat.world_chat_flow import ChatError, ChatSettings, ChatStopped, WorldChatFlow
from src.world_chat.world_chat_task import WorldChatTask, ChatView

class Backend:
    def __init__(self, verify_time=.1):
        self.time=0.; self.verify_time=verify_time; self.closed=False
        self.events=[]; self.submissions=[]; self.on_status=None
    def prepare_chat(self): self.events.append('prepare')
    def require_world(self):
        self.events.append('monitor')
        if self.closed: raise ChatStopped('closed')
    monitor_world = require_world
    def paste_verified(self, text):
        self.require_world(); self.events.append(('paste',text))
    def submit_once(self):
        self.require_world(); self.events.append('send'); self.submissions.append(self.time)
    def verify_submission(self): self.time+=self.verify_time; self.events.append('verified')
    def now(self): return self.time
    def wait(self, seconds): self.time+=seconds
    def sent_status(self, count):
        self.events.append(('count',count))
        if self.on_status: self.on_status(count)

class FlowTests(unittest.TestCase):
    def test_finite_count_and_user_interval_unchanged(self):
        b=Backend(); flow=WorldChatFlow(b,ChatSettings(' 大家好 ',interval=1.,count=3))
        self.assertEqual(flow.run(),3)
        self.assertEqual(b.submissions,[0.,1.,2.])
        self.assertEqual(b.events.count(('paste','大家好')),3)
        self.assertEqual(b.events.count('send'),3)
    def test_single_send_has_only_backend_preflight_guards(self):
        b=Backend(); WorldChatFlow(b,ChatSettings('测试')).run()
        self.assertEqual(b.events.count('monitor'),2)
    def test_slow_confirmation_does_not_add_a_second_whole_interval(self):
        b=Backend(verify_time=2.)
        WorldChatFlow(b,ChatSettings('测试',interval=1.,count=2)).run()
        self.assertEqual(b.submissions,[0.,2.])
    def test_leave_during_interval_prevents_next_message(self):
        b=Backend(); b.on_status=lambda count:setattr(b,'closed',True)
        with self.assertRaises(ChatStopped): WorldChatFlow(b,ChatSettings('测试',count=2)).run()
        self.assertEqual(b.events.count('send'),1)
    def test_continuous_mode_still_stops_on_leave(self):
        b=Backend(); b.on_status=lambda count:setattr(b,'closed',count==3)
        with self.assertRaises(ChatStopped):
            WorldChatFlow(b,ChatSettings('测试',interval=.2,continuous=True)).run()
        self.assertEqual(b.events.count('send'),3)
    def test_uncertain_send_is_not_retried_or_counted(self):
        b=Backend(); b.verify_submission=Mock(side_effect=ChatError('uncertain'))
        flow=WorldChatFlow(b,ChatSettings('测试',count=3))
        with self.assertRaises(ChatError): flow.run()
        self.assertEqual(b.events.count('send'),1)
        self.assertEqual(flow.sent,0)

class NativeGuardTests(unittest.TestCase):
    def setUp(self):
        self.open_frame=np.ones((100,200,3),np.uint8)
        self.task=SimpleNamespace(
            enabled=True, paused=False, exit_is_set=lambda:False, _stop_reason=None,
            executor=SimpleNamespace(paused=False,check_enabled=Mock(),interaction=SimpleNamespace(clickable=lambda:True,send_key_up=Mock())),
            _verify_target=Mock(), next_frame=Mock(return_value=self.open_frame), _last_frame=None,
            _region=Mock(return_value='input_box'),click=Mock(),_event=Mock(),wait=Mock(),_chord=Mock(),now=lambda:0.,
            _detect=Mock(side_effect=lambda f,**k:ChatView(bool(f[0,0,0]),bool(f[0,0,0]),False,'send')))
        for name in ['_check_active','_frame','require_world','monitor_world','_click_control']:
            setattr(self.task,name,MethodType(getattr(WorldChatTask,name),self.task))

    def test_input_click_uses_one_new_verified_frame(self):
        @contextmanager
        def interrupt(task):
            raise RuntimeError('after input click')
            yield
        with patch('src.world_chat.world_chat_task.preserved_clipboard',interrupt):
            with self.assertRaisesRegex(RuntimeError,'after input click'):
                WorldChatTask.paste_verified(self.task,'测试')
        self.task.next_frame.assert_called_once()
        self.task.click.assert_called_once_with('input_box',down_time=.08)
        self.assertIs(self.task._region.call_args.args[1],self.task._last_frame)

    def test_changed_world_page_stops_before_input_click(self):
        self.task.next_frame.return_value=np.zeros_like(self.open_frame)
        with self.assertRaises(ChatStopped): WorldChatTask.paste_verified(self.task,'测试')
        self.task.click.assert_not_called()

    def test_focus_lost_or_paused_during_capture_stops_before_input(self):
        for reason in ['focus','pause']:
            with self.subTest(reason=reason):
                self.task.executor.paused=False
                self.task.executor.interaction.clickable=lambda:True
                def capture():
                    if reason=='focus': self.task.executor.interaction.clickable=lambda:False
                    else: self.task.executor.paused=True
                    return self.open_frame
                self.task.next_frame.side_effect=capture
                with self.assertRaises(ChatStopped): WorldChatTask.paste_verified(self.task,'测试')
                self.task.click.assert_not_called()

    def test_send_requires_fresh_nonempty_input_and_visible_button(self):
        for view in [ChatView(True,True,True,'send'),ChatView(True,True,False,None),ChatView(False,False,False,None)]:
            with self.subTest(view=view):
                self.task._detect.side_effect=None; self.task._detect.return_value=view
                with self.assertRaises((ChatError,ChatStopped)): WorldChatTask.submit_once(self.task)
                self.task.click.assert_not_called()

    def test_monitor_omits_input_and_send_but_still_takes_new_frame(self):
        self.task.monitor_world()
        self.task.next_frame.assert_called_once()
        self.task._detect.assert_called_once_with(self.task._last_frame,input_state=False,send_target=False)

    def test_clipboard_readback_mismatch_never_submits(self):
        @contextmanager
        def clipboard(task): yield {'owned_sequence':0}
        with patch('src.world_chat.world_chat_task.preserved_clipboard',clipboard), \
             patch('src.world_chat.world_chat_task.set_clipboard_text',return_value=1), \
             patch('src.world_chat.world_chat_task.replace_owned_text',return_value=2), \
             patch('src.world_chat.world_chat_task.read_clipboard',return_value=('错误文字',3)):
            with self.assertRaises(ChatError): WorldChatTask.paste_verified(self.task,'测试')
        self.assertEqual(self.task.click.call_count,1)  # Input focus only, never send.
        self.assertNotIn('send_click',[call.args[0] for call in self.task._event.call_args_list])

    def test_ctrl_release_survives_key_failure(self):
        self.task.send_key_down=Mock()
        self.task.send_key=Mock(side_effect=RuntimeError('input'))
        self.task._release_ctrl=Mock()
        with self.assertRaises(RuntimeError): WorldChatTask._chord(self.task,'v')
        self.task._release_ctrl.assert_called_once()
        self.task.executor.interaction.send_key_up.assert_called_once_with('v')

    def test_native_capture_busy_recovers_without_clicking_or_reopening_chat(self):
        self.task.next_frame.side_effect=[CaptureBusyException('busy'),self.open_frame]
        self.assertTrue(self.task.require_world().world)
        self.assertEqual(self.task.next_frame.call_count,2)
        self.task.click.assert_not_called()
        self.task.wait.assert_called_once_with(.15)

    def test_permanent_capture_error_stops_after_three_reads(self):
        self.task.next_frame.side_effect=CaptureException('broken')
        with self.assertRaises(ChatStopped):self.task.require_world()
        self.assertEqual(self.task.next_frame.call_count,3)
        self.task.click.assert_not_called()

    def test_capture_recovery_after_send_retries_confirmation_reads_only(self):
        self.task.next_frame.side_effect=[self.open_frame,CaptureException('read'),self.open_frame]
        self.task._detect.side_effect=[ChatView(True,True,False,'send'),ChatView(True,True,True,'send')]
        WorldChatTask.submit_once(self.task)
        WorldChatTask.verify_submission(self.task)
        self.task.click.assert_called_once_with('send',down_time=.08)
        self.assertEqual(self.task.next_frame.call_count,3)

    def test_unreadable_confirmation_never_replays_actual_send_method(self):
        self.task.next_frame.side_effect=[self.open_frame]+[CaptureException('read') for _ in range(3)]
        self.task.prepare_chat=Mock();self.task.paste_verified=Mock();self.task.sent_status=Mock()
        self.task.submit_once=MethodType(WorldChatTask.submit_once,self.task)
        self.task.verify_submission=MethodType(WorldChatTask.verify_submission,self.task)
        flow=WorldChatFlow(self.task,ChatSettings('测试'))
        with self.assertRaises(ChatStopped):flow.run()
        self.task.click.assert_called_once_with('send',down_time=.08)
        self.assertEqual(flow.sent,0)

    def test_failed_ctrl_release_retains_pending_cleanup(self):
        import threading
        controller=SimpleNamespace(release=Mock(side_effect=[OSError('release'),OSError('release'),None]))
        self.task.executor.interaction._key_controller=lambda key:(controller,key)
        self.task._ctrl_lock=threading.Lock();self.task._ctrl_down=True
        with self.assertRaises(OSError):WorldChatTask._release_ctrl(self.task)
        self.assertTrue(self.task._ctrl_down)
        WorldChatTask._release_ctrl(self.task)
        self.assertFalse(self.task._ctrl_down)
        self.assertEqual(controller.release.call_count,3)

    def test_input_backend_change_stops_before_another_capture(self):
        self.task._run_interaction=self.task.executor.interaction
        self.task.executor.interaction=SimpleNamespace(clickable=lambda:True,send_key_up=Mock())
        with self.assertRaises(ChatStopped):self.task.require_world()
        self.task.next_frame.assert_not_called();self.task.click.assert_not_called()

    def test_ctrl_release_keeps_the_backend_that_pressed_it(self):
        import threading
        original=SimpleNamespace(send_key_up=Mock())
        self.task._ctrl_interaction=original
        self.task._ctrl_lock=threading.Lock();self.task._ctrl_down=True
        self.task.executor.interaction.send_key_up.reset_mock()
        WorldChatTask._release_ctrl(self.task)
        original.send_key_up.assert_called_once_with('ctrl')
        self.task.executor.interaction.send_key_up.assert_not_called()

    def test_mouse_cleanup_uses_original_backend_on_mid_click_failure(self):
        original=self.task.executor.interaction;original.mouse_up=Mock()
        replacement=SimpleNamespace(clickable=lambda:True,mouse_up=Mock())
        def click(*args,**kwargs):
            self.task.executor.interaction=replacement
            raise OSError('after mouse down')
        self.task.click.side_effect=click
        with self.assertRaises(OSError):self.task._click_control('send',down_time=.08)
        self.task.click.assert_called_once()
        original.mouse_up.assert_called_once_with(key='left')
        replacement.mouse_up.assert_not_called()

    def test_successful_click_still_stops_if_backend_changed_mid_call(self):
        original=self.task.executor.interaction;original.mouse_up=Mock()
        replacement=SimpleNamespace(clickable=lambda:True,mouse_up=Mock())
        self.task.click.side_effect=lambda *a,**k:setattr(self.task.executor,'interaction',replacement)
        with self.assertRaises(ChatStopped):self.task._click_control('send',down_time=.08)
        original.mouse_up.assert_called_once_with(key='left')
        replacement.mouse_up.assert_not_called()

class BackendCompatibilityTests(unittest.TestCase):
    def task(self,interaction):
        return SimpleNamespace(config={'发言文字':'测试'},paused=False,executor=SimpleNamespace(
            interaction=interaction,paused=False,feature_set=SimpleNamespace(process_data=Mock())),
            _verify_target=Mock(),activate_target=Mock(return_value=True),info_set=Mock(),
            _event=Mock(),_evidence=Mock(),_release_ctrl=Mock())

    def test_inherited_native_clipboard_backends_are_accepted(self):
        for name in ['PynputInteraction','PyDirectInteraction']:
            with self.subTest(name=name):
                base=type(name,(),{'clickable':lambda self:True})
                task=self.task(type('Derived',(base,),{})())
                flow=Mock();flow.run.return_value=0
                with patch('src.world_chat.world_chat_task.Path.mkdir'), \
                     patch('src.world_chat.clipboard_bridge.on_ui'), \
                     patch('src.world_chat.world_chat_task.WorldChatFlow',return_value=flow):
                    self.assertTrue(WorldChatTask.run(task))
                flow.run.assert_called_once()

    def test_incompatible_clipboard_backend_stops_before_flow(self):
        task=self.task(type('PostMessageInteraction',(),{})())
        with patch('src.world_chat.world_chat_task.Path.mkdir'), \
             patch('src.world_chat.world_chat_task.WorldChatFlow') as flow:
            self.assertFalse(WorldChatTask.run(task))
        flow.assert_not_called()

if __name__=='__main__': unittest.main(verbosity=2)
