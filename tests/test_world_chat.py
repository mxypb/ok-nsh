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
        self.task.config = {'粘贴后复制核对': True}
        @contextmanager
        def clipboard(task): yield {'owned_sequence': 0, 'owned_texts': set()}
        with patch('src.world_chat.world_chat_task.preserved_clipboard', clipboard), \
             patch('src.world_chat.world_chat_task.set_clipboard_text', return_value=1) as set_clip, \
             patch('src.world_chat.world_chat_task.read_clipboard', return_value=('错误文字', 3)):
            with self.assertRaises(ChatError): WorldChatTask.paste_verified(self.task, '测试')
        self.assertEqual(set_clip.call_count, 3)
        for call in set_clip.call_args_list:
            self.assertEqual(call.args[1], '测试')
        for call in self.task.click.call_args_list:
            self.assertEqual(call.args[0], 'input_box')  # Input focus only, never send.
        self.assertNotIn('send_click', [call.args[0] for call in self.task._event.call_args_list])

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


class ClipboardConflictResilienceTests(unittest.TestCase):
    def _make_task(self, config=None):
        frame = np.ones((100, 200, 3), np.uint8)
        clock = [0.0]

        def advance(seconds):
            clock[0] += seconds

        task = SimpleNamespace(
            config=config if config is not None else {'发言文字': '招人测试', '粘贴后复制核对': False},
            enabled=True, paused=False, exit_is_set=lambda: False, _stop_reason=None,
            executor=SimpleNamespace(
                paused=False, check_enabled=Mock(),
                interaction=SimpleNamespace(clickable=lambda: True, send_key_up=Mock()),
            ),
            _verify_target=Mock(), next_frame=Mock(return_value=frame), _last_frame=None,
            _region=Mock(return_value='input_box'), click=Mock(), _event=Mock(),
            wait=Mock(side_effect=advance), _chord=Mock(), now=lambda: clock[0],
            _detect=Mock(return_value=ChatView(True, True, False, 'send')),
        )
        for name in ['_check_active', '_frame', 'require_world', '_click_control']:
            setattr(task, name, MethodType(getattr(WorldChatTask, name), task))
        return task

    def test_default_config_disables_copy_verify_and_removes_sentinel_writer(self):
        from ok import BaseTask
        from src.world_chat import clipboard_bridge as cb

        def fake_base_init(self_task, *args, **kwargs):
            self_task.default_config = {}
            self_task.config_description = {}
            self_task.config_type = {}

        with patch.object(BaseTask, '__init__', fake_base_init):
            task = WorldChatTask()
        self.assertFalse(task.default_config['粘贴后复制核对'])
        self.assertFalse(hasattr(cb, 'replace_owned_text'))
        source = (Path(__file__).resolve().parents[1] / 'src' / 'world_chat' / 'world_chat_task.py').read_text(encoding='utf-8')
        self.assertNotIn('ok-script-clipboard-check-', source)

    def test_paste_verified_skips_copy_probe_by_default(self):
        task = self._make_task({'发言文字': '招人测试'})

        @contextmanager
        def fake_preserved(t):
            yield {'owned_sequence': None, 'owned_texts': set()}

        with patch('src.world_chat.world_chat_task.preserved_clipboard', fake_preserved), \
             patch('src.world_chat.world_chat_task.set_clipboard_text', return_value=1) as set_clip, \
             patch('src.world_chat.world_chat_task.read_clipboard') as read_clip:
            WorldChatTask.paste_verified(task, '招人测试')

        set_clip.assert_called_once_with(task, '招人测试')
        read_clip.assert_not_called()
        self.assertNotIn(unittest.mock.call('c'), task._chord.call_args_list)
        self.assertIn('paste_verified', [c.args[0] for c in task._event.call_args_list])

    def test_empty_input_rewrites_clipboard_and_retries_up_to_three_times(self):
        task = self._make_task({'发言文字': '招人测试', '粘贴后复制核对': False})
        paste_calls = [0]

        def fake_set_clip(t, text):
            paste_calls[0] += 1
            return paste_calls[0]

        # First 2 paste attempts leave input empty; 3rd attempt populates input.
        def fake_detect(frame, **kwargs):
            return ChatView(True, True, paste_calls[0] < 3, 'send')

        task._detect.side_effect = fake_detect

        @contextmanager
        def fake_preserved(t):
            yield {'owned_sequence': None, 'owned_texts': set()}

        with patch('src.world_chat.world_chat_task.preserved_clipboard', fake_preserved), \
             patch('src.world_chat.world_chat_task.set_clipboard_text', side_effect=fake_set_clip) as set_clip:
            WorldChatTask.paste_verified(task, '招人测试')

        self.assertEqual(set_clip.call_count, 3)
        for call in set_clip.call_args_list:
            self.assertEqual(call.args[1], '招人测试')
        events = [c.args[0] for c in task._event.call_args_list]
        self.assertEqual(events.count('paste_retry'), 2)
        self.assertIn('paste_verified', events)

    def test_empty_input_fails_after_three_paste_attempts(self):
        task = self._make_task({'发言文字': '招人测试', '粘贴后复制核对': False})
        task._detect.return_value = ChatView(True, True, True, 'send')

        @contextmanager
        def fake_preserved(t):
            yield {'owned_sequence': None, 'owned_texts': set()}

        with patch('src.world_chat.world_chat_task.preserved_clipboard', fake_preserved), \
             patch('src.world_chat.world_chat_task.set_clipboard_text', return_value=1) as set_clip:
            with self.assertRaisesRegex(ChatError, '输入框仍为空'):
                WorldChatTask.paste_verified(task, '招人测试')

        self.assertEqual(set_clip.call_count, 3)
        self.assertNotIn('send_click', [c.args[0] for c in task._event.call_args_list])

    def test_manual_copy_verify_overwrites_legacy_sentinel_without_writing_sentinel(self):
        task = self._make_task({'发言文字': '招人测试', '粘贴后复制核对': True})
        written_texts = []

        def fake_set_clip(t, text):
            written_texts.append(text)
            return len(written_texts)

        # First paste attempt reads back a stale legacy sentinel from the game input;
        # second paste attempt overwrites it cleanly and reads back '招人测试'.
        def fake_read(t):
            if len(written_texts) == 1:
                return 'ok-script-clipboard-check-legacy123', 10
            return '招人测试', 11

        @contextmanager
        def fake_preserved(t):
            yield {'owned_sequence': None, 'owned_texts': set()}

        with patch('src.world_chat.world_chat_task.preserved_clipboard', fake_preserved), \
             patch('src.world_chat.world_chat_task.set_clipboard_text', side_effect=fake_set_clip), \
             patch('src.world_chat.world_chat_task.read_clipboard', side_effect=fake_read):
            WorldChatTask.paste_verified(task, '招人测试')

        self.assertEqual(written_texts, ['招人测试', '招人测试'])
        self.assertTrue(all('ok-script-clipboard-check-' not in item for item in written_texts))
        self.assertIn('paste_verified', [c.args[0] for c in task._event.call_args_list])

    def test_manual_copy_verify_retries_on_transient_clipboard_oserror_and_succeeds(self):
        task = self._make_task({'发言文字': '招人测试', '粘贴后复制核对': True})
        read_results = [OSError('OpenClipboard busy'), ('招人测试', 2)]

        def fake_read(t):
            result = read_results.pop(0)
            if isinstance(result, Exception):
                raise result
            return result

        @contextmanager
        def fake_preserved(t):
            yield {'owned_sequence': None, 'owned_texts': set()}

        with patch('src.world_chat.world_chat_task.preserved_clipboard', fake_preserved), \
             patch('src.world_chat.world_chat_task.set_clipboard_text', return_value=1), \
             patch('src.world_chat.world_chat_task.read_clipboard', side_effect=fake_read):
            WorldChatTask.paste_verified(task, '招人测试')

        self.assertGreaterEqual(task._chord.call_args_list.count(unittest.mock.call('c')), 2)
        self.assertIn('paste_verified', [c.args[0] for c in task._event.call_args_list])

    def test_preserved_clipboard_restores_residual_sentinel_even_if_sequence_changed(self):
        from src.world_chat import clipboard_bridge as cb

        class FakeMime:
            def __init__(self, text=''):
                self._text = text
                self.data_map = {'text/plain': text.encode('utf-8')} if text else {}
            def formats(self):
                return list(self.data_map.keys())
            def data(self, name):
                return self.data_map[name]
            def setData(self, name, val):
                self.data_map[name] = val
            def hasImage(self):
                return False
            def hasUrls(self):
                return False

        class FakeClipboard:
            def __init__(self):
                self.saved_source = FakeMime('原有内容')
                self._text = '原有内容'
                self.restored = None
            def mimeData(self):
                return self.saved_source
            def text(self):
                return self._text
            def setMimeData(self, mime):
                self.restored = mime

        clip = FakeClipboard()
        fake_qapp = SimpleNamespace(clipboard=lambda: clip)
        fake_qt_core = SimpleNamespace(QMimeData=FakeMime)
        fake_qt_widgets = SimpleNamespace(QApplication=fake_qapp)
        seq_counter = [10]
        fake_win32 = SimpleNamespace(GetClipboardSequenceNumber=lambda: seq_counter[0])

        with patch.object(cb, 'on_ui', side_effect=lambda t, fn: fn()), \
             patch.dict(sys.modules, {
                 'win32clipboard': fake_win32,
                 'PySide6.QtCore': fake_qt_core,
                 'PySide6.QtWidgets': fake_qt_widgets,
             }):
            with cb.preserved_clipboard(None) as state:
                state['owned_sequence'] = 10
                clip._text = 'ok-script-clipboard-check-deadbeef'
                seq_counter[0] = 42  # Sequence changed by monitor, but sentinel still stuck!

        self.assertIsNotNone(clip.restored)
        self.assertEqual(clip.restored.data_map.get('text/plain'), '原有内容'.encode('utf-8'))
        for fmt in cb._CLIPBOARD_SUPPRESS_FORMATS:
            self.assertEqual(clip.restored.data_map.get(fmt), cb._DWORD_ZERO)


class WorldChatSmartRecoveryTests(unittest.TestCase):
    def _make_run_task(self, *, count=3, continuous=False, interval=0.5, smart_recovery=None):
        interaction = type('PynputInteraction', (), {'clickable': lambda self: True, 'send_key_up': Mock()})()
        clock = [0.0]

        def advance(seconds):
            clock[0] += seconds

        task = SimpleNamespace(
            name='世界频道自动发言',
            config={'发言文字': '组队招人', '发送间隔（秒）': interval, '持续发送': continuous, '发送次数': count, '粘贴后复制核对': False},
            enabled=True, paused=False, exit_is_set=lambda: False,
            executor=SimpleNamespace(
                interaction=interaction, paused=False, check_enabled=Mock(),
                feature_set=SimpleNamespace(process_data=Mock()),
            ),
            _verify_target=Mock(), activate_target=Mock(return_value=True),
            info_set=Mock(), _event=Mock(), _evidence=Mock(), _release_ctrl=Mock(),
            notification=Mock(), disable=Mock(),
            now=lambda: clock[0], wait=Mock(side_effect=advance),
            next_frame=Mock(return_value=np.ones((100, 200, 3), np.uint8)),
            click=Mock(), send_key=Mock(),
            _detect=Mock(return_value=ChatView(True, True, False, 'send')),
            _is_main=Mock(return_value=False),
            _find=Mock(return_value=None),
            smart_recovery=smart_recovery,
            _custom_smart_recovery=smart_recovery is not None,
        )
        return task

    def test_popup_obstruction_triggers_ai_recovery_and_resumes_remaining_count(self):
        from src.recovery import InterruptionKind, RecoveryOutcome

        captured_expected = []
        recovery_mgr = Mock()
        recovery_mgr.reset_intervention_count = Mock()

        def fake_recover_obstruction(**kwargs):
            captured_expected.append(kwargs['expected_state'])
            return RecoveryOutcome(
                recovered=True,
                kind=InterruptionKind.GAME_OBSTRUCTION,
                tier='L2_ai',
                reason='已关闭活动弹窗并回到主界面',
            )

        recovery_mgr.recover_obstruction.side_effect = fake_recover_obstruction
        task = self._make_run_task(count=3, smart_recovery=recovery_mgr)

        # Simulated backend hooks for WorldChatFlow:
        # Round 1 sends 1 message, then popup obscures chat before message 2.
        # Round 2 re-prepares world chat and sends remaining 2 messages (total = 3).
        prepared = [0]
        pasted = []
        submitted = [0]

        def prepare_chat():
            prepared[0] += 1

        def paste_verified(text):
            if submitted[0] == 1 and prepared[0] == 1:
                raise ChatStopped('已离开世界聊天发送界面，停止发言')
            pasted.append(text)

        def submit_once():
            submitted[0] += 1

        def verify_submission():
            task._submission_pending = False
            task._last_submitted_at = task.now()

        task.prepare_chat = prepare_chat
        task.paste_verified = paste_verified
        task.submit_once = submit_once
        task.verify_submission = verify_submission
        task.require_world = Mock()
        task.monitor_world = Mock()
        task.sent_status = MethodType(WorldChatTask.sent_status, task)

        with patch('src.world_chat.world_chat_task.Path.mkdir'), \
             patch('src.world_chat.clipboard_bridge.on_ui'):
            self.assertTrue(WorldChatTask.run(task))

        recovery_mgr.recover_obstruction.assert_called_once()
        self.assertIn('严禁点击发送按钮', captured_expected[0])
        self.assertEqual(prepared[0], 2)
        self.assertEqual(pasted, ['组队招人', '组队招人', '组队招人'])
        self.assertEqual(submitted[0], 3)
        sent_counts = [c.args[1] for c in task.info_set.call_args_list if c.args[0] == '已发送次数']
        self.assertEqual(sent_counts, [0, 1, 2, 3])
        # Notifications: 1 AI self-heal + 1 completion (3/3)
        self.assertEqual(task.notification.call_count, 2)
        self.assertIn('AI 自愈恢复', task.notification.call_args_list[0].args[0])
        self.assertIn('1/3', task.notification.call_args_list[0].args[0])
        self.assertIn('3/3', task.notification.call_args_list[1].args[0])

    def test_paste_failure_triggers_ai_recovery_without_precheck_short_circuit(self):
        from src.recovery import InterruptionKind, RecoveryOutcome

        verify_results = []
        recovery_mgr = Mock()
        recovery_mgr.reset_intervention_count = Mock()

        def fake_recover_obstruction(**kwargs):
            verify_fn = kwargs['verify_resumable']
            frame = np.ones((100, 200, 3), np.uint8)
            # Pre-check (call 0) must return False for paste failure so AI inspects frame.
            verify_results.append(verify_fn(frame))
            # Post-action check (call 1) returns True when full world chat is verified.
            verify_results.append(verify_fn(frame))
            return RecoveryOutcome(
                recovered=True,
                kind=InterruptionKind.GAME_OBSTRUCTION,
                tier='L2_ai',
                reason='关闭遮挡输入框的小弹窗',
            )

        recovery_mgr.recover_obstruction.side_effect = fake_recover_obstruction
        task = self._make_run_task(count=1, smart_recovery=recovery_mgr)

        attempts = [0]

        def paste_verified(text):
            attempts[0] += 1
            if attempts[0] == 1:
                raise ChatError('输入框仍为空，未点击发送')

        task.prepare_chat = Mock()
        task.paste_verified = paste_verified
        task.submit_once = Mock()
        task.verify_submission = Mock()
        task.require_world = Mock()
        task.monitor_world = Mock()
        task.sent_status = MethodType(WorldChatTask.sent_status, task)

        with patch('src.world_chat.world_chat_task.Path.mkdir'), \
             patch('src.world_chat.clipboard_bridge.on_ui'):
            self.assertTrue(WorldChatTask.run(task))

        self.assertEqual(verify_results, [False, True])
        self.assertEqual(attempts[0], 2)
        task.submit_once.assert_called_once()

    def test_ai_hard_guardrails_block_send_button_click_and_chat_enter_key(self):
        frame = np.ones((100, 200, 3), np.uint8)
        send_box = SimpleNamespace(x=150, y=70, width=30, height=20)
        task = self._make_run_task()
        task._last_frame = frame
        task._find = Mock(return_value=send_box)
        task._detect = Mock(return_value=ChatView(True, True, False, send_box))

        # Clicking inside send button area (165, 80) => nx=0.825, ny=0.80 must be blocked.
        with self.assertRaisesRegex(RuntimeError, '禁止 AI 点击聊天发送按钮'):
            WorldChatTask._ai_execute_click(task, 0.825, 0.80)
        task.click.assert_not_called()

        # Clicking a popup close button far away (20, 20) => nx=0.10, ny=0.20 is allowed.
        WorldChatTask._ai_execute_click(task, 0.10, 0.20)
        task.click.assert_called_once_with(20, 20)

        # Pressing Enter while chat panel is open must be blocked.
        with self.assertRaisesRegex(RuntimeError, '禁止 AI 按回车键'):
            WorldChatTask._ai_execute_key(task, 'enter')
        task.send_key.assert_not_called()

        # Pressing Esc to close popup is allowed.
        WorldChatTask._ai_execute_key(task, 'esc')
        task.send_key.assert_called_once_with('esc', down_time=.10)

    def test_manual_stop_and_pause_never_trigger_ai_recovery(self):
        from ok.task.exceptions import TaskDisabledException

        for mode in ('disabled', 'paused'):
            with self.subTest(mode=mode):
                recovery_mgr = Mock()
                recovery_mgr.reset_intervention_count = Mock()
                task = self._make_run_task(count=2, smart_recovery=recovery_mgr)
                if mode == 'paused':
                    task.paused = True
                flow = Mock()
                flow.sent = 0
                flow.run.side_effect = (
                    TaskDisabledException() if mode == 'disabled' else ChatStopped('任务已停止或暂停')
                )
                with patch('src.world_chat.world_chat_task.Path.mkdir'), \
                     patch('src.world_chat.clipboard_bridge.on_ui'), \
                     patch('src.world_chat.world_chat_task.WorldChatFlow', return_value=flow):
                    self.assertFalse(WorldChatTask.run(task))
                recovery_mgr.recover_obstruction.assert_not_called()
                recovery_mgr.recover_focus.assert_not_called()

    def test_uncertain_submission_never_triggers_ai_or_retries(self):
        recovery_mgr = Mock()
        recovery_mgr.reset_intervention_count = Mock()
        task = self._make_run_task(count=2, smart_recovery=recovery_mgr)
        task.prepare_chat = Mock()
        task.paste_verified = Mock()
        task.require_world = Mock(return_value=ChatView(True, True, False, 'send'))
        task.monitor_world = Mock()
        task._check_active = Mock(return_value=False)
        task._click_control = Mock()
        task.submit_once = MethodType(WorldChatTask.submit_once, task)
        task.verify_submission = Mock(side_effect=ChatError('点击后输入框未清空；发送结果不确定，停止且不重试'))

        with patch('src.world_chat.world_chat_task.Path.mkdir'), \
             patch('src.world_chat.clipboard_bridge.on_ui'):
            self.assertFalse(WorldChatTask.run(task))

        recovery_mgr.recover_obstruction.assert_not_called()
        recovery_mgr.recover_focus.assert_not_called()
        task._click_control.assert_called_once_with('send', down_time=.08)

    def test_focus_loss_recovers_via_l1_without_ai_notification(self):
        from src.recovery import InterruptionKind, RecoveryOutcome

        recovery_mgr = Mock()
        recovery_mgr.reset_intervention_count = Mock()
        focused = [False]

        def fake_recover_focus(**kwargs):
            focused[0] = True
            return RecoveryOutcome(
                recovered=True,
                kind=InterruptionKind.SYSTEM_FOCUS_LOSS,
                tier='L1_refocus',
                reason='非人工失焦已自动切回游戏窗口',
            )

        recovery_mgr.recover_focus.side_effect = fake_recover_focus
        task = self._make_run_task(count=1, smart_recovery=recovery_mgr)
        task.executor.interaction = type('PynputInteraction', (), {'clickable': lambda self: focused[0]})()
        task._run_interaction = task.executor.interaction
        task._check_active = MethodType(WorldChatTask._check_active, task)

        recovered = task._check_active()
        self.assertTrue(recovered)
        recovery_mgr.recover_focus.assert_called_once()
        recovery_mgr.recover_obstruction.assert_not_called()
        task.notification.assert_not_called()

    def test_verify_world_chat_resumable_uses_detect_and_is_main(self):
        task = self._make_run_task()
        frame = np.ones((100, 200, 3), np.uint8)

        task._detect.return_value = ChatView(False, False, False, None)
        task._is_main.return_value = False
        self.assertFalse(WorldChatTask._verify_world_chat_resumable(task, frame))

        task._is_main.return_value = True
        self.assertTrue(WorldChatTask._verify_world_chat_resumable(task, frame))

        task._is_main.return_value = False
        task._detect.return_value = ChatView(True, False, False, None)
        self.assertTrue(WorldChatTask._verify_world_chat_resumable(task, frame))
        self.assertFalse(WorldChatTask._verify_world_chat_resumable(task, frame, require_full_world=True))

        task._detect.return_value = ChatView(True, True, False, 'send')
        self.assertTrue(WorldChatTask._verify_world_chat_resumable(task, frame, require_full_world=True))

    def test_manual_focus_switch_marks_manual_stop_without_ai(self):
        from src.recovery import InterruptionKind, RecoveryOutcome

        recovery_mgr = Mock()
        recovery_mgr.reset_intervention_count = Mock()
        recovery_mgr.recover_focus.return_value = RecoveryOutcome(
            recovered=False,
            kind=InterruptionKind.MANUAL_FOCUS_SWITCH,
            tier='L0_manual_switch',
            reason='检测到人工主动切窗，且未启用自动切回',
            manual=True,
        )
        task = self._make_run_task(count=2, smart_recovery=recovery_mgr)
        task.executor.interaction = type('PynputInteraction', (), {'clickable': lambda self: False})()
        task.prepare_chat = Mock(side_effect=lambda: WorldChatTask._check_active(task))
        task.paste_verified = Mock()
        task.submit_once = Mock()
        task.verify_submission = Mock()
        task.require_world = Mock()
        task.monitor_world = Mock()

        with patch('src.world_chat.world_chat_task.Path.mkdir'), \
             patch('src.world_chat.clipboard_bridge.on_ui'):
            self.assertFalse(WorldChatTask.run(task))

        recovery_mgr.recover_focus.assert_called_once()
        recovery_mgr.recover_obstruction.assert_not_called()
        task.notification.assert_called_once()
        kwargs = task.notification.call_args.kwargs
        self.assertFalse(kwargs['error'])
        self.assertIn('params', kwargs)

    def test_continuous_mode_preserves_total_sent_across_ai_recovery(self):
        from ok.task.exceptions import TaskDisabledException
        from src.recovery import InterruptionKind, RecoveryOutcome

        recovery_mgr = Mock()
        recovery_mgr.reset_intervention_count = Mock()
        recovery_mgr.recover_obstruction.return_value = RecoveryOutcome(
            recovered=True,
            kind=InterruptionKind.GAME_OBSTRUCTION,
            tier='L2_ai',
            reason='关闭弹窗恢复聊天',
        )
        task = self._make_run_task(continuous=True, smart_recovery=recovery_mgr)
        submitted = [0]
        prepared = [0]

        def prepare_chat():
            prepared[0] += 1

        def paste_verified(text):
            if submitted[0] == 2 and prepared[0] == 1:
                raise ChatStopped('已离开世界聊天发送界面，停止发言')
            if submitted[0] == 3:
                raise TaskDisabledException()

        def submit_once():
            submitted[0] += 1

        task.prepare_chat = prepare_chat
        task.paste_verified = paste_verified
        task.submit_once = submit_once
        task.verify_submission = Mock()
        task.require_world = Mock()
        task.monitor_world = Mock()
        task.sent_status = MethodType(WorldChatTask.sent_status, task)

        with patch('src.world_chat.world_chat_task.Path.mkdir'), \
             patch('src.world_chat.clipboard_bridge.on_ui'):
            self.assertFalse(WorldChatTask.run(task))

        sent_counts = [c.args[1] for c in task.info_set.call_args_list if c.args[0] == '已发送次数']
        self.assertEqual(sent_counts, [0, 1, 2, 3])
        self.assertEqual(recovery_mgr.recover_obstruction.call_count, 1)
        # Final manual stop notification preserves total sent = 3
        self.assertIn('已发送 3 条', task.notification.call_args_list[-1].args[0])


class PrivateMessageAlertTests(unittest.TestCase):
    @staticmethod
    def _world_tab_box(width: int, height: int):
        scale_x = width / 2560.0
        scale_y = height / 1440.0
        return SimpleNamespace(
            x=round(130 * scale_x),
            y=round(130 * scale_y),
            width=round(207 * scale_x),
            height=round(66 * scale_y),
        )

    def _make_chat_frame(
        self,
        width: int,
        height: int,
        *,
        with_badge: bool = False,
        badge_bgr=(62, 84, 137),
        bg_bgr=(112, 86, 62),
    ):
        # Cool dark-blue chat navigation backdrop matching real 16:9 ok-nsh UI (R - B <= -5).
        frame = np.empty((height, width, 3), dtype=np.uint8)
        frame[:, :] = bg_bgr
        if with_badge:
            tab = self._world_tab_box(width, height)
            x1 = max(0, tab.x - round(tab.width * 0.24))
            x2 = min(width, max(x1 + 1, tab.x - round(tab.width * 0.01)))
            y1 = max(0, tab.y + round(tab.height * 0.08))
            y2 = min(height, tab.y + round(tab.height * 0.92))
            roi_w = x2 - x1
            roi_h = y2 - y1
            cx = x1 + roi_w // 2
            cy = y1 + roi_h // 2
            rx = max(3, round(roi_w * 0.36))
            ry = max(3, round(roi_h * 0.34))
            yy, xx = np.ogrid[:height, :width]
            circle = ((xx - cx) / float(rx)) ** 2 + ((yy - cy) / float(ry)) ** 2 <= 1.0
            frame[circle] = badge_bgr
        return frame

    def _make_task(self, *, width: int = 2560, height: int = 1440, config=None, clock=None):
        tab = self._world_tab_box(width, height)
        clock_ref = clock if clock is not None else [100.0]
        task = SimpleNamespace(
            name='世界频道自动发言',
            config=dict(config) if config is not None else {
                '私聊未读提醒': True,
                '未读重复提醒间隔（分钟）': 60.0,
            },
            enabled=True,
            paused=False,
            exit_is_set=lambda: False,
            _stop_reason=None,
            executor=SimpleNamespace(
                paused=False,
                check_enabled=Mock(),
                interaction=SimpleNamespace(clickable=lambda: True, send_key_up=Mock()),
            ),
            _verify_target=Mock(),
            next_frame=Mock(),
            _last_frame=None,
            _region=Mock(side_effect=lambda name, frame: tab if name == 'box_world_tab' else 'input_box'),
            click=Mock(),
            _event=Mock(),
            wait=Mock(),
            now=lambda: clock_ref[0],
            _detect=Mock(return_value=ChatView(True, True, False, 'send')),
            notification=Mock(),
        )
        for name in (
            '_check_active',
            '_frame',
            'require_world',
            'monitor_world',
            '_reset_private_message_alert_state',
            '_detect_private_message_badge',
            '_check_private_message_alert',
        ):
            setattr(task, name, MethodType(getattr(WorldChatTask, name), task))
        return task, clock_ref

    def test_default_config_and_validate_config_for_pm_alert(self):
        from ok import BaseTask

        def fake_base_init(self_task, *args, **kwargs):
            self_task.default_config = {}
            self_task.config_description = {}
            self_task.config_type = {}

        with patch.object(BaseTask, '__init__', fake_base_init):
            task = WorldChatTask()

        self.assertTrue(task.default_config['私聊未读提醒'])
        self.assertEqual(task.default_config['未读重复提醒间隔（分钟）'], 60.0)
        self.assertEqual(task.config_type['未读重复提醒间隔（分钟）'], {'min': 1, 'max': 1440})
        self.assertIsNone(task.validate_config('未读重复提醒间隔（分钟）', 1))
        self.assertIsNone(task.validate_config('未读重复提醒间隔（分钟）', 60.0))
        self.assertIsNone(task.validate_config('未读重复提醒间隔（分钟）', 1440))
        for invalid in (0, -10, 1441, True, False, '60', float('nan'), float('inf')):
            with self.subTest(invalid=invalid):
                self.assertIsInstance(task.validate_config('未读重复提醒间隔（分钟）', invalid), str)

    def test_badge_detection_scales_across_16_9_resolutions_with_zero_cool_false_positives(self):
        for width, height in ((2560, 1440), (1920, 1080), (1280, 720)):
            with self.subTest(resolution=f'{width}x{height}'):
                task, _ = self._make_task(width=width, height=height)
                cool_frame = self._make_chat_frame(width, height, with_badge=False)
                warm_frame = self._make_chat_frame(width, height, with_badge=True)
                bright_orange_frame = self._make_chat_frame(
                    width, height, with_badge=True, badge_bgr=(40, 115, 235)
                )
                self.assertFalse(task._detect_private_message_badge(cool_frame))
                self.assertTrue(task._detect_private_message_badge(warm_frame))
                self.assertTrue(task._detect_private_message_badge(bright_orange_frame))

    def test_badge_detection_handles_missing_anchor_and_invalid_frames_safely(self):
        task, _ = self._make_task()
        valid_frame = self._make_chat_frame(1920, 1080, with_badge=True)

        for bad_frame in (None, 'not-a-frame', np.zeros((10, 10), np.uint8), np.zeros((0, 10, 3), np.uint8)):
            with self.subTest(bad_frame=type(bad_frame).__name__):
                self.assertFalse(task._detect_private_message_badge(bad_frame))

        for bad_region in (
            Mock(return_value=None),
            Mock(return_value='input_box'),
            Mock(return_value=SimpleNamespace(x=10, y=10, width=0, height=20)),
            Mock(side_effect=KeyError('missing box_world_tab')),
        ):
            with self.subTest(bad_region=bad_region):
                task._region = bad_region
                self.assertFalse(task._detect_private_message_badge(valid_frame))

    def test_single_frame_flicker_does_not_alert_and_two_consecutive_frames_alert_immediately(self):
        task, clock = self._make_task(width=1920, height=1080)
        cool = self._make_chat_frame(1920, 1080, with_badge=False)
        warm = self._make_chat_frame(1920, 1080, with_badge=True)

        with patch('src.world_chat.world_chat_task.notify_task_event') as notify_mock:
            # Single warm frame -> cool frame -> single warm frame: must NOT alert.
            self.assertFalse(task._check_private_message_alert(warm))
            clock[0] += 0.2
            self.assertFalse(task._check_private_message_alert(cool))
            clock[0] += 0.2
            self.assertFalse(task._check_private_message_alert(warm))
            notify_mock.assert_not_called()

            # Second consecutive warm frame: immediately alerts with status and frame.
            clock[0] += 0.2
            self.assertTrue(task._check_private_message_alert(warm))
            notify_mock.assert_called_once()
            kwargs = notify_mock.call_args.kwargs
            self.assertEqual(kwargs['status'], '有人私聊询问')
            self.assertIs(kwargs['frame'], warm)
            self.assertFalse(kwargs['error'])
            self.assertFalse(kwargs['manual_stop'])

    def test_repeat_alert_suppressed_within_one_hour_and_fires_after_one_hour(self):
        task, clock = self._make_task(width=2560, height=1440)
        cool = self._make_chat_frame(2560, 1440, with_badge=False)
        warm = self._make_chat_frame(2560, 1440, with_badge=True)

        with patch('src.world_chat.world_chat_task.notify_task_event') as notify_mock:
            self.assertFalse(task._check_private_message_alert(warm))
            self.assertTrue(task._check_private_message_alert(warm))
            self.assertEqual(notify_mock.call_count, 1)

            # Still within 1 hour (3599s elapsed) -> suppressed.
            clock[0] += 1800.0
            self.assertFalse(task._check_private_message_alert(warm))
            # Single-frame miss flicker does NOT reset active alert or trigger early repeat.
            clock[0] += 1.0
            self.assertFalse(task._check_private_message_alert(cool))
            clock[0] += 1798.0
            self.assertFalse(task._check_private_message_alert(warm))
            self.assertEqual(notify_mock.call_count, 1)

            # Full 1 hour (3600s) elapsed since first alert -> repeat alert fires.
            clock[0] += 1.0
            self.assertTrue(task._check_private_message_alert(warm))
            self.assertEqual(notify_mock.call_count, 2)
            self.assertEqual(notify_mock.call_args.kwargs['status'], '有人私聊询问')
            self.assertIs(notify_mock.call_args.kwargs['frame'], warm)

            # Immediately after repeat alert -> suppressed again.
            clock[0] += 10.0
            self.assertFalse(task._check_private_message_alert(warm))
            self.assertEqual(notify_mock.call_count, 2)

    def test_badge_cleared_for_two_frames_resets_and_retriggers_immediately(self):
        task, clock = self._make_task(width=1280, height=720)
        cool = self._make_chat_frame(1280, 720, with_badge=False)
        warm = self._make_chat_frame(1280, 720, with_badge=True)

        with patch('src.world_chat.world_chat_task.notify_task_event') as notify_mock:
            # First alert confirmed on 2 consecutive frames.
            self.assertFalse(task._check_private_message_alert(warm))
            self.assertTrue(task._check_private_message_alert(warm))
            self.assertEqual(notify_mock.call_count, 1)

            # 1 miss frame is not enough to reset.
            clock[0] += 5.0
            self.assertFalse(task._check_private_message_alert(cool))
            self.assertTrue(task._pm_badge_active)

            # 2nd consecutive miss frame clears and resets state immediately.
            clock[0] += 5.0
            self.assertFalse(task._check_private_message_alert(cool))
            self.assertFalse(task._pm_badge_active)
            self.assertIsNone(task._pm_last_notified_at)

            # New badge appears well within 1 hour -> 2 consecutive frames trigger immediately.
            clock[0] += 10.0
            self.assertFalse(task._check_private_message_alert(warm))
            clock[0] += 0.2
            self.assertTrue(task._check_private_message_alert(warm))
            self.assertEqual(notify_mock.call_count, 2)

    def test_disabled_switch_never_alerts(self):
        task, clock = self._make_task(
            width=1920,
            height=1080,
            config={'私聊未读提醒': False, '未读重复提醒间隔（分钟）': 60.0},
        )
        warm = self._make_chat_frame(1920, 1080, with_badge=True)

        with patch('src.world_chat.world_chat_task.notify_task_event') as notify_mock:
            for _ in range(5):
                self.assertFalse(task._check_private_message_alert(warm))
                clock[0] += 1.0
            notify_mock.assert_not_called()

    def test_notification_exception_never_interrupts_world_chat_monitor_or_send(self):
        task, clock = self._make_task(width=1920, height=1080)
        warm = self._make_chat_frame(1920, 1080, with_badge=True)
        task.next_frame.return_value = warm
        task.prepare_chat = Mock()
        task.paste_verified = Mock(side_effect=lambda text: task.require_world(send_target=False))
        task.submit_once = Mock(side_effect=lambda: task.require_world())
        task.verify_submission = Mock()
        task.sent_status = Mock()
        task.wait = Mock(side_effect=lambda sec: clock.__setitem__(0, clock[0] + sec))

        with patch('src.world_chat.world_chat_task.notify_task_event', side_effect=RuntimeError('notify boom')) as notify_mock:
            flow = WorldChatFlow(task, ChatSettings('招人测试', interval=0.3, count=2))
            sent = flow.run()

        self.assertEqual(sent, 2)
        self.assertEqual(task.submit_once.call_count, 2)
        self.assertGreaterEqual(notify_mock.call_count, 1)


if __name__=='__main__': unittest.main(verbosity=2)
