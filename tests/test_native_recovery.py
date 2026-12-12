"""Native screenshot/input fault injection; no OS input or game is required."""
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
from ok.task.exceptions import CaptureException, CaptureBusyException, TaskDisabledException, FinishedException
from src.automation import native_safety as daily_safety
from src.automation.farm_flow import FarmError, FarmInterrupted, RecoveryExhausted, Observation, Target
from src.automation.task_adapter import NshmFarmTask, OkFarmBackend
from src.automation.daily_task import OkDailyBackend, OkDailyActivityBackend

from src.world_chat import native_safety as chat_safety

class NativeCaptureTests(unittest.TestCase):
    def test_transient_native_failures_retry_only_reads(self):
        for safety in [daily_safety,chat_safety]:
            for failure in [CaptureException('frame'),CaptureBusyException('busy'),OSError('read'),None]:
                with self.subTest(module=safety.__name__,failure=failure):
                    good=np.zeros((100,200,3),np.uint8)
                    task=SimpleNamespace(next_frame=Mock(side_effect=[failure,good]) if isinstance(failure,Exception)
                        else Mock(side_effect=[None,good]))
                    wait=Mock(); report=Mock()
                    result=safety.read_native_frame(task,lambda:None,wait,report)
                    self.assertTrue(np.array_equal(result,good))
                    self.assertEqual(task.next_frame.call_count,2)
                    wait.assert_called_once_with(.15);report.assert_called_once()

    def test_continuous_failures_are_bounded(self):
        for safety in [daily_safety,chat_safety]:
            with self.subTest(module=safety.__name__):
                task=SimpleNamespace(next_frame=Mock(side_effect=CaptureException('broken')))
                with self.assertRaises(safety.FrameUnavailable):
                    safety.read_native_frame(task,lambda:None,Mock(),Mock())
                self.assertEqual(task.next_frame.call_count,3)

    def test_stop_and_finished_exceptions_never_retry(self):
        for safety in [daily_safety,chat_safety]:
            for error in [TaskDisabledException(),FinishedException()]:
                task=SimpleNamespace(next_frame=Mock(side_effect=error))
                wait=Mock()
                with self.assertRaises(type(error)):
                    safety.read_native_frame(task,lambda:None,wait,Mock())
                task.next_frame.assert_called_once();wait.assert_not_called()

    def test_cancel_during_recovery_prevents_next_capture(self):
        for safety in [daily_safety,chat_safety]:
            active=[True]
            def check():
                if not active[0]:raise TaskDisabledException()
            task=SimpleNamespace(next_frame=Mock(return_value=None))
            with self.assertRaises(TaskDisabledException):
                safety.read_native_frame(task,check,lambda seconds:active.__setitem__(0,False),Mock())
            task.next_frame.assert_called_once()

    def test_bgra_and_strides_keep_color_coordinates_and_own_valid_array(self):
        for safety in [daily_safety,chat_safety]:
            source=np.random.default_rng(3).integers(0,256,(90,160,4),dtype=np.uint8)[::2,::2]
            task=SimpleNamespace(next_frame=Mock(return_value=source))
            output=safety.read_native_frame(task,lambda:None,Mock(),Mock())
            self.assertEqual(output.shape,(45,80,3))
            self.assertTrue(np.array_equal(output,source[:,:,:3]))
            self.assertTrue(output.flags.c_contiguous)

    def test_invalid_frame_formats_never_reach_recognition(self):
        for safety in [daily_safety,chat_safety]:
            for frame in [np.empty((0,2,3),np.uint8),np.zeros((5,5),np.uint8),np.zeros((5,5,3),float)]:
                with self.subTest(module=safety.__name__,shape=frame.shape):
                    with self.assertRaises(safety.FrameUnavailable):safety.normalize_frame(frame)

class CleanupTests(unittest.TestCase):
    def test_pynput_child_releases_even_when_focus_gated_native_key_up_cannot(self):
        controller=SimpleNamespace(release=Mock())
        interaction=SimpleNamespace(_key_controller=Mock(return_value=(controller,'parsed')),
            clickable=lambda:False,send_key_up=Mock())
        daily_safety.release_key(interaction,'w')
        controller.release.assert_called_once_with('parsed')
        interaction.send_key_up.assert_not_called()

    def test_pydirect_subclass_uses_its_native_backend(self):
        base=type('PyDirectInteraction',(),{})
        interaction=type('Derived', (base,), {})()
        direct=SimpleNamespace(keyUp=Mock())
        with patch.dict(sys.modules,{'pydirectinput':direct}):daily_safety.release_key(interaction,'w')
        direct.keyUp.assert_called_once_with('w')

    def test_failed_release_keeps_pending_flag_for_final_cleanup(self):
        release=Mock(side_effect=[OSError('release'),OSError('release'),None])
        task=SimpleNamespace(_held=True,_held_key='w',_event=Mock(),
            executor=SimpleNamespace(interaction=SimpleNamespace(send_key_up=release)))
        with self.assertRaises(OSError):NshmFarmTask._release_w(task)
        self.assertTrue(task._held)
        NshmFarmTask._release_w(task)
        self.assertFalse(task._held);self.assertEqual(release.call_count,3)

    def test_transient_key_up_failure_only_retries_release(self):
        release=Mock(side_effect=[OSError('release'),None])
        interaction=SimpleNamespace(send_key_up=release,send_key_down=Mock())
        daily_safety.release_key(interaction,'w')
        self.assertEqual(release.call_count,2)
        interaction.send_key_down.assert_not_called()

    def test_held_key_release_uses_original_backend_after_settings_change(self):
        original=SimpleNamespace(send_key_up=Mock())
        replacement=SimpleNamespace(send_key_up=Mock())
        task=SimpleNamespace(_held=True,_held_key='w',_held_interaction=original,_event=Mock(),
            executor=SimpleNamespace(interaction=replacement))
        NshmFarmTask._release_w(task)
        original.send_key_up.assert_called_once_with('w')
        replacement.send_key_up.assert_not_called()
        self.assertFalse(task._held)

class FarmRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.focus=[True]
        self.interaction=SimpleNamespace(clickable=lambda:self.focus[0],send_key_up=Mock(),mouse_up=Mock())
        self.task=SimpleNamespace(enabled=True,paused=False,exit_is_set=lambda:False,config={'OCR Fallback':False},
            executor=SimpleNamespace(paused=False,interaction=self.interaction,check_enabled=Mock()),
            _held=False,_held_key='w',_health_probe_pending=False,_last_state=None,
            _last_frame=np.zeros((100,200,3),np.uint8),_event=Mock(),_save_frame=Mock(),
            info={},info_set=Mock(),click=Mock(),send_key=Mock(),send_key_down=Mock(),
            next_frame=Mock(return_value=np.zeros((100,200,3),np.uint8)),
            _vision=SimpleNamespace(observe=Mock(return_value=Observation(frozenset({'main'}),{})),last_scores={}))
        self.task._release_w=MethodType(NshmFarmTask._release_w,self.task)
        self.backend=OkFarmBackend(self.task)
        self.backend.recovery.wait=Mock()
        guard=patch('src.automation.task_adapter.verify_game_target');guard.start();self.addCleanup(guard.stop)

    def test_farm_native_capture_errors_enter_existing_single_retry_budget(self):
        self.task.next_frame.side_effect=[CaptureException('read'),np.zeros((100,200,4),np.uint8)]
        result=self.backend.observe()
        self.assertEqual(result.signals,frozenset({'main'}))
        self.assertEqual(self.task.next_frame.call_count,2)
        self.assertEqual(self.task._last_frame.shape[2],3)

    def test_farm_permanent_capture_failure_is_four_attempts_not_nested(self):
        self.task.next_frame.side_effect=CaptureException('read')
        with self.assertRaises(RecoveryExhausted):self.backend.observe()
        self.assertEqual(self.task.next_frame.call_count,4)
        self.task._vision.observe.assert_not_called()

    def test_input_backend_change_during_hold_stops_and_keeps_cleanup_pending(self):
        self.task._held=True
        self.task._held_interaction=self.interaction
        self.task.executor.interaction=SimpleNamespace(clickable=lambda:True,send_key_up=Mock())
        with self.assertRaises(FarmError):self.backend._check_input()
        self.task._release_w()
        self.interaction.send_key_up.assert_called_once_with('w')

    def click_setup(self):
        target=Target(10,10,10,10)
        obs=Observation(frozenset({'ready'}),{'ready':target})
        self.task._last_observation=obs
        self.backend._observe_once=Mock(return_value=obs)
        return target,obs

    def test_capture_failure_before_click_recovers_then_uses_fresh_target_once(self):
        target,obs=self.click_setup()
        self.backend._observe_once.side_effect=[FarmInterrupted('capture','read'),obs]
        self.backend.click(target)
        self.task.click.assert_called_once_with(15,15)
        self.assertEqual(self.backend._observe_once.call_count,2)

    def test_error_after_click_attempt_never_replays_click(self):
        target,_=self.click_setup();self.task.click.side_effect=OSError('receipt failed')
        with self.assertRaises(FarmError) as caught:self.backend.click(target)
        self.assertEqual(caught.exception.state,'input_uncertain')
        self.task.click.assert_called_once();self.backend.recovery.wait.assert_not_called()
        self.interaction.mouse_up.assert_called_once_with(key='left')

    def test_focus_loss_after_click_never_replays_click(self):
        target,_=self.click_setup()
        self.task.click.side_effect=lambda *args:self.focus.__setitem__(0,False)
        with self.assertRaises(FarmError) as caught:self.backend.click(target)
        self.assertEqual(caught.exception.state,'input_uncertain')
        self.task.click.assert_called_once();self.backend.recovery.wait.assert_not_called()

    def test_uncertain_escape_is_not_replayed_and_key_is_released(self):
        self.task.send_key.side_effect=OSError('after key down')
        with self.assertRaises(FarmError) as caught:self.backend.press('esc')
        self.assertEqual(caught.exception.state,'input_uncertain')
        self.task.send_key.assert_called_once();self.interaction.send_key_up.assert_called_once_with('esc')
        self.backend.recovery.wait.assert_not_called()

    def test_tap_failure_releases_tab_and_w_and_stops_tapping(self):
        import threading
        self.task._held=True
        self.task.send_key.side_effect=RuntimeError('tap')
        stop=threading.Event();errors=[]
        self.backend._target_tap_loop(float('inf'),stop,errors)
        self.task.send_key.assert_called_once()
        self.assertEqual([c.args[0] for c in self.interaction.send_key_up.call_args_list],['tab','w'])
        self.assertTrue(stop.is_set());self.assertEqual(len(errors),1)
        self.assertFalse(self.task._held)

    def test_tab_cleanup_uses_original_backend_if_input_changes_mid_call(self):
        import threading
        original=self.interaction
        replacement=SimpleNamespace(clickable=lambda:True,send_key_up=Mock())
        self.task._held=True;self.task._held_interaction=original
        def send(*args,**kwargs):
            self.task.executor.interaction=replacement
            raise OSError('after Tab down')
        self.task.send_key.side_effect=send
        errors=[]
        self.backend._target_tap_loop(float('inf'),threading.Event(),errors)
        self.assertEqual([c.args[0] for c in original.send_key_up.call_args_list],['tab','w'])
        replacement.send_key_up.assert_not_called()
        self.assertEqual(errors[0].state,'input_uncertain')

    def test_os_error_after_tab_attempt_cannot_restart_whole_search(self):
        self.backend._observe_once=Mock(return_value=Observation(frozenset({'instance'}),{}))
        self.task.send_key.side_effect=OSError('after Tab key-down')
        with self.assertRaises(FarmError) as caught:self.backend.lock_target(2)
        self.assertEqual(caught.exception.state,'input_uncertain')
        self.task.send_key.assert_called_once_with('tab',down_time=.12)
        self.task.send_key_down.assert_called_once_with('w')
        self.backend.recovery.wait.assert_not_called()
        self.assertFalse(self.task._held)

    def test_pydirect_mouse_down_failure_is_released_once_without_retry(self):
        target,_=self.click_setup()
        direct=SimpleNamespace(mouseUp=Mock())
        interaction=type('PyDirectInteraction',(),{})()
        interaction.clickable=lambda:True
        interaction.mouse_down=Mock(side_effect=OSError('after down'))
        self.task.executor.interaction=interaction
        with patch.dict(sys.modules,{'pydirectinput':direct}):
            with self.assertRaises(FarmError) as caught:self.backend.click(target)
        self.assertEqual(caught.exception.state,'input_uncertain')
        interaction.mouse_down.assert_called_once();direct.mouseUp.assert_called_once_with(button='left')
        self.backend.recovery.wait.assert_not_called()

    def test_known_main_during_search_does_not_start_w_or_tab(self):
        self.backend._instance_context=True
        main=Observation(frozenset({'main'}),{})
        self.backend._observe_once=Mock(return_value=main)
        self.assertIs(self.backend.lock_target(1),main)
        self.task.send_key_down.assert_not_called();self.task.send_key.assert_not_called()

    def test_single_capture_drop_during_search_retries_inline_without_recovery_abort(self):
        locked = Observation(frozenset({'instance'}), {}, boss_health=81.6)
        self.backend._observe_once = Mock(side_effect=[
            Observation(frozenset({'instance'}), {}),
            FarmInterrupted('capture', 'transient drop'),
            locked,
        ])
        self.backend._recovery_wait = Mock()
        worker = SimpleNamespace(start=Mock(), join=Mock())
        timer = SimpleNamespace(start=Mock(), cancel=Mock(), join=Mock())
        with patch('src.automation.task_adapter.threading.Thread', return_value=worker), \
                patch('src.automation.task_adapter.threading.Timer', return_value=timer):
            self.assertIs(self.backend.lock_target(5), locked)
        self.backend.recovery.wait.assert_not_called()
        self.task.send_key_down.assert_called_once_with('w')

    def test_leaving_instance_during_search_releases_w_and_stops_worker(self):
        main=Observation(frozenset({'main'}),{})
        self.backend._observe_once=Mock(side_effect=[Observation(frozenset({'instance'}),{}),main,main])
        self.backend._recovery_wait=Mock()
        worker=SimpleNamespace(start=Mock(),join=Mock())
        timer=SimpleNamespace(start=Mock(),cancel=Mock(),join=Mock())
        with patch('src.automation.task_adapter.threading.Thread',return_value=worker), \
             patch('src.automation.task_adapter.threading.Timer',return_value=timer):
            self.assertIs(self.backend.lock_target(1),main)
        self.task.send_key_down.assert_called_once_with('w')
        self.interaction.send_key_up.assert_called_once_with('w')
        self.assertFalse(self.task._held);self.assertFalse(self.backend._target_searching)
        worker.join.assert_called_once()

    def test_single_misclassified_page_can_recover_with_inputs_released(self):
        locked=Observation(frozenset({'instance'}),{},75.)
        def observe():
            frame=next(frames)
            if frame is locked:self.assertFalse(self.task._held)
            return frame
        frames=iter([Observation(frozenset({'instance'}),{}),Observation(frozenset({'main'}),{}),locked])
        self.backend._observe_once=Mock(side_effect=observe)
        self.backend._recovery_wait=Mock()
        worker=SimpleNamespace(start=Mock(),join=Mock())
        timer=SimpleNamespace(start=Mock(),cancel=Mock(),join=Mock())
        with patch('src.automation.task_adapter.threading.Thread',return_value=worker), \
             patch('src.automation.task_adapter.threading.Timer',return_value=timer):
            self.assertIs(self.backend.lock_target(1),locked)
        self.task.send_key_down.assert_called_once_with('w')
        self.interaction.send_key_up.assert_called_once_with('w')

    def test_confirmed_instance_without_health_resumes_only_after_new_frame(self):
        instance=Observation(frozenset({'instance'}),{})
        locked=Observation(instance.signals,{},75.)
        self.backend._observe_once=Mock(side_effect=[instance,Observation(frozenset({'main'}),{}),instance,locked])
        self.backend._recovery_wait=Mock()
        worker=SimpleNamespace(start=Mock(),join=Mock())
        timer=SimpleNamespace(start=Mock(),cancel=Mock(),join=Mock())
        with patch('src.automation.task_adapter.threading.Thread',return_value=worker), \
             patch('src.automation.task_adapter.threading.Timer',return_value=timer):
            self.assertIs(self.backend.lock_target(1),locked)
        self.assertEqual(self.task.send_key_down.call_count,2)
        self.assertEqual(self.interaction.send_key_up.call_count,2)
        self.assertFalse(self.task._held)

    def test_capture_interruption_during_page_check_keeps_confirmation_pending(self):
        instance=Observation(frozenset({'instance'}),{})
        main=Observation(frozenset({'main'}),{})
        locked=Observation(instance.signals,{},70.)
        self.backend._observe_once=Mock(side_effect=[instance,main,FarmInterrupted('capture','read'),main,locked])
        self.backend._recovery_wait=Mock()
        worker=SimpleNamespace(start=Mock(),join=Mock())
        timer=SimpleNamespace(start=Mock(),cancel=Mock(),join=Mock())
        with patch('src.automation.task_adapter.threading.Thread',return_value=worker), \
             patch('src.automation.task_adapter.threading.Timer',return_value=timer):
            self.assertIs(self.backend.lock_target(1),locked)
        self.task.send_key_down.assert_called_once_with('w')
        self.assertFalse(self.task._held)

    def test_unknown_after_page_change_is_bounded_even_without_search_timeout(self):
        clock=[0.]
        main=Observation(frozenset({'main'}),{})
        def observe():
            if self.backend._observe_once.call_count==1:return main
            clock[0]=16.
            return Observation(frozenset(),{})
        self.backend._instance_context=True
        self.backend._observe_once=Mock(side_effect=observe)
        with patch('src.automation.task_adapter.time.monotonic',side_effect=lambda:clock[0]):
            with self.assertRaises(FarmError):self.backend.lock_target(None)
        self.task.send_key_down.assert_not_called()

class DailyCaptureRecoveryTests(unittest.TestCase):
    def test_capture_retry_has_no_input_and_preserves_guard(self):
        task=SimpleNamespace(next_frame=Mock(side_effect=[CaptureBusyException('busy'),np.zeros((100,200,4),np.uint8)]),
            _event=Mock(),_last_frame=None)
        backend=OkDailyBackend(task)
        with patch.object(backend,'_check_input'),patch.object(backend,'sleep'):
            self.assertEqual(backend._capture().shape,(100,200,3))
        self.assertEqual(task.next_frame.call_count,2)

    def test_daily_key_release_is_not_focus_gated(self):
        controller=SimpleNamespace(release=Mock())
        interaction=SimpleNamespace(_key_controller=lambda key:(controller,key))
        task=SimpleNamespace(executor=SimpleNamespace(interaction=interaction),_event=Mock(),send_key_down=Mock())
        backend=OkDailyActivityBackend(task)
        with patch.object(backend,'_check_input'),patch.object(backend,'sleep',side_effect=FarmError('stop','paused')):
            with self.assertRaises(FarmError):backend.press_key('f1')
        controller.release.assert_called_once_with('f1')

if __name__=='__main__':unittest.main(verbosity=2)
