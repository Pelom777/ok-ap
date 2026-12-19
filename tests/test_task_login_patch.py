import inspect
import threading
import unittest
from contextlib import ExitStack, chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from ok import FinishedException, TaskDisabledException, TriggerTask, WaitFailedException, og
from ok.core import start_controller
from ok.feature.FeatureSet import FeatureSet
from ok.task.TaskExecutor import TaskExecutor

from cloud.route import SuperQueueTask as CloudSuperQueueTask
from cloud.window_route import SuperQueueTask as WindowSuperQueueTask
from src.config import config
from src.core.base_game_task import BaseGameTask
from src.core.user_data import QUEUE_PLANS_FILE
from src.data.page import page_claim_popup, page_home, page_login, page_main, page_small_month_card
from src.patches import startup_patches, task_login_patch
from src.super_queue.model import Member, Plan, Schedule
from src.super_queue.store import save_plan, select_plan
from src.tasks.daily.daily_feature import DailyFeature
from src.tasks.onetime.claim_daily_task import ClaimDailyTask
from src.tasks.onetime.commission_daily_task import CommissionDailyTask
from src.tasks.onetime.daily_task import DailyTask
from src.tasks.onetime.home_daily_task import HomeDailyTask
from src.tasks.onetime.home_hatch_task import HomeHatchTask
from src.tasks.onetime.home_inventory_task import HomeInventoryTask, HomeProductionTask
from src.tasks.onetime.home_order_task import HomeOrderTask
from src.tasks.onetime.super_queue_task import SuperQueueTask
from src.tasks.test.test_interaction_task import TestInteractionTask
from src.tasks.test.test_screenshot_task import TestScreenshotTask
from src.tasks.test.test_teleport_task import TestTeleportTask
from src.tasks.test.test_treasure_band_task import TestTreasureBandTask
from src.tasks.test.test_ui_navigate_task import TestUINavigateTask
from src.tasks.trigger.auto_combat_task import AutoCombatTask
from src.tasks.trigger.auto_minigame_task import AutoMinigameTask
from src.tasks.trigger.auto_pickup_task import AutoPickupTask
from src.tasks.trigger.auto_sprint_task import AutoSprintTask
from src.tasks.trigger.skip_dialog_task import SkipDialogTask
from src.tasks.trigger.star_link_assist_task import StarLinkAssistTask


class _CustomOnetimeTask(BaseGameTask):
    def __init__(self, executor, app):
        super().__init__(executor, app)
        self.name = "自定义一次性任务"
        self.ran = 0
        self.logged_in_when_ran = []

    def run(self):
        self.ran += 1
        self.logged_in_when_ran.append(self._logged_in)


class _DummyTriggerTask(BaseGameTask, TriggerTask):
    def __init__(self, executor, app):
        super().__init__(executor, app)
        self.name = "触发任务"
        self.ran = 0

    def run(self):
        self.ran += 1
        self.executor.exit_event.set()
        return False


def _make_executor(*, onetime_tasks=(), trigger_tasks=(), paused=False):
    executor = object.__new__(TaskExecutor)
    executor._frame = None
    executor._last_frame = None
    executor.pause_start = 0.0
    executor.pause_end_time = 0.0
    executor._last_frame_time = 0.0
    executor._snapshot_enabled = False
    executor._frame_snapshot = None
    executor.paused = paused
    executor.config = {}
    executor.scene = None
    executor.locale = "zh_CN"
    executor.text_fix = {}
    executor.ocr_po_translation = None
    executor.device_manager = Mock()
    executor.device_manager.interaction = Mock()
    executor.device_manager.interaction.should_capture.return_value = True
    executor.device_manager.capture_method = Mock()
    executor.device_manager.capture_method.connected.return_value = True
    executor.device_manager.capture_method.width = 1920
    executor.device_manager.capture_method.height = 1080
    executor.device_manager.get_preferred_device.return_value = {"device": "windows", "connected": True}
    executor.device_manager.supported_ratio = 16 / 9
    executor.feature_set = None
    executor.wait_scene_timeout = 10
    executor.exit_event = threading.Event()
    executor.debug_mode = False
    executor.debug = False
    executor.global_config = Mock()
    executor.basic_options = {"Trigger Interval": 0}
    executor.current_task = None
    executor.config_folder = "configs"
    executor.trigger_task_index = -1
    executor.trigger_tasks = list(trigger_tasks)
    executor.onetime_tasks = list(onetime_tasks)
    executor.onetime_task_queue = []
    executor.current_job = None
    executor._job_queue = []
    executor._exclusive_owner = None
    executor.thread = threading.current_thread()
    executor.lock = threading.Lock()
    executor._wake_condition = threading.Condition()
    executor._wake_version = 0
    executor._destroy_lock = threading.Lock()
    executor._destroyed = False
    executor.blur_overlay_processor = None
    return executor


class TestTaskLoginPatch(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)

        exec_cls = TaskExecutor
        ctrl_cls = start_controller.StartController
        self.stack.enter_context(patch.object(exec_cls, "_prepare_task_for_run", exec_cls._prepare_task_for_run))
        self.stack.enter_context(patch.object(exec_cls, "start", exec_cls.start))
        self.stack.enter_context(patch.object(exec_cls, "pause", exec_cls.pause))
        self.stack.enter_context(patch.object(exec_cls, "next_task", exec_cls.next_task))
        self.stack.enter_context(patch.object(ctrl_cls, "_do_start", ctrl_cls._do_start))
        self.stack.enter_context(patch.object(ctrl_cls, "start", ctrl_cls.start))
        self.stack.enter_context(
            patch.object(ctrl_cls, "_mark_task_enabled", staticmethod(ctrl_cls._mark_task_enabled))
        )
        self.stack.enter_context(patch.object(ctrl_cls, "start_device", ctrl_cls.start_device))
        self.stack.enter_context(patch.object(task_login_patch, "_PATCH_INSTALLED", False))
        self.stack.enter_context(patch.object(task_login_patch, "prevent_sleeping"))
        self.stack.enter_context(patch("ok.task.TaskExecutor.prevent_sleeping"))
        self.stack.enter_context(patch("ok.task.TaskExecutor.communicate"))
        self.mock_communicate = self.stack.enter_context(patch.object(task_login_patch, "communicate"))
        task_login_patch.install_task_login_patch()

    def _build_task(self, cls, executor=None):
        ex = executor if executor is not None else _make_executor()
        app = SimpleNamespace(tr=str)
        task = cls(ex, app)
        task.config = dict(task.default_config)
        return task

    def _wire_login_timeline(self, task, timeline):
        frames = iter(timeline)
        now = 0.0
        visible = None
        clicks = []

        def advance(timeout):
            nonlocal now
            now += timeout
            return True

        def next_frame():
            nonlocal now, visible
            now, visible = next(frames)
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            task.executor._frame = frame
            return frame

        task.check_resolution = Mock()
        task.active_time = lambda: now
        task.sleep = advance
        task.next_frame = next_frame
        task.is_loading_screen = lambda frame=None: visible == "loading"
        task._ui_page_appear_in_frame = lambda page, frame: page is visible
        task.box_of_screen = lambda *bounds: bounds
        task.click = Mock(side_effect=lambda box: clicks.append(visible) or True)
        task.back = Mock()
        return clicks

    def test_business_onetime_tasks_opt_in_and_debug_or_trigger_tasks_opt_out(self):
        opt_in = (
            HomeDailyTask,
            HomeHatchTask,
            CommissionDailyTask,
            ClaimDailyTask,
            HomeInventoryTask,
            HomeOrderTask,
            TestTeleportTask,
            _CustomOnetimeTask,
        )
        for cls in opt_in:
            with self.subTest(opt_in=cls.__name__):
                self.assertTrue(self._build_task(cls).should_ensure_main_on_start())

        opt_out = (
            SuperQueueTask,
            CloudSuperQueueTask,
            HomeProductionTask,
            TestScreenshotTask,
            TestInteractionTask,
            TestTreasureBandTask,
            TestUINavigateTask,
            AutoCombatTask,
            SkipDialogTask,
            StarLinkAssistTask,
            AutoSprintTask,
            AutoPickupTask,
            AutoMinigameTask,
        )
        for cls in opt_out:
            with self.subTest(opt_out=cls.__name__):
                self.assertFalse(self._build_task(cls).should_ensure_main_on_start())

    def test_daily_task_startup_policy(self):
        task = self._build_task(DailyTask)
        task.config = {"多账户模式": True, "家园每日": False, "委托每日": False, "每日收菜": False}
        self.assertFalse(task.should_ensure_main_on_start())

        task.config = {"多账户模式": False, "家园每日": True, "委托每日": False, "每日收菜": False}
        self.assertFalse(task.should_ensure_main_on_start())

        task.config = {"多账户模式": False, "家园每日": False, "委托每日": False, "每日收菜": False}
        self.assertTrue(task.should_ensure_main_on_start())

    def test_any_onetime_task_handles_login_month_card_and_claim_before_run(self):
        timeline = [
            (0.0, page_login),
            (2.0, "loading"),
            (45.0, page_main),
            (45.8, page_main),
            (46.0, page_small_month_card),
            (48.0, page_small_month_card),
            (50.0, None),
            (52.0, page_main),
            (53.0, page_claim_popup),
            (55.0, page_main),
            (55.8, page_main),
            (56.6, page_main),
        ]
        for cls in (
            HomeDailyTask,
            ClaimDailyTask,
            CommissionDailyTask,
            HomeInventoryTask,
            HomeOrderTask,
        ):
            with self.subTest(task=cls.__name__):
                executor = _make_executor()
                task = self._build_task(cls, executor)
                executor.onetime_tasks = [task]
                executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))
                clicks = self._wire_login_timeline(task, timeline)
                events = []

                def fake_run(t=task, ev=events):
                    ev.append(("run", t._logged_in, list(clicks)))
                    executor.exit_event.set()

                task.run = fake_run
                task._enabled = True
                executor.enqueue_onetime_task(task)
                executor.execute()

                self.assertEqual(
                    events,
                    [("run", True, [page_login, page_small_month_card, page_small_month_card, page_claim_popup])],
                )
                task.back.assert_not_called()

    def test_repeated_run_of_same_task_resets_logged_in_for_new_login(self):
        executor = _make_executor()
        executor.destroy = Mock()
        task = self._build_task(_CustomOnetimeTask, executor)
        executor.onetime_tasks = [task]
        executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))

        for run_index in range(2):
            executor.exit_event.clear()
            clicks = self._wire_login_timeline(
                task,
                [
                    (0.0, page_login),
                    (2.0, "loading"),
                    (15.0, page_main),
                    (15.5, page_small_month_card),
                    (18.0, page_claim_popup),
                    (20.0, page_main),
                    (20.8, page_main),
                    (21.6, page_main),
                ],
            )
            orig_run = _CustomOnetimeTask.run

            def run_once(orig=orig_run):
                orig(task)
                executor.exit_event.set()

            task.run = run_once
            task._enabled = True
            executor.enqueue_onetime_task(task)
            executor.execute()
            self.assertEqual(clicks, [page_login, page_small_month_card, page_claim_popup])
            self.assertEqual(task.ran, run_index + 1)

        self.assertEqual(task.logged_in_when_ran, [True, True])

    def test_daily_task_multi_account_preserves_login_page_and_resets_each_round(self):
        class _ConfigDict(dict):
            pass

        executor = _make_executor()
        task = self._build_task(DailyTask, executor)
        task._logged_in = True  # 模拟上一轮遗留状态
        task.config = _ConfigDict(
            {
                **task.default_config,
                "多账户模式": True,
                "账号列表": "13800001111\n13800002222",
                "家园每日": False,
                "委托每日": False,
                "每日收菜": False,
                "生成汇总文件": False,
            }
        )
        task.resolve_account_id = lambda username: f"acc_{username}"
        executor.onetime_tasks = [task]
        executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))

        seen_logged_in = []
        ensure_timeouts = []

        self.enterContext(patch("src.tasks.daily.account_mixin.prepare_account_switch"))

        def fake_login_flow(username):
            seen_logged_in.append((username, task._logged_in))
            return True

        def fake_ensure_main(*, time_out=90, **kwargs):
            ensure_timeouts.append(time_out)
            task._logged_in = True

        task.login_flow = fake_login_flow
        task.ensure_main = fake_ensure_main
        orig_run = task.run

        def run_then_exit():
            try:
                orig_run()
            finally:
                executor.exit_event.set()

        task.run = run_then_exit
        task._enabled = True
        executor.enqueue_onetime_task(task)
        executor.execute()

        self.assertEqual(seen_logged_in, [("13800001111", False), ("13800002222", False)])
        self.assertEqual(ensure_timeouts, [600, 600])

    def test_debug_inspection_tasks_skip_pre_run_ensure_main(self):
        for cls in (TestScreenshotTask, TestInteractionTask, TestTreasureBandTask, TestUINavigateTask):
            with self.subTest(task=cls.__name__):
                executor = _make_executor()
                task = self._build_task(cls, executor)
                task.ensure_main = Mock()
                ran = []

                def fake_run(r=ran, ex=executor):
                    r.append(True)
                    ex.exit_event.set()

                task.run = fake_run
                executor.onetime_tasks = [task]
                executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))
                task._enabled = True
                executor.enqueue_onetime_task(task)
                executor.execute()

                task.ensure_main.assert_not_called()
                self.assertEqual(ran, [True])

    def test_daily_feature_subtask_call_does_not_run_startup_ensure_main(self):
        executor = _make_executor()
        host = self._build_task(HomeDailyTask, executor)
        hatch = self._build_task(HomeHatchTask, executor)
        hatch.ensure_main = Mock()
        hatch.run = Mock(return_value="hatched")
        executor.onetime_tasks = [host, hatch]

        result = DailyFeature(host, HomeHatchTask, switch_key="自动孵化").run()
        self.assertEqual(result, "hatched")
        hatch.ensure_main.assert_not_called()
        hatch.run.assert_called_once_with()

    def test_pre_run_exception_or_stop_skips_task_run(self):
        for error in (TaskDisabledException(), WaitFailedException("login timeout")):
            with self.subTest(error=type(error).__name__):
                executor = _make_executor()
                task = self._build_task(_CustomOnetimeTask, executor)
                task.ensure_main = Mock(side_effect=error)
                task.run = Mock()
                executor.onetime_tasks = [task]
                executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))

                original_finish = executor._finish_task

                def finish_and_exit(finished_task, is_trigger):
                    original_finish(finished_task, is_trigger)
                    executor.exit_event.set()

                executor._finish_task = finish_and_exit
                task._enabled = True
                executor.enqueue_onetime_task(task)
                executor.execute()

                task.ensure_main.assert_called_once_with(time_out=90.0)
                task.run.assert_not_called()
                self.assertFalse(task.enabled)

    def _make_controller(self, ex, *, connected: bool):
        device_manager = Mock()
        device_manager.uses_child_session.return_value = False
        device_manager.get_preferred_device.return_value = {"device": "windows", "connected": connected, "nick": "game"}
        global_config = Mock()
        global_config.get_config.return_value = {"Launch with DX11": False}
        self.stack.enter_context(patch.object(og, "device_manager", device_manager))
        self.stack.enter_context(patch.object(og, "executor", ex, create=True))
        self.stack.enter_context(patch.object(og, "global_config", global_config, create=True))
        self.stack.enter_context(patch.object(start_controller, "Handler"))
        self.stack.enter_context(patch.object(start_controller, "communicate"))

        controller = start_controller.StartController({"start_timeout": 10}, ex.exit_event)
        self.stack.enter_context(patch.object(controller, "check_auto_hdr"))
        self.stack.enter_context(patch.object(controller, "check_gpu_driver_post_processing"))
        self.stack.enter_context(patch.object(controller, "_wait_until_started_window_stable", return_value=True))
        self.stack.enter_context(patch.object(controller, "_wait_until_device_ready", return_value=True))
        self.stack.enter_context(patch.object(start_controller, "is_admin", return_value=True))
        self.stack.enter_context(patch.object(start_controller, "execute", return_value=True))
        device_manager.get_exe_path.return_value = "game.exe"
        self.stack.enter_context(patch.object(ex, "_start_thread_locked"))
        return controller

    def _run_controller_start(self, *, connected: bool, task=None, executor=None):
        ex = executor if executor is not None else _make_executor(paused=True)
        controller = self._make_controller(ex, connected=connected)
        self.assertTrue(controller.do_start(task))
        return ex

    def _scheduled_queue(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        ex = _make_executor(paused=True)
        host = self._build_task(WindowSuperQueueTask, ex)
        ex.onetime_tasks = [host]
        args = {"task": "cloud.window_route.SuperQueueTask"}
        self.enterContext(patch.object(og, "ok", SimpleNamespace(args=args)))
        return self._make_controller(ex, connected=True), host, args

    def test_scheduled_queue_runs_the_selected_saved_plan_without_opening_the_tab(self):
        controller, host, _ = self._scheduled_queue()
        plan = Plan((Member("route", "demo", schedule=Schedule()),), production=False)
        save_plan("other", Plan())
        save_plan("selected", plan)
        select_plan("selected")
        controller.start(host)
        controller.handler.post.call_args.args[0]()
        self.assertEqual(host.executor.onetime_task_queue, [host])
        self.assertEqual(host.pending_plan, plan)
        select_plan("other")
        with patch.object(host, "_dispatch") as dispatch:
            host.run()
        dispatch.assert_called_once_with()
        self.assertEqual(host.snapshot.plan, plan)
        self.assertIsNone(host.pending_plan)

    def test_schedule_rejects_missing_invalid_or_inactive_plans_before_game_launch(self):
        controller, host, _ = self._scheduled_queue()
        save_plan("other", Plan())
        save_plan("disabled", Plan((Member("route", "demo", enabled=False),), production=False))
        with patch.object(controller, "start_device") as launch:
            for name in ("", "deleted", "disabled", "broken"):
                with self.subTest(name=name):
                    if name:
                        select_plan(name)
                    if name == "broken":
                        QUEUE_PLANS_FILE.write_text("{", encoding="utf-8")
                    self.mock_communicate.starting_emulator.emit.reset_mock()
                    self.assertFalse(controller.do_start(host))
                    self.mock_communicate.starting_emulator.emit.assert_called_once()
                    self.assertIsNone(host.pending_plan)
                    self.assertFalse(host.enabled)
            launch.assert_not_called()

    def test_failed_scheduled_launch_does_not_arm_legacy_or_unrequested_starts(self):
        controller, host, args = self._scheduled_queue()
        save_plan("production", Plan())
        select_plan("production")
        with patch.object(controller, "start_device", return_value=False) as launch:
            self.assertFalse(controller.do_start(host))
            self.assertIsNone(host.pending_plan)
            for target in (0, 9, "RunRouteTask", "RunPatrolTask"):
                args["task"] = target
                self.assertFalse(controller.do_start(host))
            launch.assert_called_once()

    def test_cancelled_schedule_leaves_manual_trial_in_control(self):
        controller, host, _ = self._scheduled_queue()
        save_plan("production", Plan())
        select_plan("production")
        self.assertTrue(controller.do_start(host, exit_after=True))
        self.assertTrue(host.exit_after_task)
        host.disable()
        self.assertIsNone(host.pending_plan)
        draft = Plan((Member("route", "demo"),), production=False)
        host.pending_plan = draft
        host.trial = True
        self.assertTrue(controller.do_start(host))
        self.assertFalse(host.exit_after_task)
        self.assertIs(host.pending_plan, draft)
        self.assertTrue(host.trial)

    def test_run_bar_pause_keeps_the_same_live_queue(self):
        ex = _make_executor()
        host = self._build_task(SuperQueueTask, ex)
        ex.current_task = host
        ex.onetime_tasks = [host]
        host._enabled = True
        member = Member("route", "demo")
        host._load(Plan((member,), production=False))
        run = host.queue.acquire(member.id, 10)
        ex.pause()
        self.assertTrue(ex.paused)
        ex.start()
        self.assertFalse(ex.paused)
        self.assertIs(host.queue.state.runs[member.id], run)

    def test_game_launch_cannot_drain_a_conflicting_request_into_the_queue(self):
        ex = _make_executor(paused=True)
        host = self._build_task(SuperQueueTask, ex)
        other = self._build_task(HomeInventoryTask, ex)
        ex.onetime_tasks = [host, other]
        host.pending_plan = Plan()
        self.enterContext(patch.object(og, "executor", ex))
        self.enterContext(patch.object(og, "device_manager", Mock()))
        self.enterContext(patch.object(start_controller, "Handler"))
        self.enterContext(patch.object(start_controller, "communicate"))
        controller = start_controller.StartController({}, ex.exit_event)

        def launch(**kwargs):
            controller.start(other)
            self.assertFalse(controller.is_task_pending(other))
            return True

        with (
            patch.object(controller, "start_device", side_effect=launch) as start,
            patch.object(controller, "check_auto_hdr"),
            patch.object(controller, "check_gpu_driver_post_processing"),
        ):
            self.assertTrue(controller.do_start(host))
            start.assert_called_once()
        self.assertTrue(host.enabled)
        self.assertFalse(other.enabled)
        controller._mark_task_enabled(other)
        self.assertFalse(other.enabled)
        self.assertEqual(ex.onetime_task_queue, [host])

    def test_trigger_only_start_from_launched_game_logs_in_before_trigger_runs(self):
        executor = _make_executor(paused=True)
        trigger = self._build_task(_DummyTriggerTask, executor)
        trigger._enabled = True
        executor.trigger_tasks = [trigger]
        executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))

        self._run_controller_start(connected=False, task=None, executor=executor)
        self.assertTrue(getattr(executor, "_startup_login_pending", False))
        self.assertTrue(getattr(executor, "_startup_login_launched", False))

        timeline = [
            (0.0, page_login),
            (2.0, "loading"),
            (20.0, page_small_month_card),
            (23.0, page_claim_popup),
            (25.0, page_main),
            (25.8, page_main),
            (26.6, page_main),
        ]
        helper_cls = task_login_patch._StartupLoginHelper
        recorded = []

        def make_helper(ex, app):
            helper = helper_cls(ex, app)
            nonlocal recorded
            recorded = self._wire_login_timeline(helper, timeline)
            return helper

        with patch.object(task_login_patch, "_StartupLoginHelper", side_effect=make_helper):
            executor.execute()

        self.assertEqual(recorded, [page_login, page_small_month_card, page_claim_popup])
        self.assertEqual(trigger.ran, 1)
        executor.device_manager.interaction.on_run.assert_called_once_with()

    def test_trigger_only_start_already_connected_on_login_or_month_card_runs_ensure_main(self):
        for visible_page in (page_login, page_small_month_card, "loading"):
            with self.subTest(visible=str(visible_page)):
                executor = _make_executor(paused=True)
                trigger = self._build_task(_DummyTriggerTask, executor)
                trigger._enabled = True
                executor.trigger_tasks = [trigger]
                frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
                executor.next_frame = Mock(return_value=frame)

                self._run_controller_start(connected=True, task=None, executor=executor)
                helper = task_login_patch._StartupLoginHelper(executor, SimpleNamespace(tr=str))
                executor._frame = frame
                helper.is_loading_screen = lambda frame=None, v=visible_page: v == "loading"
                helper.ui_page_appear = lambda page, v=visible_page: page is v
                helper._has_login_out_button = lambda frame=None: False
                helper.ensure_main = Mock()

                with patch.object(task_login_patch, "_StartupLoginHelper", return_value=helper):
                    executor.execute()

                helper.ensure_main.assert_called_once_with(esc=True, time_out=90.0)
                self.assertEqual(trigger.ran, 1)

    def test_trigger_only_start_already_in_game_does_not_click_or_escape(self):
        for visible_page in (page_main, page_home, None):
            with self.subTest(visible=str(visible_page)):
                executor = _make_executor(paused=True)
                trigger = self._build_task(_DummyTriggerTask, executor)
                trigger._enabled = True
                executor.trigger_tasks = [trigger]
                frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
                executor.next_frame = Mock(return_value=frame)

                self._run_controller_start(connected=True, task=None, executor=executor)
                helper = task_login_patch._StartupLoginHelper(executor, SimpleNamespace(tr=str))
                executor._frame = frame
                helper.is_loading_screen = lambda frame=None: False
                helper.ui_page_appear = lambda page, v=visible_page: page is v
                helper._has_login_out_button = lambda frame=None: False
                helper.ensure_main = Mock()

                with patch.object(task_login_patch, "_StartupLoginHelper", return_value=helper):
                    executor.execute()

                helper.ensure_main.assert_not_called()
                executor.device_manager.interaction.on_run.assert_not_called()
                self.assertEqual(trigger.ran, 1)

    def test_onetime_start_does_not_arm_trigger_startup_login(self):
        executor = _make_executor(paused=True)
        daily = self._build_task(DailyTask, executor)
        executor.onetime_tasks = [daily]

        self._run_controller_start(connected=False, task=daily, executor=executor)
        self.assertFalse(getattr(executor, "_startup_login_pending", False))

    def test_cloud_entry_marks_trigger_only_start_as_launched(self):
        executor = _make_executor(paused=True)
        device_manager = Mock()
        device_manager.uses_child_session.return_value = False
        device_manager.get_preferred_device.return_value = {
            "device": "browser",
            "connected": True,
            "nick": "官方云游戏",
        }
        with (
            patch.object(og, "device_manager", device_manager),
            patch.object(og, "executor", executor, create=True),
            patch.object(start_controller, "Handler"),
            patch.object(start_controller, "communicate"),
            patch.object(executor, "_start_thread_locked"),
        ):
            controller = start_controller.StartController({"start_timeout": 10}, executor.exit_event)

            def fake_inner_start(self_ctrl, initial_refresh_done=False):
                self_ctrl._last_start_entered_cloud = True
                return True

            with (
                patch.object(controller, "check_auto_hdr"),
                patch.object(controller, "check_gpu_driver_post_processing"),
                patch.object(start_controller.StartController, "start_device", fake_inner_start),
            ):
                # Reinstall wrapper around our fake inner start_device.
                self.stack.enter_context(patch.object(task_login_patch, "_PATCH_INSTALLED", False))
                task_login_patch.install_task_login_patch()
                self.assertTrue(controller.do_start(None))
            self.assertTrue(getattr(executor, "_startup_login_pending", False))
            self.assertTrue(getattr(executor, "_startup_login_launched", False))

    def test_onetime_launch_unifies_ensure_main_for_opt_out_tasks_and_defers_super_queue(self):
        from src.tasks.onetime.chiyo_task import ChiyoTask

        for cls in (HomeProductionTask, ChiyoTask):
            with self.subTest(task=cls.__name__):
                executor = _make_executor()
                task = self._build_task(cls, executor)
                task.ensure_main = Mock()
                task.run = Mock(side_effect=lambda ex=executor: ex.exit_event.set())
                executor.onetime_tasks = [task]
                executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))

                with (
                    patch.object(task_login_patch._start_state, "armed", True, create=True),
                    patch.object(task_login_patch._start_state, "launched", True, create=True),
                    patch.object(executor, "_start_thread_locked"),
                ):
                    task._enabled = True
                    executor.enqueue_onetime_task(task)
                    executor.start()

                self.assertFalse(getattr(executor, "_startup_login_pending", False))
                self.assertTrue(getattr(executor, "_pending_launch_ensure_main", False))
                executor.execute()

                task.ensure_main.assert_called_once_with(time_out=90.0)
                task.run.assert_called_once_with()
                self.assertFalse(task._launch_ensure_main)
                self.assertFalse(getattr(executor, "_pending_launch_ensure_main", False))

        for cls in (SuperQueueTask, CloudSuperQueueTask):
            with self.subTest(deferred_host=cls.__name__):
                executor = _make_executor()
                task = self._build_task(cls, executor)
                task.ensure_main = Mock()
                seen_launch = []

                def observe_run(host=task, ex=executor):
                    seen_launch.append(host._launch_ensure_main)
                    ex.exit_event.set()

                task.run = Mock(side_effect=observe_run)
                executor.onetime_tasks = [task]
                executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))

                with (
                    patch.object(task_login_patch._start_state, "armed", True, create=True),
                    patch.object(task_login_patch._start_state, "launched", True, create=True),
                    patch.object(executor, "_start_thread_locked"),
                ):
                    task._enabled = True
                    executor.enqueue_onetime_task(task)
                    executor.start()

                self.assertTrue(getattr(executor, "_pending_launch_ensure_main", False))
                executor.execute()

                task.ensure_main.assert_not_called()
                self.assertEqual(seen_launch, [True])
                self.assertFalse(getattr(executor, "_pending_launch_ensure_main", False))

    def test_onetime_launch_preserves_login_page_for_multi_account_daily_debug_and_queue_hosts(self):
        executor = _make_executor()
        daily = self._build_task(DailyTask, executor)
        daily.config = {**daily.default_config, "多账户模式": True}
        self.assertFalse(task_login_patch._should_ensure_main_before_run(daily, launch_ensure_main=True))

        daily.config = {**daily.default_config, "多账户模式": False, "家园每日": True}
        self.assertFalse(task_login_patch._should_ensure_main_before_run(daily, launch_ensure_main=True))

        daily.config = {
            **daily.default_config,
            "多账户模式": False,
            "家园每日": False,
            "委托每日": False,
            "每日收菜": False,
        }
        self.assertTrue(task_login_patch._should_ensure_main_before_run(daily, launch_ensure_main=True))

        for cls in (
            SuperQueueTask,
            CloudSuperQueueTask,
            TestScreenshotTask,
            TestInteractionTask,
            TestTreasureBandTask,
            TestUINavigateTask,
        ):
            with self.subTest(task=cls.__name__):
                task = self._build_task(cls, executor)
                self.assertFalse(task_login_patch._should_ensure_main_before_run(task, launch_ensure_main=True))

    def test_super_queue_defers_launch_ensure_main_to_actual_dispatched_member(self):
        from datetime import datetime
        from types import SimpleNamespace

        from src.home.terminal import TerminalStore
        from src.tasks.onetime.chiyo_task import ChiyoTask

        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(chdir(root))
        home_store = TerminalStore(root / "home.json")
        self.enterContext(patch("src.tasks.onetime.super_queue_task.terminal_store", home_store))

        def run_launched(executor, host):
            executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))
            with (
                patch.object(task_login_patch._start_state, "armed", True, create=True),
                patch.object(task_login_patch._start_state, "launched", True, create=True),
                patch.object(executor, "_start_thread_locked"),
            ):
                host._enabled = True
                executor.enqueue_onetime_task(host)
                executor.start()
            executor.execute()

        # 1. Schedule boundary crosses 12:00 between launch preparation and _dispatch():
        #    host never leaves login page before acquiring the scheduled multi-account DailyTask.
        executor = _make_executor()
        daily = self._build_task(DailyTask, executor)
        daily.config = {**daily.default_config, "多账户模式": True}
        daily.ensure_main = Mock()
        daily.run = Mock(side_effect=lambda: executor.exit_event.set())
        daily_target = f"{type(daily).__module__}.{type(daily).__name__}"
        host = self._build_task(SuperQueueTask, executor)
        host.ensure_main = Mock()
        host.run_route = Mock()
        host.sleep = Mock()
        executor.onetime_tasks = [daily, host]

        noon = datetime(2026, 12, 19, 12, 0, 1).timestamp()
        host.pending_plan = Plan(
            (
                Member("route", "demo"),
                Member("task", daily_target, schedule=Schedule(mode="daily", clock="12:00", grace=600)),
            ),
            production=False,
        )
        with patch("src.tasks.onetime.super_queue_task.time.time", return_value=noon):
            run_launched(executor, host)
        host.ensure_main.assert_not_called()
        daily.ensure_main.assert_not_called()
        host.run_route.assert_not_called()
        daily.run.assert_called_once_with()
        self.assertFalse(host._launch_ensure_main)

        # 2. Trial skips scheduled multi-account DailyTask and runs loop route -> route calls ensure_main once.
        executor = _make_executor()
        daily = self._build_task(DailyTask, executor)
        daily.config = {**daily.default_config, "多账户模式": True}
        daily.ensure_main = Mock()
        daily.run = Mock()
        host = self._build_task(SuperQueueTask, executor)
        host.ensure_main = Mock()
        host.run_route = Mock(side_effect=lambda _plan: executor.exit_event.set())
        host.sleep = Mock()
        executor.onetime_tasks = [daily, host]
        host.pending_plan = Plan(
            (
                Member("route", "demo"),
                Member("task", daily_target, schedule=Schedule(mode="daily", clock="12:00", grace=600)),
            ),
            production=False,
        )
        host.trial = True
        fake_route = SimpleNamespace(runnable=True)
        with patch("src.tasks.onetime.super_queue_task.route_store.load", return_value=fake_route):
            run_launched(executor, host)
        host.ensure_main.assert_called_once_with(time_out=90.0)
        host.run_route.assert_called_once_with(fake_route)
        daily.run.assert_not_called()
        self.assertFalse(host._launch_ensure_main)

        # 3. Single route via single_route_key calls ensure_main once inside _single() (not twice).
        executor = _make_executor()
        host = self._build_task(SuperQueueTask, executor)
        host.ensure_main = Mock()
        host.run_route = Mock(side_effect=lambda _plan: executor.exit_event.set())
        executor.onetime_tasks = [host]
        host.single_route_key = "demo"
        with patch("src.tasks.onetime.super_queue_task.route_store.load", return_value=fake_route):
            run_launched(executor, host)
        host.ensure_main.assert_called_once_with(time_out=90.0)
        host.run_route.assert_called_once_with(fake_route)
        self.assertFalse(host._launch_ensure_main)

        # 4. order + debug member preserve _launch_ensure_main; ChiyoTask consumes it only on first run.
        executor = _make_executor()
        debug_shot = self._build_task(TestScreenshotTask, executor)
        debug_shot.visible = True
        debug_shot.ensure_main = Mock()
        debug_shot.run = Mock()
        chiyo = self._build_task(ChiyoTask, executor)
        chiyo.ensure_main = Mock()
        chiyo_runs = 0

        def chiyo_run():
            nonlocal chiyo_runs
            chiyo_runs += 1
            if chiyo_runs >= 2:
                host._enabled = False
                executor.exit_event.set()

        chiyo.run = Mock(side_effect=chiyo_run)
        host = self._build_task(SuperQueueTask, executor)
        host.ensure_main = Mock()
        host.sleep = Mock()
        executor.onetime_tasks = [debug_shot, chiyo, host]
        debug_target = f"{type(debug_shot).__module__}.{type(debug_shot).__name__}"
        chiyo_target = f"{type(chiyo).__module__}.{type(chiyo).__name__}"
        from src.data.home_orders import ITEM_RECIPES

        order_item = str(next(iter(ITEM_RECIPES)))
        host.pending_plan = Plan(
            (
                Member("order", order_item),
                Member("task", debug_target),
                Member("task", chiyo_target),
            ),
            production=False,
        )
        run_launched(executor, host)
        host.ensure_main.assert_not_called()
        debug_shot.ensure_main.assert_not_called()
        debug_shot.run.assert_called()
        chiyo.ensure_main.assert_called_once_with(time_out=90.0)
        self.assertEqual(chiyo_runs, 2)
        self.assertFalse(host._launch_ensure_main)

        # 5. Single-account DailyTask keeps DailyTaskRunner summary when sub-tasks enabled,
        #    and clears _launch_ensure_main so a following ChiyoTask does not re-run ensure_main.
        executor = _make_executor()
        daily = self._build_task(DailyTask, executor)
        daily.config = {**daily.default_config, "多账户模式": False, "家园每日": True}
        daily.ensure_main = Mock()
        daily.run = Mock()
        chiyo = self._build_task(ChiyoTask, executor)
        chiyo.ensure_main = Mock()

        def stop_after_chiyo():
            host._enabled = False
            executor.exit_event.set()

        chiyo.run = Mock(side_effect=stop_after_chiyo)
        host = self._build_task(SuperQueueTask, executor)
        host.ensure_main = Mock()
        host.sleep = Mock()
        executor.onetime_tasks = [daily, chiyo, host]
        host.pending_plan = Plan(
            (Member("task", daily_target), Member("task", chiyo_target)),
            production=False,
        )
        run_launched(executor, host)
        host.ensure_main.assert_not_called()
        daily.ensure_main.assert_not_called()
        daily.run.assert_called_once_with()
        chiyo.ensure_main.assert_not_called()
        chiyo.run.assert_called_once_with()
        self.assertFalse(host._launch_ensure_main)

        # 6. Cancelling SuperQueueTask before run clears the deferred launch flag.
        host._launch_ensure_main = True
        host.disable()
        self.assertFalse(host._launch_ensure_main)

    def test_next_task_transfers_startup_login_launched_when_onetime_task_arrives(self):
        executor = _make_executor(paused=True)
        task = self._build_task(SuperQueueTask, executor)
        task._enabled = True
        executor.onetime_tasks = [task]
        executor._startup_login_pending = True
        executor._startup_login_launched = True
        executor._pending_launch_ensure_main = False

        executor.next_task()
        self.assertFalse(executor._startup_login_pending)
        self.assertFalse(executor._startup_login_launched)
        self.assertTrue(executor._pending_launch_ensure_main)

    def test_next_task_preserves_launched_when_startup_login_is_interrupted_by_onetime_task(self):
        executor = _make_executor(paused=False)
        task = self._build_task(SuperQueueTask, executor)
        executor.onetime_tasks = [task]
        executor._startup_login_pending = True
        executor._startup_login_launched = True
        executor._pending_launch_ensure_main = False

        def interrupt_with_onetime(ex, *, launched):
            task._enabled = True
            return True

        with patch.object(task_login_patch, "_run_startup_login", side_effect=interrupt_with_onetime):
            self.assertEqual(executor.next_task(), (None, False, False))
        self.assertFalse(executor._startup_login_pending)
        self.assertFalse(executor._startup_login_launched)
        self.assertTrue(executor._pending_launch_ensure_main)

    def test_startup_login_waits_until_capture_available_when_not_launched(self):
        executor = _make_executor(paused=True)
        executor.device_manager.capture_method.connected.return_value = False
        self._run_controller_start(connected=True, task=None, executor=executor)
        self.assertTrue(getattr(executor, "_startup_login_pending", False))

        # 窗口暂不可捕获时保留待检查标记，不丢失登录检测机会。
        self.assertEqual(executor.next_task(), (None, False, False))
        self.assertTrue(getattr(executor, "_startup_login_pending", False))

    def test_startup_login_helper_interrupts_on_pause_job_or_onetime_task(self):
        executor = _make_executor(paused=False)
        helper = task_login_patch._StartupLoginHelper(executor, SimpleNamespace(tr=str))

        executor.paused = True
        with self.assertRaises(TaskDisabledException):
            helper.sleep(1.0)
        executor.paused = False

        executor._job_queue.append(object())
        with self.assertRaises(TaskDisabledException):
            helper.next_frame()
        executor._job_queue.clear()

        onetime = self._build_task(_CustomOnetimeTask, executor)
        onetime._enabled = True
        executor.onetime_tasks = [onetime]
        with self.assertRaises(TaskDisabledException):
            helper.sleep(1.0)

    def test_startup_login_failure_does_not_crash_executor(self):
        executor = _make_executor(paused=True)
        trigger = self._build_task(_DummyTriggerTask, executor)
        trigger._enabled = True
        executor.trigger_tasks = [trigger]
        executor.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))

        self._run_controller_start(connected=False, task=None, executor=executor)
        helper = task_login_patch._StartupLoginHelper(executor, SimpleNamespace(tr=str))
        helper.ensure_main = Mock(side_effect=WaitFailedException("timed out"))

        with patch.object(task_login_patch, "_StartupLoginHelper", return_value=helper):
            executor.execute()

        helper.ensure_main.assert_called_once()
        self.mock_communicate.notification.emit.assert_called_once()
        self.assertEqual(trigger.ran, 1)

    def test_check_resolution_propagates_task_disabled_and_finished(self):
        for error in (TaskDisabledException(), FinishedException()):
            with self.subTest(error=type(error).__name__):
                task = self._build_task(_CustomOnetimeTask)
                task.next_frame = Mock(side_effect=error)
                with self.assertRaises(type(error)):
                    task._stable_resolution()

    def test_real_templates_login_to_main_for_non_daily_task(self):
        templates = Path(__file__).resolve().parents[1] / "ok_templates"
        frames_by_name = {
            name: cv2.imread(str(templates / filename))
            for name, filename in (
                ("login", "screenshot_20261201_194738.png"),
                ("card", "screenshot_20261208_164835.png"),
                ("claim", "screenshot_20260925_123947.png"),
                ("main", "screenshot_20260918_224930.png"),
            )
        }
        for frame in frames_by_name.values():
            self.assertIsNotNone(frame)

        # ty: ignore[invalid-argument-type]  ok-script 3.0.27 FeatureSet.__init__ 漏标 str | None
        feature_set = FeatureSet(debug=False, coco_json=None, **config["template_matching"])
        executor = _make_executor()
        executor.feature_set = feature_set
        task = self._build_task(HomeInventoryTask, executor)
        executor.onetime_tasks = [task]

        timeline = iter(
            [
                (0.0, frames_by_name["login"]),
                (2.0, frames_by_name["main"]),
                (2.8, frames_by_name["card"]),
                (4.5, frames_by_name["main"]),
                (5.5, frames_by_name["claim"]),
                (7.5, frames_by_name["main"]),
                (8.3, frames_by_name["main"]),
                (9.1, frames_by_name["main"]),
            ]
        )
        now = 0.0
        clicked_boxes = []

        def next_frame():
            nonlocal now
            now, frame = next(timeline, (now + 0.5, frames_by_name["main"]))
            executor._frame = frame
            return frame

        def advance(timeout):
            nonlocal now
            now += timeout
            return True

        task.check_resolution = Mock()
        task.active_time = lambda: now
        task.sleep = advance
        task.next_frame = next_frame
        task.click = Mock(side_effect=lambda box, *a, **kw: clicked_boxes.append(box) or True)
        task.back = Mock()
        executor.next_frame = Mock(return_value=frames_by_name["main"])

        ran = []

        def fake_run():
            ran.append((task._logged_in, len(clicked_boxes)))
            executor.exit_event.set()

        task.run = fake_run
        task._enabled = True
        executor.enqueue_onetime_task(task)
        executor.execute()

        self.assertEqual(ran, [(True, 3)])
        task.back.assert_not_called()

    def test_install_is_idempotent_and_registered_in_startup_patches(self):
        before_prepare = TaskExecutor._prepare_task_for_run
        before_start = TaskExecutor.start
        before_pause = TaskExecutor.pause
        before_next = TaskExecutor.next_task
        before_do_start = start_controller.StartController._do_start
        before_request = start_controller.StartController.start
        before_enable = start_controller.StartController._mark_task_enabled
        before_start_device = start_controller.StartController.start_device

        task_login_patch.install_task_login_patch()

        self.assertIs(TaskExecutor._prepare_task_for_run, before_prepare)
        self.assertIs(TaskExecutor.start, before_start)
        self.assertIs(TaskExecutor.pause, before_pause)
        self.assertIs(TaskExecutor.next_task, before_next)
        self.assertIs(start_controller.StartController._do_start, before_do_start)
        self.assertIs(start_controller.StartController.start, before_request)
        self.assertIs(start_controller.StartController._mark_task_enabled, before_enable)
        self.assertIs(start_controller.StartController.start_device, before_start_device)

        source = inspect.getsource(startup_patches.install_startup_patches)
        self.assertIn("install_task_login_patch()", source)


if __name__ == "__main__":
    unittest.main()
