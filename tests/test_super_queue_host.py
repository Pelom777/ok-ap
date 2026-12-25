import json
import time
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import cv2
import numpy as np
from ok import Box, TaskDisabledException, WaitFailedException, og
from ok.core.start_controller import StartController
from ok.feature.FeatureSet import FeatureSet
from ok.task.exceptions import CaptureBusyException, CaptureException, FinishedException
from ok.ui.qt.kit.theme import Theme, theme
from ok.ui.qt.tasks.ScheduleTaskTab import CreateScheduleTaskDialog, ScheduleTaskTab
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QListView

from src.account import store as accounts
from src.config import config
from src.core.base_game_task import BaseGameTask
from src.core.base_mixin.runtime_mixin import FocusRecoveryFailed
from src.core.user_data import queue_selection_file
from src.data.feature_list import FeatureList
from src.data.home_orders import FOOD_PRIORITIES, ITEM_RECIPES
from src.data.page import Page, PageNotFoundError
from src.gui.account_config_tab import AccountConfigTab
from src.gui.home_item_grid import SearchableChoiceBox
from src.gui.super_queue_tab import MemberDialog, SuperQueueTab
from src.home.forge import ForgeTargetingOccupiedError
from src.home.terminal import HomeTerminal, VirtualRecipe
from src.interaction.game_interaction import GameInteraction
from src.interaction.key import InputReleaseError
from src.interaction.mouse import InputFocusError
from src.route.collect_scheduler import CollectScheduler
from src.route.default_scheduler import DefaultScheduler, PointResult
from src.route.navigation import (
    RouteFocusError,
    RouteInputReleaseError,
    RouteKeys,
    RouteNavigationError,
    RoutePathBlocked,
)
from src.route.task import RecordingControl
from src.super_queue.model import PRODUCTION, Member, Plan, Schedule
from src.super_queue.scheduler import Defer, Done, Entry, Yield
from src.super_queue.store import TimingStore, legacy_plans, load_plan, save_plan
from src.tasks.daily.daily_task_runner import DailyTaskRunner
from src.tasks.home_production import ProductionJob
from src.tasks.onetime.daily_task import DailyTask
from src.tasks.onetime.home_daily_task import HomeDailyTask
from src.tasks.onetime.home_inventory_task import HomeInventoryTask, HomeProductionTask
from src.tasks.onetime.super_queue_task import SuperQueueTask
from src.tasks.queue_members import MemberSession, ReviewRequired, _panel_exit_button, registered, task_options
from tests.test_home_fixtures import screen_executor

ITEM = next(iter(ITEM_RECIPES))


class Sample(BaseGameTask):
    def __init__(self, executor, app):
        super().__init__(executor, app)
        self.name = "sample"
        self.config = {"count": 2}
        self.default_config = {"count": 1}
        self.ensure_main = Mock()
        self.run = Mock()


class QueueFixture(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.timing = self.root / "timing.json"
        self.enterContext(patch("src.super_queue.store.QUEUE_TIMING_FILE", self.timing))
        self.enterContext(patch("src.home.terminal.HOME_TERMINAL_FILE", self.root / "home.json"))
        self.enterContext(patch("src.tasks.onetime.home_inventory_task.HOME_RULES_FILE", self.root / "rules.json"))
        self.home = HomeTerminal("")
        self.enterContext(patch.object(accounts, "_STORE_PATH", str(self.root / "accounts.json")))
        self.enterContext(patch.object(accounts, "_LEGACY_STORE_PATH", str(self.root / "legacy.json")))
        self.enterContext(patch.object(accounts, "_CACHE_MTIME", accounts._UNSET))
        self.enterContext(patch.object(accounts, "_CACHE_DATA", accounts._new_store()))
        self.executor = Mock(current_task=None, current_job=None, exclusive_owner=None, paused=False, pause_start=None)
        self.executor.device_manager.config = {"preferred": "pc"}
        self.executor.trigger_tasks = []
        self.app = SimpleNamespace(tr=str)
        self.host: Any = SuperQueueTask(self.executor, self.app)
        self.host.sleep = Mock()
        self.host.ensure_main = Mock()
        self.child: Any = Sample(self.executor, self.app)
        self.production = HomeProductionTask(self.executor, self.app)
        self.executor.onetime_tasks = [self.host, self.child, self.production]
        self.executor.get_task_by_class.side_effect = {type(t): t for t in self.executor.onetime_tasks}.__getitem__
        self.member = Member("task", next(iter(registered(self.executor))), options={"count": 4})


class FocusRecoveryCase(QueueFixture):
    def setUp(self):
        super().setUp()
        self.now = 0.0
        self.host.active_time = lambda: self.now
        self.executor.sleep.side_effect = self.advance
        self.window = self.executor.device_manager.hwnd_window = SimpleNamespace(hwnd=42)
        self.executor.exit_event = Event()
        self.device = self.executor.interaction = Mock(
            spec=GameInteraction, hwnd_window=self.window, has_held_inputs=False
        )
        self.focus = self.enterContext(patch("src.core.base_mixin.runtime_mixin.ensure_foreground", return_value=True))
        self.lost = InputFocusError("lost", hwnd=42)
        self.loading = object()
        self.host.is_loading_screen = lambda frame: frame is self.loading
        self.host._known_screen = Mock(side_effect=lambda frame: frame == "hud")

    def advance(self, seconds):
        self.now += seconds

    def start(self, member):
        self.host._load(Plan((member,), production=False))
        return self.host.queue.acquire(member.id, time.time())

    def test_drag_releases_before_reactivation_and_reprojects_after_partial_movement(self):
        events = []
        self.host.move = Mock()
        self.enterContext(patch("src.core.base_mixin.map_mixin.require_foreground"))
        self.enterContext(
            patch("src.core.base_mixin.map_mixin.click_down", side_effect=lambda *_: events.append("down"))
        )
        self.enterContext(patch("src.core.base_mixin.map_mixin.click_up", side_effect=lambda *_: events.append("up")))
        drag = self.enterContext(patch("src.core.base_mixin.map_mixin.smooth_drag"))
        self.focus.side_effect = lambda hwnd, activate: events.append("activate" if activate else "verify") or True
        point = SimpleNamespace(pixel=(0, 0))

        def screen(x, y):
            return SimpleNamespace(shape=(1080, 1920, 3), map_to_screen=lambda *_: (x, y), scale=1)

        unknown = object()
        locate = self.enterContext(patch("src.core.base_mixin.map_mixin.locate_map_view"))
        locate.side_effect = lambda frame, area: None if frame is unknown else frame
        target = screen(1000, 540)
        for current in (target, screen(970, 1080)):
            with self.subTest(already_visible=current is target):
                events.clear()
                drag.reset_mock()
                drag.side_effect = [self.lost, None]
                self.executor.next_frame.side_effect = [
                    screen(2200, 540),
                    None,
                    self.loading,
                    unknown,
                    current,
                    unknown,
                    current,
                    target,
                ]
                self.assertEqual(self.host._reveal_waypoint(object(), point), (1000, 540))
                self.assertEqual(events[:4], ["down", "up", "activate", "activate"])
                self.assertEqual(events.count("verify"), 1)
                if current is target:
                    self.assertEqual(drag.call_count, 1)
                else:
                    self.assertEqual(events[-2:], ["down", "up"])
                    first, second = drag.call_args_list
                    self.assertNotEqual(first.args[2], second.args[2])
                    _, (x, y), end = second.args
                    self.assertEqual(end, (x - 10, y - 324))

    def test_safe_member_rechecks_focus_after_capture_and_reenters_same_run_once(self):
        run = self.start(self.member)
        events = []
        self.child.queue_replay_safe = True
        self.device.release_inputs.side_effect = lambda: events.append("released")
        self.focus.side_effect = [False, False, True, False, True, True]
        self.executor.next_frame.side_effect = ["hud", "hud"]

        def execute():
            events.append(self.child.queue_context.run)
            if len(events) == 1:
                raise self.lost

        self.child.run.side_effect = execute
        self.host._run_member(run)
        self.assertEqual(events, [run, "released", run])
        self.assertEqual(self.child.ensure_main.call_count, 2)
        self.assertEqual(self.host._known_screen.call_count, 2)
        self.assertEqual(self.host.queue.state.history[self.member.id].result, "done")
        self.assertEqual(run.attempts, 0)
        self.assertIsNone(self.host.queue_context)

    def test_route_resumes_at_interrupted_subroute_only_when_replay_is_allowed(self):
        starts = []
        host = self.host
        self.executor.next_frame.return_value = "hud"

        class Demo(DefaultScheduler):
            def begin_subroute(self, subroute, lap=1):
                starts.append(subroute)
                if starts == [0, 1]:
                    raise InputFocusError("lost", hwnd=42)

            def go_to_point(self, index, **kwargs):
                pass

        host.run_route = lambda route: Demo(host, route).run()
        with (
            patch("src.tasks.onetime.super_queue_task.route_store") as store,
            patch("src.route.default_scheduler._route_subroutes") as subs,
        ):
            store.load.return_value = SimpleNamespace(runnable=True)
            subs.return_value = [SimpleNamespace(points=[0]), SimpleNamespace(points=[1])]
            run = self.start(Member("route", "demo"))
            host._run_member(run)
            self.assertEqual(host.queue.state.history[run.member_id].result, "failed")
            self.assertTrue(self.focus.called)
            self.assertEqual(starts, [0, 1])
            starts.clear()
            Demo.retry_blocked = True
            run = self.start(Member("route", "demo"))
            host._run_member(run)
            self.assertEqual(starts, [0, 1, 1])
            self.assertEqual(host.queue.state.history[run.member_id].result, "done")

    def test_ambiguous_start_cannot_be_replayed(self):
        self.host._load(Plan())
        with patch("src.tasks.home_production.run_once", return_value=("blocked", ("start", "unconfirmed"))) as run:
            self.host._run_member(self.host.queue.acquire(PRODUCTION.id, time.time()))
        run.assert_called_once()
        self.assertFalse(self.home.read()["batches"])
        self.assertFalse(self.host.queue.state.runs)

    def test_exhausted_map_recovery_uses_fresh_screen_before_member_retry(self):
        self.child.queue_replay_safe = True
        self.child._pan_map = Mock(side_effect=[self.lost] * 3)
        self.child.is_loading_screen = Mock(return_value=False)
        frame = SimpleNamespace(shape=(1080, 1920, 3))
        self.executor.next_frame.side_effect = [frame] * 5 + ["hud", frame]
        view = SimpleNamespace(map_to_screen=lambda *_: (2000, 540), scale=1)
        visible = SimpleNamespace(map_to_screen=lambda *_: (850, 540), scale=1)
        self.child.run.side_effect = lambda: self.child._reveal_waypoint(object(), SimpleNamespace(pixel=(0, 0)))
        with patch("src.core.base_mixin.map_mixin.locate_map_view", side_effect=[view] * 5 + [visible]):
            self.host._run_member(self.start(self.member))
        self.assertEqual(self.child._pan_map.call_count, 3)
        self.host._known_screen.assert_called_once_with("hud")
        self.assertEqual(self.child.run.call_count, 2)
        self.assertEqual(self.host.queue.state.history[self.member.id].result, "done")

    def test_position_read_after_interrupted_drag_rechecks_two_fresh_observations(self):
        frame = np.zeros((108, 192, 3), np.uint8)
        self.executor.next_frame.return_value = frame
        self.host._pan_map = Mock(side_effect=self.lost)
        self.host._map_text = Mock(return_value=[object()])
        position = SimpleNamespace(area_id=1, x=2, z=3, heading_deg=4)

        def read(*args, **kwargs):
            self.advance(4)
            return None if not self.host._pan_map.called else position

        with (
            patch("src.core.base_mixin.map_mixin.locate_map_view", return_value=True),
            patch("src.core.base_mixin.map_mixin.locate_player", side_effect=read) as locate,
        ):
            self.assertIs(self.host._read_map_position(), position)
        self.host._pan_map.assert_called_once()
        self.assertEqual([c.kwargs["recentered"] for c in locate.call_args_list], [True, False, False])

    def test_pause_before_recovery_does_not_activate_and_cancellation_wins(self):
        self.host._paused = True
        self.executor.sleep.side_effect = TaskDisabledException()
        with self.assertRaises(TaskDisabledException):
            self.host.recover_input_focus(self.lost, self.host._known_screen)
        self.focus.assert_not_called()

    def test_unavailable_focus_or_unknown_screen_stops_queue_without_second_member(self):
        self.child.ensure_main.side_effect = self.lost
        for focused in (False, True):
            with self.subTest(focused=focused):
                self.focus.return_value = focused
                self.executor.next_frame.return_value = "unknown"
                self.host.trial = True
                self.host.pending_plan = Plan((self.member, Member("task", self.member.target)), production=False)
                start = self.now
                with self.assertRaises(FocusRecoveryFailed):
                    self.host.run()
                self.assertAlmostEqual(self.now - start, self.host.start_ensure_main_timeout, delta=0.11)
                self.assertFalse(self.host._recovering_focus)
                self.assertIsNone(self.host.queue_context)
                self.assertEqual(self.host.snapshot.history[self.member.id].result, "stopped")
                self.child.run.assert_not_called()
        self.assertEqual(self.child.ensure_main.call_count, 2)

    def test_target_change_during_capture_cancels_recovery(self):
        run = self.start(self.member)
        self.child.ensure_main.side_effect = self.lost

        def capture():
            self.window.hwnd = 99
            return "hud"

        self.executor.next_frame.side_effect = capture
        with self.assertRaises(FocusRecoveryFailed):
            self.host._run_member(run)
        self.focus.assert_called_once_with(42, activate=True)
        self.child.run.assert_not_called()

    def test_failed_activation_before_map_drag_never_presses_mouse_or_reuses_coordinates(self):
        point = SimpleNamespace(pixel=(0, 0))
        frame = SimpleNamespace(shape=(1080, 1920, 3))
        outside = SimpleNamespace(map_to_screen=lambda *_: (2200, 540))
        inside = SimpleNamespace(map_to_screen=lambda *_: (1150, 550))
        self.executor.next_frame.return_value = frame
        with (
            patch("src.core.base_mixin.map_mixin.locate_map_view", side_effect=[outside, inside, inside]),
            patch("src.core.base_mixin.map_mixin.require_foreground", side_effect=self.lost),
            patch("src.core.base_mixin.map_mixin.click_down") as down,
        ):
            self.assertEqual(self.host._reveal_waypoint(object(), point), (1150, 550))
        down.assert_not_called()
        self.device.move.assert_not_called()

    def test_repeated_loss_after_restart_uses_backoff_and_allows_another_member(self):
        run = self.start(self.member)
        self.executor.next_frame.return_value = "hud"
        self.child.ensure_main.side_effect = self.lost
        self.host._run_member(run)
        self.assertEqual(self.child.ensure_main.call_count, 2)
        self.assertEqual(self.device.release_inputs.call_count, 2)
        self.assertEqual((run.phase, run.attempts), ("retry", 1))
        self.assertEqual(self.host._known_screen.call_count, 2)
        self.assertIsNone(self.host.queue.select(run.due - 1))
        self.assertEqual(self.host.queue.select(run.due), self.member.id)

    def test_missing_target_release_error_and_cancellation_never_restart(self):
        for error in (InputFocusError(), InputReleaseError(), FinishedException(), TaskDisabledException()):
            with self.subTest(error=error):
                self.child.run.reset_mock()
                self.child.run.side_effect = error
                self.child.queue_replay_safe = True
                with self.assertRaises(type(error)):
                    self.host._run_member(self.start(self.member))
                self.child.run.assert_called_once()
                self.focus.assert_not_called()

    def test_non_replayable_failure_does_not_stop_the_next_member(self):
        second = Member("task", self.member.target)
        self.child.run.side_effect = [self.lost, None]
        self.executor.next_frame.side_effect = [None, self.loading, "unknown", "hud"]
        self.host.trial = True
        self.host.pending_plan = Plan((self.member, second), production=False)
        self.host.run()
        self.assertEqual(self.child.run.call_count, 2)
        self.assertEqual(self.host.snapshot.history[self.member.id].result, "failed")
        self.assertEqual(self.host.snapshot.history[second.id].result, "done")
        self.assertEqual(self.executor.next_frame.call_count, 4)

    def test_pointer_mismatch_only_passively_verifies_before_fresh_entry(self):
        self.child.ensure_main.side_effect = [InputFocusError("pointer", hwnd=42, activate=False), None]
        self.executor.next_frame.side_effect = ["unknown", "hud"]
        self.host._run_member(self.start(self.member))
        self.assertEqual(self.focus.call_count, 3)
        self.assertTrue(all(not c.kwargs["activate"] for c in self.focus.call_args_list))
        self.child.run.assert_called_once()

    def test_stall_cannot_allow_handoff_while_the_game_is_unfocused(self):
        self.host.trial = True
        self.host.start_ensure_main_timeout = 6
        self.host.pending_plan = Plan(
            (replace(self.member, stall_timeout=1), Member("task", self.member.target)), production=False
        )
        self.child.ensure_main.side_effect = self.lost
        self.focus.return_value = False
        with self.assertRaises(FocusRecoveryFailed):
            self.host.run()
        self.assertEqual(self.now, 6)
        self.child.ensure_main.assert_called_once()
        self.assertEqual(self.host.snapshot.history[self.member.id].result, "stopped")
        self.child.run.assert_not_called()

    def test_stall_during_recovery_is_counted_after_focus_is_verified(self):
        self.child.ensure_main.side_effect = self.lost
        self.focus.side_effect = lambda hwnd, activate: self.now > 4
        self.executor.next_frame.return_value = "hud"
        run = self.start(replace(self.member, stall_timeout=1, retries=0))
        self.host._run_member(run)
        self.assertGreater(run.active, 4)
        self.child.ensure_main.assert_called_once()
        self.host._known_screen.assert_called_once_with("hud")
        self.assertIn("没有进展", self.host.queue.state.history[self.member.id].detail)

    def test_focus_lost_in_popup_cleanup_does_not_replay_failed_task(self):
        self.child.run.side_effect = TimeoutError("original")
        self.executor.next_frame.side_effect = ["popup", "hud", "other"]
        self.host._handle_bond_level_up = Mock(side_effect=[self.lost, False])
        self.host._run_member(self.start(self.member))
        self.assertEqual([c.args[0] for c in self.host._handle_bond_level_up.call_args_list], ["popup", "other"])
        self.host._known_screen.assert_called_once_with("hud")
        self.child.run.assert_called_once()
        self.assertEqual(self.host.queue.state.history[self.member.id].detail, "original")

    def test_trial_end_keeps_failure_detail_for_an_unfinished_retry(self):
        second = Member("task", self.member.target)
        self.child.ensure_main.side_effect = [PageNotFoundError("original"), None]
        self.executor.next_frame.side_effect = ["popup", "hud", "hud"]
        self.host._handle_bond_level_up = Mock(side_effect=[self.lost, False])
        self.host.trial = True
        self.host.pending_plan = Plan((self.member, second), production=False)
        self.host.run()
        history = self.host.snapshot.history
        self.assertEqual((history[self.member.id].result, history[self.member.id].detail), ("failed", "original"))
        self.assertEqual(history[second.id].result, "done")
        self.child.run.assert_called_once()
        self.assertFalse(self.host.snapshot.runs)

    def test_route_refusal_uses_same_recovery_even_if_capture_stalls(self):
        self.child.ensure_main.side_effect = [RouteFocusError("refused"), None]
        self.executor.next_frame.side_effect = [CaptureBusyException(), TimeoutError(), CaptureException(), "hud"]
        self.host._run_member(self.start(self.member))
        self.assertEqual(self.executor.next_frame.call_count, 4)
        self.child.run.assert_called_once()

    def test_local_map_timeout_can_escalate_to_a_different_page(self):
        self.child.queue_replay_safe = True
        self.child.is_loading_screen = self.host.is_loading_screen
        self.executor.next_frame.return_value = "hud"

        def work():
            if self.child.run.call_count == 1:
                self.child.recover_input_focus(self.lost, lambda frame: False)

        self.child.run.side_effect = work
        self.host._run_member(self.start(self.member))
        self.assertGreaterEqual(self.now, self.child.FOCUS_RECOVERY_TIMEOUT)
        self.host._known_screen.assert_called_once_with("hud")
        self.assertEqual(self.child.run.call_count, 2)
        self.assertFalse(self.child._recovering_focus)

    def test_recognizer_failure_does_not_bypass_verification(self):
        self.child.queue_replay_safe = True
        self.child.is_loading_screen = self.host.is_loading_screen
        self.executor.next_frame.return_value = "hud"
        self.host._known_screen.side_effect = [ValueError("resize"), False, True]

        def work():
            if self.child.run.call_count == 1:
                self.child.recover_input_focus(self.lost, Mock(side_effect=ValueError("registration")))

        self.child.run.side_effect = work
        self.host._run_member(self.start(self.member))
        self.assertEqual(self.host._known_screen.call_count, 3)
        self.assertEqual(self.child.run.call_count, 2)

    def test_unconfirmed_submission_prevents_every_handoff_including_skip(self):
        for error in (self.lost, TimeoutError("missing receipt"), None):
            with self.subTest(error=error):

                def submit(error=error):
                    ctx = self.child.queue_context
                    ctx.pending_review = "missing receipt"
                    self.host.skip_id = ctx.run.id
                    if error:
                        raise error

                self.child.run.side_effect = submit
                self.host.trial = True
                self.host.pending_plan = Plan((self.member, Member("task", self.member.target)), production=False)
                with self.assertRaisesRegex(ReviewRequired, "missing receipt"):
                    self.host.run()
                self.assertEqual(self.host.snapshot.history[self.member.id].detail, "missing receipt")
                self.child.run.assert_called_once()
                self.child.run.reset_mock()
        self.focus.assert_not_called()
        self.executor.next_frame.assert_not_called()

    def test_partial_delivery_cannot_be_replayed_on_focus_loss(self):
        self.host._load(Plan())

        def incomplete(*args, **kwargs):
            self.host.queue_context.pending_review = "verify delivery"
            raise InputFocusError("focus lost", hwnd=1)

        with (
            patch("src.tasks.home_production.run_once", side_effect=incomplete) as run,
            self.assertRaises(ReviewRequired),
        ):
            self.host._run_member(self.host.queue.acquire(PRODUCTION.id, time.time()))
        run.assert_called_once()

    def test_map_release_failure_wins_over_focus_and_keeps_the_queue_stopped(self):
        self.host.move = Mock()
        self.child.run.side_effect = lambda: self.host._pan_map(1920, 1080, 500, 0)
        with (
            patch("src.core.base_mixin.map_mixin.require_foreground"),
            patch("src.core.base_mixin.map_mixin.click_down"),
            patch("src.core.base_mixin.map_mixin.smooth_drag", side_effect=self.lost),
            patch("src.core.base_mixin.map_mixin.click_up", side_effect=OSError("release failed")),
            self.assertRaises(InputReleaseError),
        ):
            self.host._run_member(self.start(self.member))
        self.focus.assert_not_called()
        self.executor.next_frame.assert_not_called()

    def test_cleanup_failure_stops_before_any_focus_or_screen_check(self):
        self.child.run.side_effect = self.lost
        self.device.release_inputs.side_effect = InputReleaseError("stuck w")
        with self.assertRaises(InputReleaseError):
            self.host._run_member(self.start(self.member))
        self.focus.assert_not_called()
        self.executor.next_frame.assert_not_called()
        self.assertIsNone(self.host.queue_context)

    def test_explicit_pause_on_failure_and_skip_survive_focus_recovery(self):
        self.host.pause = Mock()
        self.executor.next_frame.return_value = "hud"
        self.child.run.side_effect = self.lost
        self.host._run_member(self.start(replace(self.member, pause_on_failure=True)))
        self.host.pause.assert_called_once()
        self.child.queue_replay_safe = True
        run = self.start(self.member)
        self.host.skip_id = run.id
        self.host._run_member(run)
        self.assertEqual(self.child.run.call_count, 2)
        self.assertEqual(self.host.queue.state.history[self.member.id].result, "skipped")
        self.assertEqual(self.host._known_screen.call_count, 2)

    def test_cancellation_propagates_during_recovery(self):
        self.focus.return_value = False
        self.executor.sleep.side_effect = TaskDisabledException()
        self.child.ensure_main.side_effect = self.lost
        with self.assertRaises(TaskDisabledException):
            self.host._run_member(self.start(self.member))
        self.assertFalse(self.host._recovering_focus)
        self.child.run.assert_not_called()

    def test_local_recovery_never_activates_editor_child_or_cloud_window(self):
        for target, attr, value in (
            (self.executor, "current_job", object()),
            (self.window, "is_child_session", True),
            (self.executor, "interaction", Mock()),
        ):
            with patch.object(target, attr, value, create=True), self.assertRaises(InputFocusError):
                self.host.recover_input_focus(self.lost, self.host._known_screen)
        self.focus.assert_not_called()

    def test_pausing_route_waits_without_focus_error_and_resumes_when_refocused(self):
        fg = [42]
        self.device.hold_route_key = None
        self.device.send_key_down.return_value = True
        self.device.send_key_up.return_value = None
        self.host.active_and_send_mouse_delta = Mock(return_value=True)
        with (
            patch("src.route.navigation.win32gui.GetForegroundWindow", side_effect=lambda: fg[0]),
            patch("src.interaction.mouse.win32gui.GetForegroundWindow", side_effect=lambda: fg[0]),
            RouteKeys(self.device, self.host._can_drive, on_blocked=self.host._handle_drive_blocked) as keys,
        ):
            keys.set("w")
            self.assertEqual(keys.held, {"w"})
            # 模拟点击队列 GUI 暂停按钮：应用窗口抢占前台且任务进入暂停。
            fg[0] = 99
            self.host._paused = True
            keys.set("w")
            self.assertFalse(keys.held)
            self.assertFalse(self.host._route_turn(80, 0))
            self.executor.sleep.assert_called_with(0.1)

            def resume(_seconds):
                fg[0] = 42
                self.host._paused = False

            self.executor.sleep.side_effect = resume
            CollectScheduler(self.host, None)._require_focus()
            self.assertTrue(self.host._can_drive())
            keys.set("w")
            self.assertEqual(keys.held, {"w"})
        self.host.active_and_send_mouse_delta.assert_not_called()

    def test_cancelling_route_preview_or_stopping_task_raises_disabled_instead_of_focus_error(self):
        self.device.hold_route_key = None
        self.device.send_key_down.return_value = True
        self.device.send_key_up.return_value = None
        self.host.active_and_send_mouse_delta = Mock(return_value=True)
        with (
            patch("src.route.navigation.win32gui.GetForegroundWindow", return_value=99),
            patch("src.interaction.mouse.win32gui.GetForegroundWindow", return_value=99),
        ):
            control = RecordingControl()
            control.cancel.set()
            self.host._control = control
            self.executor.current_job = SimpleNamespace(cancel_requested=True, ignore_pause=True, owner=None)
            with (
                RouteKeys(self.device, self.host._can_drive, on_blocked=self.host._handle_drive_blocked) as keys,
                self.assertRaises(TaskDisabledException),
            ):
                keys.set("w")
            with self.assertRaises(TaskDisabledException):
                self.host._route_turn(80, 0)

            self.host._control = None
            self.executor.current_job = None
            self.executor.current_task = self.host
            self.host._enabled = False
            with (
                RouteKeys(self.device, self.host._can_drive, on_blocked=self.host._handle_drive_blocked) as keys,
                self.assertRaises(TaskDisabledException),
            ):
                keys.set("w")
            with self.assertRaises(TaskDisabledException):
                self.host._route_turn(80, 0)

    def test_route_drive_reports_focus_error_including_missing_hwnd(self):
        self.device.hold_route_key = None
        self.host.active_and_send_mouse_delta = Mock(return_value=True)
        with (
            patch("src.route.navigation.win32gui.GetForegroundWindow", return_value=99),
            patch("src.interaction.mouse.win32gui.GetForegroundWindow", return_value=99),
        ):
            with (
                RouteKeys(self.device, self.host._can_drive, on_blocked=self.host._handle_drive_blocked) as keys,
                self.assertRaises(InputFocusError) as caught,
            ):
                keys.set("w")
            self.assertEqual(caught.exception.hwnd, 42)
            with self.assertRaises(InputFocusError) as caught:
                self.host._route_turn(80, 0)
            self.assertEqual(caught.exception.hwnd, 42)

            self.executor.device_manager.hwnd_window = None
            with self.assertRaises(InputFocusError) as caught:
                self.host._route_turn(80, 0)
            self.assertIsNone(caught.exception.hwnd)


class QueueRecoveryCase(QueueFixture):
    """用真实页面图和模板回放队列成员交接，不向游戏发送输入。"""

    def setUp(self):
        super().setUp()
        self.now = 0.0
        self.host.active_time = lambda: self.now
        self.executor.exit_event = None
        self.executor.feature_set = FeatureSet(debug=False, coco_json="", **config["template_matching"])
        self.executor.method.width, self.executor.method.height = 1920, 1080
        self.executor.device_manager.supported_ratio = 16 / 9
        self.actions = []
        self.main = self.screen("screenshot_20260918_224930")
        self.detail = self.screen("screenshot_20261127_222930")
        self.blank = np.zeros_like(self.main)

    @staticmethod
    def screen(name):
        image = cv2.imread(str(Path(__file__).resolve().parents[1] / "ok_templates" / f"{name}.png"))
        assert image is not None
        return cv2.resize(image, (1920, 1080))

    def replay(self, task, timeline):
        del task.ensure_main
        task.check_resolution = Mock()
        task.once_sleep_time = 0.45
        task.sleep = Mock()
        task.ocr = Mock(return_value=[])
        task.map_panel_visible = Mock(return_value=False)
        task.handle_confirm = Mock(side_effect=AssertionError("队列不得代为确认"))
        task.back = Mock(side_effect=AssertionError("不能在未核实的页面返回"))
        frames = iter(timeline)

        def capture():
            self.now, frame = next(frames)
            if isinstance(frame, Exception):
                raise frame
            self.executor.frame = frame
            return frame

        def record(action, *args, **kwargs):
            self.actions.append((self.now, action.center() if isinstance(action, Box) else action, *args))
            return False

        self.executor.next_frame.side_effect = capture
        task.click = task.send_key = record

    def test_focus_recovery_detects_real_hud_and_does_not_repeat_previous_back_action(self):
        window = self.executor.device_manager.hwnd_window = SimpleNamespace(hwnd=42)
        self.executor.interaction = Mock(spec=GameInteraction, hwnd_window=window, has_held_inputs=False)
        self.host.map_panel_visible = Mock(return_value=False)
        self.host.ocr = Mock(return_value=[])
        self.host._load(Plan((self.member,), production=False))
        self.replay(
            self.child,
            [
                (0, self.detail),
                (0.1, None),
                (0.3, self.blank),
                (0.6, self.main),
                (0.7, self.main),
                (1.8, self.main),
                (2.3, self.main),
            ],
        )
        self.child.send_key = Mock(side_effect=InputFocusError("lost", hwnd=42))
        with patch("src.core.base_mixin.runtime_mixin.ensure_foreground", return_value=True):
            self.host._run_member(self.host.queue.acquire(self.member.id, time.time()))
        self.child.send_key.assert_called_once()
        self.child.run.assert_called_once()
        self.assertEqual(self.now, 2.3)
        self.assertEqual(self.host.queue.state.history[self.member.id].result, "done")

    def test_production_retry_leaves_each_layer_and_waits_for_stable_hud(self):
        host = self.host
        host._load(Plan())
        q = host.queue
        run = q.acquire(PRODUCTION.id, time.time())
        self.executor.next_frame.return_value = self.detail
        with patch("src.tasks.home_production.run_once") as advance:
            advance.return_value = ("done", None)
            host._prepare_member = Mock(side_effect=[PageNotFoundError(), None])
            host._run_member(run)
            self.assertEqual((run.phase, run.attempts), ("retry", 1))
            self.assertEqual(self.actions, [])
            buildings = self.screen("screenshot_20261213_010652")
            home = self.screen("screenshot_20261127_220754")
            menu = self.screen("screenshot_20261127_221520")
            self.replay(
                host,
                [
                    (0, self.detail),
                    (0.1, self.detail),
                    (0.6, self.detail),
                    (1.2, self.detail),
                    (1.3, None),
                    (1.4, self.blank),
                    (1.9, buildings),
                    (2.5, home),
                    (3.1, menu),
                    (3.3, self.main),
                    (4, self.main),
                    (5, self.main),
                ],
            )
            del host._prepare_member
            host._run_member(q.acquire(PRODUCTION.id, run.due))
        self.assertEqual(self.actions, [(at, "esc") for at in (0, 0.6, 1.2, 1.9, 2.5, 3.1)])
        self.assertEqual((advance.call_count, self.now), (1, 5))
        self.assertEqual(q.state.history[PRODUCTION.id].result, "done")
        self.assertIsNone(host.queue_context)
        with self.assertRaises(RouteNavigationError):
            host._inspect_frame(None)

    def test_next_task_relocates_close_and_skips_loading_empty_and_unknown_frames(self):
        child = self.child
        self.host._load(Plan((self.member,), production=False))
        shop = self.screen("screenshot_20261127_172905")
        confirm = self.screen("screenshot_20260925_124000")
        panel = self.screen("seed_shop_list")
        loading = shop.copy()
        child.is_loading_screen = lambda frame: frame is loading
        self.replay(
            child,
            [
                (0, shop),
                (0.4, shop),
                (0.5, shop),
                (1, shop),
                (1.1, None),
                (1.9, loading),
                (2, self.blank),
                (2.5, self.blank),
                (3, confirm),
                (3.1, panel),
                (3.6, panel),
                (3.7, self.main),
                (4.6, self.main),
                (5.3, self.main),
            ],
        )
        self.host._run_member(self.host.queue.acquire(self.member.id, time.time()))
        self.assertEqual(self.actions, [(0.4, (1618, 339)), (1, (1618, 339)), (3, (1426, 437)), (3.6, "esc")])
        child.run.assert_called_once()
        child.handle_confirm.assert_not_called()
        self.assertNotIn("queue_context", vars(child))

    def test_only_foreground_close_and_enabled_tutorial_arrow_are_clicked(self):
        host = self.host
        host._load(Plan())
        host.queue_context = MemberSession(host, host.queue, host.queue.acquire(PRODUCTION.id, time.time()))
        records = self.screen("screenshot_20260916_022346")
        first = self.screen("screenshot_20261126_103132")
        last = self.screen("screenshot_20261126_103140")
        self.replay(
            host,
            [
                (0, records),
                (0.5, records),
                (1, first),
                (1.5, first),
                (2, last),
                (2.5, last),
                (3, self.main),
                (4, self.main),
                (5, self.main),
            ],
        )
        # 模拟末页的“关闭”文字暂时漏识，禁止继续翻页。
        host._prepare_member()
        self.assertEqual(self.actions, [(0.5, (1372, 243)), (1.5, (1544, 486))])

    def test_result_panels_picker_inventory_and_map_use_their_own_exits(self):
        host = self.host
        host._load(Plan())
        host.queue_context = MemberSession(host, host.queue, host.queue.acquire(PRODUCTION.id, time.time()))

        def fixture(name, x, y):
            frame = self.blank.copy()
            crop = cv2.imread(str(Path(__file__).parent / "fixtures" / name))
            assert crop is not None
            frame[y : y + crop.shape[0], x : x + crop.shape[1]] = crop
            return frame

        panels = [
            self.screen("home_hatch_result"),
            self.screen("screenshot_20261127_225433"),
            self.screen("screenshot_20260925_153427"),
            fixture("home_orders/ja_material_choice.jpg", 300, 246),
            fixture("home_orders/inventory.jpg", 167, 160),
            fixture("home_forge/equip_slot1_p1.webp", 167, 160),
            self.screen("screenshot_20260925_130033"),
            fixture("map/valley.webp", 548, 298),
            fixture("home_buildings/forge.png", 88, 420),
            fixture("home_buildings/orchard.png", 288, 264),
            fixture("home_buildings/bright_tin_mine.png", 288, 264),
        ]
        timeline = [(i + dt, frame) for i, frame in enumerate(panels) for dt in (0, 0.5)]
        self.replay(host, [*timeline, *((len(panels) + dt, self.main) for dt in range(3))])
        del host.map_panel_visible
        host._map_text = Mock(return_value=[])
        host._prepare_member()
        self.assertEqual(
            self.actions,
            [
                (0.5, 0.5, 0.93),
                (1.5, host.safe_box.center()),
                (2.5, host.safe_box.center()),
                (3.5, (1578, 284)),
                *((i + 0.5, "esc") for i in range(4, len(panels))),
            ],
        )

    def test_exit_label_requires_one_matching_button_and_skips_repeat_or_continue(self):
        executor = screen_executor()
        task = BaseGameTask(executor, self.app)
        japanese = cv2.imread(str(Path(__file__).parent / "fixtures/commission/ja_result_buttons.png"))
        assert japanese is not None
        for name, expected in (
            ("screenshot_20260925_001334", (1280, 943)),
            ("ja_result_buttons", (1280, 943)),
            ("screenshot_20261126_103140", (960, 864)),
            ("screenshot_20261126_103132", None),
            ("screenshot_20261217_230959", None),
        ):
            with self.subTest(name=name):
                frame = japanese if name == "ja_result_buttons" else self.screen(name)
                executor.frame = frame
                executor.method.height, executor.method.width = frame.shape[:2]
                button = _panel_exit_button(task, frame)
                if expected is None:
                    self.assertIsNone(button)
                else:
                    self.assertIsNotNone(button)
                    for actual, target in zip(button.center(), expected, strict=True):
                        self.assertAlmostEqual(actual, target, delta=5)

        with patch.object(task, "ocr", return_value=[Mock(), Mock()]):
            self.assertIsNone(_panel_exit_button(task, self.main))
        with (
            patch.object(task.lang.navigation, "matchers_for_all_locales", return_value=[]),
            patch.object(task, "ocr") as ocr,
        ):
            self.assertIsNone(_panel_exit_button(task, self.main))
            ocr.assert_not_called()

    def test_main_already_visible_and_back_disabled_do_not_send_inputs(self):
        host = self.host
        host._load(Plan())
        host.queue_context = MemberSession(host, host.queue, host.queue.acquire(PRODUCTION.id, time.time()))
        popup = self.screen("screenshot_20261127_172905")
        self.replay(host, [(0, self.main), (0.8, self.main), (1.6, self.main), (2, popup), (3, popup), (4, self.main)])
        host._prepare_member()
        self.assertEqual(self.now, 1.6)
        host.ensure_main(esc=False)
        self.assertEqual(self.now, 4)
        self.assertFalse(self.actions)

    def test_missing_exit_never_confirms_or_backtracks_and_cancellation_propagates(self):
        host = self.host
        host._load(Plan((self.member,), production=False))
        run = host.queue.acquire(self.member.id, time.time())
        host.queue_context = MemberSession(host, host.queue, run)
        # 只剩确认勾，没有可核实的关闭入口。跨过一次 PageNotFoundError 仍不能点确认。
        confirm = self.screen("screenshot_20260925_124000")
        confirm[:550] = 0
        self.replay(host, [(0, self.blank), (1, self.blank), (3.1, confirm), (3.2, confirm), (4, confirm)])
        with self.assertRaises(WaitFailedException):
            host.ensure_main(time_out=4)
        self.assertFalse(self.actions)
        host.handle_confirm.assert_not_called()
        self.executor.next_frame.side_effect = [self.detail, TaskDisabledException()]
        with self.assertRaises(TaskDisabledException):
            host._prepare_member()
        self.assertEqual(self.actions, [(4, "esc")])
        self.assertFalse(host._logged_in)
        self.assertTrue(all(page.parent is None for page in Page.iter_pages()))
        with self.assertRaises(RouteNavigationError):
            host._inspect_frame(None)


class HostCase(QueueFixture):
    def test_standalone_switch_keeps_each_ledger(self):
        self.home.add_request(ITEM, 1)
        daily = DailyTask(self.executor, self.app)
        daily.config = {**daily.default_config, "多账户模式": True, "账号列表": "a\nb"}
        daily.login_flow = Mock(return_value=True)
        from src.tasks.account_session import task_terminal

        for _ in daily.iter_multi_account_context(1):
            terminal = task_terminal(daily)
            self.assertEqual(terminal.account, daily.current_account_id)
            self.assertFalse(terminal.read()["requests"])
            terminal.add_request(ITEM, 2)
        self.assertEqual(daily.login_flow.call_count, 2)
        self.assertEqual(self.home.read()["requests"][0]["quantity"], 1)

    def test_selection_checks_both_the_list_and_the_collapsed_account_field(self):
        task = DailyTask(self.executor, self.app)
        task.find_one = Mock(return_value="switch")
        task.is_loading_screen = Mock(return_value=False)
        task._has_login_out_button = Mock(side_effect=lambda f: f == "accepted")
        task.loop = Mock(
            side_effect=[["switch", "row"], ["switch", "row", "collapsed"], ["switch", "row", "collapsed", "accepted"]]
        )
        task.active_time = Mock(side_effect=range(0, 200, 2))
        task.box_of_screen = Mock()
        task.click_at_box = Mock()
        task.find_one.side_effect = lambda feature, frame, **_: None if frame == "accepted" else feature
        task.ocr = Mock(side_effect=[["a", "b"], ["a"], [], [], ["a"], [], ["selected"]])
        self.assertFalse(task.login_flow("a.b"))
        pattern = task.ocr.call_args.kwargs["match"]
        self.assertIsNone(pattern.search("axb"))
        self.assertIsNone(pattern.search("a.b2"))
        self.assertFalse(task.login_flow("a.b"))
        self.assertNotIn(FeatureList.login_in, [args.args[0] for args in task.click_at_box.call_args_list])
        self.assertTrue(task.login_flow("13800001111"))
        self.assertTrue(task.ocr.call_args.kwargs["match"].fullmatch("138****1111"))
        task.click_at_box.assert_called_with(FeatureList.login_in)

    def test_daily_does_not_use_another_accounts_terminal(self):
        from src.tasks.account_session import task_terminal

        self.host._load(Plan(account="A"))
        task = SimpleNamespace(queue_context=SimpleNamespace(host=self.host), current_account_id="B", tr=str)
        with self.assertRaises(RuntimeError):
            task_terminal(task)
        task.current_account_id = ""
        with self.assertRaises(RuntimeError):
            task_terminal(task)
        task.current_account_id = "A"
        self.assertIs(task_terminal(task), self.host.home_terminal)

    def test_legacy_sale_time_override_preserves_lead_and_does_not_rewrite_plan(self):
        home = HomeDailyTask(self.executor, self.app)
        home.config = dict(home.default_config)
        old = {"出售时间": "02:30"}
        self.assertEqual(task_options(home, old, "")["提前出售分钟数"], 90)
        self.assertEqual(old, {"出售时间": "02:30"})
        self.assertEqual(task_options(home, {**old, "提前出售分钟数": 15}, "")["提前出售分钟数"], 15)

    def test_nested_account_config_is_scoped_to_executor_and_row(self):
        uid = accounts.resolve_account_id("first", create_if_missing=True)
        accounts.set_account_task_overrides(uid, "HomeDailyTask", {"自动买种子": False, "派派种子": 250})
        home = HomeDailyTask(self.executor, self.app)
        self.executor.onetime_tasks.append(home)
        original = home.config = dict(home.default_config)
        home.ensure_main = Mock()
        seen = []
        outside = []

        def collect(task):
            viewer = Thread(target=lambda: outside.append((home.config, home.current_account_id)))
            viewer.start()
            viewer.join()
            accounts.set_account_task_overrides(uid, "HomeDailyTask", {"派派种子": 0})

        m = Member("task", "src.tasks.onetime.home_daily_task.HomeDailyTask", options={"自动买种子": True})
        self.host._load(Plan((m,), account="first", production=False))
        self.assertEqual(self.host.home_terminal.account, uid)
        with (
            patch("src.tasks.onetime.home_daily_task.claim_home", side_effect=collect),
            patch("src.tasks.onetime.home_daily_task.SeedShop") as shop,
        ):
            shop.return_value.buy.side_effect = lambda limits: seen.append(
                (home.current_account_id, limits["派派种子"])
            )
            self.host._run_member(self.host.queue.acquire(m.id, time.time()))
        self.assertEqual(seen, [(uid, 250)])
        self.assertEqual(outside, [(original, "")])
        self.assertIs(home.config, original)
        self.assertEqual(home.config["派派种子"], 1000)

    def test_multi_account_rounds_are_detached_and_do_not_lock_future_launches(self):
        daily = DailyTask(self.executor, self.app)
        self.executor.onetime_tasks.append(daily)
        original = daily.config = {**daily.default_config, "账号列表": "a\nb\nc", "生成汇总文件": False}
        for name, enabled in (("plan", False), ("a", False), ("b", True), ("c", True)):
            accounts.set_account_task_overrides(
                name, "DailyTask", {"家园每日": enabled, "孵化奇波": False, "每日收菜": False, "多账户模式": False}
            )
        owned = HomeTerminal(accounts.account_key("plan"))
        owned.apply_scan(0, {ITEM: 9}, 1)
        daily.ensure_main = Mock()
        daily.screenshot = Mock()
        daily.login_flow = Mock(side_effect=[True, True, False])
        seen = []
        daily.home_daily.run = lambda **_: seen.append((daily.current_user, "home"))
        daily.claim_daily.run = lambda **_: seen.append((daily.current_user, "claim"))
        member = Member(
            "task",
            "src.tasks.onetime.daily_task.DailyTask",
            options={"多账户模式": True, "多账户独立配置": True, "每日收菜": True},
        )
        plan = Plan((member,), account="plan")
        self.host._load(plan)
        with self.assertRaisesRegex(RuntimeError, "未能确认切换账号"):
            ctx = MemberSession(self.host, self.host.queue, self.host.queue.acquire(member.id, time.time()))
            ctx.task()
        self.assertEqual(seen, [("a", "claim"), ("b", "home"), ("b", "claim")])
        self.assertIs(daily.config, original)
        self.assertEqual((daily.current_user, daily.current_account_id), ("", ""))
        self.assertEqual(owned.read()["revision"], 1)
        self.host._load(plan)
        self.assertFalse(self.host.queue.state.runs)
        self.assertEqual(self.host.home_terminal.read()["stock"][ITEM]["last_count"], 9)

    def test_multi_account_login_ends_only_the_current_dispatch(self):
        daily = DailyTask(self.executor, self.app)
        daily.config = {**daily.default_config, "多账户模式": True}
        daily.run = Mock(return_value=True)
        daily.ensure_main = Mock()
        self.executor.onetime_tasks.append(daily)
        member = Member("task", "src.tasks.onetime.daily_task.DailyTask")
        self.host.pending_plan = Plan((member, self.member), production=False)
        self.host.sleep.side_effect = AssertionError("unexpected second dispatch")
        self.host.run()
        daily.run.assert_called_once()
        self.child.run.assert_not_called()
        self.host.sleep.side_effect = None
        self.host.pending_plan = Plan((self.member,), production=False)
        self.host.trial = True
        self.host.run()
        self.child.run.assert_called_once()

    def test_materials_backoff_retains_request_and_uses_fresh_scope(self):
        self.home.add_request(ITEM, 1)
        self.host._load(Plan())
        with patch("src.tasks.home_production.run_once", return_value=("blocked", ("materials", "missing"))) as run:
            start = time.time()
            self.host._run_member(self.host.queue.acquire(PRODUCTION.id, start))
        self.assertEqual(run.call_args.kwargs["scanned"], set())
        self.assertGreaterEqual(self.host.queue.state.history[PRODUCTION.id].blocked_until, start + 60)
        self.assertTrue(self.home.read()["requests"])

    def test_blocked_route_respects_disabled_retries_without_leaving_pending_work(self):
        member = Member("route", "demo")
        self.host._load(Plan((member,), production=False))
        actions = []

        class Demo(DefaultScheduler):
            def begin_subroute(self, subroute, lap=1):
                pass

            def go_to_point(self, index, **kwargs):
                if index == 1:
                    raise RoutePathBlocked("blocked")

            def on_point(self, index, lap):
                actions.append(index)
                return PointResult.NEXT

        self.host.run_route = lambda route: Demo(self.host, route).run()
        q = self.host.queue
        with patch("src.tasks.onetime.super_queue_task.route_store") as store:
            store.load.return_value = SimpleNamespace(directory=self.root, runnable=True, points=[1, 2])
            self.host._run_member(q.acquire(member.id, time.time()))
        self.assertEqual(actions, [0])
        self.assertFalse(q.state.runs)
        self.assertEqual(q.state.history[member.id].result, "failed")
        self.assertIsNone(q.select(time.time()))

    def test_patrol_failure_checks_bond_after_cleanup_and_keeps_retry_budget(self):
        member = Member("patrol", "demo", retries=1)
        host = self.host
        host._load(Plan((member,), production=False))
        panel = cv2.imread(str(Path(__file__).resolve().parents[1] / "ok_templates/screenshot_20260925_001303.png"))
        self.assertIsNotNone(panel)
        host.next_frame = Mock(side_effect=[panel, object()])
        host.box_of_screen = lambda *bounds: bounds
        events = []

        def patrol(folder):
            try:
                host.queue_context.replay_checkpoint = {"next_subroute": 1}
                raise RouteNavigationError("lost position")
            finally:
                events.append("released")

        host.run_patrol = patrol
        host.click = lambda box: events.append(box)
        run = host.queue.acquire(member.id, time.time())
        with patch("src.tasks.onetime.super_queue_task.patrol_store") as store:
            store.load.return_value = SimpleNamespace(directory=self.root, runnable=True)
            host._run_member(run)
        self.assertEqual(events, ["released", host.safe_box])
        self.assertEqual(host.next_frame.call_count, 2)
        self.assertEqual((run.phase, run.attempts), ("retry", 1))
        self.assertEqual(run.checkpoint, {"next_subroute": 1})
        host.ensure_main.assert_called_once()

    def test_recovery_does_not_replay_a_task_or_disturb_protected_exits(self):
        host = self.host
        host.next_frame = Mock(return_value=object())
        host.click = Mock()
        host._load(Plan((self.member,), production=False))
        self.child.run.side_effect = TimeoutError()
        host._run_member(host.queue.acquire(self.member.id, time.time()))
        self.child.run.assert_called_once()
        host.next_frame.assert_called_once()
        host.click.assert_not_called()
        self.assertFalse(host.queue.state.runs)
        self.assertEqual(host.queue.state.history[self.member.id].result, "failed")

        for error in (TaskDisabledException, RouteInputReleaseError, ReviewRequired):
            with self.subTest(error=error):
                host._load(Plan((self.member,), production=False))
                self.child.run.side_effect = error()
                with self.assertRaises(error):
                    host._run_member(host.queue.acquire(self.member.id, time.time()))
                host.next_frame.assert_called_once()

    def test_hidden_entries_and_unarmed_launch(self):
        names = [n for _, n in config["onetime_tasks"]]
        self.assertEqual(names[6:8], ["SuperQueueTask", "HomeProductionTask"])
        self.assertFalse({"RunRouteTask", "RunPatrolTask"}.intersection(names))
        self.assertEqual(list(registered(self.executor).values()), [self.child])
        for task in (self.host, self.production):
            with self.assertRaises(ValueError):
                task.run()
        self.host.ensure_main.assert_not_called()

    def test_task_config_isolated_and_failure_finishes_the_row(self):
        host = self.host
        original = self.child.config

        def work():
            self.assertEqual(self.child.config, {"count": 4})
            self.child.config["count"] = 99
            raise RuntimeError("no receipt")

        self.child.run.side_effect = work
        host._load(Plan((self.member,)))
        run = host.queue.acquire(self.member.id, time.time())
        host._run_member(run)
        self.assertIs(original, self.child.config)
        self.assertEqual(original, {"count": 2})
        self.assertNotIn("queue_context", vars(self.child))
        self.child.ensure_main.assert_called_once()
        self.assertFalse(host.queue.state.runs)
        self.assertEqual(host.queue.state.history[self.member.id].result, "failed")
        self.assertIsNone(host.queue.select(time.time()))

    def test_queue_suppresses_inline_crafting_even_with_explicit_overrides(self):
        for cls, key in ((HomeInventoryTask, "自动开始制作"),):
            task = cls(self.executor, self.app)
            original = task.config = dict(task.default_config)
            task.ensure_main = Mock()
            self.executor.onetime_tasks.append(task)
            member = Member("task", f"{cls.__module__}.{cls.__name__}", options={key: True})
            for production in (True, False):
                with self.subTest(task=cls.__name__, production=production):
                    self.host._load(Plan((member,), production=production))
                    seen = []
                    task.run = lambda **_: seen.append((task.config[key], vars(task)["queue_production"]))
                    self.host._run_member(self.host.queue.acquire(member.id, time.time()))
                    self.assertEqual(seen, [(False, production)])
                    self.assertIs(task.config, original)
                    self.assertTrue(original[key])
                    self.assertTrue(member.options[key])
                    self.assertNotIn("queue_context", vars(task))

    def test_waiting_order_never_blocks_other_home_steps(self):
        self.home.add_request(VirtualRecipe(((ITEM, 2),), "home.submit_orders"), 1, owner="home.orders")
        order = HomeDailyTask(self.executor, self.app)
        self.executor.onetime_tasks.append(order)
        member = Member("task", "src.tasks.onetime.home_daily_task.HomeDailyTask")
        self.host._load(Plan((self.member, member)))
        self.assertTrue(self.host._check_home())
        self.assertEqual(self.host.blocked, set())

    def test_production_progress_and_waiting_defer(self):
        self.host._load(Plan(threshold=120))
        ctx = MemberSession(self.host, self.host.queue, self.host.queue.acquire(PRODUCTION.id, time.time()))
        ctx.progress = Mock()
        eta = time.time() + 300
        self.home.apply_scan(0, {300000: 3}, 1)
        rid = self.home.add_request(ITEM, 1)

        def start_batch(*args, **kwargs):
            recipe = ITEM_RECIPES[ITEM]
            self.home.confirm_start(rid, ITEM, recipe, recipe.buildings[0], 1, {300000: 3}, eta)
            return "waiting", eta

        with patch("src.tasks.home_production.run_once", side_effect=start_batch) as run:
            self.assertEqual(self.host._produce(ctx), Defer(eta, {}))
        run.assert_called_once()
        ctx.progress.assert_called_once()
        ctx.progress.reset_mock()
        with patch("src.tasks.home_production.run_once", return_value=("waiting", eta)):
            self.assertEqual(self.host._produce(ctx), Defer(eta, {}))
        ctx.progress.assert_not_called()

    def test_sale_can_wake_queue_without_enabling_production_or_losing_account(self):
        self.child.uses_home = True
        self.host._load(Plan((self.member,), production=False, account="first"))
        window = self.host.sale_window = Mock()
        window.next_at.return_value = time.time() - 5
        self.assertTrue(self.host._check_home())
        queue = self.host.queue
        ctx = MemberSession(self.host, queue, queue.acquire(PRODUCTION.id, time.time()))
        seen = []
        with (
            patch(
                "src.tasks.home_production.process_sales",
                side_effect=lambda task, t, *a, **kw: seen.append((task.current_account_id, t.account, kw["window"])),
            ),
            patch("src.tasks.home_production.run_once") as run,
        ):
            self.assertEqual(self.host._execute(ctx), Done())
        run.assert_not_called()
        uid = accounts.account_key("first")
        self.assertEqual(seen, [(uid, uid, window)])
        self.assertEqual(self.host.current_account_id, "")
        self.assertFalse(queue.state.plan.production)
        window.next_at.return_value = time.time() + 300
        self.assertFalse(self.host._check_home())

    def test_queue_defers_until_earlier_sale_and_wakes_waiting_work(self):
        self.host._load(Plan(threshold=120))
        queue = self.host.queue
        now = time.time()
        ctx = MemberSession(self.host, queue, queue.acquire(PRODUCTION.id, now))
        window = self.host.sale_window = Mock()
        window.next_at.return_value = now + 300
        with patch("src.tasks.home_production.run_once", return_value=("waiting", now + 3600)):
            self.assertEqual(self.host._produce(ctx), Defer(now + 300, {}))
        queue.apply(ctx.run, Defer(now + 300, {}), now)
        window.next_at.return_value = now
        self.assertTrue(self.host._check_home())
        self.assertEqual(queue.select(time.time(), production=True), PRODUCTION.id)

    def test_production_short_wait_reuses_scanned_and_skip_defers(self):
        self.host._load(Plan(threshold=120))
        ctx = MemberSession(self.host, self.host.queue, self.host.queue.acquire(PRODUCTION.id, time.time()))
        ctx.should_yield = Mock(return_value=True)
        now = [100.0]
        self.host.sleep.side_effect = lambda dt: now.__setitem__(0, now[0] + dt)
        with (
            patch("src.tasks.onetime.super_queue_task.time.time", side_effect=lambda: now[0]),
            patch("src.tasks.home_production.run_once", side_effect=[("waiting", 102.0), ("done", None)]) as run,
        ):
            self.assertEqual(self.host._produce(ctx), Done())
        self.assertIs(run.call_args_list[0].kwargs["scanned"], run.call_args_list[1].kwargs["scanned"])
        self.assertEqual(self.host.sleep.call_count, 2)
        ctx.should_yield.assert_not_called()
        self.host.skip_id = ctx.run.id
        with (
            patch("src.tasks.onetime.super_queue_task.time.time", return_value=100.0),
            patch("src.tasks.home_production.run_once", return_value=("waiting", 102.0)),
        ):
            self.assertEqual(self.host._produce(ctx), Defer(105.0, {}))

    def test_stopping_mid_task_then_launching_same_or_edited_plan_starts_fresh(self):
        other = Member("task", self.member.target, options={"count": 7})
        plan = Plan((self.member, other), production=False)
        seen = []

        def work():
            seen.append(self.child.config["count"])
            if len(seen) == 2:
                raise TaskDisabledException()

        self.child.run.side_effect = work
        self.host.pending_plan = plan
        with self.assertRaises(TaskDisabledException):
            self.host.run()
        self.assertFalse(self.host.snapshot.runs)
        self.assertEqual(self.host.snapshot.history[other.id].result, "stopped")
        self.assertEqual(self.host.snapshot.events[-1][1:3], [other.id, "stopped"])
        self.executor.device_manager.config["preferred"] = "other"
        for next_plan in (plan, Plan((other, self.member), production=False)):
            self.host.pending_plan = next_plan
            self.host.trial = True
            self.host.run()
        self.assertEqual(seen, [4, 7, 4, 7, 7, 4])
        self.assertEqual(self.host.snapshot.cycle, 1)
        self.assertFalse(self.timing.exists())

    def test_timed_occurrence_is_saved_before_the_task_runs_even_if_stopped(self):
        now = datetime(2026, 12, 15, 8, tzinfo=UTC).timestamp()
        timed = replace(self.member, schedule=Schedule())
        plan = Plan((timed,), offset=0, production=False)
        saved = []

        def interrupt():
            saved.append(TimingStore(plan).load()[timed.id].last_slot)
            raise TaskDisabledException()

        self.child.run.side_effect = interrupt
        self.host.loop = Mock(return_value=[None])
        self.host.pending_plan = plan
        with patch("time.time", return_value=now + 1), self.assertRaises(TaskDisabledException):
            self.host.run()
        self.assertEqual(saved, [now])
        self.host._load(plan)
        self.assertFalse(self.host.queue.state.runs)
        self.assertIsNone(self.host.queue.select(now + 300))
        self.assertEqual(self.host.queue.select(now + 86400), timed.id)

    def test_transient_write_failure_retries_only_the_timing_write(self):
        from src.super_queue.store import atomic_write

        member = replace(self.member, cooldown=3600)
        plan = Plan((member,), production=False)
        writes = []

        def save(path, payload):
            writes.append(payload)
            if len(writes) in (1, 3):
                raise PermissionError("locked")
            atomic_write(path, payload)

        def work():
            self.assertEqual(TimingStore(plan).load()[member.id].start, self.host.queue.state.history[member.id].start)

        self.host._load(plan)
        run = self.host.queue.acquire(member.id, time.time())
        self.child.run.side_effect = work
        with patch("src.super_queue.store.atomic_write", side_effect=save):
            self.host._run_member(run)
        self.assertEqual(len(writes), 4)
        self.assertEqual(writes[::2], writes[1::2])
        self.assertIsNotNone(TimingStore(plan).load()[member.id].end)
        self.child.run.assert_called_once()
        self.assertEqual(self.host.queue.state.history[member.id].result, "done")

    def test_permanent_timing_failure_prevents_dispatch_and_still_clears_host(self):
        member = replace(self.member, cooldown=300)
        self.host.pending_plan = Plan((member,), production=False)
        with patch("src.super_queue.store.atomic_write", side_effect=OSError("locked")), self.assertRaises(OSError):
            self.host.run()
        self.child.run.assert_not_called()
        self.assertFalse(self.host.snapshot.runs)
        self.assertIsNone(self.host._queue)
        self.assertIsNone(self.host._timing)
        self.assertIn("locked", self.host.snapshot.history[member.id].detail)

    def test_trial_ignores_and_preserves_formal_cooldown(self):
        member = replace(self.member, cooldown=3600)
        plan = Plan((member,), production=False)
        self.host._load(plan)
        self.host._run_member(self.host.queue.acquire(member.id, time.time()))
        before = self.timing.read_bytes()
        self.host.trial = True
        self.host.pending_plan = plan
        self.host.run()
        self.assertEqual(self.child.run.call_count, 2)
        self.assertEqual(self.timing.read_bytes(), before)
        self.host._load(plan)
        self.assertIsNone(self.host.queue.select(time.time()))

    def test_task_defer_wake_and_cooperative_skip(self):
        self.child.ensure_main_on_start = False
        self.child.run.side_effect = [Defer(time.time() + 60, {"pos": 5}), Done()]
        self.host._load(Plan((self.member,)))
        q = self.host.queue
        now = time.time()
        run = q.acquire(self.member.id, now)
        self.host._run_member(run)
        self.assertEqual(run.entry, Entry.WAKE)
        self.assertIsNone(q.select(now))
        self.host._run_member(q.acquire(self.member.id, now + 65))
        self.child.ensure_main.assert_not_called()
        self.assertFalse(q.state.runs)

        def work():
            ctx = self.child.queue_context
            self.host.skip_id = ctx.run.id
            self.assertTrue(ctx.boundary({"next": 3}))

        self.child.run.side_effect = work
        self.host._run_member(q.acquire(self.member.id, now + 80))
        self.assertFalse(q.state.runs)
        self.assertEqual(q.state.history[self.member.id].result, "skipped")

    def test_trial_orders_persist_with_owner_scoped_to_plan_and_member(self):
        item = next(iter(FOOD_PRIORITIES))
        order = Member("order", str(item), options={"quantity": 2})
        plan = Plan((order,))
        for current in (plan, plan, Plan((order,))):
            self.host.pending_plan = current
            self.host.trial = True
            self.host.run()
        requests = self.home.read()["requests"]
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0]["owner"], f"queue/{plan.id}/{order.id}")
        self.assertEqual((requests[0]["item"], requests[0]["quantity"]), (item, 2))
        self.host.ensure_main.assert_not_called()
        with self.assertRaises(ValueError):
            Member("order", "-1")

    def test_daily_starts_outer_production_then_continues_even_during_a_short_wait(self):
        daily: Any = DailyTask(self.executor, self.app)
        daily.config = {**daily.default_config, "生成汇总文件": False}
        daily.ensure_main = Mock()
        daily.log_info = Mock()
        daily.incubate.run = Mock()
        self.executor.onetime_tasks.append(daily)

        def submit(**kwargs):
            self.home.add_request(ITEM, 1)
            return ProductionJob(self.home)

        daily.home_daily.run = Mock(side_effect=submit)
        member = Member("task", "src.tasks.onetime.daily_task.DailyTask")
        self.host._load(Plan((member,), threshold=120))
        q = self.host.queue
        self.host._run_member(q.acquire(member.id, time.time()))
        self.assertEqual(q.state.runs[member.id].phase, "yielded")
        daily.incubate.run.assert_not_called()
        self.assertEqual(q.select(time.time(), production=self.host._check_home()), PRODUCTION.id)
        due = time.time() + 30
        with patch("src.tasks.home_production.run_once", return_value=("waiting", due)) as advance:
            self.host._run_member(q.acquire(PRODUCTION.id, time.time()))
        advance.assert_called_once()
        self.assertEqual(q.state.runs[PRODUCTION.id].due, due)
        self.assertEqual(q.select(time.time(), production=self.host._check_home()), member.id)
        self.host._run_member(q.acquire(member.id, time.time()))
        daily.home_daily.run.assert_called_once()
        daily.incubate.run.assert_called_once()
        self.assertEqual(q.state.history[member.id].result, "done")
        self.assertEqual(q.state.runs[PRODUCTION.id].phase, "waiting")

    def test_daily_without_requests_does_not_preempt_its_own_remaining_tasks(self):
        daily: Any = DailyTask(self.executor, self.app)
        daily.config = {**daily.default_config, "生成汇总文件": False}
        daily.ensure_main = Mock()
        daily.log_info = Mock()
        daily.incubate.run = Mock()
        daily.home_daily.run = Mock(return_value=ProductionJob(self.home))
        self.executor.onetime_tasks.append(daily)
        member = Member("task", "src.tasks.onetime.daily_task.DailyTask")
        self.host._load(Plan((member,)))
        q = self.host.queue
        self.host._run_member(q.acquire(member.id, time.time()))
        daily.incubate.run.assert_called_once()
        self.assertEqual(q.state.history[member.id].result, "done")
        self.assertFalse(q.state.runs)
        self.assertIsNone(q.select(time.time(), above=0))

    def test_real_single_account_daily_resumes_without_repeating_or_resetting_account(self):
        daily: Any = DailyTask(self.executor, self.app)
        original = daily.config = dict(daily.default_config)
        daily.ensure_main = Mock()
        daily.log_info = Mock()
        accounts = []
        daily.home_daily.run = Mock(side_effect=lambda **_: accounts.append(daily.current_account_id))
        daily.incubate.run = Mock(side_effect=lambda: accounts.append(daily.current_account_id))
        daily.claim_daily.run = Mock(side_effect=lambda: accounts.append(daily.current_account_id))
        self.executor.onetime_tasks.append(daily)
        member = Member("task", "src.tasks.onetime.daily_task.DailyTask", options={"每日收菜": True})
        self.host._load(Plan((member,), production=False, account="first"))
        q = self.host.queue
        with (
            patch("src.tasks.onetime.daily_task.create_task_summary_report") as report,
        ):
            with patch.object(MemberSession, "should_yield", return_value=True):
                self.host._run_member(q.acquire(member.id, time.time()))
            self.assertEqual(accounts, ["first"])
            self.assertEqual(q.state.runs[member.id].phase, "yielded")
            report.assert_not_called()
            self.host._run_member(q.acquire(member.id, time.time()))
            report.assert_called_once()
        self.assertEqual(accounts, ["first", "first", "first"])
        self.assertEqual(q.state.history[member.id].result, "done")
        self.assertIs(daily.config, original)
        self.assertFalse(daily.config["每日收菜"])
        self.assertEqual(daily.current_account_id, "")

    def test_daily_returns_after_one_confirmed_step_and_restores_subtasks(self):
        self.child.config = {"a": True, "b": True}
        a, b = Mock(), Mock()
        host = self.host
        host._load(Plan((self.member,)))
        q = host.queue
        run = q.acquire(self.member.id, time.time())
        session = MemberSession(host, q, run)
        session.should_yield = Mock(return_value=True)
        self.child.queue_context = session
        first = DailyTaskRunner(self.child, [("a", a), ("b", b)])
        a.side_effect = lambda: first.home_issued.add(350000)
        first.run()
        a.assert_called_once()
        b.assert_not_called()
        assert isinstance(session.result, Yield)
        q.apply(run, session.result, time.time())
        self.child.queue_context = MemberSession(host, q, q.acquire(self.member.id, time.time()))
        runner = DailyTaskRunner(self.child, [("a", a), ("b", b)])
        runner.run()
        a.assert_called_once()
        b.assert_called_once()
        self.assertEqual(runner.task_status["success"], ["a", "b"])
        self.assertEqual(runner.home_issued, {350000})

    def test_member_timeout_uses_active_time(self):
        host = self.host
        host.active_time = Mock(return_value=0)
        host._load(Plan((self.member,)))
        q = host.queue
        run = q.acquire(self.member.id, time.time())
        ctx = MemberSession(host, q, run)
        host.active_time.return_value = 905
        with self.assertRaises(TimeoutError):
            ctx.check()
        self.assertEqual(run.active, 905)

    def test_equipment_schedules_production_and_blocks_multi_account_daily(self):
        self.home.add_request(50045, 1)
        daily = DailyTask(self.executor, self.app)
        self.executor.onetime_tasks.append(daily)
        member = Member("task", "src.tasks.onetime.daily_task.DailyTask", options={"多账户模式": True})
        self.host._load(Plan((member,)))
        self.assertTrue(self.host._check_home())
        self.assertIn(member.id, self.host.blocked)
        self.host._load(Plan((member,), production=False))
        self.assertFalse(self.host._check_home())

    def test_forge_targeting_occupied_raises_review_required(self):
        self.host._load(Plan())
        with (
            patch(
                "src.tasks.home_production.run_once",
                side_effect=ForgeTargetingOccupiedError("锻造定向槽非空，请清空后再试。"),
            ),
            self.assertRaisesRegex(ReviewRequired, "锻造定向槽非空"),
        ):
            self.host._run_member(self.host.queue.acquire(PRODUCTION.id, time.time()))

    def test_load_account_does_not_migrate_or_touch_another_account(self):
        other = HomeTerminal("a")
        other.add_request(ITEM, 1)
        before = (self.root / "home.json").read_bytes()
        self.host._load(Plan(production=True, account="b"))
        self.assertEqual(self.host.home_terminal.account, "b")
        self.assertFalse(self.host.home_terminal.read()["requests"])
        self.assertEqual((self.root / "home.json").read_bytes(), before)
        self.host.ensure_main.assert_not_called()

    def test_missing_route_is_isolated_and_later_tasks_continue(self):
        invalid = Member("route", "not-found")
        self.host._load(Plan((invalid, self.member)))
        q = self.host.queue
        with patch("src.tasks.onetime.super_queue_task.route_store") as store:
            store.load.side_effect = FileNotFoundError()
            self.host._run_member(q.acquire(invalid.id, time.time()))
        self.assertTrue(q.state.history[invalid.id].isolated)
        self.assertEqual(q.select(time.time()), self.member.id)
        self.host.ensure_main.assert_not_called()

    def test_yielded_or_deferred_member_is_discarded_on_stop(self):
        for outcome in (Yield({"next": 3}), Defer(time.time() + 3600, {"pos": 7})):
            with self.subTest(result=outcome):
                plan = Plan((self.member,), production=False)
                self.child.run.return_value = outcome
                self.host.pending_plan = plan
                self.host.sleep.side_effect = TaskDisabledException()
                with self.assertRaises(TaskDisabledException):
                    self.host.run()
                self.assertFalse(self.host.snapshot.runs)
                self.host._load(plan)
                q = self.host.queue
                fresh = q.acquire(self.member.id, time.time())
                self.assertEqual(fresh.entry, Entry.START)
                self.assertEqual(fresh.checkpoint, {})
                self.assertFalse(fresh.attempts)

    def test_route_yields_at_subroute_and_resumes_at_the_next(self):
        route = Member("route", "a")
        self.host._load(Plan((route,)))
        q = self.host.queue
        r = q.acquire(route.id, time.time())
        first = MemberSession(self.host, q, r)
        first.should_yield = Mock(return_value=True)
        s: Any = object.__new__(DefaultScheduler)
        s.task = self.host
        s.route = SimpleNamespace(subroutes=[SimpleNamespace(points=[1]), SimpleNamespace(points=[2])])
        self.enterContext(patch("src.route.default_scheduler._route_subroutes", return_value=s.route.subroutes))
        s.begin_subroute = Mock()
        s.go_to_point = Mock()
        self.host.queue_context = first
        s.run()
        assert isinstance(first.result, Yield)
        q.apply(r, first.result, time.time())
        self.host.queue_context = MemberSession(self.host, q, q.acquire(route.id, time.time()))
        s.run()
        self.assertEqual([c.args[0] for c in s.go_to_point.call_args_list], [0, 1])
        self.assertEqual(r.checkpoint, {"next_subroute": 1})

    def test_paused_or_stopped_cannot_advance_at_boundary(self):
        self.host._load(Plan((self.member,)))
        self.host._paused = True
        self.executor.sleep.side_effect = TaskDisabledException()
        with self.assertRaises(TaskDisabledException):
            self.host._dispatch()
        self.child.run.assert_not_called()

    def test_legacy_import_survives_bad_files_plans_and_empty_editor_rows(self):
        route = self.root / "RunRouteTask.json"
        route.write_text(json.dumps({"路线队列": ["valid", "", None, "valid"]}))
        named = self.root / "named.json"
        named.write_text(json.dumps({"": {}, "bad": {"queue": 1}, "usable": {"queue": ["missing"]}}))
        broken = self.root / "bad.json"
        broken.write_text("[")
        files = (route, named, broken)
        before = [f.read_bytes() for f in files]
        skipped = []
        plans = dict(legacy_plans(self.root, broken, named, skipped=skipped))
        self.assertEqual([m.target for m in plans["路线队列 · RunRouteTask.json"].members], ["valid", "valid"])
        self.assertEqual(plans["巡游队列 · usable"].members[0].target, "missing")
        self.assertEqual(len(skipped), 5)
        self.assertEqual(before, [f.read_bytes() for f in files])

    def test_legacy_import_preserves_order_and_source(self):
        old = self.root / "RunPatrolTask.json"
        old.write_text(json.dumps({"巡游队列": ["a", "b", "a"]}))
        before = old.read_bytes()
        plans = list(legacy_plans(self.root, self.root / "r", self.root / "p"))
        self.assertEqual([m.target for m in plans[0][1].members], ["a", "b", "a"])
        self.assertEqual(plans, list(legacy_plans(self.root, self.root / "r", self.root / "p")))
        self.assertEqual(before, old.read_bytes())

    def test_super_queue_respects_disabled_subroutes_for_route_and_patrol(self):
        from concurrent.futures import Future

        from src.core.subroute_settings import subroute_settings
        from src.data.game_map import map_catalog
        from src.patrol.store import PatrolPoint, PatrolStore
        from src.route.store import RoutePose, RouteStore

        settings_file = self.root / "configs" / "subroute_settings.json"
        self.enterContext(patch("src.core.user_data.SUBROUTE_SETTINGS_FILE", settings_file))

        rstore = RouteStore(self.root / "route")
        pstore = PatrolStore(self.root / "patrol")
        area1 = map_catalog()[100000]
        wp1 = area1.waypoint(1000003)
        area2 = map_catalog()[200000]
        wp2 = area2.waypoint(2000001)
        r1 = rstore.create("北线", area1, wp1, wp1.spawn_xz, type_id="shiny")
        r1 = rstore.save_segment(
            r1, 0, (RoutePose(r1.origin, False), RoutePose((r1.origin[0] + 15, r1.origin[1]), False))
        )
        r2 = rstore.create("南线", area2, wp2, wp2.spawn_xz, type_id="shiny")
        r2 = rstore.save_segment(
            r2, 0, (RoutePose(r2.origin, False), RoutePose((r2.origin[0] + 15, r2.origin[1]), False))
        )
        merged_route = rstore.merge("队列路线", [r1.directory.name, r2.directory.name], type_id="shiny")
        merged_route.meta_file.write_text(
            "from src.route import DefaultScheduler\nMETA = {'shiny': {'name': '测试', 'scheduler': DefaultScheduler}}\n",
            encoding="utf-8",
        )
        subroute_settings.set_enabled("route", merged_route, [False, True])

        p1 = pstore.create("巡1", 200000, 2000001)
        p1 = pstore.update(p1, points=(PatrolPoint(p1.origin[0] + 12, p1.origin[1]),))
        p2 = pstore.create("巡2", 100000, 1000003)
        p2 = pstore.update(p2, points=(PatrolPoint(p2.origin[0] + 12, p2.origin[1]),))
        merged_patrol = pstore.merge("队列巡游", [p1.directory.name, p2.directory.name])
        subroute_settings.set_enabled("patrol", merged_patrol, [True, False])

        # A Windows directory alias must use the same settings as the editor's original key.
        route_member = Member("route", merged_route.directory.name.upper())
        patrol_member = Member("patrol", merged_patrol.directory.name.upper())
        self.host._load(Plan((route_member, patrol_member), production=False))
        self.host.teleport_to = Mock(return_value=SimpleNamespace(area_id=200000, x=p1.origin[0], z=p1.origin[1]))
        self.host.replay_segment = Mock()
        self.host.rejoin_segment = Mock()
        self.host._can_drive = Mock(return_value=True)
        self.host._set_mounted = Mock(return_value=True)
        self.host._ensure_airborne = Mock()
        self.host._resting_position = Mock(return_value=p1.origin)
        self.host.next_frame = Mock(return_value=np.zeros((1080, 1920, 3), np.uint8))

        offline = Future()
        offline.set_result(None)
        with (
            patch("src.tasks.onetime.super_queue_task.route_store", rstore),
            patch("src.tasks.onetime.super_queue_task.patrol_store", pstore),
            patch("src.patrol.scheduler.request_map", return_value=offline),
            patch("src.patrol.scheduler.PatrolScheduler.approach"),
            patch("src.patrol.scheduler.PatrolScheduler.change_height"),
            patch("src.patrol.scheduler.PatrolScheduler.detect", return_value=()),
            patch("src.patrol.scheduler.save_report", return_value=self.root / "rep"),
        ):
            q = self.host.queue
            self.host._run_member(q.acquire(route_member.id, time.time()))
            self.assertEqual(q.state.history[route_member.id].result, "done")
            self.assertEqual(self.host.teleport_to.call_args_list, [((200000, 2000001),)])
            self.assertEqual([c.args[1] for c in self.host.replay_segment.call_args_list], [1])

            self.host.teleport_to.reset_mock()
            self.host._run_member(q.acquire(patrol_member.id, time.time()))
            self.assertEqual(q.state.history[patrol_member.id].result, "done")
            self.assertEqual(self.host.teleport_to.call_args_list, [((200000, 2000001),)])
            self.assertEqual(self.host.progress.completed, {0})

            # Disabling all subroutes isolates the member with a clear reason.
            subroute_settings.set_enabled("route", merged_route, [False, False])
            self.host._load(Plan((route_member,), production=False))
            q2 = self.host.queue
            self.host._run_member(q2.acquire(route_member.id, time.time()))
            self.assertEqual(q2.state.history[route_member.id].result, "failed")
            self.assertTrue(q2.state.history[route_member.id].isolated)
            self.assertEqual(q2.state.history[route_member.id].detail, "请先启用至少一条子路线。")


class GuiCase(QueueFixture):
    @classmethod
    def setUpClass(cls):
        cls.qt_app = QApplication.instance() or QApplication(["queue", "-platform", "offscreen"])

    def close_tab(self, tab):
        # CustomTab installs an application-wide touch filter. Destroy its owner
        # while the Python wrapper and this test's executor are still alive.
        tab.close()
        tab.deleteLater()
        self.qt_app.sendPostedEvents(tab, QEvent.Type.DeferredDelete)

    def setUp(self):
        super().setUp()
        with patch("ok.core.start_controller.Handler"):
            self.controller: Any = StartController({}, Event())
        self.app.start_controller = self.controller
        self.enterContext(patch.object(og, "app", self.app))
        self.enterContext(patch.object(og, "executor", self.executor))
        self.tab = SuperQueueTab(self.root / "plans.json")
        self.tab.executor = self.executor
        self.tab.resize(920, 650)
        self.tab.show()
        self.addCleanup(self.close_tab, self.tab)
        self.tab.set_plan(
            Plan((self.member, Member("order", str(ITEM)), Member("patrol", "missing", schedule=Schedule())))
        )

    def test_schedule_dialog_offers_queue_alongside_daily_and_emits_original_index(self):
        daily = DailyTask(self.executor, self.app)
        self.executor.onetime_tasks = [daily, self.child, self.host, self.production]
        dialog = CreateScheduleTaskDialog(self.tab)
        self.addCleanup(self.close_tab, dialog)
        self.assertEqual(dialog.tasks, [daily, self.host])
        dialog.task_combo.setCurrentIndex(1)
        self.assertEqual(dialog.task_combo.currentText(), "超级队列")
        created = Mock()
        dialog.task_created.connect(created)
        dialog.on_create()
        created.assert_called_once()
        name, index = created.call_args.args[:2]
        self.assertEqual((name, index), ("超级队列", 3))
        self.assertEqual(ScheduleTaskTab._task_identifier(index), "src.tasks.onetime.super_queue_task.SuperQueueTask")

    def test_account_editor_only_persists_changes_for_the_edited_account(self):
        accounts.sync_account_list_text("first\nsecond")
        daily = DailyTask(self.executor, self.app)
        daily.config = dict(daily.default_config)
        self.executor.onetime_tasks.append(daily)
        tab = AccountConfigTab()
        self.addCleanup(self.close_tab, tab)
        tab.executor = self.executor
        tab.sync_from_source()
        self.assertIs(tab.current_task, daily)
        tab.account_selector.setCurrentIndex(1)
        self.assertEqual(accounts.list_accounts(), [])
        config = tab.current_virtual_config
        assert config is not None
        self.assertNotIn("多账户模式", config)
        config["委托每日"] = True
        tab.account_selector.setCurrentIndex(0)
        self.assertFalse(daily.config["委托每日"])
        self.assertEqual(accounts.get_account_task_overrides("first", "DailyTask"), {})
        self.assertTrue(accounts.get_account_task_overrides("second", "DailyTask")["委托每日"])

    def test_terminal_targets_include_game_priorities(self):
        choices = self.tab.choices("order")
        for key, mode in FOOD_PRIORITIES.items():
            self.assertIn("优先高品质食材" if mode == "high" else "优先低品质食材", choices[str(key)])

    def test_failed_trial_does_not_block_the_next_plan(self):
        self.host.trial = True
        self.host.pending_plan = Plan((self.member,), production=False)
        self.child.run.side_effect = RuntimeError("failed")
        self.host.run()
        self.child.run.assert_called_once()
        self.tab._tick()
        assert self.tab.preview is not None
        self.assertEqual(self.tab.preview.history[self.member.id].result, "failed")
        self.assertTrue(self.tab.start.isEnabled())
        self.assertTrue(self.tab.trial.isEnabled())
        self.tab.set_plan(Plan((Member("route", "other"),), production=False))
        for button in (self.tab.start, self.tab.trial):
            button.click()
            self.assertEqual(self.host.pending_plan, self.tab.plan)
            self.assertIsNone(self.tab.preview)
            self.tab.stop.click()

    def test_trial_shows_the_result_without_setting_a_cooldown(self):
        member = Member("task", self.member.target, cooldown=3600)
        self.tab.set_plan(Plan((member,), production=False))
        self.host.pending_plan = self.tab.plan
        self.host.trial = True
        self.host.run()
        self.tab._tick()
        for page, status in (("active", "已完成"), ("loop", "—")):
            self.tab.tabs.set_current(page)
            due = self.tab.table.item(0, 4)
            result = self.tab.table.item(0, 5)
            assert due is not None and result is not None
            self.assertEqual((due.text(), result.text()), ("—", status))
        self.assertFalse(self.timing.exists())

    def test_sale_only_visit_is_visible_in_history_without_enabling_production(self):
        plan = Plan((self.member,), production=False)
        self.tab.set_plan(plan)
        self.host._load(plan)
        queue = self.host.queue
        queue.wake_home(time.time())
        queue.apply(queue.acquire(PRODUCTION.id, time.time()), Done(), time.time())
        self.host._publish()
        self.tab._tick()
        for page, row in (("active", 1), ("events", 0)):
            self.tab.tabs.set_current(page)
            name = self.tab.table.item(row, 1)
            assert name is not None
            self.assertEqual(name.text(), "定时收菜出售")
        self.assertFalse(self.tab.plan.production)

    def test_editor_previews_next_due_time_from_saved_history(self):
        now = datetime(2026, 12, 15, 8, tzinfo=UTC).timestamp()
        timed = replace(self.member, schedule=Schedule())
        interval = Schedule("interval", "08:00", "2026-12-15", interval=60)
        cooling = Member("task", self.member.target, schedule=interval, cooldown=610)
        loop = Member("task", self.member.target, cooldown=600)
        plan = Plan((timed, cooling, loop), offset=0, production=False)
        with patch("time.time", return_value=now):
            self.host._load(plan)
            for row in plan.members:
                self.host._run_member(self.host.queue.acquire(row.id, now))
        with patch("time.time", return_value=now + 300):
            self.tab.set_plan(plan)
            for page, index, delay in (("timed", 0, 86400), ("timed", 1, 660), ("loop", 0, 600)):
                self.tab.tabs.set_current(page)
                due = self.tab.table.item(index, 4)
                status = self.tab.table.item(index, 5)
                assert due is not None and status is not None
                self.assertEqual(due.text(), time.strftime("%m-%d %H:%M:%S", time.localtime(now + delay)))
                self.assertIn(time.strftime("%m-%d %H:%M:%S", time.localtime(now)), status.text())

    def test_old_runtime_files_are_ignored_and_untouched(self):
        from contextlib import chdir

        self.enterContext(chdir(self.root))
        folder = self.root / "user_data" / "super_queue"
        folder.mkdir(parents=True)
        files = ("runtime.json", "runtime.previous.json", "runtime.trial.json", "runtime.hold")
        for name in files:
            (folder / name).write_bytes(b"old state")
        self.tab.set_plan(Plan((self.member,), production=False))
        self.tab.start.click()
        self.assertEqual(self.host.pending_plan, self.tab.plan)
        self.tab.stop.click()
        self.host.pending_plan = self.tab.plan
        self.host.trial = True
        self.host.run()
        self.child.run.assert_called_once()
        self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, dict.fromkeys(files, b"old state"))

    def test_cancel_editor_then_launch_queue(self):
        from ok.ui.qt.tasks.tasks_page import stop_task

        from src.gui.route_tab import start_single_route

        start_single_route(self.host, self.tab, "example")
        self.assertTrue(self.controller.is_task_pending(self.host))
        stop_task(self.host)
        self.tab.start.click()
        self.assertTrue(self.controller.is_task_pending(self.host))
        self.assertEqual(self.host.pending_plan, self.tab.plan)
        self.assertIsNone(self.host.single_route_key)
        self.assertTrue(self.tab.stop.isEnabled())
        self.tab.stop.click()

    def test_launch_once_cancel_pending_and_conflict(self):
        self.tab.start.click()
        self.tab.start.click()
        self.assertTrue(self.controller.is_task_pending(self.host), self.tab.message.text())
        self.controller.handler.post.assert_called_once()
        self.assertTrue(self.tab.stop.isEnabled())
        self.tab.stop.click()
        self.assertFalse(self.controller.is_task_pending(self.host))
        self.assertIsNone(self.host.pending_plan)
        self.production._enabled = True
        self.tab.start.click()
        self.assertFalse(self.controller.is_task_pending(self.host))

    def test_table_uses_themed_header_and_numbered_rows_without_select_all_corner(self):
        self.addCleanup(theme.set_theme, theme.mode)
        theme.install(self.tab)
        self.addCleanup(theme.uninstall, self.tab)
        table = self.tab.table
        for mode in (Theme.DARK, Theme.LIGHT):
            theme.set_theme(mode)
            for page in ("loop", "timed", "active", "events"):
                with self.subTest(theme=mode, page=page):
                    self.tab.tabs.set_current(page)
                    self.qt_app.processEvents()
                    self.assertFalse(table.isCornerButtonEnabled())
                    self.assertTrue(table.verticalHeader().isHidden())
                    image = table.grab().toImage()
                    self.assertEqual(
                        image.pixelColor(QPoint(11, 6) * image.devicePixelRatio()), theme.color("surface_alt")
                    )
                    for row in range(table.rowCount()):
                        number = table.item(row, 0)
                        assert number is not None
                        self.assertEqual(number.text(), str(row + 1))
        self.tab.tabs.set_current("loop")
        table.setCurrentCell(1, 0)
        self.assertEqual(self.tab._key(), self.tab.plan.members[1].id)

    def test_edit_two_lanes_and_member_validation(self):
        self.assertEqual(self.tab.table.rowCount(), 2)
        self.tab.copy.click()
        self.assertEqual(len({m.id for m in self.tab.plan.members}), 4)
        self.tab.down.click()
        self.assertEqual(self.tab.plan.members[1].kind, "order")
        self.tab.remove.click()
        self.assertEqual(len(self.tab.plan.members), 3)
        self.tab.tabs.set_current("timed")
        self.assertEqual(self.tab.table.rowCount(), 1)
        row = self.tab.table.item(0, 1)
        assert row is not None
        self.assertIn("missing", row.text())
        dlg = MemberDialog(self.tab, self.member)
        self.addCleanup(dlg.deleteLater)
        dlg.open()
        dlg.options.setPlainText('{"bad":1}')
        dlg.tabs.set_current("schedule")
        self.qt_app.sendEvent(dlg, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
        self.assertTrue(dlg.isVisible())
        self.assertTrue(dlg.error.isVisible())
        self.assertTrue(dlg.options.isVisible())
        dlg.options.setPlainText('{"count":7}')
        self.assertFalse(dlg.error.isVisible())
        dlg.tabs.set_current("schedule")
        dlg.mode.setCurrentIndex(dlg.mode.findData("weekly"))
        self.assertTrue(dlg.weekday.isVisible())
        self.assertFalse(dlg.date.isVisible())
        dlg.ok_button.click()
        self.assertTrue(dlg.result())
        assert dlg.member and dlg.member.schedule
        self.assertEqual(dlg.member.id, self.member.id)
        self.assertEqual(dlg.member.schedule.mode, "weekly")
        self.assertEqual(dlg.member.options, {"count": 7})

    def test_home_member_placeholder_shows_effective_crafting_switch(self):
        for cls, key in ((HomeInventoryTask, "自动开始制作"),):
            task = cls(self.executor, self.app)
            self.executor.onetime_tasks.append(task)
            dlg = MemberDialog(self.tab, Member("task", f"{cls.__module__}.{cls.__name__}"))
            self.addCleanup(dlg.deleteLater)
            self.assertIs(json.loads(dlg.options.placeholderText())[key], False)
            self.assertIs(task.default_config[key], True)

    def test_add_member_pages_follow_dialog_theme(self):
        self.addCleanup(theme.set_theme, theme.mode)
        key = "12345678-1234-5678-9abc-123456789abc"
        with patch("src.gui.super_queue_tab._folders", return_value={key: "测试路线"}):
            dlg = MemberDialog(self.tab, timed=True)
        self.addCleanup(dlg.deleteLater)
        dlg.open()
        self.assertFalse(dlg.hint.isVisible())
        self.assertEqual(dlg.target.currentText(), "测试路线")
        self.assertEqual(dlg.target.toolTip(), key)
        for mode in (Theme.DARK, Theme.LIGHT):
            theme.set_theme(mode)
            for tab, field in (("member", dlg.target), ("strategy", dlg.cooldown), ("schedule", dlg.clock)):
                with self.subTest(theme=mode, tab=tab):
                    dlg.tabs.item(tab).click()
                    self.qt_app.processEvents()
                    self.assertTrue(field.isVisible())
                    image = dlg.panel.grab().toImage()
                    point = dlg.pages.stack.mapTo(dlg.panel, QPoint(2, 2))
                    self.assertEqual(image.pixelColor(point * image.devicePixelRatio()), theme.color("surface_alt"))
            label = dlg.form.labelForField(dlg.target)
            assert label is not None
            self.assertEqual(label.palette().windowText().color(), theme.color("text"))
        dlg.mode.setCurrentIndex(dlg.mode.findData("interval"))
        dlg.interval.setValue(90)
        self.qt_app.sendEvent(dlg, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
        self.assertTrue(dlg.result())
        assert dlg.member and dlg.member.schedule
        self.assertEqual(dlg.member.target, key)
        self.assertEqual(dlg.member.schedule.interval, 90)

    def test_add_member_resizes_for_optional_fields_and_scrolls_in_small_window(self):
        with patch("src.gui.super_queue_tab._folders", side_effect=[{}, {"patrol": "巡游"}]):
            dlg = MemberDialog(self.tab)
            self.addCleanup(dlg.deleteLater)
            dlg.open()
            self.assertTrue(dlg.hint.isVisible())
            self.assertFalse(dlg.ok_button.isEnabled())
            dlg.kind.setCurrentIndex(dlg.kind.findData("patrol"))
            self.assertTrue(dlg.ok_button.isEnabled())
            self.assertFalse(dlg.hint.isVisible())
        dlg.kind.setCurrentIndex(dlg.kind.findData("order"))
        self.qt_app.processEvents()
        self.assertFalse(hasattr(dlg, "target_search"))
        self.assertIsInstance(dlg.target, SearchableChoiceBox)
        self.assertTrue(dlg.target.isEditable())
        target_view = dlg.target.view()
        self.assertIsInstance(target_view, QListView)
        assert isinstance(target_view, QListView)
        self.assertTrue(target_view.uniformItemSizes())
        self.assertTrue(dlg.target.popup_view().uniformItemSizes())
        self.assertTrue(dlg.kiln.isVisible())
        self.assertLess(dlg.quantity.geometry().bottom(), dlg.kiln.y())
        target_edit = dlg.target.lineEdit()
        assert target_edit is not None
        target_edit.setText("ruanmub")
        self.assertEqual(dlg.target.currentData(), "350000")
        self.assertEqual(dlg.target.currentData(Qt.ItemDataRole.DisplayRole), "软木板")
        target_edit.setText("普通派派粉")
        self.assertEqual(dlg.target.currentData(), "1400601")
        self.assertEqual(dlg.target.currentData(Qt.ItemDataRole.DisplayRole), "普通派派粉 · 1★")
        self.assertEqual(self.tab.choices("order")["1400601"], "普通派派粉 · 1★")
        self.assertEqual(self.tab.choices("order")["1400605"], "臻品派派粉 · 5★")
        self.assertTrue(dlg.ok_button.isEnabled())
        target_edit.setText("zzzz_nonexistent")
        self.assertEqual(dlg.target.count(), 0)
        self.assertIsNone(dlg.target.currentData())
        self.assertTrue(dlg.target.isEnabled())
        self.assertFalse(dlg.ok_button.isEnabled())
        self.assertTrue(dlg.hint.isVisible())
        self.assertEqual(dlg.hint.text(), "没有匹配的物品")
        target_edit.setText("")
        self.assertIsNone(dlg.target.currentData())
        self.assertFalse(dlg.ok_button.isEnabled())
        self.assertFalse(dlg.hint.isVisible())
        # Missing saved order target keeps the unavailable-target hint visible.
        missing_dlg = MemberDialog(self.tab, Member("order", "999999"))
        self.addCleanup(missing_dlg.deleteLater)
        missing_dlg.open()
        self.qt_app.processEvents()
        self.assertFalse(missing_dlg.ok_button.isEnabled())
        self.assertTrue(missing_dlg.hint.isVisible())
        self.assertEqual(missing_dlg.hint.text(), "没有可用目标，请检查配置。")
        missing_dlg.close()
        dlg.kind.setCurrentIndex(dlg.kind.findData("task"))
        self.qt_app.processEvents()
        self.assertFalse(dlg.target.isEditable())
        self.assertTrue(dlg.options.isVisible())
        self.assertFalse(dlg.kiln.isVisible())
        self.assertEqual(dlg.pages.verticalScrollBar().maximum(), 0)
        self.assertLess(dlg.options.geometry().bottom(), dlg.enabled.y())
        self.tab.resize(600, 450)
        self.qt_app.processEvents()
        self.assertTrue(dlg.rect().contains(dlg.panel.geometry()))
        self.assertGreater(dlg.pages.verticalScrollBar().maximum(), 0)
        self.assertLess(dlg.pages.geometry().bottom(), dlg.ok_button.y())
        dlg.pages.verticalScrollBar().setValue(100)
        dlg.tabs.set_current("schedule")
        self.assertEqual(dlg.pages.verticalScrollBar().value(), 0)
        self.assertTrue(dlg.mode.isVisible())
        self.assertFalse(dlg.clock.isVisible())

    def test_production_defaults_on_but_respects_saved_opt_out_and_trial(self):
        self.assertTrue(self.tab.plan.production)
        self.tab.trial.click()
        self.host._load(self.host.pending_plan)
        trial = self.host.queue.state.plan
        self.assertFalse(trial.production)
        self.assertEqual(trial.members, self.tab.plan.members[:2])
        self.tab.stop.click()
        self.assertTrue(self.tab.plan.production)
        save_plan("manual", Plan(production=False), self.tab.plans)
        self.tab.set_plan(load_plan("manual", self.tab.plans))
        self.assertFalse(self.tab.plan.production)

    def reopen_tab(self):
        tab = SuperQueueTab(self.tab.plans)
        self.addCleanup(self.close_tab, tab)
        tab.executor = self.executor
        tab.show()
        return tab

    def test_reopen_restores_last_saved_or_opened_plan_without_starting(self):
        saved = self.tab.plan
        other = Plan((self.member,), production=False)
        save_plan("夜间", other, self.tab.plans)
        with patch("src.gui.super_queue_tab.choose_plan_name", return_value="日常"):
            self.tab._save()
        self.tab.copy.click()
        self.tab.hide()
        self.tab.show()
        self.assertEqual(len(self.tab.plan.members), len(saved.members) + 1)
        tab = self.reopen_tab()
        self.assertEqual((tab.title.text(), tab.plan), ("日常", saved))
        self.assertEqual(tab.table.rowCount(), 2)

        before = self.tab.plans.read_bytes()
        with patch("src.gui.super_queue_tab.choose_plan_name", return_value="夜间"):
            self.tab._open()
        with (
            patch("src.gui.super_queue_tab.choose_plan_name", return_value="日常"),
            patch("src.gui.super_queue_tab.confirm_overwrite", return_value=False),
        ):
            self.tab._save()
        tab = self.reopen_tab()
        self.assertEqual((tab.title.text(), tab.plan), ("夜间", other))
        self.assertEqual(self.tab.plans.read_bytes(), before)
        self.assertIsNone(self.host.pending_plan)
        self.controller.handler.post.assert_not_called()

    def test_missing_or_invalid_last_plan_falls_back_to_new_plan(self):
        with patch("src.gui.super_queue_tab.choose_plan_name", return_value="日常"):
            self.tab._save()
        for data in ('{"日常": {}}', "{", "{}"):
            with self.subTest(data=data):
                self.tab.plans.write_text(data, encoding="utf-8")
                tab = self.reopen_tab()
                self.assertEqual(tab.title.text(), "新方案")
                self.assertFalse(tab.plan.members)
                self.assertEqual(self.tab.plans.read_text(encoding="utf-8"), data)

    def test_bad_selection_can_be_replaced_and_imported_drafts_do_not_change_it(self):
        plan = self.tab.plan
        save_plan("日常", plan, self.tab.plans)
        selection = queue_selection_file(self.tab.plans)
        selection.write_text('{"plan": []}', encoding="utf-8")
        tab = self.reopen_tab()
        self.assertEqual(tab.title.text(), "新方案")
        with patch("src.gui.super_queue_tab.choose_plan_name", return_value="日常"):
            tab._open()
        with (
            patch("src.gui.super_queue_tab.legacy_plans", return_value=[("旧路线", Plan())]),
            patch("src.gui.super_queue_tab.choose_plan_name", return_value="旧路线"),
        ):
            tab._import()
        self.assertEqual(tab.title.text(), "旧路线")
        self.assertEqual(self.reopen_tab().plan, plan)

    def test_overwrite_confirmation_and_failed_save_leave_file_unchanged(self):
        path = self.tab.plans
        original = Plan()
        save_plan("a", original, path)
        with (
            patch("src.gui.super_queue_tab.choose_plan_name", return_value="a"),
            patch("src.gui.super_queue_tab.confirm_overwrite", return_value=False),
        ):
            self.tab._save()
        self.assertEqual(load_plan("a", path), original)
        with patch("src.core.queue_plans.os.replace", side_effect=OSError), self.assertRaises(OSError):
            save_plan("a", self.tab.plan, path, overwrite=True)
        self.assertEqual(load_plan("a", path), original)

    def test_order_member_supports_equipment_and_validates_quantity(self):
        with self.assertRaises(ValueError):
            Member("order", "50045", options={"quantity": 1000})
        self.assertIn("50045", self.tab.choices("order"))
        dlg = MemberDialog(self.tab)
        self.addCleanup(dlg.deleteLater)
        dlg.open()
        dlg.kind.setCurrentIndex(dlg.kind.findData("order"))
        self.qt_app.processEvents()
        self.assertTrue(dlg.kiln.isVisible())
        dlg.target.select_key("50045")
        self.qt_app.processEvents()
        self.assertFalse(dlg.kiln.isVisible())
        self.assertEqual(dlg.quantity.spin_box.maximum(), 999)
        dlg.quantity.setValue(3)
        dlg.ok_button.click()
        self.assertTrue(dlg.result())
        assert dlg.member is not None
        self.assertEqual(dlg.member.options, {"quantity": 3, "kiln": False})
        self.host.pending_plan = Plan((dlg.member,), production=False)
        self.host.trial = True
        self.host.run()
        (req,) = self.home.read()["requests"]
        self.assertEqual((req["item"], req["quantity"]), (50045, 3))
