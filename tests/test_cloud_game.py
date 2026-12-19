import threading
import time
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from ok.task.exceptions import TaskDisabledException

from cloud.route import SuperQueueTask
from cloud.route_recovery import CloudRouteStalled, ShinyProgress
from cloud.stream_recovery import CloudStreamInterrupted, recover_stream
from src.combat import CombatTeamError
from src.interaction.cloud_game import (
    CLOUD_SCROLL_CHUNK_TICKS,
    CLOUD_WHEEL_TICK_BUDGET,
    CloudInteraction,
    cloud_scroll_budget,
    key_fields,
)
from src.interaction.key_mapping import key_mapping
from src.route.base_scheduler import RoutePause
from src.route.navigation import RouteNavigationError, RouteNavigationMixin, RoutePathBlocked
from src.route.store import RoutePose


class CloudTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(key_mapping, "_bindings", {}))

    def test_flash_tap_bounds_cloud_rpc_and_releases_on_cancellation(self):
        session = SimpleNamespace(call=Mock(return_value=True))
        capture = SimpleNamespace(connected=lambda: True, session=session)
        interaction = CloudInteraction(capture, hwnd_window=None)
        wait = Mock(return_value=True)
        with patch("src.interaction.cloud_game.time.monotonic", return_value=1.0):
            self.assertTrue(interaction.tap_flash_control("mouse_right", "right", 0.08, 0.25, wait))
        fields = {"x": 960, "y": 540, "button": "right", "clickCount": 1}
        self.assertEqual(
            session.call.call_args_list,
            [
                call("mouse", type="mousePressed", key_deadline=1.25, timeout=0.25, **fields),
                call("mouse", type="mouseReleased", timeout=0.25, **fields),
            ],
        )
        wait.assert_called_once_with(0.08)

    def test_only_queue_launch_enables_cloud_recovery(self):
        from src.super_queue.model import Plan
        from src.tasks.onetime.super_queue_task import SuperQueueTask as Native

        for plan in (None, Plan()):
            task = SuperQueueTask(Mock(), SimpleNamespace(tr=str))
            task.pending_plan = plan

            def check(t=task, expected=plan is not None):
                self.assertEqual(t._repeat_queue, expected)
                raise TaskDisabledException()

            with patch.object(Native, "run", side_effect=check), self.assertRaises(TaskDisabledException):
                task.run()
            self.assertFalse(task._repeat_queue)

    def test_confirmed_error_exhausts_refresh_budget_without_waiting_out_the_login_timeout(self):
        task = Mock()
        task._repeat_queue = True
        now = [0]
        task.active_time.side_effect = lambda: now[0]

        def ticks(**kwargs):
            for now[0] in range(301):
                yield

        task.loop = ticks

        def page(session, action="read", phase=None):
            return "reloading" if action == "reload" else "error"

        with patch("cloud.stream_recovery._page", side_effect=page) as read, self.assertRaises(TimeoutError):
            recover_stream(task)
        self.assertEqual(sum(args.args[1:2] == ("reload",) for args in read.call_args_list), 2)
        self.assertEqual(now[0], 30)

    def test_repeating_cloud_route_skips_team_error_but_replays_an_interrupted_lap(self):
        from src.tasks.onetime.super_queue_task import SuperQueueTask as NativeRoute

        for phase, field, failure, expected_runs in (
            ("play", True, CombatTeamError("missing Metsa"), 1),
            ("play", False, CombatTeamError("loading screen"), 2),
            ("ended", False, CombatTeamError("missing Metsa"), 2),
            ("start", False, CloudStreamInterrupted("start"), 2),
        ):
            with self.subTest(phase=phase):
                task = SuperQueueTask(Mock(), SimpleNamespace(tr=str))
                task._repeat_queue = True
                task.logger = Mock()
                task.executor.check_enabled.side_effect = [None] * 4 + [AssertionError("unexpected retry")]
                task.watching = Mock(return_value=nullcontext())
                task.reconnect_cloud_stream = Mock(side_effect=[TimeoutError(), None])
                with (
                    patch.object(NativeRoute, "run_route", side_effect=[failure, None]) as run,
                    patch("cloud.route_recovery._page", return_value=phase),
                    patch("cloud.route_recovery.party_and_minimap_visible", return_value=field),
                    patch("cloud.route_recovery.battle_visible", return_value=False),
                    self.assertRaises(CombatTeamError) if expected_runs == 1 else nullcontext(),
                ):
                    task.run_route(SimpleNamespace(type_id="shiny"))
                self.assertEqual(run.call_count, expected_runs)
                self.assertEqual(task.reconnect_cloud_stream.call_count, 2 if expected_runs == 2 else 0)
                self.assertFalse(task._watch_stream)

    def test_player_pause_is_never_converted_to_a_repeat(self):
        from src.tasks.onetime.super_queue_task import SuperQueueTask as NativeRoute

        task = SuperQueueTask(Mock(), SimpleNamespace(tr=str))
        task._repeat_queue = True
        task.executor.check_enabled.side_effect = [None, None, AssertionError("unexpected retry after stop")]
        task.reconnect_cloud_stream = Mock()
        for stop in (RoutePause("shiny", None), TaskDisabledException()):
            with patch.object(NativeRoute, "run_route", side_effect=stop), self.assertRaises(type(stop)):
                task.run_route(SimpleNamespace(type_id="shiny"))
        task.reconnect_cloud_stream.assert_not_called()

    def test_route_reconnect_budget_resets_only_after_a_completed_point(self):
        task, scheduler = Mock(), Mock()
        scheduler._retry_route.return_value = True
        ShinyProgress(task, scheduler).attach()
        error = RouteNavigationError("lost position")
        retried = set()
        self.assertTrue(scheduler._retry_route(error, 1, retried))
        task.reconnect_cloud_stream.assert_not_called()
        self.assertTrue(scheduler._retry_route(error, 1, retried))
        task.reconnect_cloud_stream.assert_called_once_with(task)
        self.assertTrue(scheduler._retry_route(error, 1, retried))
        with self.assertRaises(CloudRouteStalled):
            scheduler._retry_route(error, 1, retried)
        scheduler.on_point(1, 1)
        self.assertTrue(scheduler._retry_route(error, 2, retried))
        self.assertTrue(scheduler._retry_route(error, 2, retried))
        self.assertEqual(task.reconnect_cloud_stream.call_args_list, [call(task), call(task)])

    def test_preloaded_route_and_map_send_mouse_only_to_the_bound_browser(self):
        import pyautogui

        from cloud import launcher
        from src.core.base_mixin import framework_override_mixin, map_mixin
        from src.interaction import mouse

        session = Mock(hwnd=101)
        session.connected.return_value = True
        window = SimpleNamespace(hwnd=session.hwnd)
        device = CloudInteraction(SimpleNamespace(session=session, connected=session.connected), window)
        manager = SimpleNamespace(hwnd_window=window, interaction=device)
        task = object.__new__(SuperQueueTask)
        task._executor = SimpleNamespace(
            device_manager=manager, interaction=device, nullable_frame=lambda: None, reset_scene=Mock()
        )
        task._can_drive = lambda: True
        task.move, task.sleep = device.move, Mock()
        with (
            patch.object(mouse, "window_input_handlers"),
            patch.object(launcher, "og", SimpleNamespace(device_manager=manager)),
            patch.object(mouse, "user32") as native,
            patch.object(mouse, "win32gui") as windows,
            patch("src.core.base_game_task.find_game_hwnd", return_value=202) as find_edge,
            patch("time.sleep"),
        ):
            launcher._bind_task_input(session)
            self.assertTrue(task._route_turn(84, 0))
            self.assertEqual(
                [(c.kwargs["x"], c.kwargs["y"]) for c in session.call.call_args_list],
                [(988, 540), (1016, 540), (1044, 540)],
            )
            task._pan_map(1920, 1080, 60, 25)
            self.assertEqual(
                [(c.kwargs["type"], c.kwargs["x"], c.kwargs["y"]) for c in session.call.call_args_list[-2:]],
                [("mouseReleased", 838, 479), ("mouseMoved", 1912, 1072)],
            )
            self.assertEqual(device.position, (1912, 1072))
            task.click_at(800, 700)
            task.scroll(650, 500, -2)
            wheels = [c.kwargs for c in session.call.call_args_list[-3:-1]]
            park = session.call.call_args_list[-1].kwargs
            self.assertEqual(
                [(w["type"], w["x"], w["y"], w["deltaY"]) for w in wheels],
                [("mouseWheel", 650, 500, 120), ("mouseWheel", 650, 500, 120)],
            )
            self.assertEqual((park["type"], park["x"], park["y"]), ("mouseMoved", 1912, 1072))
            session.call.reset_mock()
            self.assertFalse(map_mixin.active_and_send_mouse_delta(202))
            with self.assertRaises(ConnectionError):
                map_mixin.click_down(202, 10, 15)
            with self.assertRaises(ValueError):
                framework_override_mixin.run_at_window_pos(101, pyautogui.scroll, 10, 15)
            with self.assertRaises(ValueError):
                mouse.run_in_window(101, pyautogui.click)
            with patch.object(device.capture, "session", Mock(hwnd=101)), self.assertRaises(ConnectionError):
                task._route_turn(84, 0)
            with patch.object(manager, "interaction", None), self.assertRaises(ConnectionError):
                task._route_turn(84, 0)
            session.connected.return_value = False
            self.assertFalse(task._route_turn(84, 0))
            find_edge.assert_not_called()
            session.call.assert_not_called()
            self.assertEqual(native.mock_calls, [])
            self.assertEqual(windows.mock_calls, [])

    def test_native_turn_keeps_its_existing_mouse_path(self):
        from src.core.base_mixin.runtime_mixin import send_mouse_delta
        from src.interaction import mouse

        with (
            patch.object(mouse, "window_input_handlers", None),
            patch.object(mouse.win32gui, "GetForegroundWindow", return_value=101),
            patch.object(mouse, "user32") as native,
        ):
            self.assertTrue(send_mouse_delta(101, 84, 0, activate=False, steps=3, delay=0))
            self.assertEqual(native.mouse_event.call_args_list, [call(mouse.MOUSEEVENTF_MOVE, 28, 0, 0, 0)] * 3)

    def test_check_only_resumes_and_preserves_a_lost_reply(self):
        from cloud.launcher import check

        session = Mock()
        with patch("cloud.launcher.CloudCapture") as capture, patch("cloud.launcher.time.sleep"):
            capture.return_value.get_frame.side_effect = [None, TimeoutError("frame timeout")]
            with self.assertRaisesRegex(TimeoutError, "frame timeout"):
                check(session, 5, enter=True)
        self.assertEqual(session.call.call_args_list, [call("resume")])

    def test_takeoff_requires_the_ground_prompt_and_confirms_altitude_controls(self):
        task = Mock()
        task.lang.cloud_route.matchers_for_all_locales.side_effect = lambda key: [key]
        task.loop.side_effect = [["ground", None, "ground", "transition", "air", "ground"], ["air"]]
        task.ocr.side_effect = lambda *_, frame, match: (
            (frame == "ground" and match == ["takeoff"]) or (frame == "air" and match == ["altitude"])
        )
        SuperQueueTask._ensure_airborne(task)
        self.assertEqual([call.args for call in task.send_key.call_args_list], [("space",)] * 4)
        task.send_key.reset_mock()
        SuperQueueTask._ensure_airborne(task)
        task.send_key.assert_not_called()
        task.loop.side_effect = [["unknown"], ["unknown"]]
        task.tr.side_effect = str
        with self.assertRaises(RouteNavigationError):
            SuperQueueTask._ensure_airborne(task)
        task.send_key.assert_not_called()

    def test_mount_entries_confirm_takeoff_without_a_lift_waypoint(self):
        task = object.__new__(SuperQueueTask)
        task._ensure_airborne = Mock()
        with patch.object(RouteNavigationMixin, "_set_mounted", return_value=True):
            self.assertTrue(task._set_mounted(False))
            task._ensure_airborne.assert_not_called()
            self.assertTrue(task._set_mounted(True))
        with patch.object(RouteNavigationMixin, "_take_off_near_point", return_value=True):
            self.assertTrue(task._take_off_near_point())
        self.assertEqual(task._ensure_airborne.call_count, 2)

    def test_airborne_confirmation_precedes_first_height_check_on_a_level_route(self):
        task = object.__new__(SuperQueueTask)
        task._can_drive = lambda: True
        checks = Mock()
        task._ensure_airborne, task._settle_flight = checks.airborne, checks.height
        task._follow_line = Mock()
        start, end = RoutePose((0.0, 0.0), True), RoutePose((5.0, 0.0), True)
        task._resting_position = Mock(return_value=end.xz)
        with (
            patch.object(SuperQueueTask, "executor", Mock()),
            patch.object(RouteNavigationMixin, "_set_mounted", return_value=True),
        ):
            task.replay_segment(Mock(), 0, [start, end], locator=SimpleNamespace(position=start.xz))
        self.assertEqual([c[0] for c in checks.mock_calls], ["airborne", "height", "height"])

    def test_departure_requires_an_observed_camera_heading(self):
        task, locator = Mock(), Mock()
        locator.area.projection.rotation_deg = 0
        locator.locate.return_value = (0.0, 0.0)
        for camera in (None, 90.0):
            task.loop.return_value = ["frame"]
            with patch("src.route.navigation.minimap_heading", side_effect=[camera, 90.0]):
                self.assertEqual(
                    RouteNavigationMixin._face_departure(task, locator, direction=90.0), camera is not None
                )

    def test_predicted_turn_waits_for_camera_without_turning_again(self):
        task, locator = Mock(), Mock()
        locator.area.projection.rotation_deg = 0
        locator.locate.return_value = (0.0, 0.0)
        task.active_time.return_value = 0.0
        for headings, confirmed in [([0.0, 1.0, None, 10.0], True), ([0.0, 1.0, None], False)]:
            task.loop.return_value = range(len(headings))
            with patch("src.route.navigation.minimap_heading", side_effect=headings):
                self.assertEqual(RouteNavigationMixin._face_departure(task, locator, direction=10.0), confirmed)
            task._route_turn.assert_called_once_with(85, 0)
            task._route_turn.reset_mock()

    def test_departure_corrects_a_turn_that_settles_outside_tolerance(self):
        task, locator = Mock(), Mock()
        locator.area.projection.rotation_deg = 0
        locator.locate.return_value = (0.0, 0.0)
        # The delayed turn becomes visible, moves over several frames, then stops 5° short.
        task.loop.return_value = [
            (0.0, 0.0),
            (0.4, 0.0),
            (0.51, 2.0),
            (0.60, 3.0),
            (0.70, 5.0),
            (0.84, 5.0),
            (0.91, 5.0),
            (1.1, 10.0),
        ]
        now = 0.0
        turns = []

        def heading(frame, *, camera):
            nonlocal now
            now, angle = frame
            return angle

        task._route_turn.side_effect = lambda dx, dy: turns.append((now, dx)) or True
        task.active_time.side_effect = lambda: now
        with patch("src.route.navigation.minimap_heading", side_effect=heading):
            self.assertTrue(RouteNavigationMixin._face_departure(task, locator, direction=10.0))
        self.assertEqual(turns, [(0.0, 85), (0.91, 42)])

    def test_departure_waits_for_delayed_feedback_even_on_a_large_turn(self):
        # The camera can stay on the original heading beyond 300 ms, with a degree of jitter.
        now = 0.0

        def frames(**kwargs):
            nonlocal now
            for observed_at, heading in [(0.0, 0.0), (0.1, 0.0), (0.4, None), (0.8, 1.0), (1.2, 359.0), (2.3, 0.0)]:
                now = observed_at
                yield heading

        for bearing, first_dx in [(10.0, 85), (70.0, 460), (290.0, -460)]:
            with self.subTest(bearing=bearing):
                task, locator = Mock(), Mock()
                locator.area.projection.rotation_deg = 0
                locator.locate.return_value = (0.0, 0.0)
                task.loop.side_effect = frames
                task.active_time.side_effect = lambda: now
                with patch("src.route.navigation.minimap_heading", side_effect=lambda frame, **_: frame):
                    self.assertFalse(RouteNavigationMixin._face_departure(task, locator, direction=bearing))
                task._route_turn.assert_called_once_with(first_dx, 0)

    def test_cloud_recovery_rejoins_the_blocked_fix_before_resuming(self):
        task = object.__new__(SuperQueueTask)
        task.logger = Mock()
        task._can_drive = lambda: True
        task._resting_position = Mock(return_value=(4.0, 0.0))
        task._nudge_to_fix = Mock(return_value=True)
        task._join_ground_path = Mock()
        poses = [RoutePose((x, 0.0), True) for x in (0.0, 5.0, 10.0)]
        keys, locator, flight = Mock(), Mock(), Mock()
        stalled = RoutePathBlocked("blocked", next_index=1)
        with patch.object(RouteNavigationMixin, "_follow_line", side_effect=[stalled, False]) as native:
            self.assertFalse(task._follow_line(locator, poses, keys, flight, stop_at_end=True))
        keys.set.assert_called_once_with()
        task._nudge_to_fix.assert_called_once_with(locator, poses[1], flight)
        task._join_ground_path.assert_not_called()
        self.assertEqual(native.call_args.args[1], poses[1:])
        task._nudge_to_fix.return_value = False
        with patch.object(RouteNavigationMixin, "_follow_line", side_effect=stalled) as native:
            with self.assertRaises(RoutePathBlocked):
                task._follow_line(locator, poses, keys, flight, stop_at_end=True)
            native.assert_called_once()

    def test_hover_nudge_checks_stop_position_and_releases_each_pulse(self):
        task, locator = Mock(), Mock()
        locator.area.projection.rotation_deg = 0
        task.loop.return_value = [object(), None, object()]
        task._resting_position.side_effect = [(0.0, 0.0), (4.5, 0.0), (3.2, 0.0)]
        target = RoutePose((3.0, 0.0), True)
        with patch("cloud.route.minimap_heading", return_value=90):
            self.assertTrue(SuperQueueTask._nudge_to_fix(task, locator, target, True))
        self.assertEqual([call.args[0] for call in task._pulse.call_args_list], [("w",), ("s",)])
        self.assertEqual(task._resting_position.call_count, 3)
        task.reset_mock()
        task._resting_position.side_effect = None
        task._resting_position.return_value = (0.0, 0.0)
        task._can_drive.return_value = False
        self.assertFalse(SuperQueueTask._nudge_to_fix(task, locator, target, True))
        task._pulse.assert_not_called()
        task._can_drive.return_value = True
        task._face_departure.return_value = False
        with patch("cloud.route.minimap_heading", return_value=None):
            self.assertFalse(SuperQueueTask._nudge_to_fix(task, locator, target, True))
        task._pulse.assert_not_called()

    def test_combat_click_keeps_the_view_after_turning(self):
        events = []

        def dispatch(op, **fields):
            events.append((fields["type"], fields["x"], fields["y"]))
            return True

        capture = SimpleNamespace(session=SimpleNamespace(call=dispatch), connected=lambda: True)
        interaction = CloudInteraction(capture, None)
        interaction.move(1350, 510)
        interaction.click(key="middle", down_time=0)
        interaction.mouse_down()
        interaction.mouse_up()
        self.assertEqual(
            events,
            [
                (kind, 1350, 510)
                for kind in (
                    "mouseMoved",
                    "mousePressed",
                    "mouseReleased",
                    "mousePressed",
                    "mouseReleased",
                )
            ],
        )
        events.clear()
        with patch("src.interaction.cloud_game.time.sleep"):
            interaction.click(800, 700, down_time=0)
        self.assertEqual(
            events,
            [
                ("mouseMoved", 800, 700),
                ("mousePressed", 800, 700),
                ("mouseReleased", 800, 700),
                ("mouseMoved", 1912, 1072),
            ],
        )

    def test_cloud_idle_cursor_parking_and_scroll_chunks(self):
        from cloud import launcher
        from src.core.base_mixin.framework_override_mixin import FrameworkOverrideMixin
        from src.interaction import mouse

        # Idle move failure does not raise or corrupt position.
        def blocked_idle(op, **fields):
            return not (fields["type"] == "mouseMoved" and (fields["x"], fields["y"]) == (1912, 1072))

        capture = SimpleNamespace(session=SimpleNamespace(call=blocked_idle, hwnd=77), connected=lambda: True)
        interaction = CloudInteraction(capture, SimpleNamespace(hwnd=77))
        with patch("src.interaction.cloud_game.time.sleep"):
            interaction.click(420, 520, down_time=0)
        self.assertEqual(interaction.position, (420, 520))

        # Multi-chunk scroll defers parking until the final chunk.
        events = []

        def record(op, **fields):
            events.append((fields["type"], fields["x"], fields["y"], fields.get("deltaY")))
            return True

        capture.session.call = record
        manager = SimpleNamespace(interaction=interaction)
        with (
            patch.object(mouse, "window_input_handlers"),
            patch.object(launcher, "og", SimpleNamespace(device_manager=manager)),
            patch("src.interaction.cloud_game.time.sleep"),
        ):
            from ok.task.task import BaseTask

            class _RealScrollTask(FrameworkOverrideMixin, BaseTask):
                width, height = 1920, 1080

                def get_game_hwnd(self):
                    return 77

                def sleep(self, timeout):
                    pass

            task = object.__new__(_RealScrollTask)
            task._executor = SimpleNamespace(
                device_manager=manager, interaction=interaction, nullable_frame=lambda: None, reset_scene=Mock()
            )
            launcher._bind_task_input(capture.session)
            task.scroll(800, 600, -9, step=4, step_sleep=0.06)

        parks = [e for e in events if e[:3] == ("mouseMoved", 1912, 1072)]
        moves = [e for e in events if e[:3] == ("mouseMoved", 800, 600)]
        wheels = [e for e in events if e[0] == "mouseWheel"]
        self.assertEqual(moves, [("mouseMoved", 800, 600, None)])
        self.assertEqual(wheels, [("mouseWheel", 800, 600, 120)] * 9)
        self.assertEqual(len(parks), 1)
        self.assertEqual(events[-1], ("mouseMoved", 1912, 1072, None))

        # Mid-scroll abort still parks the cursor once.
        events.clear()
        with (
            patch.object(mouse, "window_input_handlers"),
            patch.object(launcher, "og", SimpleNamespace(device_manager=manager)),
            patch("src.interaction.cloud_game.time.sleep"),
        ):
            from ok.task.task import BaseTask

            class _AbortScrollTask(FrameworkOverrideMixin, BaseTask):
                width, height = 1920, 1080

                def get_game_hwnd(self):
                    return 77

                def sleep(self, timeout):
                    raise RuntimeError("cancelled")

            abort_task = object.__new__(_AbortScrollTask)
            abort_task._executor = SimpleNamespace(
                device_manager=manager, interaction=interaction, nullable_frame=lambda: None, reset_scene=Mock()
            )
            launcher._bind_task_input(capture.session)
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                abort_task.scroll(800, 600, -9, step=4, step_sleep=0.06)

        self.assertEqual([e for e in events if e[0] == "mouseWheel"], [("mouseWheel", 800, 600, 120)] * 4)
        self.assertEqual(events[-1], ("mouseMoved", 1912, 1072, None))

    def test_cloud_scroll_splits_ticks_ignores_zero_and_syncs_initial_position(self):
        events = []

        def record(op, **fields):
            events.append((fields["type"], fields["x"], fields["y"], fields.get("deltaY")))
            return True

        capture = SimpleNamespace(session=SimpleNamespace(call=record, hwnd=77), connected=lambda: True)
        interaction = CloudInteraction(capture, SimpleNamespace(hwnd=77))

        interaction.scroll(960, 540, 0)
        self.assertEqual(events, [])

        # Default position is (960, 540), but the first scroll still moves once to sync cursor position.
        interaction.scroll(960, 540, -1)
        self.assertEqual(events, [("mouseMoved", 960, 540, None), ("mouseWheel", 960, 540, 120)])

        # Subsequent scroll at the same point skips redundant mouseMoved and emits one event per tick.
        events.clear()
        interaction.scroll(960, 540, 3)
        self.assertEqual(events, [("mouseWheel", 960, 540, -120)] * 3)

        # Negative coordinates reuse the synced position without moving.
        events.clear()
        interaction.scroll(-1, -1, -2)
        self.assertEqual(events, [("mouseWheel", 960, 540, 120)] * 2)

        # New target coordinates move once before dispatching all ticks.
        events.clear()
        interaction.scroll(500, 400, -2)
        self.assertEqual(
            events,
            [
                ("mouseMoved", 500, 400, None),
                ("mouseWheel", 500, 400, 120),
                ("mouseWheel", 500, 400, 120),
            ],
        )

    def test_cloud_large_unchunked_scroll_interrupts_between_slices_and_parks(self):
        from ok.task.task import BaseTask

        from cloud import launcher
        from src.core.base_mixin.framework_override_mixin import FrameworkOverrideMixin
        from src.interaction import mouse

        events = []

        def record(op, **fields):
            events.append((fields["type"], fields["x"], fields["y"], fields.get("deltaY")))
            return True

        capture = SimpleNamespace(session=SimpleNamespace(call=record, hwnd=77), connected=lambda: True)
        interaction = CloudInteraction(capture, SimpleNamespace(hwnd=77))
        manager = SimpleNamespace(interaction=interaction)
        resets = 0

        def cancel_on_second_slice():
            nonlocal resets
            resets += 1
            if resets >= 2:
                raise TaskDisabledException()

        class _CancelScrollTask(FrameworkOverrideMixin, BaseTask):
            width, height = 1920, 1080

            def get_game_hwnd(self):
                return 77

            def sleep(self, timeout):
                pass

        task = object.__new__(_CancelScrollTask)
        task._executor = SimpleNamespace(
            device_manager=manager,
            interaction=interaction,
            nullable_frame=lambda: None,
            reset_scene=cancel_on_second_slice,
        )
        with (
            patch.object(mouse, "window_input_handlers"),
            patch.object(launcher, "og", SimpleNamespace(device_manager=manager)),
            patch("src.interaction.cloud_game.time.sleep"),
        ):
            launcher._bind_task_input(capture.session)
            with self.assertRaises(TaskDisabledException):
                task.scroll(600, 500, CLOUD_SCROLL_CHUNK_TICKS * 3)

        moves = [e for e in events if e[:3] == ("mouseMoved", 600, 500)]
        wheels = [e for e in events if e[0] == "mouseWheel"]
        self.assertEqual(moves, [("mouseMoved", 600, 500, None)])
        self.assertEqual(wheels, [("mouseWheel", 600, 500, -120)] * (CLOUD_SCROLL_CHUNK_TICKS * 2))
        self.assertEqual(events[-1], ("mouseMoved", 1912, 1072, None))

    def test_cloud_scroll_budget_only_expands_cloud_loops(self):
        from src.home.production import scroll_views
        from src.home.reading import HomeReadError

        cloud_interaction = CloudInteraction(SimpleNamespace(session=Mock(), connected=lambda: True), None)
        native_task = SimpleNamespace(executor=SimpleNamespace(interaction=Mock()), loop=Mock(return_value=[]))
        cloud_task = SimpleNamespace(
            executor=SimpleNamespace(interaction=cloud_interaction), loop=Mock(return_value=[])
        )

        self.assertEqual(cloud_scroll_budget(native_task, 200, 7), 0.0)
        self.assertAlmostEqual(cloud_scroll_budget(cloud_task, -200, 7), 200 * 7 * CLOUD_WHEEL_TICK_BUDGET)

        for task, expected in (
            (native_task, 13.0),
            (cloud_task, 13.0 + 200 * 7 * CLOUD_WHEEL_TICK_BUDGET),
        ):
            panel = SimpleNamespace(task=task, on_building=lambda _: True)
            with self.assertRaises(HomeReadError):
                next(scroll_views(panel, (0, 0, 1, 1), lambda: None, 4, ticks=200))
            self.assertAlmostEqual(task.loop.call_args.args[0], expected)

    def test_camera_wrap_rearms_held_movement(self):
        events = []

        def dispatch(op, **fields):
            events.append((op, fields))
            return True

        capture = SimpleNamespace(session=SimpleNamespace(call=dispatch), connected=lambda: True)
        interaction = CloudInteraction(capture, None)
        interaction.position = (1890, 540)
        with patch("src.interaction.cloud_game.time.sleep"):
            interaction.send_key_down("w")
            interaction.delta(100, 0, 1, 0)
        self.assertEqual(
            [(f["code"], f["type"]) for op, f in events if op == "key"],
            [
                ("KeyW", "keyDown"),
                ("KeyW", "keyUp"),
                ("AltLeft", "keyDown"),
                ("AltLeft", "keyUp"),
                ("KeyW", "keyDown"),
            ],
        )
        self.assertEqual(interaction.position, (1060, 540))
        self.assertEqual(interaction.keys, {"KeyW": "w"})

    def test_refused_mouse_up_is_reconciled_before_another_press(self):
        session = Mock()
        interaction = CloudInteraction(SimpleNamespace(session=session, connected=lambda: True), None)
        interaction.mouse_down(key="right")
        interaction.mouse_down(key="left")
        session.call.return_value = False
        with self.assertRaises(RuntimeError):
            interaction.mouse_up(key="left")
        session.call.return_value = True
        session.call.reset_mock()
        interaction.move(400, 300)
        interaction.mouse_down(key="left")
        events = [c.kwargs for c in session.call.call_args_list]
        self.assertEqual(
            [(e["type"], e["button"], e["buttons"]) for e in events],
            [
                ("mouseMoved", "right", 2),
                ("mouseReleased", "left", 2),
                ("mousePressed", "left", 3),
            ],
        )

    def test_camera_wrap_does_not_rearm_movement_pending_release(self):
        session = Mock()
        capture = SimpleNamespace(session=session, connected=lambda: True)
        interaction = CloudInteraction(capture, None)
        interaction.send_key_down("w")
        session.call.return_value = False
        with self.assertRaises(RuntimeError):
            interaction.send_key_up("w")
        self.assertIn("KeyW", interaction.keys)
        session.call.return_value = True
        session.call.reset_mock()
        with patch("src.interaction.cloud_game.time.sleep"):
            interaction._recenter_camera()
        self.assertFalse(
            any(c.kwargs.get("code") == "KeyW" and c.kwargs["type"] == "keyDown" for c in session.call.call_args_list)
        )
        interaction.send_key_down("w")
        self.assertFalse(session.call.call_args.kwargs["autoRepeat"])

    def test_camera_wrap_rearms_only_the_remaining_key_duration(self):
        session = Mock()
        capture = SimpleNamespace(session=session, connected=lambda: True)
        interaction = CloudInteraction(capture, None)
        clock = [0.0]

        def sleep(duration):
            clock[0] += duration

        with patch("time.monotonic", side_effect=lambda: clock[0]), patch("time.sleep", side_effect=sleep):
            interaction.send_key_down("w", max_hold=0.2)
            interaction.send_key_down("d", max_hold=1.0)
            interaction._recenter_camera()
            downs = [c.kwargs for c in session.call.call_args_list if c.kwargs["type"] == "keyDown"]
            self.assertEqual([d["code"] for d in downs], ["KeyW", "KeyD", "AltLeft", "KeyD"])
            self.assertAlmostEqual(downs[-1]["key_deadline"] - clock[0], 0.55)
            self.assertEqual(interaction.key_deadlines, {"KeyD": 1.0})

    def test_click_and_swipe_accept_framework_arguments(self):
        session = Mock()
        device = CloudInteraction(SimpleNamespace(session=session, connected=lambda: True), None)
        with patch("src.interaction.cloud_game.time.sleep") as sleep:
            device.click(800, 700, False, None, True, 0.15, "right")
            self.assertEqual(sleep.call_args_list, [call(0.15), call(0.1)])
            device.swipe(from_x=800, from_y=700, to_x=600, to_y=500, duration=0)
        release = session.call.call_args_list[-2].kwargs
        park = session.call.call_args_list[-1].kwargs
        self.assertEqual((release["type"], release["x"], release["y"]), ("mouseReleased", 600, 500))
        self.assertEqual((park["type"], park["x"], park["y"]), ("mouseMoved", 1912, 1072))
        self.assertFalse(device.buttons)

    def test_background_route_keeps_stop_and_target_checks(self):
        executor = SimpleNamespace(
            interaction=SimpleNamespace(background_route_hwnd=101),
            current_job=None,
            exit_event=threading.Event(),
            paused=False,
        )
        task = Mock(executor=executor, hwnd=SimpleNamespace(hwnd=101), _control=None)
        with patch("win32gui.GetForegroundWindow", return_value=22):
            self.assertTrue(RouteNavigationMixin._can_drive(task))
            executor.paused = True
            self.assertFalse(RouteNavigationMixin._can_drive(task))
            executor.paused = False
            task.hwnd.hwnd = 102
            self.assertFalse(RouteNavigationMixin._can_drive(task))
            task.hwnd.hwnd = 101
            executor.exit_event.set()
            self.assertFalse(RouteNavigationMixin._can_drive(task))

    def test_camera_wrap_observes_route_cancel_and_an_explicit_stop_during_recenter(self):
        session = Mock()
        device = CloudInteraction(SimpleNamespace(session=session, connected=lambda: True), None)
        for explicit_stop in (False, True):
            with self.subTest(explicit_stop=explicit_stop):
                can_move = threading.Event()
                can_move.set()
                device.hold_route_key("w", time.monotonic() + 5, can_move=can_move.is_set)
                device.position = (1890, 540)
                session.call.reset_mock()
                paused, resume = threading.Event(), threading.Event()

                def pause(duration, paused=paused, resume=resume):
                    if duration == 0.18:
                        paused.set()
                        resume.wait(2)

                with patch("src.interaction.cloud_game.time.sleep", side_effect=pause):
                    worker = threading.Thread(target=device.delta, args=(100, 0, 1, 0))
                    worker.start()
                    try:
                        self.assertTrue(paused.wait(1))
                        if explicit_stop:
                            device.send_key_up("w")
                            self.assertTrue(worker.is_alive())
                        else:
                            can_move.clear()
                    finally:
                        resume.set()
                        worker.join(2)
                self.assertFalse(worker.is_alive())
                self.assertFalse(
                    any(
                        c.kwargs.get("code") == "KeyW" and c.kwargs["type"] == "keyDown"
                        for c in session.call.call_args_list
                    )
                )

    def test_keyboard_layout(self):
        self.assertEqual(key_fields("w"), ("w", "KeyW", 87))
        self.assertEqual(key_fields("2"), ("2", "Digit2", 50))
        self.assertEqual(key_fields("ESCAPE"), key_fields("esc"))
        self.assertEqual(key_fields("rshift")[1], "ShiftRight")
        self.assertEqual(key_fields("F10")[2], 121)

    def test_enter_cloud_stream_fast_path_when_frame_already_ready(self):
        from cloud.stream_recovery import enter_cloud_stream

        session = Mock()
        session.connected.return_value = True
        capture = Mock()
        capture.get_frame.return_value = object()
        with patch("cloud.stream_recovery._page") as read_page:
            result = enter_cloud_stream(session, capture, exit_event=threading.Event())
        self.assertEqual(result, (True, False, None))
        read_page.assert_not_called()

    def test_enter_cloud_stream_clicks_start_waits_queue_then_enters_play(self):
        from cloud.stream_recovery import enter_cloud_stream

        session = Mock()
        session.connected.return_value = True
        capture = Mock()
        frames = iter([None, None, None, object()])
        capture.get_frame.side_effect = lambda **kw: next(frames)
        phases = iter(["lobby", "start", "queue", "queue", "play", "play", "play"])
        clock_now = [0.0]
        statuses = []
        actions = []

        def page(sess, action="read", phase=None):
            if action == "read":
                return next(phases)
            actions.append((action, phase))
            return "entering"

        def wait(duration):
            clock_now[0] += duration
            return False

        with patch("cloud.stream_recovery._page", side_effect=page):
            result = enter_cloud_stream(
                session,
                capture,
                exit_event=threading.Event(),
                on_status=lambda phase, msg: statuses.append(phase),
                wait=wait,
                clock=lambda: clock_now[0],
            )
        self.assertEqual(result, (True, True, None))
        self.assertEqual(actions, [("enter", "start")])
        self.assertEqual(statuses, ["lobby", "start", "queue", "play"])

    def test_enter_cloud_stream_returns_immediately_when_start_bounces_to_login(self):
        from cloud.stream_recovery import ENTER_ERROR_MESSAGES, enter_cloud_stream

        session = Mock()
        session.connected.return_value = True
        capture = Mock()
        capture.get_frame.return_value = None
        phases = iter(["lobby", "start", "login"])
        clock_now = [0.0]
        statuses = []
        actions = []

        def page(sess, action="read", phase=None):
            if action == "read":
                return next(phases)
            actions.append((action, phase))
            return "entering"

        def wait(duration):
            clock_now[0] += duration
            return False

        with patch("cloud.stream_recovery._page", side_effect=page):
            result = enter_cloud_stream(
                session,
                capture,
                exit_event=threading.Event(),
                on_status=lambda phase, msg: statuses.append(phase),
                wait=wait,
                clock=lambda: clock_now[0],
                login_notify_delay=5.0,
            )
        self.assertEqual(result, (False, True, ENTER_ERROR_MESSAGES["login"]))
        self.assertEqual(actions, [("enter", "start")])
        self.assertEqual(statuses, ["lobby", "start"])

    def test_enter_cloud_stream_does_not_treat_skipped_enter_click_as_login_bounce(self):
        from cloud.stream_recovery import enter_cloud_stream

        session = Mock()
        session.connected.return_value = True
        capture = Mock()
        frames = iter([None, object()])
        capture.get_frame.side_effect = lambda **kw: next(frames)
        phases = iter(["start", "login", "login", "start", "play"])
        enter_results = iter(["login", "entering"])
        clock_now = [0.0]
        statuses = []

        def page(sess, action="read", phase=None):
            if action == "read":
                return next(phases)
            return next(enter_results)

        def wait(duration):
            clock_now[0] += duration
            return False

        with patch("cloud.stream_recovery._page", side_effect=page):
            result = enter_cloud_stream(
                session,
                capture,
                exit_event=threading.Event(),
                on_status=lambda phase, msg: statuses.append(phase),
                wait=wait,
                clock=lambda: clock_now[0],
                poll_interval=0.8,
                login_notify_delay=5.0,
            )
        self.assertEqual(result, (True, True, None))
        self.assertEqual(statuses, ["start", "start", "play"])

    def test_enter_cloud_stream_suppresses_transient_login_during_lobby_hydration(self):
        from cloud.stream_recovery import enter_cloud_stream

        session = Mock()
        session.connected.return_value = True
        capture = Mock()
        frames = iter([None, object()])
        capture.get_frame.side_effect = lambda **kw: next(frames)
        phases = iter(["login", "login", "login", "start", "play"])
        clock_now = [0.0]
        statuses = []

        def page(sess, action="read", phase=None):
            if action == "read":
                return next(phases)
            return "entering"

        def wait(duration):
            clock_now[0] += duration
            return False

        with patch("cloud.stream_recovery._page", side_effect=page):
            result = enter_cloud_stream(
                session,
                capture,
                exit_event=threading.Event(),
                on_status=lambda phase, msg: statuses.append(phase),
                wait=wait,
                clock=lambda: clock_now[0],
                poll_interval=0.8,
                login_notify_delay=5.0,
            )
        self.assertEqual(result, (True, True, None))
        self.assertEqual(statuses, ["start", "play"])

    def test_enter_cloud_stream_returns_login_prompt_once_unauthenticated_lobby_persists(self):
        from cloud.stream_recovery import ENTER_ERROR_MESSAGES, enter_cloud_stream

        session = Mock()
        session.connected.return_value = True
        capture = Mock()
        capture.get_frame.return_value = None
        phases = iter(["login", "login", "login", "login"])
        clock_now = [0.0]
        statuses = []

        def page(sess, action="read", phase=None):
            if action == "read":
                return next(phases)
            return "entering"

        def wait(duration):
            clock_now[0] += 2.0
            return False

        with patch("cloud.stream_recovery._page", side_effect=page):
            result = enter_cloud_stream(
                session,
                capture,
                exit_event=threading.Event(),
                on_status=lambda phase, msg: statuses.append(phase),
                wait=wait,
                clock=lambda: clock_now[0],
                login_notify_delay=5.0,
            )
        self.assertEqual(result, (False, True, ENTER_ERROR_MESSAGES["login"]))
        self.assertEqual(statuses, [])

    def test_enter_cloud_stream_retries_swallowed_start_and_caps_attempts(self):
        from cloud.stream_recovery import enter_cloud_stream

        session = Mock()
        session.connected.return_value = True
        capture = Mock()
        capture.get_frame.return_value = None
        clock_now = [0.0]
        actions = []

        def page(sess, action="read", phase=None):
            if action == "read":
                return "start"
            actions.append((clock_now[0], action, phase))
            return "start"

        def wait(duration):
            clock_now[0] += 5.0
            return False

        with patch("cloud.stream_recovery._page", side_effect=page):
            result = enter_cloud_stream(
                session,
                capture,
                exit_event=threading.Event(),
                wait=wait,
                clock=lambda: clock_now[0],
                enter_retry_interval=15.0,
                max_enter_attempts=3,
            )
        self.assertEqual(result[0], False)
        self.assertTrue(result[1])
        assert result[2] is not None
        self.assertIn("开始游戏", result[2])
        self.assertEqual(actions, [(0.0, "enter", "start"), (15.0, "enter", "start"), (30.0, "enter", "start")])

    def test_enter_cloud_stream_handles_error_refresh_budget_and_timeout(self):
        from cloud.stream_recovery import ERROR_WAIT, enter_cloud_stream

        session = Mock()
        session.connected.return_value = True
        capture = Mock()
        capture.get_frame.return_value = None
        clock_now = [0.0]
        actions = []

        def page(sess, action="read", phase=None):
            if action == "read":
                return "error"
            actions.append((action, phase))
            if action == "lobby":
                return "navigating"
            return "reloading"

        def wait(duration):
            clock_now[0] += ERROR_WAIT
            return False

        with patch("cloud.stream_recovery._page", side_effect=page):
            result = enter_cloud_stream(
                session,
                capture,
                exit_event=threading.Event(),
                wait=wait,
                clock=lambda: clock_now[0],
            )
        self.assertEqual(result[0], False)
        assert result[2] is not None
        self.assertIn("初始化或网络失败", result[2])
        self.assertEqual(actions, [("reload", "error"), ("lobby", "error")])

    def test_enter_cloud_stream_handles_cancel_and_window_close(self):
        from cloud.stream_recovery import enter_cloud_stream

        session = Mock()
        session.connected.return_value = True
        capture = Mock()
        capture.get_frame.return_value = None
        cancelled = threading.Event()
        with patch("cloud.stream_recovery._page", return_value="login") as read_page:
            cancelled.set()
            self.assertEqual(
                enter_cloud_stream(session, capture, exit_event=threading.Event(), is_cancelled=cancelled.is_set),
                (False, False, None),
            )
            read_page.assert_not_called()

        session.connected.return_value = False
        with patch("cloud.stream_recovery._page") as read_page:
            ready, entered, error = enter_cloud_stream(session, capture, exit_event=threading.Event())
            self.assertFalse(ready)
            self.assertFalse(entered)
            assert error is not None
            self.assertIn("已关闭", error)
            read_page.assert_not_called()

    def test_enter_cloud_stream_times_out_when_play_never_yields_frame(self):
        from cloud.stream_recovery import NO_FIELD_WAIT, enter_cloud_stream

        session = Mock()
        session.connected.return_value = True
        capture = Mock()
        capture.get_frame.return_value = None
        clock_now = [0.0]

        def wait(duration):
            clock_now[0] += NO_FIELD_WAIT
            return False

        with patch("cloud.stream_recovery._page", return_value="play"):
            ready, entered, error = enter_cloud_stream(
                session,
                capture,
                exit_event=threading.Event(),
                wait=wait,
                clock=lambda: clock_now[0],
            )
        self.assertFalse(ready)
        self.assertFalse(entered)
        assert error is not None
        self.assertIn("超时", error)

    def test_enter_cloud_stream_continues_if_lobby_becomes_ready_during_timeout_reload(self):
        from cloud.stream_recovery import NO_FIELD_WAIT, enter_cloud_stream

        session = Mock()
        session.connected.return_value = True
        capture = Mock()
        frames = iter([None, object()])
        capture.get_frame.side_effect = lambda **kw: next(frames)
        reads = iter(["lobby", "lobby", "start", "play"])
        clock_now = [0.0]
        actions = []

        def page(sess, action="read", phase=None):
            if action == "read":
                return next(reads)
            actions.append((action, phase))
            if action == "reload":
                return "start"
            return "entering"

        def wait(duration):
            clock_now[0] += NO_FIELD_WAIT if clock_now[0] == 0.0 else duration
            return False

        with patch("cloud.stream_recovery._page", side_effect=page):
            result = enter_cloud_stream(
                session,
                capture,
                exit_event=threading.Event(),
                wait=wait,
                clock=lambda: clock_now[0],
            )
        self.assertEqual(result, (True, True, None))
        self.assertEqual(actions, [("reload", "lobby"), ("enter", "start")])

    def test_on_destroy_clears_inputs_when_browser_closes_concurrently(self):
        capture = Mock()
        capture.session.connected.return_value = True
        device = CloudInteraction(capture, Mock())
        device.keys = {"KeyW": "w"}
        device.buttons = {"left"}
        with patch.object(device, "release_inputs", side_effect=ConnectionError("云游戏浏览器已关闭")):
            device.on_destroy()
        self.assertEqual(device.keys, {})
        self.assertEqual(device.buttons, set())
