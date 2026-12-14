import json
import math
import unittest
from concurrent.futures import Future
from contextlib import chdir, nullcontext
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from ok import TaskDisabledException, og
from ok.ui.qt.kit.dialogs import Dialog
from ok.ui.qt.tasks import config_form
from ok.util.config import Config
from PIL import Image
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QLineEdit

from src.core.base_mixin.map_mixin import MapArrivalTimeout, MapLockedError, MapUnavailableError, WaypointLockedError
from src.core.config_migration import migrate_config_file_keys
from src.core.game_window import ManualCaptureError
from src.gui.patrol_tab import PatrolTab
from src.image.kibo_hunt import ShinyBadge, hunt_view
from src.image.route_navigation import MinimapLocator
from src.patches import cascade_dropdown_patch
from src.patrol import PatrolPoint, PatrolScheduler, PatrolStore, PatrolSubroute
from src.patrol.progress import Discoveries, Progress, discovery_markers, marker_position
from src.route.navigation import RouteInputReleaseError, RouteNavigationError, RouteNavigationMixin, RoutePathBlocked
from src.tasks.onetime.run_patrol_task import RunPatrolTask
from src.workshop import installer, package

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class PatrolTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        offline = Future()
        offline.set_result(None)
        self.enterContext(patch("src.gui.patrol_map.request_map", return_value=offline))
        self.enterContext(patch("src.patrol.scheduler.request_map", return_value=offline))
        self.store = PatrolStore()
        plan = self.store.create("Test", 200000, 2000001)
        self.x, self.z = plan.origin
        self.plan = self.store.update(
            plan,
            points=(
                PatrolPoint(self.x + 18, self.z, 6, {"wait": 1}),
                PatrolPoint(self.x + 18, self.z + 12, -3),
            ),
        )

    def test_edits_are_atomic_preserve_custom_code_and_reject_stale_or_invalid_data(self):
        meta = self.plan.directory / "meta.py"
        meta.write_text("raise AssertionError('must not execute')", encoding="utf-8")
        edited = self.store.update(self.plan, points=self.plan.points[::-1], options={"custom": [1]})
        self.assertEqual(edited.points[1].options, {"wait": 1})
        with self.assertRaises(ValueError):
            self.store.update(self.plan, name="stale")
        for point in (PatrolPoint(math.nan, 0), PatrolPoint(1e8, 0), PatrolPoint(0, 0, 1001)):
            with self.assertRaises(ValueError):
                self.store.update(edited, points=(point,))
        self.assertEqual(self.store.load(edited.directory.name), edited)
        self.assertIn("AssertionError", meta.read_text())
        for key in ("", "..", "../outside", "C:/windows"):
            with self.assertRaises(ValueError):
                self.store.folder(key)

    def test_workshop_preview_trust_relative_import_and_changed_plan(self):
        self.plan = self.store.update(self.plan, start_height=-4.5)
        folder = self.plan.directory
        (folder / "meta.py").write_text(
            "from .custom import Scheduler\nMETA = {'scheduler': Scheduler}\n", encoding="utf-8"
        )
        (folder / "custom.py").write_text(
            "from src.patrol import PatrolScheduler\n"
            "class Scheduler(PatrolScheduler):\n"
            "    def run(self):\n"
            "        self.task.record_options(self.plan.points[0].options)\n",
            encoding="utf-8",
        )
        manifest = package.suggest_manifest(folder, "patrol")
        data = package.build_package(folder, manifest)
        details = package.inspect_package(data)
        self.assertTrue(details["cover"])
        self.assertEqual(details["manifest"]["route"]["length_m"], 30)
        row = installer.install(data)
        task = Mock()
        task._watch_frames.return_value = nullcontext()
        task.active_time.return_value = 1.0
        with self.assertRaises(ValueError):
            RunPatrolTask.run_patrol(task, row["path"])
        task.record_options.assert_not_called()
        installer.set_trust(row["id"], installer.inspect_installed(row["id"])["digest"])
        RunPatrolTask.run_patrol(task, row["path"])
        task.record_options.assert_called_once_with({"wait": 1})
        installed = self.store.load(row["directory"])
        self.assertEqual(installed.start_height, -4.5)
        self.store.update(installed, points=installed.points[::-1])
        with self.assertRaises(ValueError):
            RunPatrolTask.run_patrol(task, row["path"])
        with self.assertRaises(ValueError):
            self.store.delete(installed)
        installer.uninstall(row["id"], preserve=True)

    def test_empty_plan_is_editable_but_cannot_be_published(self):
        plan = self.store.update(self.plan, points=())
        with self.assertRaises(ValueError):
            package.build_package(plan.directory, package.suggest_manifest(plan.directory, "patrol"))

    def test_queue_migration_preserves_existing_order(self):
        path = Path.cwd() / "RunPatrolTask.json"
        key = self.plan.directory.name
        with patch.object(Config, "config_folder", str(path.parent)):
            task = RunPatrolTask(Mock(), Mock())
            path.write_text(json.dumps({"巡游路线": key}), encoding="utf-8")
            migrate_config_file_keys("RunPatrolTask", task.config_key_migrations)
            self.assertEqual(json.loads(path.read_bytes())["巡游队列"], key)
            task.load_config()
            self.assertEqual(task.config["巡游队列"], [key])
            task.config["巡游队列"] = [key, "other", key]
            task.load_config()
            self.assertEqual(task.config["巡游队列"], [key, "other", key])

    def test_framework_queue_refreshes_saves_reorders_and_runs_once(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        self.enterContext(patch.object(og, "app", SimpleNamespace(tr=str)))
        self.enterContext(patch.object(Config, "config_folder", str(Path.cwd() / "configs")))
        self.enterContext(patch.object(config_form, "config_editor", config_form.config_editor))
        self.enterContext(patch.object(cascade_dropdown_patch, "_PATCH_INSTALLED", False))
        cascade_dropdown_patch.install_cascade_dropdown_patch()
        task = RunPatrolTask(Mock(), og.app)
        task.load_config()
        form = config_form.ConfigForm(task, task.config, task.default_config, task.config_description, task.config_type)
        self.addCleanup(form.close)
        form.show()
        app.processEvents()
        self.assertNotIn("循环运行", task.default_config)
        editor = form.config_widget_by_key[task.route_config_key]
        combo = editor.rows.itemAt(0).widget().combo
        other = self.store.create("New", 200000, 2000001)
        self.store.update(other, points=self.plan.points)
        combo.showPopup()
        index = combo.findData(other.directory.name)
        self.assertGreaterEqual(index, 0)
        combo.setCurrentIndex(index)
        combo.hidePopup()
        for key in (self.plan.directory.name, other.directory.name):
            editor.add_button.click()
            row = editor.rows.itemAt(editor.rows.count() - 1).widget()
            row.combo.setCurrentIndex(row.combo.findData(key))
        editor.rows.itemAt(1).widget().up.click()
        editor._save_plan("常用")
        editor.rows.itemAt(0).widget().remove.click()
        editor._load_plan("常用")
        expected = [self.plan.directory.name, other.directory.name, other.directory.name]
        self.assertEqual(task.config[task.route_config_key], expected)
        self.assertFalse(Path("user_data/configs/route_plans.json").exists())
        with patch.object(task, "run_patrol") as run, patch.object(task, "info_set"):
            task.run()
            self.assertEqual(
                run.call_args_list, [call(self.plan.directory), call(other.directory), call(other.directory)]
            )
            run.reset_mock()
            task.single_route_key = other.directory.name
            task.run()
            run.assert_called_once_with(other.directory)
            self.assertIsNone(task.single_route_key)
            self.assertEqual(task.config[task.route_config_key], expected)
            run.reset_mock()
            task.executor.check_enabled.side_effect = [None, TaskDisabledException()]
            with self.assertRaises(TaskDisabledException):
                task.run()
            run.assert_called_once_with(self.plan.directory)

    def test_manual_capture_uses_fresh_frames_and_matches_the_selected_map(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[298:782, 548:1372] = cv2.imread(str(FIXTURES / "map/village.webp"))
        task = object.__new__(RunPatrolTask)
        with (
            patch.object(RunPatrolTask, "executor", Mock()),
            patch.object(RunPatrolTask, "tr", staticmethod(str)),
            patch("src.tasks.onetime.run_patrol_task.capture_manual_frame", return_value=frame) as capture,
        ):
            point = task.capture_point(200000)
            self.assertLess(math.dist(point.xz, self.plan.origin), 1)
            with self.assertRaises(ValueError):
                task.capture_point(100000)
            capture.side_effect = ManualCaptureError("window changed")
            with self.assertRaises(ManualCaptureError):
                task.capture_point(200000)
            self.assertFalse(task._capturing)

    def test_minimap_projection_and_refinement(self):
        area = self.plan.area
        locator = SimpleNamespace(area=area, position=self.plan.origin, ratio=0.25, scale=0.4)
        pos, source = marker_position(locator, 85, 60)
        self.assertEqual(source, "minimap")
        px, py = area.projection.world_to_pixel(*pos)
        x, y = area.projection.world_to_pixel(*self.plan.origin)
        self.assertAlmostEqual(px - x, (2 * (85 - 2.6) - 145) * 1.6)
        self.assertAlmostEqual(py - y, (2 * (60 + 1.3) - 123) * 1.6)
        items = Discoveries()
        items.add(*marker_position(locator, 400, 200), 1, 1)
        self.assertEqual(items.items[0].source, "sighting")
        items.add(pos, source, 1, 2)
        self.assertIsNone(items.add(pos, source, 2, 9))
        self.assertEqual([item.source for item in items.items], ["minimap"])
        items.add((pos[0] + 15, pos[1]), source, 2, 10)
        self.assertEqual(len(items.items), 2)

    def test_distant_pinned_badge_is_one_sighting_during_flight(self):
        locator = SimpleNamespace(area=self.plan.area, position=self.plan.origin, ratio=0.25, scale=0.4)
        items = Discoveries()
        # Consecutive observed directions on the same APAP flight.
        for i, ear in enumerate(((106, 46), (108, 61), (107, 72), (101, 81), (92, 88))):
            locator.position = self.plan.origin[0] + 14 * i, self.plan.origin[1]
            items.add(*marker_position(locator, *ear), 4, 2 * i)
        self.assertEqual([item.source for item in items.items], ["sighting"])
        self.assertEqual(items.items[0].xz, self.plan.origin)

    def test_two_pinned_badges_share_a_sighting_position_but_refine_separately(self):
        task = Mock(tr=str, paused=True)
        scheduler = PatrolScheduler(task, self.plan)
        scheduler._started = 0.0
        locator = MinimapLocator(self.plan.area, self.plan.origin)
        locator.scale = 1.6 * locator.ratio
        scheduler.locator = locator
        frame = np.zeros((540, 960, 3), np.uint8)

        def observe(seconds, *ears):
            task.active_time.return_value = seconds
            task.executor.method.frame_timestamp = seconds
            badges = [ShinyBadge(x - 8, y - 4, 12.5, 13.5, 0.9, True) for x, y in ears]
            # The same pair is also visible in the field.
            badges.extend(ShinyBadge(x, 411, 19, 21, 0.9, False) for x in (309, 353))
            with patch("src.image.kibo_hunt.special_kibo_badges", return_value=badges):
                scheduler.observe(frame.copy(), locator.position)
            return task.progress.discoveries

        # R1124, two different bearings at radii 63.95 and 67.81 pixels.
        first, second = observe(1, (96, 36), (108, 52))
        self.assertEqual(first.xz, second.xz)
        self.assertEqual(first.xz, self.plan.origin)
        self.assertNotEqual(first.bearing, second.bearing)
        self.assertEqual(discovery_markers((first, second), self.plan.area_id), {(first.xz, "sighting"): [1, 2]})
        with patch.object(scheduler, "mark", wraps=scheduler.mark) as mark:
            self.assertEqual(observe(1.2, (96, 36), (108, 52)), (first, second))
            self.assertEqual(mark.call_count, 4)  # Two map pins and two confirmed field boxes.
        locator.position = self.x + 14, self.z
        self.assertEqual(observe(3, (108, 52), (96, 36)), (first, second))
        left, right = observe(4, (94, 55), (96, 36))
        self.assertEqual(left, first)
        self.assertEqual(right.xz, marker_position(locator, 94, 55)[0])
        left, right = observe(5, (87, 46), (94, 55))
        self.assertEqual((left.source, right.source), ("minimap", "minimap"))
        self.assertEqual(left.xz, marker_position(locator, 87, 46)[0])
        self.assertEqual(right.xz, marker_position(locator, 94, 55)[0])
        task.screenshot.assert_called_once()
        self.assertIsNone(scheduler._shiny_evidence)

    def test_nearby_field_badges_moving_together_remain_two_discoveries(self):
        task = Mock(tr=str, paused=True)
        scheduler = PatrolScheduler(task, self.plan)
        scheduler._started = 0.0
        scheduler.locator = MinimapLocator(self.plan.area, self.plan.origin)
        frame = cv2.imread(str(FIXTURES / "kibo/shiny_separate_pair.png"))
        assert frame is not None
        # Both move 30 px per scan. The new left badge is closest to the old right badge.
        for index in range(5):
            task.active_time.return_value = task.executor.method.frame_timestamp = 1 + index * 0.2
            scheduler.observe(np.roll(frame, 30 * index, axis=1), self.plan.origin)
        self.assertEqual(len(scheduler.discoveries.items), 2)
        self.assertTrue(all(item.source == "sighting" for item in scheduler.discoveries.items))

    def test_only_confirmed_field_badges_are_registered_and_drawn(self):
        task = Mock(tr=str, paused=True)
        scheduler = PatrolScheduler(task, self.plan)
        scheduler._started = 0.0
        scheduler.locator = MinimapLocator(self.plan.area, self.plan.origin)
        frame = np.zeros((540, 960, 3), np.uint8)
        first, second = (ShinyBadge(x, 411, 19, 21, 0.99, False) for x in (309, 353))
        with (
            patch("src.image.kibo_hunt.special_kibo_badges", side_effect=[[first], [], [first, second]]),
            patch("src.patrol.scheduler.draw_shiny_badges", return_value=frame) as draw,
        ):
            for seconds in (1.0, 1.2):
                task.active_time.return_value = seconds
                task.executor.method.frame_timestamp = seconds
                scheduler.observe(frame.copy(), self.plan.origin)
                self.assertFalse(scheduler.discoveries.items)
                task.screenshot.assert_not_called()
            task.active_time.return_value = 1.4
            task.executor.method.frame_timestamp = 1.4
            scheduler.observe(frame, self.plan.origin)
            self.assertEqual(len(scheduler.discoveries.items), 1)
            task.screenshot.assert_called_once()
            draw.assert_called_once_with(frame, (first,))

    def test_actual_hud_terrain_and_badge_feed_the_same_discovery(self):
        plan = self.store.create("Forest", 100000, 1000003)
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[35:211, 56:233] = cv2.imread(str(FIXTURES / "map/forest_node_minimap.png"))
        badge = hunt_view(cv2.imread(str(FIXTURES / "kibo/shiny_field.jpg")))[268:325, 315:377]
        frame[56:122, 149:215] = cv2.resize(badge, (66, 66))
        task = Mock(tr=str)
        task.active_time.return_value = 1.0
        scheduler = PatrolScheduler(task, plan)
        scheduler._started = 0.0
        scheduler.locator = MinimapLocator(plan.area, plan.origin)
        here = scheduler.locator.locate(frame)
        self.assertIsNotNone(here)
        ((position, source),) = scheduler.detect(frame)
        self.assertEqual(source, "minimap")
        self.assertGreater(math.dist(position, here), 5)
        self.assertLess(math.dist(position, here), 60)

        scheduler.observe(frame, here)
        task.active_time.return_value = 2.0
        scheduler.observe(frame, here)
        task.screenshot.assert_called_once()
        self.assertEqual(task.screenshot.call_args.args, ("shiny/patrol",))
        annotated = task.screenshot.call_args.kwargs["frame"]
        self.assertEqual(annotated.shape, frame.shape)
        self.assertTrue(np.any(np.any(annotated != frame, axis=2) & np.all(annotated == (60, 255, 60), axis=2)))
        self.assertIsNone(scheduler._shiny_evidence)

    def test_editor_click_pan_zoom_reorder_height_and_reload(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = PatrolTab(self.store)
        self.addCleanup(tab.close)
        tab.resize(980, 720)
        tab.show()
        app.processEvents()
        canvas = tab.canvas
        canvas.fit()
        assert tab.plan is not None and canvas.plan is not None
        pos = QPointF(123, 119)

        def mouse(kind, position):
            button = Qt.MouseButton.LeftButton
            event = QMouseEvent(kind, position, position, button, button, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(canvas, event)

        anchor = canvas.native(pos)
        canvas.zoom_by(1.5, pos)
        self.assertLess((canvas.native(pos) - anchor).manhattanLength(), 1e-6)
        mouse(QEvent.Type.MouseButtonPress, pos)
        mouse(QEvent.Type.MouseMove, pos + QPointF(40, 20))
        mouse(QEvent.Type.MouseButtonRelease, pos + QPointF(40, 20))
        self.assertEqual(len(tab.plan.points), 2)
        self.assertNotEqual(canvas.native(pos), anchor)
        expected = tab.plan.area.projection.pixel_to_world(*canvas.native(pos).toTuple())
        mouse(QEvent.Type.MouseButtonPress, pos)
        mouse(QEvent.Type.MouseButtonRelease, pos)
        self.assertEqual(len(tab.plan.points), 3)
        self.assertLess(math.dist(tab.plan.points[-1].xz, expected), 1e-5)
        tab.coords[2].setValue(-9.5)
        self.assertEqual(canvas.plan.points[-1].height, -9.5)
        tab.up.click()
        self.assertEqual(canvas.plan.points[1].height, -9.5)
        self.assertEqual(canvas.plan.points[2], self.plan.points[1])
        tab.start_height.setText("-7.5")
        tab.start_height.editingFinished.emit()
        tab._refresh()
        self.assertEqual(tab.plan.start_height, -7.5)
        tab.start_height.clear()
        tab.start_height.editingFinished.emit()
        self.assertIsNone(tab.plan.start_height)
        self.assertEqual(tab.plan, self.store.load(self.plan.directory.name))
        progress = Progress(tab.plan, "running", 1, frozenset({0}), expected, (), 42)
        task = SimpleNamespace(enabled=True, progress=progress)
        tab.executor = Mock(current_task=task)
        tab.executor.get_task_by_class.return_value = task
        tab._sync()
        self.assertEqual(canvas.progress, progress)
        self.assertIn("1/3", tab.status.text())
        self.assertIn("预计完成", tab.status.text())
        self.assertEqual([tab.points.item(i).text()[0] for i in range(3)], ["✓", "▶", "·"])
        self.assertFalse(tab.remove.isEnabled())
        self.assertFalse(canvas.editable)
        self.assertFalse(canvas.grab().isNull())

    def test_rename_and_delete_use_themed_dialogs_and_clean_queue(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        tab = PatrolTab(self.store)
        self.addCleanup(tab.close)
        tab.show()
        app.processEvents()
        key = self.plan.directory.name
        task = SimpleNamespace(
            enabled=False, progress=None, route_config_key="巡游队列", config={"巡游队列": [key, "other", key]}
        )
        tab.executor = Mock(current_task=None)
        tab.executor.get_task_by_class.return_value = task
        seen = []

        def respond(accept, new_name=None):
            dialog = next(d for d in tab.findChildren(Dialog) if d.isVisible())
            seen.append(dialog.title_label.text())
            if new_name:
                field = dialog.findChild(QLineEdit)
                assert field is not None
                field.setText(new_name)
            (dialog.ok_button if accept else dialog.cancel_button).click()

        QTimer.singleShot(0, lambda: respond(True, "Renamed"))
        tab.rename.click()
        self.assertEqual(self.store.load(key).name, "Renamed")
        with patch.object(self.store, "delete") as delete:
            QTimer.singleShot(0, lambda: respond(False))
            tab.delete.click()
            delete.assert_not_called()
            QTimer.singleShot(0, lambda: respond(True))
            tab.delete.click()
            delete.assert_called_once()
        self.assertEqual(seen, ["重命名", "删除巡游", "删除巡游"])
        self.assertEqual(task.config["巡游队列"], ["other"])

    def flight(self):
        task = Mock(paused=False, tr=str)
        task._can_drive.return_value = True
        task._set_mounted.return_value = True
        task.teleport_to.return_value = SimpleNamespace(area_id=200000, x=self.x, z=self.z)
        task.active_time.side_effect = lambda: self.now
        self.now = 0.0
        self.frames = []
        self.held = set()
        self.presses = []

        def down(key, **kwargs):
            self.presses.append(key)
            self.held.add(key)

        task.executor.interaction = SimpleNamespace(send_key_down=down, send_key_up=self.held.remove)
        self.position = self.plan.origin

        def locate(locator, frame, **kwargs):
            locator.position = self.position
            return self.position

        self.enterContext(patch("src.image.route_navigation.MinimapLocator.locate", locate))
        task._resting_position.side_effect = lambda locator: locator.locate(None)

        def loop(time_out, **kwargs):
            for _ in range(math.ceil(time_out * 10)):
                self.now += 0.1
                self.frames.append(task.progress)
                yield None

        task.loop = loop

        def follow(locator, poses, keys, flight, **kwargs):
            keys.set("w")
            locator.locate(None)
            self.now += 2
            self.position = poses[-1].xz
            locator.locate(None)

        task._follow_line.side_effect = follow
        scheduler = PatrolScheduler(task, self.plan)
        scheduler.detect = lambda frame: [(self.plan.points[0].xz, "minimap")]
        return scheduler

    def test_start_height_overrides_launch_before_the_first_leg_including_zero(self):
        for height in (9, -4, 0, None):
            with self.subTest(height=height):
                scheduler = self.flight()
                scheduler.launch_height = 17
                scheduler.plan = replace(self.plan, start_height=height)
                scheduler.detect = lambda frame: ()
                scheduler.change_height = Mock()
                scheduler.go_to_start()
                scheduler.change_height.assert_called_once_with(17 if height is None else height)
                scheduler.task._follow_line.assert_not_called()

    def test_flight_switches_lifts_releases_and_reports_even_after_last_point(self):
        scheduler = self.flight()
        task = scheduler.task
        scheduler.execute()
        task.teleport_to.assert_called_once_with(200000, 2000001)
        task._ensure_airborne.assert_called_once()
        self.assertEqual(self.presses, ["space", "w", "space", "w", "ctrl"])
        self.assertFalse(self.held)
        self.assertEqual([c.args[0] for c in task.send_key.call_args_list][:3], ["1", "2", "3"])
        self.assertTrue(any(p.segment == 1 and p.completed == {0} and p.remaining > 0 for p in self.frames))
        result = task.progress
        self.assertEqual(result.state, "completed")
        doc = json.loads((result.report / "report.json").read_bytes())
        self.assertEqual(doc["completed_segments"], [1, 2])
        self.assertEqual(len(doc["discoveries"]), 1)
        with Image.open(result.report / doc["map"]) as image:
            self.assertEqual(image.size, (1920, 1080))
            self.assertIn((255, 224, 77), {color for _, color in image.getcolors(1 << 20) or []})

    def test_cancellation_releases_keys_and_preserves_partial_report(self):
        scheduler = self.flight()
        task = scheduler.task
        scheduler.plan = replace(self.plan, options={"switch_interval": 0})

        def stop(locator, poses, keys, *args, **kwargs):
            keys.set("w")
            raise TaskDisabledException()

        task._follow_line.side_effect = stop
        with self.assertRaises(TaskDisabledException):
            scheduler.execute()
        self.assertFalse(self.held)
        task.send_key.assert_not_called()
        self.assertEqual(task.progress.state, "stopped")
        self.assertEqual(task.progress.completed, set())
        self.assertTrue((task.progress.report / "report.json").is_file())

    def test_descent_defers_switching_and_arrival_does_not_count_the_lift_twice(self):
        scheduler = self.flight()
        scheduler.plan = replace(self.plan, points=(PatrolPoint(self.x, self.z, -24),))
        switches = []
        scheduler.task.send_key.side_effect = lambda *a, **kw: switches.append(set(self.held))

        def hover(index, point):
            self.assertEqual(scheduler.task.progress.remaining, 0)
            scheduler.wait(0.3)

        scheduler.on_point = hover
        scheduler.execute()
        self.assertTrue(switches)
        self.assertFalse(any("ctrl" in keys for keys in switches))
        self.assertEqual(switches[-1], set())

    def test_lost_lift_fix_releases_then_only_holds_for_the_remaining_time(self):
        scheduler = self.flight()
        scheduler.locator = Mock(position=self.position)
        scheduler.locator.locate.side_effect = [self.position, self.position, None, *([self.position] * 10)]

        def recover(locator):
            self.assertFalse(self.held)
            self.now += 2.0
            return self.position

        scheduler.task._resting_position.side_effect = recover
        scheduler.change_height(-8)
        self.assertEqual(self.presses, ["ctrl", "ctrl"])
        self.assertAlmostEqual(self.now, 3, delta=0.1)
        self.assertFalse(self.held)
        self.assertIsNone(scheduler._lifting_until)

    def test_lost_lift_fix_cannot_resume_if_displaced_or_lost_again(self):
        for drift in (4, 0):
            with self.subTest(drift=drift):
                scheduler = self.flight()
                scheduler.locator = Mock(position=self.position)
                scheduler.locator.locate.return_value = None
                scheduler.task._resting_position.side_effect = lambda locator: (self.x + drift, self.z)
                with self.assertRaises(RouteNavigationError):
                    scheduler.change_height(8)
                scheduler.task._resting_position.assert_called_once()
                self.assertEqual(len(self.presses), 1 if drift else 2)
                self.assertFalse(self.held)

    def test_navigation_rechecks_coasting_distance_and_corrects_from_rest(self):
        scheduler = self.flight()
        scheduler.arrival_radius = 2
        task = scheduler.task
        task._follow_line.side_effect = lambda *a, **kw: RouteNavigationMixin._follow_line(task, *a, **kw)
        stops = []

        def coast(locator):
            if stops:
                self.assertFalse(self.held)
                self.position = self.position[0] + 1, self.z
            stops.append(self.position)
            return locator.locate(None)

        task._resting_position.side_effect = coast

        def loop(time_out, **kwargs):
            for _ in range(math.ceil(time_out * 10)):
                self.now += 0.1
                if "w" in self.held:
                    self.position = (min(self.x + 18, self.position[0] + 0.8), self.z)
                yield None

        task.loop = loop
        scheduler.plan = replace(self.plan, points=self.plan.points[:1])
        heading = (90 + self.plan.area.projection.rotation_deg) % 360
        with (
            patch("src.route.navigation.minimap_heading", return_value=heading),
            patch("src.patrol.scheduler.minimap_heading", return_value=heading),
        ):
            scheduler.execute()
        self.assertGreaterEqual(len(stops), 3)
        self.assertLess(stops[1][0], self.plan.points[0].x - 2)
        self.assertLessEqual(math.dist(self.position, self.plan.points[0].xz), 2)
        self.assertFalse(self.held)

    def test_patrol_allows_coasting_but_still_settles_before_point_actions(self):
        scheduler = self.flight()
        task = scheduler.task
        scheduler.on_point = Mock()
        scheduler.plan = replace(self.plan, points=self.plan.points[:1])

        def stop_short(locator, poses, keys, flight, **kwargs):
            self.assertEqual(kwargs["arrival_radius"], 6)
            keys.set("w")
            self.position = (self.x + 12, self.z)

        def settle(locator):
            self.assertFalse(self.held)
            return locator.locate(None)

        task._follow_line.side_effect = stop_short
        task._resting_position.side_effect = settle
        scheduler.execute()
        task._follow_line.assert_called_once()
        self.assertEqual(task._resting_position.call_count, 2)
        scheduler.on_point.assert_called_once_with(0, self.plan.points[0])
        self.assertEqual(self.presses, ["space", "w", "space"])
        self.assertEqual(task.progress.position, (self.x + 12, self.z))

    def test_blocked_leg_realigns_from_fresh_fix_without_repeating_previous_points(self):
        scheduler = self.flight()
        task = scheduler.task
        follow = task._follow_line.side_effect
        scheduler.on_point = Mock()
        scheduler.change_height = Mock()
        stopped = self.x + 18, self.z + 2

        def block_once(locator, poses, keys, flight, **kwargs):
            if task._follow_line.call_count == 2:
                keys.set("w")
                self.position = stopped
                raise RoutePathBlocked("tree")
            if task._follow_line.call_count == 3:
                self.assertFalse(self.held)
                self.assertEqual(poses[0].xz, stopped)
                self.assertEqual(task.progress.completed, {0})
            follow(locator, poses, keys, flight, **kwargs)

        task._follow_line.side_effect = block_once
        scheduler.execute()
        task.teleport_to.assert_called_once()
        self.assertEqual(task._follow_line.call_count, 3)
        self.assertEqual(scheduler.change_height.call_args_list, [call(12), call(6), call(8), call(-3)])
        self.assertEqual(scheduler.on_point.call_args_list, [call(i, p) for i, p in enumerate(self.plan.points)])
        self.assertEqual(task.progress.completed, {0, 1})
        self.assertFalse(self.held)

    def test_early_exit_brakes_measured_glide_before_waiting_for_rest_and_retrying(self):
        scheduler = self.flight()
        task = scheduler.task
        scheduler.plan = replace(self.plan, points=self.plan.points[:1])
        task._resting_position.side_effect = lambda locator: RouteNavigationMixin._resting_position(task, locator)
        follow = task._follow_line.side_effect
        loop = task.loop
        gliding = False

        def block_once(locator, poses, keys, *args, **kwargs):
            nonlocal gliding
            if task._follow_line.call_count == 1:
                keys.set("w")
                gliding = True
                raise RoutePathBlocked("unexpected exit in flight")
            self.assertFalse(gliding)
            self.assertFalse(self.held)
            self.assertEqual(poses[0].xz, self.position)
            self.assertGreater(self.position[0], self.x)
            follow(locator, poses, keys, *args, **kwargs)

        def coast(*args, **kwargs):
            for frame in loop(*args, **kwargs):
                if gliding:
                    self.position = (self.position[0] + 0.6, self.z)
                yield frame

        def brake(seconds):
            nonlocal gliding
            self.assertEqual(self.held, {"s"})
            self.assertLessEqual(seconds, 0.2)
            gliding = False

        task.loop = coast
        task.sleep.side_effect = brake
        task._follow_line.side_effect = block_once
        heading = (90 + self.plan.area.projection.rotation_deg) % 360
        with patch("src.patrol.scheduler.minimap_heading", return_value=heading):
            scheduler.execute()
        self.assertEqual(self.presses, ["space", "w", "s", "space", "w", "space"])
        self.assertFalse(self.held)
        self.assertEqual(task.progress.completed, {0})

    def test_braking_needs_continuous_fixes_visible_camera_and_focus(self):
        scheduler = self.flight()
        locator = Mock(area=self.plan.area)
        locator.locate.side_effect = lambda frame: (self.x + 6 * self.now, self.z)
        with patch("src.patrol.scheduler.minimap_heading", return_value=None):
            scheduler._brake_glide(locator)
        with patch("src.patrol.scheduler.minimap_heading", return_value=0):
            locator.locate.side_effect = lambda frame: (
                None if round(self.now * 10) % 2 else (self.x + 6 * self.now, self.z)
            )
            scheduler._brake_glide(locator)
            locator.locate.side_effect = lambda frame: (self.x, self.z)
            scheduler._brake_glide(locator)
            scheduler.task._can_drive.return_value = False
            with self.assertRaises(RouteNavigationError):
                scheduler._brake_glide(locator)
        self.assertFalse(self.presses)

    def test_retry_budget_never_accepts_a_distant_fix_or_repeats_a_lift(self):
        scheduler = self.flight()
        task = scheduler.task
        scheduler.on_point = Mock()
        task._follow_line.side_effect = RoutePathBlocked("tree")
        with self.assertRaisesRegex(RoutePathBlocked, "tree"):
            scheduler.execute()
        self.assertEqual(task._follow_line.call_count, 3)
        self.assertEqual(self.presses, ["space", "space"])
        scheduler.on_point.assert_not_called()
        self.assertFalse(self.held)
        self.assertEqual(task.progress.state, "failed")
        self.assertEqual(task.progress.completed, set())
        self.assertEqual(task.progress.segment, 0)

    def test_no_navigation_retry_after_loss_of_control_or_failed_release(self):
        for error in (RouteInputReleaseError("release"), RoutePathBlocked("blocked")):
            with self.subTest(error=error):
                scheduler = self.flight()
                task = scheduler.task

                def fail(locator, poses, keys, *args, **kwargs):
                    keys.set("w")
                    if isinstance(error, RoutePathBlocked):
                        task._can_drive.return_value = False
                    raise error

                task._follow_line.side_effect = fail
                expected = RouteNavigationError if isinstance(error, RoutePathBlocked) else RouteInputReleaseError
                with self.assertRaises(expected):
                    scheduler.execute()
                task._follow_line.assert_called_once()
                self.assertFalse(self.held)

    def test_lost_minimap_does_not_restart_movement_until_the_position_is_confirmed(self):
        scheduler = self.flight()
        task = scheduler.task
        task._follow_line.side_effect = RouteNavigationError("lost fix")
        task._resting_position.side_effect = [
            self.position,
            RouteNavigationError("moving"),
            RouteNavigationError("lost"),
        ]
        with self.assertRaisesRegex(RouteNavigationError, "lost"):
            scheduler.execute()
        task._follow_line.assert_called_once()
        self.assertEqual(task.progress.completed, set())
        self.assertFalse(self.held)

    def test_teleport_rechecks_late_arrivals_with_the_strict_spawn_radius(self):
        for drift, expected in ((0.33, 1), (4, 2)):
            with self.subTest(drift=drift):
                scheduler = self.flight()
                task = scheduler.task
                self.position = self.x + drift, self.z
                task.teleport_to.side_effect = [MapArrivalTimeout("late"), task.teleport_to.return_value]
                scheduler.execute()
                self.assertEqual(task.teleport_to.call_count, expected)
                task._return_map_hud.assert_called_once()
                task._set_mounted.assert_called_once()

    def test_only_transient_teleport_errors_retry_and_only_once(self):
        for error, attempts in ((MapUnavailableError, 2), (MapLockedError, 1), (WaypointLockedError, 1)):
            with self.subTest(error=error):
                scheduler = self.flight()
                task = scheduler.task
                task.teleport_to.side_effect = error("unavailable")
                with self.assertRaises(error):
                    scheduler.execute()
                self.assertEqual(task.teleport_to.call_count, attempts)
                task._set_mounted.assert_not_called()
                self.assertFalse(self.held)

    def interrupted_task(self, plan, *, copies=1, failure=TaskDisabledException):
        task = self.flight().task
        task.single_route_key = task.interrupted = None
        task._configured_queue.return_value = (plan.directory.name,) * copies
        task.run_patrol = RunPatrolTask.run_patrol.__get__(task)
        task._watch_frames.return_value = nullcontext()
        self.enterContext(patch.object(PatrolScheduler, "detect", return_value=()))
        self.enterContext(patch.object(PatrolScheduler, "on_point", task.arrived))
        follow = task._follow_line.side_effect

        def stop_on_last_leg(locator, poses, keys, flight, **kwargs):
            if task._follow_line.call_count >= copies * len(plan.points):
                keys.set("w")
                raise failure("interrupted")
            follow(locator, poses, keys, flight, **kwargs)

        task._follow_line.side_effect = stop_on_last_leg
        with self.assertRaises(failure):
            RunPatrolTask.run(task)
        self.assertFalse(self.held)
        self.assertEqual(task.progress.completed, set(range(len(plan.points) - 1)))
        self.assertEqual(task.progress.state, "stopped" if failure is TaskDisabledException else "failed")
        task._follow_line.side_effect = follow
        task.get_player_position.return_value = SimpleNamespace(area_id=200000, x=self.position[0], z=self.position[1])
        task.reset_mock()
        self.presses.clear()
        return task

    def test_resume_same_queue_occurrence_in_place_and_clear_after_success(self):
        task = self.interrupted_task(self.plan, copies=2, failure=RoutePathBlocked)
        previous_report = task.progress.report
        RunPatrolTask.run(task)
        task.teleport_to.assert_not_called()
        task._ensure_airborne.assert_called_once_with(allow_takeoff=False)
        task._follow_line.assert_called_once()
        task.arrived.assert_called_once_with(1, self.plan.points[1])
        self.assertEqual(self.presses, ["w", "ctrl"])
        self.assertIsNone(task.interrupted)
        doc = json.loads((task.progress.report / "report.json").read_bytes())
        self.assertEqual(doc["resumed_from"], previous_report.name)
        self.assertEqual(doc["completed_segments"], [1, 2])
        self.assertEqual(json.loads((previous_report / "report.json").read_bytes())["status"], "failed")
        RunPatrolTask.run(task)
        self.assertEqual(task.teleport_to.call_count, 2)

    def test_moved_player_rebuilds_only_the_interrupted_subroute_without_repeating_actions(self):
        key = self.plan.directory.name
        merged = self.store.merge("Two", [key, key])
        task = self.interrupted_task(merged)
        task.get_player_position.return_value = SimpleNamespace(area_id=100000)
        self.position = self.plan.origin
        RunPatrolTask.run(task)
        task.teleport_to.assert_called_once()
        self.assertEqual(task._follow_line.call_count, 2)
        self.assertEqual(self.presses, ["space", "w", "space", "w", "ctrl"])
        task.arrived.assert_called_once_with(3, merged.points[3])
        self.assertEqual(task.progress.completed, {0, 1, 2, 3})

    def test_resume_allows_a_short_glide_only_along_the_unfinished_leg(self):
        scheduler = self.flight()
        scheduler.plan = replace(self.plan, points=(PatrolPoint(self.x + 40, self.z),))
        expected = self.position
        for dx, dz, accepted in ((7, 0, True), (18, 3, True), (25, 0, False), (-12, 0, False), (12, 9, False)):
            with self.subTest(dx=dx, dz=dz):
                self.position = self.x + dx, self.z + dz
                scheduler.task.get_player_position.return_value = SimpleNamespace(
                    area_id=200000, x=self.position[0], z=self.position[1]
                )
                self.assertEqual(
                    scheduler._rejoin_position(scheduler.plan.subroutes[0], expected),
                    self.position if accepted else None,
                )
        scheduler.plan = self.plan
        self.assertFalse(scheduler._near_interrupted_leg((self.x + 10, self.z), (self.x + 27, self.z)))
        self.assertFalse(self.presses)

    def test_edited_patrol_cannot_reuse_an_old_interruption(self):
        task = self.interrupted_task(self.plan)
        edited = self.store.update(self.plan, start_height=3)
        self.position = self.plan.origin
        RunPatrolTask.run(task)
        task.get_player_position.assert_not_called()
        task.teleport_to.assert_called_once()
        self.assertEqual(task.arrived.call_args_list, [call(i, p) for i, p in enumerate(edited.points)])
        self.assertIsNone(task.progress.resumed_from)

    def test_editor_offers_resume_or_fresh_start_for_the_interrupted_patrol(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        task = self.interrupted_task(self.plan)
        task.enabled = False
        tab = PatrolTab(self.store)
        self.addCleanup(tab.close)
        tab.executor = Mock(current_task=None, current_job=None, exclusive_owner=None, onetime_tasks=[])
        tab.executor.get_task_by_class.return_value = task
        tab.show()
        app.processEvents()
        self.assertEqual(tab.run_button.text(), "继续巡游")
        self.assertTrue(tab.restart.isVisible())
        with patch("src.gui.patrol_tab.start_single_route") as start:
            tab.run_button.click()
            self.assertIsNotNone(task.interrupted)
            tab.restart.click()
            self.assertIsNone(task.interrupted)
            self.assertEqual(start.call_args_list, [call(task, tab, self.plan.directory.name)] * 2)
            self.assertEqual(tab.run_button.text(), "运行巡游")
            self.assertFalse(tab.restart.isVisible())

    def test_subroutes_merge_import_cross_map_execution_and_reports(self):
        first = self.store.update(self.plan, start_height=8, options={"switch_interval": 2})
        second = self.store.create("Forest", 100000, 1000003)
        fx, fz = second.origin
        second = self.store.update(
            second,
            start_height=-3,
            options={"switch_interval": 0},
            points=(PatrolPoint(fx + 14, fz + 6, 4, {"wait": 2}),),
        )
        merged = self.store.merge("Combined", [first.directory.name, second.directory.name])
        self.assertTrue(merged.is_multi)
        self.assertEqual(len(merged.subroutes), 2)
        self.assertEqual(merged.areas, (200000, 100000))
        self.assertEqual([s.name for s in merged.subroutes], ["Test", "Forest"])
        self.assertEqual([s.start_height for s in merged.subroutes], [8, -3])
        self.assertEqual([s.options["switch_interval"] for s in merged.subroutes], [2, 0])
        self.assertAlmostEqual(merged.distance, first.distance + second.distance)
        self.assertEqual(self.store.load(merged.directory.name), merged)
        # Legacy single-subroute patrol still round-trips as flat v1 JSON.
        raw_legacy = json.loads((first.directory / "patrol.json").read_text(encoding="utf-8"))
        self.assertNotIn("subroutes", raw_legacy)
        self.assertEqual(raw_legacy["area"], 200000)

        # Importing appends subroutes without modifying source patrols.
        imported = self.store.import_subroutes(first, [second.directory.name])
        self.assertEqual(len(imported.subroutes), 2)
        self.assertEqual(self.store.load(second.directory.name), second)

        # Invalid mixed or empty subroutes are rejected on parse/publish.
        with self.assertRaises(ValueError):
            self.plan.parse(
                self.plan.directory,
                json.dumps(
                    {
                        "version": 1,
                        "name": "Bad",
                        "area": 200000,
                        "waypoint": 2000001,
                        "points": [],
                        "subroutes": [{"area": 200000, "waypoint": 2000001, "points": []}],
                    }
                ),
            )
        with_empty = self.store.update(
            merged, subroutes=(*merged.subroutes, PatrolSubroute(100000, 1000003, (), "Empty"))
        )
        self.assertFalse(with_empty.runnable)
        with self.assertRaises(ValueError):
            package.build_package(with_empty.directory, package.suggest_manifest(with_empty.directory, "patrol"))
        merged = self.store.update(with_empty, subroutes=merged.subroutes)

        # Multi-subroute cross-map execution teleports to each start, separates tracks and discoveries, and writes per-area maps.
        scheduler = self.flight()
        scheduler.plan = merged
        task = scheduler.task
        task.teleport_to.side_effect = [
            SimpleNamespace(area_id=200000, x=self.x, z=self.z),
            SimpleNamespace(area_id=100000, x=fx, z=fz),
        ]
        # Same world coordinates on different maps must NOT be deduplicated.
        scheduler.detect = lambda frame: [((100.0, 200.0), "minimap")]
        scheduler.execute()
        self.assertEqual(task.teleport_to.call_args_list, [call(200000, 2000001), call(100000, 1000003)])
        self.assertEqual(len(scheduler.tracks), 2)
        self.assertEqual([area_id for area_id, _ in scheduler.tracks], [200000, 100000])
        self.assertEqual(len(task.progress.discoveries), 2)
        self.assertEqual([d.area_id for d in task.progress.discoveries], [200000, 100000])
        report_dir = task.progress.report
        doc = json.loads((report_dir / "report.json").read_bytes())
        self.assertEqual(doc["completed_segments"], [1, 2, 3])
        self.assertEqual(set(doc["maps"]), {"200000", "100000"})
        for filename in ("map.png", "map_200000.png", "map_100000.png"):
            with Image.open(report_dir / filename) as img:
                self.assertEqual(img.size, (1920, 1080))

        # Workshop packaging preserves subroutes summary and generates a 960x540 composite cover.
        archive = package.build_package(merged.directory, package.suggest_manifest(merged.directory, "patrol"))
        details = package.inspect_package(archive)
        self.assertEqual(len(details["manifest"]["route"]["subroutes"]), 2)
        self.assertIn("、", details["manifest"]["route"]["area_name"])
        with Image.open(BytesIO(details["cover"])) as cover:
            self.assertEqual(cover.size, (960, 540))

    def test_patrol_tab_subroute_management_and_live_progress_switch(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        other = self.store.create("Other", 100000, 1000003)
        ox, oz = other.origin
        other = self.store.update(other, points=(PatrolPoint(ox + 15, oz + 5),))
        merged = self.store.merge("Multi", [self.plan.directory.name, other.directory.name])
        tab = PatrolTab(self.store)
        self.addCleanup(tab.close)
        tab.resize(980, 720)
        tab.show()
        tab._refresh(merged.directory.name)
        app.processEvents()
        self.assertEqual(tab.subroutes.count(), 2)
        self.assertEqual(tab.points.count(), 2)
        self.assertEqual(tab.areas.currentData(), 200000)
        tab.subroutes.setCurrentIndex(1)
        app.processEvents()
        self.assertEqual(tab.points.count(), 1)
        self.assertEqual(tab.areas.currentData(), 100000)
        tab.subroute_up.click()
        app.processEvents()
        self.assertEqual(tab.subroute_index, 0)
        self.assertEqual(self.store.load(merged.directory.name).subroutes[0].area_id, 100000)
        reloaded = self.store.load(merged.directory.name)
        progress = Progress(reloaded, "running", 1, frozenset({0}), self.plan.origin, (), 30, subroute=1)
        task = SimpleNamespace(enabled=True, progress=progress)
        tab.executor = Mock(current_task=task)
        tab.executor.get_task_by_class.return_value = task
        tab._sync()
        self.assertEqual(tab.subroute_index, 1)
        self.assertEqual(tab.areas.currentData(), 200000)
        self.assertIn("子路线 2/2", tab.status.text())
        self.assertFalse(tab.canvas.grab().isNull())
