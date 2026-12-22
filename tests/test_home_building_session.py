from asyncio import CancelledError
from collections import Counter
from dataclasses import FrozenInstanceError
from unittest import TestCase
from unittest.mock import Mock, call, patch

from ok.feature.Box import Box

from src.data.home_buildings import HomeBuilding
from src.home.building_session import BuildingObservation, BuildingSession
from src.home.buildings import BuildingIndex, BuildingNavigator

MILL = HomeBuilding.MILL
FORGE = HomeBuilding.FORGE
KILN = HomeBuilding.ELEMENTAL_KILN


class TestBuildingSession(TestCase):
    def setUp(self):
        self.nav = Mock(spec=BuildingNavigator)
        self.factory = Mock(return_value=self.nav)
        self.session = BuildingSession(Mock(), self.factory)
        self.production = self.enterContext(patch("src.home.building_session.ProductionPanel"))
        self.forge = self.enterContext(patch("src.home.building_session.ForgePanel"))
        self.a, self.b, self.c = Box(0, 0, 1, 1), Box(1, 0, 1, 1), Box(2, 0, 1, 1)
        self.nav.index_buildings.return_value = BuildingIndex(
            {MILL: [(0, self.a), (2, self.b)], FORGE: [(1, self.c)]}, Counter(), 3
        )
        self.production.return_value.read_queue.side_effect = [(None, 0), (None, 3)]
        self.forge.return_value.read_queue.return_value = (None, 1, 2)

    def test_empty_targets_do_not_enter_management(self):
        self.assertEqual(self.session.probe_all(set()), {})
        self.factory.assert_not_called()

    def test_single_probe_and_reuse(self):
        row = self.session.probe(MILL, 1, 2, self.b)
        self.assertEqual(row, BuildingObservation(MILL, 1, 2, self.b, 0))
        with self.assertRaises(FrozenInstanceError):
            row.free_slots = 4  # ty: ignore[invalid-assignment]
        self.assertEqual(self.session.probe(MILL, 1, 2, self.b).free_slots, 3)
        self.nav.ensure_list.assert_called_once_with()
        self.nav.open.assert_called_once_with(MILL, self.b)
        self.assertEqual(self.session.current, (MILL, 1))

    def test_exhaustive_index_then_only_requested_instances(self):
        rows = self.session.probe_all({MILL, KILN})
        self.assertEqual(rows[KILN], [])
        self.assertEqual(
            rows[MILL],
            [
                BuildingObservation(MILL, 0, 0, self.a, 0),
                BuildingObservation(MILL, 1, 2, self.b, 3),
            ],
        )
        self.assertEqual(
            self.nav.method_calls,
            [
                call.index_buildings({MILL, KILN}, exhaustive=True),
                call.seek(3, 0),
                call.open(MILL, self.a),
                call.close(),
                call.seek(0, 2),
                call.open(MILL, self.b),
                call.close(),
            ],
        )
        self.forge.assert_not_called()
        self.assertIsNone(self.session.current)

    def test_forge_read_only_and_keep_last(self):
        rows = self.session.probe_all([MILL, FORGE], keep_last_open=True)
        self.assertEqual(rows[FORGE], [BuildingObservation(FORGE, 0, 1, self.c, 1, 2)])
        self.assertEqual(self.forge.mock_calls, [call(self.nav), call().read_queue()])
        self.assertEqual(self.nav.close.call_count, 2)
        self.assertEqual(self.session.current, (FORGE, 0))
        self.session.open(FORGE, 0, 1, self.c)
        self.assertEqual(self.nav.open.call_count, 3)
        self.session.leave()
        self.assertEqual(self.nav.method_calls[-2:], [call.close(), call.leave_to_home()])

    def test_new_scan_drops_missing_instances(self):
        self.session.probe_all({MILL}, keep_last_open=True)
        self.nav.index_buildings.return_value = BuildingIndex({}, Counter(), 0)
        self.assertEqual(self.session.probe_all({MILL}, keep_last_open=True), {MILL: []})
        self.assertIsNone(self.session.current)
        self.assertEqual(self.nav.open.call_count, 2)
        self.assertEqual(self.session.locations[MILL], [])

    def test_interrupted_second_read_defers_cleanup_to_leave(self):
        for error in (RuntimeError(), TimeoutError(), CancelledError()):
            with self.subTest(error=error):
                self.nav.reset_mock()
                self.production.return_value.read_queue.side_effect = [(None, 1), error]
                with self.assertRaises(type(error)) as caught:
                    self.session.probe_all({MILL}, keep_last_open=True)
                self.assertIs(caught.exception, error)
                self.assertIsNone(self.session.current)
                self.assertEqual(self.nav.method_calls[-1], call.open(MILL, self.b))
                self.session.leave()
                self.session.leave()
                self.assertEqual(self.nav.method_calls[-2:], [call.close(), call.leave_to_home()])
                self.assertIsNone(self.session.nav)
                self.assertFalse(self.session.locations)
                self.assertEqual(self.session.page, 0)

    def test_leave_clears_state_on_close_or_exit_error(self):
        for operation in (self.nav.close, self.nav.leave_to_home):
            self.session.probe_all({FORGE}, keep_last_open=True)
            operation.side_effect = TimeoutError
            with self.assertRaises(TimeoutError):
                self.session.leave()
            operation.side_effect = None
            self.assertIsNone(self.session.nav)
            self.assertIsNone(self.session.current)
            self.assertFalse(self.session._needs_close)
            self.assertFalse(self.session.locations)
            self.assertEqual(self.session.page, 0)

    def test_navigation_failure_allows_leave(self):
        for method in ("index_buildings", "seek", "open", "close"):
            with self.subTest(method=method):
                self.nav.reset_mock()
                operation = getattr(self.nav, method)
                operation.side_effect = TimeoutError
                with self.assertRaises(TimeoutError):
                    self.session.probe_all({MILL})
                self.assertIsNone(self.session.current)
                operation.side_effect = None
                self.session.leave()
                self.nav.leave_to_home.assert_called_once_with()
                if method in ("open", "close"):
                    self.assertEqual(self.nav.method_calls[-2:], [call.close(), call.leave_to_home()])
