import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, call

import cv2
import numpy as np
from ok import Box
from ok.feature.FeatureSet import FeatureSet

from src.config import config
from src.tasks.onetime.home_building_task import HomeBuildingTask
from src.tasks.onetime.home_hatch_task import HatchClaimFailed, HomeHatchTask

ROOT = Path(__file__).resolve().parents[1]


def _read(name):
    frame = cv2.imread(str(ROOT / name))
    assert frame is not None, name
    return frame


class HatchClaimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # ty: ignore[invalid-argument-type]  ok-script 3.0.23 允许拆分模板不传 COCO。
        cls.templates = FeatureSet(debug=False, coco_json=None, **config["template_matching"])
        cls.queue = cv2.resize(_read("ok_templates/home_hatch_claim.png"), (1280, 720))
        cls.result = cv2.resize(_read("ok_templates/home_hatch_result.png"), (1280, 720))
        cls.grid = cv2.resize(_read("ok_templates/home_hatch_list.png"), (1280, 720))
        cls.empty = cls.queue.copy()
        cls.empty[355:396, 273:312] = 0
        cls.transition = np.zeros_like(cls.queue)
        # #269 报告 14:56:12 的两个局部样本。通知可以遮住领取区，也可能只有倒计时仍可见。
        cls.notice = cls.queue.copy()
        cls.notice[336:442, :282] = _read("tests/fixtures/home_hatch/raid_notice.png")
        cls.raid = cls.transition.copy()
        cls.raid[544:616, 752:1088] = _read("tests/fixtures/home_hatch/raid_buttons.png")

    def setUp(self):
        executor = Mock(feature_set=self.templates, pause_start=None)
        executor.method.width, executor.method.height = 1280, 720
        executor.device_manager.supported_ratio = 16 / 9
        self.task = HomeHatchTask(executor, Mock(tr=str))
        self.actions = []
        self.tick = 0
        self.task.active_time = lambda: self.tick
        self.task.sleep = Mock()
        self.task.click_box = Mock(side_effect=lambda box, **kw: self.actions.append((self.tick, box.name)))
        self.task.click = Mock(side_effect=lambda x, y, **kw: self.actions.append((self.tick, (x, y))))
        self.task.send_key = Mock(side_effect=lambda key, **kw: self.actions.append((self.tick, key)))

    def replay(self, *frames):
        stream = iter(frames)

        def next_frame():
            self.tick += 1
            self.task.executor.frame = next(stream)
            return self.task.executor.frame

        self.task.next_frame = next_frame

    def test_notice_and_both_challenge_buttons_scale_with_game(self):
        one_button = self.raid.copy()
        one_button[:, 920:] = 0
        for size in ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)):
            with self.subTest(size=size):
                self.task.executor.method.width, self.task.executor.method.height = size
                self.assertTrue(self.task._notice_visible(cv2.resize(self.notice, size)))
                self.assertFalse(self.task._notice_visible(cv2.resize(self.queue, size)))
                self.assertTrue(self.task._challenge_visible(cv2.resize(self.raid, size)))
                self.assertFalse(self.task._challenge_visible(cv2.resize(one_button, size)))
                self.assertFalse(self.task._challenge_visible(cv2.resize(self.result, size)))

    def test_third_claim_recovers_from_raid_and_waits_out_notice(self):
        self.replay(
            self.queue,
            self.result,
            self.queue,
            self.queue,
            self.result,
            self.queue,
            self.queue,
            self.raid,
            self.raid,
            None,
            self.transition,
            self.notice,
            self.notice,
            self.queue,
            self.result,
            self.empty,
            self.empty,
            self.empty,
            self.empty,
        )
        self.task.process_building()
        self.assertEqual(
            self.actions,
            [
                (1, "home_hatch_collect"),
                (2, (0.5, 0.93)),
                (4, "home_hatch_collect"),
                (5, (0.5, 0.93)),
                (7, "home_hatch_collect"),
                (8, "esc"),
                (14, "home_hatch_collect"),
                (15, (0.5, 0.93)),
            ],
        )

    def test_notice_blocks_visible_basket_and_does_not_count_as_empty(self):
        notice = self.notice.copy()
        notice[:, 272:] = self.queue[:, 272:]
        self.replay(*([self.notice] * 15), notice, self.queue, self.result, *([self.empty] * 4))
        self.task.process_building()
        self.assertEqual(self.actions, [(17, "home_hatch_collect"), (18, (0.5, 0.93))])

    def test_persistent_notice_cannot_extend_claim_indefinitely(self):
        self.replay(*([self.notice] * 45))
        with self.assertRaises(HatchClaimFailed):
            self.task.process_building()
        self.assertEqual(self.actions, [])

    def test_no_result_limits_retries_to_same_slot_and_preserves_timeout(self):
        other_slot = self.empty.copy()
        other_slot[421:462, 273:312] = self.queue[355:396, 273:312]
        self.replay(self.queue, other_slot, *([self.queue] * 12))
        with self.assertRaises(HatchClaimFailed):
            self.task.process_building()
        self.assertEqual(
            self.actions, [(1, "home_hatch_collect"), (3, "home_hatch_collect"), (4, "home_hatch_collect")]
        )
        self.assertLessEqual(self.tick, 12)

    def test_retry_only_on_queue_and_only_close_a_visible_result(self):
        self.replay(
            self.queue,
            None,
            self.transition,
            self.queue,
            self.result,
            self.transition,
            self.empty,
            self.empty,
            self.empty,
            self.empty,
        )
        self.task.process_building()
        self.assertEqual(self.actions, [(1, "home_hatch_collect"), (4, "home_hatch_collect"), (5, (0.5, 0.93))])

    def test_claim_stops_after_four(self):
        self.replay(*([self.queue, self.result, self.queue] * 4))
        self.task.process_building()
        self.assertEqual([action for _, action in self.actions], ["home_hatch_collect", (0.5, 0.93)] * 4)

    def test_unconfirmed_claim_does_not_count_as_empty_or_spam_escape(self):
        self.replay(self.queue, *([self.empty] * 4), *([self.raid] * 45))
        with self.assertRaises(HatchClaimFailed):
            self.task.process_building()
        self.assertEqual(self.actions, [(1, "home_hatch_collect"), (6, "esc")])

    def test_exit_to_grid_discards_old_positions_and_rescans_only_once(self):
        self.task.ui_ensure = Mock(return_value=True)
        self.task.wait_click_feature = Mock()
        self.task.wait_building_open = Mock()
        self.task._find_row_buildings = Mock(return_value={(0, 0): Box(30, 30, 50, 50)})
        self.replay(*([self.queue, self.raid, self.grid] * 2))
        with self.assertRaises(HatchClaimFailed):
            self.task.run()
        self.assertEqual(self.task._find_row_buildings.call_count, 2)
        self.assertEqual(self.actions, [(1, "home_hatch_collect"), (2, "esc"), (4, "home_hatch_collect"), (5, "esc")])


class HomeHatchTaskTest(unittest.TestCase):
    def test_scan_collects_matches_across_frames_once_per_column(self):
        task = MagicMock()
        task.ROW_COUNT = HomeBuildingTask.ROW_COUNT
        task.COLUMN_COUNT = HomeBuildingTask.COLUMN_COUNT
        task.ROW_BOUNDARIES = HomeBuildingTask.ROW_BOUNDARIES
        task.COLUMN_BOUNDARIES = HomeBuildingTask.COLUMN_BOUNDARIES
        task.box_of_screen.return_value = Box(80, 14, 720, 29)
        first = Box(100, 20, 10, 10)
        repeated = Box(105, 20, 10, 10)
        third = Box(470, 20, 10, 10)
        task.loop.return_value = ["frame1", "frame2"]
        task.find_feature.side_effect = [[first], [repeated, third]]
        result = HomeBuildingTask._find_row_buildings(task)
        self.assertEqual(result, {(0, 0): first, (0, 2): third})

    def test_two_rows_in_same_column_are_distinct(self):
        task = MagicMock()
        task.ROW_COUNT = HomeBuildingTask.ROW_COUNT
        task.COLUMN_COUNT = HomeBuildingTask.COLUMN_COUNT
        task.ROW_BOUNDARIES = HomeBuildingTask.ROW_BOUNDARIES
        task.COLUMN_BOUNDARIES = HomeBuildingTask.COLUMN_BOUNDARIES
        task.box_of_screen.return_value = Box(80, 140, 720, 580)
        task.loop.return_value = ["frame1", "frame2"]
        upper = Box(100, 200, 20, 20)
        lower = Box(100, 500, 20, 20)
        task.find_feature.side_effect = [[upper, lower], [upper, lower]]
        result = HomeBuildingTask._find_row_buildings(task)
        self.assertEqual(result, {(0, 0): upper, (1, 0): lower})

    def test_bottom_two_rows_allow_empty_last_cell(self):
        task = MagicMock()
        task.ROW_COUNT = HomeBuildingTask.ROW_COUNT
        task.COLUMN_COUNT = HomeBuildingTask.COLUMN_COUNT
        task.ROW_BOUNDARIES = HomeBuildingTask.ROW_BOUNDARIES
        task.COLUMN_BOUNDARIES = HomeBuildingTask.COLUMN_BOUNDARIES
        task.box_of_screen.return_value = Box(154, 270, 1382, 572)
        task.loop.return_value = ["frame"]
        upper = [Box(x, 410, 60, 60) for x in (270, 617, 964, 1311)]
        lower = [Box(x, 710, 60, 60) for x in (270, 617, 964)]
        task.find_feature.return_value = upper + lower
        result = HomeBuildingTask._find_row_buildings(task)
        self.assertEqual(set(result), {(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)})

    def test_stops_mid_batch_at_building_limit(self):
        task = MagicMock()
        task.MAX_SCROLLS = 5
        task.MAX_BUILDINGS = 3
        task.ROW_COUNT = 2
        task._find_row_buildings.side_effect = [
            {(0, 0): "first"},
            {(0, 0): "skip", (1, 0): "third", (1, 2): "second"},
        ]
        task._scroll_to_next_row_at_end.return_value = False

        HomeBuildingTask.run(task)

        self.assertEqual(task._visit_building.call_args_list, [call("first"), call("second"), call("third")])
        task._scroll_to_next_row_at_end.assert_called_once_with()

    def test_does_not_rescan_when_scroll_stops(self):
        task = MagicMock()
        task.MAX_SCROLLS = 5
        task.MAX_BUILDINGS = 3
        task.ROW_COUNT = 2
        task._find_row_buildings.return_value = {}
        task._scroll_to_next_row_at_end.return_value = True

        HomeBuildingTask.run(task)

        task._find_row_buildings.assert_called_once_with()
        task._visit_building.assert_not_called()


if __name__ == "__main__":
    unittest.main()
