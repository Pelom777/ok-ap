import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
from ok.feature.Box import relative_box
from ok.feature.FeatureSet import FeatureSet

from cloud.stream_recovery import _title_point
from src.config import config
from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList
from src.data.page import page_login
from src.patches.start_login_page_patch import _is_page_login_visible

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "ok_templates"


class TestLoginScreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # ty: ignore[invalid-argument-type]  ok-script 3.0.27 FeatureSet.__init__ 漏标 str | None
        cls.features = FeatureSet(debug=False, coco_json=None, **config["template_matching"])

    def test_page_login_matches_jp_and_cn_login_screens_via_icons(self):
        for name in ("screenshot_20261201_194738.png", "screenshot_20260915_200549.png"):
            with self.subTest(source=name):
                frame = cv2.imread(str(SOURCE_DIR / name))
                self.assertIsNotNone(frame)
                self.assertTrue(_is_page_login_visible(frame, self.features, page=page_login))

        # Blurred popups over the login screen and normal main HUD must not match.
        for name in (
            "screenshot_20260915_215005.png",
            "screenshot_20260916_022346.png",
            "screenshot_20260918_224930.png",
        ):
            with self.subTest(non_login=name):
                frame = cv2.imread(str(SOURCE_DIR / name))
                self.assertIsNotNone(frame)
                self.assertFalse(_is_page_login_visible(frame, self.features, page=page_login))

    def test_page_login_uses_login_setting_without_login_out_fallback(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        feature_set = Mock()
        feature_set.find_feature.side_effect = lambda _f, name, **kwargs: (
            [object()] if name == FeatureList.login_setting.value else []
        )
        self.assertTrue(_is_page_login_visible(frame, feature_set, page=page_login))
        self.assertEqual(
            [c.args[1] for c in feature_set.find_feature.call_args_list],
            [FeatureList.login_setting.value],
        )

    def test_handle_login_clicks_when_page_login_matches_without_login_out(self):
        task = object.__new__(BaseGameTask)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        task._logged_in = False
        task._has_login_out_button = Mock(return_value=False)
        task._ui_page_appear_in_frame = Mock(return_value=True)
        task.click = Mock()

        self.assertTrue(task.handle_login(frame))
        task._ui_page_appear_in_frame.assert_called_once_with(page_login, frame)
        task.click.assert_called_once_with(0.5, 0.5)

    def test_cloud_title_point_uses_page_login_features_and_relative_box(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        task = SimpleNamespace(
            find_feature=Mock(
                side_effect=lambda feat, frame=None, **kw: [object()] if feat == FeatureList.login_setting else []
            )
        )
        self.assertEqual(_title_point(task, frame), (round(0.5015 * 1920), round(0.8921 * 1080)))
        self.assertEqual(task.find_feature.call_count, 1)
        assert page_login.relative_box is not None
        expected_box = relative_box(
            1920, 1080, *page_login.relative_box[:2], to_x=page_login.relative_box[2], to_y=page_login.relative_box[3]
        )
        for call in task.find_feature.call_args_list:
            box = call.kwargs["box"]
            self.assertEqual(
                (box.x, box.y, box.width, box.height),
                (expected_box.x, expected_box.y, expected_box.width, expected_box.height),
            )
            self.assertIn("mask_function", call.kwargs)

        miss_task = SimpleNamespace(find_feature=Mock(return_value=[]))
        self.assertIsNone(_title_point(miss_task, frame))


if __name__ == "__main__":
    unittest.main()
