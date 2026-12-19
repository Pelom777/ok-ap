import unittest

import cv2
import numpy as np

from src.image.combat_flash import read_combat_flash


class TestCombatFlash(unittest.TestCase):
    YELLOW = (20, 207, 255)
    RED = (20, 20, 255)

    def cross(self, x, y, color, *, left=True):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        cv2.line(frame, (x - 78 if left else x, y), (x + 78, y), color, 2)
        cv2.line(frame, (x, y - 78), (x, y + 78), color, 2)
        return frame

    def test_yellow_cross_with_one_arm_clipped_at_each_screen_edge(self):
        for center in ((24, 270), (935, 270), (480, 24), (480, 515)):
            with self.subTest(center=center):
                frame = self.cross(*center, self.YELLOW)
                self.assertEqual(read_combat_flash(frame), "yellow")
                self.assertEqual(read_combat_flash(cv2.resize(frame, (1920, 1080))), "yellow")

    def test_incomplete_yellow_shapes_without_enough_evidence_are_ignored(self):
        self.assertIsNone(read_combat_flash(self.cross(480, 270, self.YELLOW, left=False)))
        self.assertIsNone(read_combat_flash(self.cross(24, 270, self.YELLOW, left=False)))
        self.assertIsNone(read_combat_flash(self.cross(24, 24, self.YELLOW)))
        ring = np.zeros((540, 960, 3), dtype=np.uint8)
        cv2.circle(ring, (24, 270), 68, self.YELLOW, 2)
        self.assertIsNone(read_combat_flash(ring))

    def test_yellow_cross_with_four_detectable_arms_near_edge(self):
        for x in (50, 51, 60, 63, 64):
            with self.subTest(x=x):
                self.assertEqual(read_combat_flash(self.cross(x, 270, self.YELLOW)), "yellow")

    def test_complete_flashes_still_match_and_partial_red_is_ignored(self):
        for color, expected in ((self.RED, "red"), (self.YELLOW, "yellow")):
            with self.subTest(expected=expected):
                self.assertEqual(read_combat_flash(self.cross(480, 270, color)), expected)
        self.assertIsNone(read_combat_flash(self.cross(24, 270, self.RED)))

    def test_a_wide_band_cannot_supply_both_arms_on_one_axis(self):
        for color in (self.RED, self.YELLOW):
            for end_points in (((402, 270), (558, 270)), ((480, 192), (480, 348))):
                with self.subTest(color=color, end_points=end_points):
                    frame = self.cross(480, 270, color)
                    cv2.line(frame, *end_points, color, 16)
                    self.assertIsNone(read_combat_flash(frame))

    def test_solid_yellow_block_at_screen_edge_does_not_count_as_a_flash(self):
        flash = self.cross(480, 270, self.YELLOW)
        block = np.zeros_like(flash)
        block[210:331, :111] = self.YELLOW
        self.assertIsNone(read_combat_flash(block))
        self.assertEqual(read_combat_flash(cv2.bitwise_or(block, flash)), "yellow")

    def test_bloom_and_partial_obscuring_effect_keep_thin_arm_evidence(self):
        frame = self.cross(480, 270, self.YELLOW)
        cv2.circle(frame, (480, 270), 38, self.YELLOW, -1)
        cv2.line(frame, (480, 270), (558, 270), self.YELLOW, 16)
        cv2.line(frame, (480, 270), (480, 348), self.YELLOW, 16)
        self.assertEqual(read_combat_flash(frame), "yellow")

    def test_red_cross_near_roi_border_and_thin_arm_clamps_both_endpoints(self):
        from src.image.combat_flash import _has_thin_arm

        # Full red cross at (150, 270) has left arm x=72..150 extending outside ROI x>=112
        self.assertEqual(read_combat_flash(self.cross(150, 270, self.RED)), "red")

        # Near left edge x=8, distant thin line at x=800 must NOT satisfy the left arm
        mask = np.zeros((40, 960), dtype=np.uint8)
        mask[20, 790:820] = 1
        self.assertFalse(_has_thin_arm(mask, 8, 20))

    def test_dull_cross_with_bright_center_speck_is_ignored(self):
        for dull, bright in (((80, 165, 180), self.YELLOW), ((60, 60, 175), self.RED)):
            with self.subTest(dull=dull):
                frame = self.cross(480, 270, dull)
                frame[270, 480] = bright
                self.assertIsNone(read_combat_flash(frame))

    def test_white_cross_on_yellow_background_is_ignored(self):
        frame = np.full((540, 960, 3), (120, 175, 200), dtype=np.uint8)
        cv2.line(frame, (402, 270), (558, 270), (255, 255, 255), 2)
        cv2.line(frame, (480, 192), (480, 348), (255, 255, 255), 2)
        self.assertIsNone(read_combat_flash(frame))

    def test_bright_yellow_corner_edge_is_ignored(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        frame[268:360, 478:580] = (80, 220, 255)
        frame[268:271, 380:580] = (80, 220, 255)
        frame[180:360, 478:481] = (80, 220, 255)
        frame[270, 480] = (200, 245, 255)
        self.assertIsNone(read_combat_flash(frame))

    def test_dull_cross_cannot_borrow_brightness_from_adjacent_white_line(self):
        frame = self.cross(480, 270, (80, 165, 180))
        frame[270, 480] = self.YELLOW
        cv2.line(frame, (402, 272), (558, 272), (255, 255, 255), 1)
        cv2.line(frame, (482, 192), (482, 348), (255, 255, 255), 1)
        self.assertIsNone(read_combat_flash(frame))

    def test_bright_cross_in_bloom_arena_with_flat_brightness_still_matches(self):
        # Real flashes can sit over near-white bloom where V contrast is ~0
        # but the colour ridge stands out sharply against both flanks.
        cases = (
            ((240, 238, 252), (140, 150, 255), "red"),
            ((230, 245, 255), (145, 235, 255), "yellow"),
        )
        for bg, arm, expected in cases:
            with self.subTest(expected=expected):
                frame = np.full((540, 960, 3), bg, dtype=np.uint8)
                cv2.line(frame, (402, 270), (558, 270), arm, 2)
                cv2.line(frame, (480, 192), (480, 348), arm, 2)
                self.assertEqual(read_combat_flash(frame), expected)

    def test_thin_yellow_flash_on_yellow_ground_matches_while_wide_band_stays_rejected(self):
        ground = np.full((540, 960, 3), (120, 175, 200), dtype=np.uint8)
        thin = ground.copy()
        cv2.line(thin, (402, 270), (558, 270), (110, 240, 255), 2)
        cv2.line(thin, (480, 192), (480, 348), (110, 240, 255), 2)
        self.assertEqual(read_combat_flash(thin), "yellow")

        wide = thin.copy()
        cv2.line(wide, (402, 270), (558, 270), (110, 240, 255), 16)
        self.assertIsNone(read_combat_flash(wide))
