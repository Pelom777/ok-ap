import math
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from ok import Box

from src.core.base_mixin.runtime_mixin import RuntimeMixin
from src.image.kibo_hunt import (
    ShinyBadge,
    ShinyConfirmation,
    confirmed_markers,
    special_kibo_badges,
    special_kibo_markers,
)
from src.image.shiny_appearance import Candidate, separate
from src.image.shiny_detector import MINIMAP_CONFIDENCE, REVIEW_LOGIT, REVIEW_MODEL, ShinyDetector, shiny_detector
from src.image.shiny_views import PAD_COLOR, ShinyLayout
from src.yolo.loader import YoloModelLoader
from src.yolo.models import DEFAULT_MODEL_KEY, YOLO_MODELS

FIXTURES = Path(__file__).parent / "fixtures" / "kibo"


def insert(frame, name, x, y, scale=1):
    patch = cv2.imread(str(FIXTURES / (name + ".png")))
    if patch is None:
        raise FileNotFoundError(name)
    if scale != 1:
        patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    h, w = patch.shape[:2]
    frame[y : y + h, x : x + w] = patch


class TestShinyConfirmation(unittest.TestCase):
    def setUp(self):
        self.confirmation = ShinyConfirmation()
        self.frame = np.zeros((1, 1, 3), np.uint8)
        self.field = ShinyBadge(320, 200, 19, 21, 0.99, False)
        self.near = ShinyBadge(335, 200, 19, 21, 0.99, False)
        self.far = ShinyBadge(600, 200, 19, 21, 0.99, False)

    def test_map_is_immediate_and_unrelated_field_hits_do_not_confirm_each_other(self):
        pin = ShinyBadge(66, 45, 12.5, 13.5, 0.9, True)
        self.assertEqual(self.confirmation.update(self.frame, [pin, self.field], 1), (pin,))
        self.assertEqual(self.confirmation.update(self.frame.copy(), [self.far], 1.2), ())
        self.assertEqual(self.confirmation.update(self.frame.copy(), [self.near], 1.4), (self.near,))

    def test_same_frame_and_same_timestamp_cannot_supply_two_votes(self):
        self.assertEqual(self.confirmation.update(self.frame, [self.field], 1), ())
        self.assertEqual(self.confirmation.update(self.frame, [self.field], 1.1), ())
        self.assertEqual(self.confirmation.update(self.frame.copy(), [self.field], 1), ())

    def test_capture_without_timestamps_can_confirm_two_distinct_fast_frames(self):
        with (
            patch("src.image.kibo_hunt.special_kibo_badges", return_value=[self.field]),
            patch("src.image.kibo_hunt.time.perf_counter", side_effect=[1.0, 1.008]),
        ):
            self.assertEqual(self.confirmation.scan(self.frame, None), ())
            self.assertEqual(self.confirmation.scan(self.frame.copy(), None), (self.field,))

    def test_expired_or_twice_missed_sighting_cannot_confirm_a_new_one(self):
        self.assertEqual(self.confirmation.update(self.frame, [self.field], 1), ())
        self.assertEqual(self.confirmation.update(self.frame.copy(), [self.field], 2), ())
        for t in (2.2, 2.4):
            self.assertEqual(self.confirmation.update(self.frame.copy(), [], t), ())
        self.assertEqual(self.confirmation.update(self.frame.copy(), [self.field], 2.6), ())

    def test_one_previous_hit_cannot_confirm_an_extra_box_in_the_same_scan(self):
        self.assertEqual(self.confirmation.update(self.frame, [self.field], 1), ())
        pair = (self.near, self.field)
        self.assertEqual(self.confirmation.update(self.frame.copy(), pair, 1.2), (self.field,))
        self.assertEqual(self.confirmation.update(self.frame.copy(), pair, 1.4), pair)

    def test_disappearing_neighbour_cannot_displace_a_stationary_match(self):
        left, centre, right = (ShinyBadge(x, 200, 19, 21, 0.99, False) for x in (300, 340, 380))
        for x in (340, 344):
            with self.subTest(x=x):
                track = ShinyConfirmation()
                stable = ShinyBadge(x, 200, 19, 21, 0.99, False)
                self.assertEqual(track.update(self.frame, [left, centre], 1), ())
                self.assertEqual(track.update(self.frame.copy(), [stable, right], 1.2), (stable,))
                self.assertEqual(track.update(self.frame.copy(), [centre], 1.4), (centre,))

    def test_moving_pair_respects_capture_time_and_displacement_limit(self):
        def badge(y):
            return ShinyBadge(300, y, 19, 21, 0.99, False)

        for shift, count in ((30, 2), (48, 2), (49, 1)):
            with self.subTest(shift=shift):
                track = ShinyConfirmation()
                pair = (badge(200 - shift), badge(222 - shift))
                track.update(self.frame, [badge(222), badge(200)], 1)
                self.assertEqual(len(track.update(self.frame.copy(), pair, 1.2)), count)

        # The same geometry spread over two scans is insufficient evidence of a common pan.
        for visible in (200, 222):
            with self.subTest(visible=visible):
                track = ShinyConfirmation()
                track.update(self.frame, [badge(200), badge(222)], 1)
                track.update(self.frame.copy(), [badge(visible)], 1.2)
                self.assertEqual(track.update(self.frame.copy(), [badge(170), badge(192)], 1.4), (badge(192),))

    def test_unrelated_motion_cannot_borrow_the_other_badges_history(self):
        left, right, moving, new = (
            ShinyBadge(x, y, 19, 21, 0.99, False) for x, y in [(300, 200), (340, 200), (330, 200), (340, 240)]
        )
        self.assertEqual(self.confirmation.update(self.frame, [left, right], 1), ())
        self.assertEqual(self.confirmation.update(self.frame.copy(), [moving, new], 1.2), (moving,))


class TestShinyDetector(unittest.TestCase):
    def test_minimap_and_field_each_report_only_the_shiny_beside_an_egg(self):
        # Original held-out flight screenshot. Both views contain a badge and an ordinary egg.
        frame = cv2.imread(str(FIXTURES / "shiny_flight.png"))
        assert frame is not None
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                image = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2BGRA)
                minimap, field = special_kibo_markers(image)
                self.assertLessEqual(math.dist(minimap, (80, 66)), 3)
                self.assertLessEqual(math.dist(field, (320, 416)), 4)

    def test_field_badge_and_pink_hair_without_ocr(self):
        frame = cv2.imread(str(FIXTURES / "shiny_field.jpg"))
        hud, ocr = Mock(), Mock()
        (marker,) = confirmed_markers(frame, hud, ocr)
        self.assertLessEqual(math.dist(marker, (347, 293)), 4)
        hud.assert_not_called()
        ocr.assert_not_called()

    def test_hair_and_purple_creature_do_not_trigger(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        insert(frame, "portal_hair", 600, 400)
        insert(frame, "purple_kibo_body", 1100, 640, scale=2)
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                self.assertEqual(list(special_kibo_markers(cv2.resize(frame, size))), [])

    def test_minimap_badge_near_neighboring_hud_button(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        insert(frame, "shiny_near_hud", 0, 0)
        (marker,) = special_kibo_markers(frame)
        self.assertLessEqual(math.dist(marker, (51, 86)), 4)

    def test_wing_crossing_the_minimap_rim_does_not_trigger(self):
        # Only the pixels inside the notification box, without its green strokes.
        # Replay at the original position and move the same colours inside the map.
        detector = ShinyDetector()
        for x, expected_reviews in ((50, 0), (82, 1)):
            with self.subTest(x=x), patch.object(detector, "_review", wraps=detector._review) as review:
                frame = np.zeros((1080, 1920, 3), np.uint8)
                insert(frame, "shiny_false_map_wing", x, 160)
                self.assertEqual(detector.detect(frame, threshold=0), [])
                self.assertEqual(review.call_count, expected_reviews)

    def test_compressed_minimap_badge_beside_egg_keeps_its_colour_transition(self):
        # Original 960x540 crop from overlap_004_0. JPEG softens the outline
        # but the blue body and pink ear are still distinct.
        frame = np.zeros((540, 960, 3), np.uint8)
        insert(frame, "shiny_map_beside_egg", 32, 72)
        layout = ShinyLayout(960, 540)
        ok, encoded = cv2.imencode(".jpg", layout.minimap_view(frame), [cv2.IMWRITE_JPEG_QUALITY, 70])
        self.assertTrue(ok)
        view = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        (hit,) = shiny_detector()._scan(layout, view, True, MINIMAP_CONFIDENCE)
        self.assertLessEqual(math.dist(hit.right_ear(), (48, 81)), 2)

    def test_minimap_clear_badge_beside_player_arrow(self):
        frame = cv2.imread(str(FIXTURES / "shiny_flight.png"))
        (badge,) = (b for b in special_kibo_badges(frame) if b.minimap)
        self.assertTrue(badge.minimap)
        self.assertLessEqual(math.dist(badge.right_ear(), (80, 66)), 6)
        self.assertGreaterEqual(badge.width, 8)
        self.assertGreaterEqual(badge.height, 10)

    def test_field_background_and_team_hud_do_not_trigger(self):
        for name, x, y in (
            ("shiny_false_blue_flower", 260, 550),
            ("shiny_false_team_hud", 1768, 114),
            ("shiny_false_gold_border", 694, 570),
        ):
            with self.subTest(name=name):
                frame = np.zeros((1080, 1920, 3), np.uint8)
                insert(frame, name, x, y)
                self.assertEqual(list(special_kibo_badges(frame)), [])

    def test_lilacs_and_enemy_status_from_false_alerts_are_rejected_at_all_user_cutoffs(self):
        # Notification interiors, excluding the green annotation strokes.
        for name, x, y in (
            ("shiny_false_lilac_spike", 1574, 626),
            ("shiny_false_lilac_cluster", 1458, 782),
            ("shiny_false_enemy_status", 736, 336),
        ):
            with self.subTest(name=name):
                frame = np.zeros((1080, 1920, 3), np.uint8)
                insert(frame, name, x, y)
                self.assertEqual(shiny_detector().detect(frame, threshold=0), [])
                self.assertEqual(list(special_kibo_badges(frame)), [])

    def test_vertical_light_above_a_gold_ring_fails_field_contour_check(self):
        frame = np.zeros((540, 960, 3), np.uint8)
        insert(frame, "shiny_false_light_column", 431, 422)
        self.assertEqual(shiny_detector().detect(frame, threshold=0), [])
        self.assertEqual(list(special_kibo_badges(frame)), [])

    def test_bright_badges_survive_white_overlay_and_distance_text(self):
        for number in range(1, 5):
            with self.subTest(number=number):
                frame = np.zeros((1080, 1920, 3), np.uint8)
                insert(frame, f"shiny_field_bright_{number}", 850, 450)
                (hit,) = special_kibo_badges(frame)
                self.assertFalse(hit.minimap)
                self.assertLessEqual(math.dist(hit.right_ear(), (453, 245)), 5)

    def test_minimap_partial_occlusion_by_player_arrow(self):
        # The oldest crop is the top-left of auditD/05_2. Its left edge, base
        # and chevron are visible, and the full frame labels the ear at (71, 63).
        frame = np.zeros((1080, 1920, 3), np.uint8)
        insert(frame, "shiny_arrow_overlap", 0, 0)
        (badge,) = special_kibo_badges(frame)
        self.assertTrue(badge.minimap)
        self.assertLessEqual(math.dist(badge.right_ear(), (71, 63)), 6)
        for name, ear in (("shiny_map_near_arrow_47", (67, 69)), ("shiny_map_near_arrow_812", (74, 65))):
            with self.subTest(name=name):
                view = cv2.imread(str(FIXTURES / (name + ".png")))
                (hit,) = shiny_detector()._scan(ShinyLayout(1920, 1080), view, True, MINIMAP_CONFIDENCE)
                self.assertLessEqual(math.dist(hit.right_ear(), ear), 6)

    def test_colour_bands_cannot_be_a_badge_or_split_from_a_real_neighbour(self):
        with np.load(Path(__file__).resolve().parents[1] / "assets/data/shiny_profiles.npz") as profiles:
            for name in ("minimap", "field"):
                with self.subTest(view=name):
                    profile = profiles[name]
                    h, w = profile.shape[:2]
                    x, y = 24 - w // 2, 32 - h // 2
                    view = np.full((64, 64, 3), (190, 160, 165), np.uint8)
                    view[y : y + h, x : x + w] = profile
                    # Preserve every row's mean colour but remove the left/right contours.
                    view[y : y + h, x + 17 : x + 17 + w] = profile.mean(axis=1, keepdims=True)
                    (hit,) = shiny_detector().boxes(view, name == "minimap")
                    self.assertAlmostEqual((hit[0] + hit[2]) / 2, 24.5, delta=1)
                    view[y : y + h, x : x + w] = (190, 160, 165)
                    self.assertEqual(shiny_detector().boxes(view, name == "minimap"), [])

    def test_crystal_and_flower_on_apap_flights_do_not_trigger(self):
        for name in (
            "shiny_cliff_crystal.png",
            "shiny_sunset_crystal.png",
            "shiny_cliff_flower.png",
            "shiny_lilac_plant.png",
            "shiny_blue_cliff.png",
            "shiny_blue_cliff_branch.png",
        ):
            with self.subTest(name=name):
                frame = cv2.imread(str(FIXTURES / name))
                assert frame is not None
                self.assertEqual(frame.shape, (540, 960, 3))
                self.assertEqual(list(special_kibo_badges(frame)), [])

    def test_minimap_button_portal_and_landmark_do_not_trigger(self):
        for name in ("shiny_map_esc.png", "shiny_map_portal.png", "shiny_map_vs.png"):
            with self.subTest(name=name):
                view = cv2.imread(str(FIXTURES / name))
                assert view is not None
                self.assertEqual(view.shape, (256, 256, 3))
                self.assertEqual(shiny_detector()._scan(ShinyLayout(1920, 1080), view, True, MINIMAP_CONFIDENCE), [])

    def test_two_pinned_minimap_badges(self):
        for name in ("shiny_map_pair.png", "shiny_map_pair_pulse.png"):
            with self.subTest(name=name):
                view = cv2.imread(str(FIXTURES / name))
                badges = shiny_detector()._scan(ShinyLayout(1920, 1080), view, True, MINIMAP_CONFIDENCE)
                left, right = sorted(badges, key=lambda b: b.x)
                self.assertLessEqual(math.dist(left.right_ear(), (67, 25)), 3)
                self.assertLessEqual(math.dist(right.right_ear(), (77, 25)), 3)

    def test_minimap_pulses_keep_visible_body_and_covered_neighbour_is_rejected(self):
        # Original 256px APAP views from the waterfall and two adjacent pinned markers.
        for name, ear in (
            ("shiny_map_outer_pulse", (92, 30)),
            ("shiny_map_pulse_at_rim", (71, 93)),
            ("shiny_map_obscured_pair", (67, 26)),
        ):
            with self.subTest(name=name):
                view = cv2.imread(str(FIXTURES / (name + ".png")))
                (hit,) = shiny_detector()._scan(ShinyLayout(1920, 1080), view, True, MINIMAP_CONFIDENCE)
                self.assertLessEqual(math.dist(hit.right_ear(), ear), 3)

    def test_deduplication_prefers_confirmed_shapes_over_a_higher_correlation(self):
        confirmed = Candidate(163, 65, 0.76, True)
        duplicate = Candidate(164, 65, 0.94, False)
        neighbour = Candidate(173, 65, 0.68, True)
        self.assertEqual(separate([duplicate, neighbour, confirmed], True), [confirmed, neighbour])

    def test_one_score_can_confirm_only_its_own_centre(self):
        view = np.zeros((120, 240, 3), np.uint8)
        weak = [Candidate(35, 50, 0.70, False), Candidate(42, 51, 0.74, False)]
        detector = ShinyDetector()
        with (
            patch("src.image.shiny_detector.candidates", return_value=(weak, [])),
            patch.object(detector, "_review", return_value=[REVIEW_LOGIT - 0.01, REVIEW_LOGIT]),
        ):
            (hit,) = detector.boxes(view, False)
        self.assertEqual((hit[0] + hit[2]) / 2, 42.5)
        self.assertAlmostEqual(hit[4], 0.99)

    def test_live_field_false_positives_must_pass_review_even_with_clear_shapes(self):
        detector = ShinyDetector()
        for name in ("hair_sky", "task_hud"):
            view = cv2.imread(str(FIXTURES / f"shiny_field_{name}.png"))
            with self.subTest(name=name), patch.object(detector, "_review", wraps=detector._review) as review:
                self.assertEqual(detector.boxes(view, False), [])
                review.assert_called_once()
                (candidate,) = review.call_args.args[1]
                self.assertTrue(candidate.independent)

    def test_rejected_field_shape_does_not_hide_a_distant_recovery_badge(self):
        detector = ShinyDetector()
        view = np.zeros((540, 960, 3), np.uint8)
        sample = cv2.imread(str(FIXTURES / "shiny_field_bright_2.png"))
        assert sample is not None
        crop = cv2.resize(sample, None, fx=0.515, fy=0.515, interpolation=cv2.INTER_AREA)
        view[224 : 224 + crop.shape[0], 426 : 426 + crop.shape[1]] = crop
        (expected,) = detector.boxes(view, False)
        for name in ("shiny_field_task_hud", "shiny_field_hair_sky"):
            with self.subTest(name=name), patch.object(detector, "_review", wraps=detector._review) as review:
                insert(view, name, 752, 196)
                self.assertEqual(detector.boxes(view, False), [expected])
                self.assertEqual(review.call_count, 2)
                self.assertTrue(review.call_args_list[0].args[1][0].independent)
                self.assertFalse(review.call_args_list[1].args[1][0].independent)

    def test_field_recovery_is_deferred_only_when_a_strong_shape_was_present(self):
        view = np.zeros((144, 320, 3), np.uint8)
        strong = Candidate(40, 40, 0.86, True)
        weak = Candidate(130, 40, 0.64, False)
        extra = Candidate(260, 40, 0.55, False)
        detector = ShinyDetector()
        with (
            patch("src.image.shiny_detector.candidates") as proposals,
            patch.object(detector, "_review") as review,
        ):
            for scores in ([8, -8], [-8, 8]):
                proposals.return_value = [strong, weak], [extra]
                review.return_value = scores
                self.assertEqual(len(detector.boxes(view, False)), 1)
                self.assertEqual(review.call_args.args[1], [strong, weak])
            proposals.return_value = [weak], [extra]
            review.return_value = [8, 8]
            self.assertEqual(len(detector.boxes(view, False)), 2)
            self.assertEqual(review.call_args.args[1], [weak, extra])

    def test_failed_fallback_review_disables_network_but_preserves_direct_map_hits(self):
        view = np.zeros((128, 128, 3), np.uint8)
        strong = Candidate(40, 40, 0.86, True)
        extra = Candidate(90, 40, 0.55, False)
        detector = ShinyDetector()
        with (
            patch("src.image.shiny_detector.candidates", return_value=([strong], [extra])),
            patch.object(detector, "_review", side_effect=[[-8], []]) as review,
            patch("src.image.shiny_detector.logger") as log,
        ):
            self.assertEqual(detector.boxes(view, False), [])
            self.assertEqual(detector.boxes(view, False), [])
            self.assertEqual(len(detector.boxes(view, True)), 1)
            self.assertEqual(review.call_count, 2)
            log.error.assert_called_once()

    def test_model_error_keeps_only_clear_minimap_centres(self):
        hits = [Candidate(45, 50, 0.85, True), Candidate(90, 50, 0.74, False)]
        for error in (OSError, ImportError, RuntimeError):
            detector = ShinyDetector()
            with (
                self.subTest(error=error),
                patch("src.image.shiny_detector.candidates", return_value=(hits, [])),
                patch("src.image.shiny_detector.ShinyReviewModel", side_effect=error) as load,
                patch("src.image.shiny_detector.logger") as log,
            ):
                for _ in range(2):
                    view = np.zeros((128, 128, 3), np.uint8)
                    self.assertEqual(detector.boxes(view, False), [])
                    (confirmed,) = detector.boxes(view, True)
                    self.assertEqual(confirmed[-1], 0.85)
                load.assert_called_once()
                log.error.assert_called_once()

    def test_map_outline_and_gold_base_recover_a_faint_badge_without_a_field_sighting(self):
        view = cv2.imread(str(FIXTURES / "shiny_map_faint_core.png"))
        detector = ShinyDetector()
        with patch.object(detector, "_review") as review:
            (hit,) = detector._scan(ShinyLayout(1920, 1080), view, True, MINIMAP_CONFIDENCE)
        self.assertLessEqual(math.dist(hit.right_ear(), (70, 65)), 3)
        review.assert_not_called()

    def test_exposed_outer_ear_and_base_restore_the_rear_badge(self):
        view = cv2.imread(str(FIXTURES / "shiny_pair_outer_ear.png"))
        detector = shiny_detector()
        with patch.object(detector, "_review", wraps=detector._review) as review:
            left, right = sorted(detector.boxes(view, False))
        self.assertAlmostEqual((left[0] + left[2]) / 2, 39.5, delta=1)
        self.assertAlmostEqual((right[0] + right[2]) / 2, 45.5, delta=1)
        review.assert_called_once()
        self.assertEqual(len(review.call_args.args[1]), 2)

    def test_higher_scoring_recovery_peak_does_not_duplicate_the_primary(self):
        detector = ShinyDetector()
        view = np.zeros((120, 240, 3), np.uint8)
        with (
            patch(
                "src.image.shiny_detector.candidates",
                return_value=([Candidate(50, 50, 0.70, False)], [Candidate(59, 51, 0.40, False)]),
            ),
            patch.object(detector, "_review", return_value=[5, 10]),
        ):
            (hit,) = detector.boxes(view, False)
        self.assertEqual((hit[0] + hit[2]) / 2, 50.5)

    def test_higher_cutoff_cannot_promote_a_neighbour_to_a_shared_score(self):
        frame = cv2.imread(str(FIXTURES / "shiny_adjacent.png"))
        detector = shiny_detector()
        strong, weak = sorted(detector.detect(frame), key=lambda box: -box.confidence)
        self.assertLess(weak.confidence, strong.confidence)
        cutoff = (weak.confidence + strong.confidence) / 2
        (filtered,) = detector.detect(frame, threshold=cutoff)
        self.assertEqual((filtered.x, filtered.y, filtered.confidence), (strong.x, strong.y, strong.confidence))

    @patch("openvino.Core")
    @patch("src.image.shiny_detector.candidates")
    def test_all_field_and_uncertain_map_centres_share_one_network(self, proposals, core):
        detector = ShinyDetector()
        view = np.full((256, 256, 3), (9, 127, 210), np.uint8)
        clear = Candidate(65, 60, 0.76, True)
        partial = Candidate(100, 90, 0.61, True, partial=True)
        uncertain = Candidate(130, 90, 0.92, False)
        for centres in ([], [clear], [partial], [clear, partial]):
            proposals.return_value = centres, []
            self.assertEqual(len(detector.boxes(view, True)), len(centres))
            core.assert_not_called()
        proposals.return_value = [clear, uncertain], []
        self.assertEqual(len(detector.boxes(view, True)), 1)
        core.assert_not_called()
        compile_model = core.return_value.compile_model
        request = compile_model.return_value.create_infer_request.return_value
        inputs = np.full((4, 3, 33, 33), -1, np.float32)
        request.get_input_tensor.return_value.data = inputs
        # Even high scores in the padded slots must not create detections.
        scores = np.array([[-8.0], [8.0], [8.0], [8.0]], np.float32)
        request.infer.return_value = [scores]
        (kept,) = detector.boxes(view, False)
        self.assertEqual((kept[0] + kept[2]) / 2, uncertain.x + 0.5)
        np.testing.assert_array_equal(inputs[0, :, 16, 16], [9, 127, 210])
        np.testing.assert_array_equal(inputs[1, :, 16, 16], [9, 127, 210])
        self.assertFalse(inputs[2:].any())
        proposals.return_value = [], [uncertain]
        scores[0, 0] = 8.0
        (accepted,) = detector.boxes(view, True)
        self.assertGreater(accepted[4], 0.99)
        core.assert_called_once()
        compile_model.assert_called_once()
        self.assertEqual(request.infer.call_count, 2)
        detector.release()
        self.assertEqual(detector.boxes(view, True), [])
        self.assertIsNone(detector._network)

    def test_real_classifier_accepts_a_partly_covered_map_badge(self):
        view = cv2.imread(str(FIXTURES / "shiny_map_near_arrow_47.png"))
        assert view is not None
        view[151:157, 102:127] = (70, 95, 58)
        detector = ShinyDetector()
        with patch.object(detector, "_review", wraps=detector._review) as review:
            (hit,) = detector._scan(ShinyLayout(1920, 1080), view, True, MINIMAP_CONFIDENCE)
        review.assert_called_once()
        self.assertLessEqual(math.dist(hit.right_ear(), (67, 69)), 3)
        self.assertGreaterEqual(hit.confidence, 0.99)
        with patch.object(detector, "_review", return_value=[-1.0]):
            self.assertEqual(detector.boxes(view, True), [])

    def test_clear_shape_outside_the_map_cannot_hide_a_covered_badge(self):
        view = cv2.imread(str(FIXTURES / "shiny_map_near_arrow_47.png"))
        assert view is not None
        # Copy the clear badge beyond the rim before covering the real one.
        view[155:188, 27:60] = view[128:161, 96:129]
        view[151:157, 102:127] = (70, 95, 58)
        (hit,) = shiny_detector()._scan(ShinyLayout(1920, 1080), view, True, MINIMAP_CONFIDENCE)
        self.assertLessEqual(math.dist(hit.right_ear(), (67, 69)), 3)

    def test_openvino_preserves_crop_order_across_full_and_partial_batches(self):
        detector = ShinyDetector()
        image = cv2.imread(str(FIXTURES / "shiny_map_near_arrow_47.png"))
        pending = [Candidate(112, 144, 0.61, False)] + [Candidate(10 * i, 52, 0.5, False) for i in range(18)]
        batch = detector._review(image, pending)
        singles = [detector._review(image, [p])[0] for p in pending]
        np.testing.assert_allclose(batch, singles, atol=0.00005)
        self.assertGreater(batch[0], REVIEW_LOGIT)
        self.assertLess(max(batch[1:]), REVIEW_LOGIT)

    def test_published_resources_and_legacy_target_do_not_use_shiny_yolo(self):
        root = Path(__file__).resolve().parents[1]
        self.assertTrue(REVIEW_MODEL.is_file())
        self.assertEqual(list((root / "assets/models/yolo").glob("shiny*.onnx")), [])
        self.assertNotIn("shiny", YOLO_MODELS)
        frame = cv2.imread(str(FIXTURES / "shiny_flight.png"))
        loader = YoloModelLoader()
        self.addCleanup(loader.release)
        self.assertEqual(loader.target_names("shiny"), ["shiny"])
        self.assertEqual(loader.target_names(), ["battle_end"])
        self.assertEqual(loader.default_model_key, DEFAULT_MODEL_KEY)
        self.assertEqual(loader.get_model_info("shiny")["model_path"], str(REVIEW_MODEL))
        self.assertEqual(YoloModelLoader({"default_model": "shiny"}).target_names(), ["shiny"])
        with patch("src.yolo.openvino_detector.OpenVinoYolo8Detect") as network:
            key, detector = loader.get_detector_for_name("shiny")
            self.assertEqual(key, "shiny")
            self.assertIsInstance(detector, ShinyDetector)
            boxes = detector.detect(frame, label=0)
            self.assertEqual([box.name for box in boxes], ["shiny", "shiny"])
            self.assertEqual(detector.detect(frame, label=1), [])
            network.assert_not_called()
            loader.release()
            self.assertEqual(detector.detect(frame), [])
            self.assertEqual(len(list(special_kibo_badges(frame))), 2)
            loader.get_detector_for_name("battle_end")
            network.assert_called_once_with(weights="assets/models/yolo/best.onnx", labels={0: "battle_end"})

    def test_rescoring_replay_at_runtime_cutoffs_preserves_boxes_and_scores(self):
        detector = shiny_detector()
        layout = ShinyLayout(1920, 1080)
        for name, minimap in (
            ("shiny_map_pair_pulse", True),
            ("shiny_map_obscured_pair", True),
            ("shiny_adjacent", False),
            ("shiny_overlapping_pair", False),
        ):
            view = cv2.imread(str(FIXTURES / (name + ".png")))
            replay = detector._scan(layout, view, minimap, 0.005)
            for cutoff in (0.01, 0.15, 0.20, 0.80):
                with self.subTest(name=name, cutoff=cutoff):
                    live = detector._scan(layout, view, minimap, cutoff)
                    self.assertEqual(live, [b for b in replay if b.confidence >= cutoff])

    def test_two_touching_field_badges_remain_distinct(self):
        frame = cv2.imread(str(FIXTURES / "shiny_adjacent.png"))
        left, right = sorted(special_kibo_badges(frame), key=lambda b: b.x)
        self.assertFalse(left.minimap or right.minimap)
        self.assertLessEqual(math.dist(left.right_ear(), (349, 423)), 4)
        self.assertLessEqual(math.dist(right.right_ear(), (358, 426)), 4)
        self.assertGreaterEqual(right.x - left.x, 7)

    def test_field_badge_on_pale_road(self):
        frame = cv2.imread(str(FIXTURES / "shiny_pale_road.png"))
        (badge,) = special_kibo_badges(frame)
        self.assertFalse(badge.minimap)
        self.assertLessEqual(math.dist(badge.right_ear(), (780, 300)), 5)

    def test_field_pairs_with_distinct_bases_are_counted_once_each(self):
        for name, first, second in (
            ("shiny_separate_pair.png", (346, 423), (366, 428)),
            ("shiny_offset_pair.png", (355, 423), (369, 427)),
            ("shiny_overlapping_pair.png", (389, 432), (395, 433)),
        ):
            with self.subTest(name=name):
                frame = cv2.imread(str(FIXTURES / name))
                left, right = sorted(special_kibo_badges(frame), key=lambda b: b.x)
                self.assertFalse(left.minimap or right.minimap)
                self.assertLessEqual(math.dist(left.right_ear(), first), 4)
                self.assertLessEqual(math.dist(right.right_ear(), second), 4)
                self.assertGreaterEqual(right.x - left.x, 6)

    def test_field_badge_remains_visible_with_its_base_obscured(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        insert(frame, "shiny_field_partial_base", 632, 788)
        (badge,) = special_kibo_badges(frame)
        self.assertFalse(badge.minimap)
        self.assertLessEqual(math.dist(badge.right_ear(), (357, 427)), 4)

    def test_right_badge_partly_behind_its_neighbour_keeps_its_own_foot(self):
        frame = np.zeros((540, 960, 3), np.uint8)
        insert(frame, "shiny_pair_right_ear", 334, 400)
        left, right = sorted(special_kibo_badges(frame), key=lambda b: b.x)
        self.assertLessEqual(math.dist(left.right_ear(), (372, 429)), 2)
        self.assertLessEqual(math.dist(right.right_ear(), (378, 431)), 2)

    def test_minimap_transitions_and_obscured_flashes_do_not_trigger(self):
        for name in (
            "minimap_question",
            "minimap_empty_rings",
            "shiny_arrow_hidden",
            "shiny_halo",
        ):
            with self.subTest(name=name):
                frame = np.zeros((1080, 1920, 3), np.uint8)
                insert(frame, name, 0, 0)
                self.assertEqual(list(special_kibo_markers(frame)), [])
        with self.subTest(name="shiny_flash_pair_blown_out"):
            frame = np.zeros((1080, 1920, 3), np.uint8)
            insert(frame, "shiny_flash_pair", 600, 400)
            self.assertEqual(list(special_kibo_markers(frame)), [])

    def test_no_frame(self):
        for frame in (None, np.empty((0, 0, 3), np.uint8)):
            self.assertEqual(list(special_kibo_markers(frame)), [])

    def test_task_roi_filters_specialist_boxes_in_original_frame_coordinates(self):
        frame = cv2.imread(str(FIXTURES / "shiny_flight.png"))
        task = Mock()
        task.set_yolo_model.return_value = shiny_detector()
        task._is_debug_overlay_enabled.return_value = False
        region = Box(550, 750, 180, 165)
        (hit,) = RuntimeMixin.yolo_detect(task, "shiny", frame=frame, box=region, model_key="shiny")
        self.assertAlmostEqual(hit.x + hit.width * 0.67, 640, delta=8)
        self.assertAlmostEqual(hit.y + hit.height * 0.25, 832, delta=8)
        self.assertEqual(RuntimeMixin.yolo_detect(task, "shiny", frame=frame, conf=1, model_key="shiny"), [])

    def test_native_minimap_crop_and_field_mask_share_exact_bounds(self):
        layout = ShinyLayout(1920, 1080)
        frame = np.full((1080, 1920, 3), 37, dtype=np.uint8)
        crop = layout.minimap_view(frame)
        self.assertTrue(np.shares_memory(frame, crop))
        self.assertEqual(layout.minimap_rect, (17, 0, 273, 256))
        self.assertEqual(crop.shape[:2], (256, 256))
        field = layout.field_view(frame)
        expected = np.full((540, 960, 3), 37, dtype=np.uint8)
        expected[:128, 8:136] = PAD_COLOR
        np.testing.assert_array_equal(field, expected)
        self.assertTrue((frame == 37).all())

    def test_ultrawide_bgra_preserves_aspect_and_source_coordinates(self):
        layout = ShinyLayout(2560, 1080)
        self.assertEqual(layout.minimap_rect, (17, 0, 273, 256))
        frame = np.zeros((1080, 2560, 4), np.uint8)
        self.assertEqual(layout.minimap_view(frame).shape, (256, 256, 3))
        field = layout.field_view(frame)
        self.assertEqual(field.shape, (405, 960, 3))
        sx, sy, ox, oy = layout.to_reference(True)
        self.assertEqual((128 * sx + ox, 123 * sy + oy), (145 * 960 / 2560, 61.5))
