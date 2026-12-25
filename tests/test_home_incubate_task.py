import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from ok import Box, WaitFailedException
from ok.feature.FeatureSet import FeatureSet

from src.config import config
from src.core.i18n import ensure_mo_compiled, mo_path_for, read_mo
from src.data.feature_list import FeatureList
from src.data.lang import SUPPORTED_LOCALES
from src.home.hatch import HatchCollector
from src.home.incubate import HatchIncubator
from src.home.production import count_idle_slots
from src.image.home_hatch import has_card_cost, scroll_position, visible_eggs
from src.tasks.onetime.home_incubate_task import HomeIncubateTask
from tests.test_home_fixtures import screen_executor

ROOT = Path(__file__).resolve().parents[1]


def paste(frame, name, x, y):
    crop = cv2.imread(str(ROOT / "tests/fixtures/home_hatch" / f"{name}.png"))
    assert crop is not None, name
    h, w = crop.shape[:2]
    frame[y : y + h, x : x + w] = crop
    return frame


class HomeIncubateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features = FeatureSet(debug=False, coco_json="", **config["template_matching"])
        claim = cv2.imread(str(ROOT / "ok_templates/home_hatch_claim.png"))
        assert claim is not None
        cls.claim = cv2.resize(claim, (1920, 1080), interpolation=cv2.INTER_AREA)
        empty = cls.claim.copy()
        empty[168:940, 515:1210] = 220
        empty[540:950, 206:462] = 60
        cls.empty = paste(empty, "empty_slots", 211, 550)
        # 同一座空桩，前四格依次为其他桩孵化中、带标志、其他桩排队中、可用。
        cls.other = paste(empty.copy(), "other_station", 530, 184)
        cls.queued = paste(cls.other.copy(), "other_queue", 530, 184)
        cls.ready = paste(cls.queued.copy(), "available", 910, 184)
        cls.ready[184:325, 775:901] = cls.other[184:325, 775:901]
        paste(cls.ready, "card_cost", 1270, 300)
        paste(cls.ready, "start_button", 1470, 866)
        cls.prompt = paste(np.zeros_like(cls.claim), "card_prompt", 515, 470)
        cls.checked = paste(cls.prompt.copy(), "remembered", 865, 537)
        cls.jp_prompt = paste(np.zeros_like(cls.claim), "card_prompt_jp", 515, 470)
        cls.jp_checked = paste(cls.jp_prompt.copy(), "remembered_jp", 817, 550)
        cls.started = empty.copy()
        cls.started[550:650, 211:304] = cls.claim[550:650, 211:304]

    def setUp(self):
        executor = screen_executor()
        executor.feature_set = self.features
        self.task = task = HomeIncubateTask(executor, Mock(tr=str))
        task.config = dict(task.default_config)
        task.click = self.click = Mock(return_value=True)
        task.sleep = Mock()
        task.scroll_relative = self.scroll = Mock()
        self.inc = HatchIncubator(task)

    def replay(self, *frames):
        stream = iter(frames)
        self.task.loop = Mock(side_effect=lambda *args, **kwargs: stream)

    def replay_tracked(self, *frames):
        position = [-1]
        clicked = []

        def stream(*args, **kwargs):
            for index, frame in enumerate(frames):
                position[0] = index
                yield frame

        def click(*args, **kwargs):
            clicked.append((position[0], getattr(args[0], "name", args[0])))
            return True

        self.task.loop = Mock(side_effect=stream)
        self.click.side_effect = click
        return clicked

    def test_registered_default_and_translations(self):
        task = self.task
        self.assertIn([HomeIncubateTask.__module__, HomeIncubateTask.__name__], config["onetime_tasks"])
        self.assertTrue(task.visible)
        self.assertIs(task.config["孵化带特殊标志的蛋"], False)
        ensure_mo_compiled()
        for locale in SUPPORTED_LOCALES:
            catalog = read_mo(mo_path_for(locale, ROOT / "i18n"))
            for key in [task.name, task.description, *task.default_config, *task.config_description.values()]:
                self.assertTrue(catalog.get(key), (locale, key))
        with patch("src.tasks.onetime.home_incubate_task.HatchCollector") as collect:
            task.run()
            collect.assert_called_once_with(task)
            collect.return_value.run.assert_called_once_with()
        task.config["自动孵蛋"] = True
        task.config["孵化带特殊标志的蛋"] = True
        with patch("src.tasks.onetime.home_incubate_task.HatchIncubator") as make:
            task.info_set = Mock()
            task.run()
            make.assert_called_once_with(task, include_special=True)
            make.return_value.run.assert_called_once_with()

    def test_read_marks_queue_and_empty_cells_at_game_resolutions(self):
        for size in ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)):
            with self.subTest(size=size):
                eggs = visible_eggs(cv2.resize(self.claim, size))
                self.assertEqual(len(eggs), 22)
                self.assertEqual([i for i, e in enumerate(eggs) if e.busy], [0, 1, 2, 3])
                self.assertEqual([i for i, e in enumerate(eggs) if e.special], [4, 19, 20, 21])
                self.assertEqual([e.x for e in visible_eggs(cv2.resize(self.ready, size)) if e.selected], [967])
                self.assertTrue(has_card_cost(cv2.resize(self.ready, size)))
                self.assertFalse(has_card_cost(cv2.resize(self.other, size)))
        self.assertFalse(visible_eggs(self.empty))
        self.assertFalse(has_card_cost(np.zeros_like(self.ready)))

    def test_only_starts_first_free_unmarked_egg_and_verifies_slot(self):
        self.assertEqual(count_idle_slots(self.task, self.other), 4)
        self.assertEqual(count_idle_slots(self.task, self.started), 3)
        self.task.active_time = Mock(side_effect=range(0, 100, 2))
        self.replay(
            self.other,
            self.other,
            self.queued,
            self.queued,
            self.ready,
            self.ready,
            self.ready,
            self.prompt,
            self.prompt,
            self.checked,
            self.checked,
            self.other,
            self.started,
            None,
            self.started,
            self.started,
        )
        egg = self.inc._select_next(self.other, 4)
        self.assertIsNotNone(egg)
        _, free = self.inc._queue(after_start=4, egg=egg)
        self.assertEqual(free, 3)
        clicks = [c.args for c in self.click.call_args_list]
        self.assertEqual([round(c[0] * 1920) for c in clicks[:3]], [840, 967, 1574])
        self.assertEqual(
            [c[0].name for c in clicks[3:]],
            [FeatureList.dialog_remember_uncheck] * 2 + [FeatureList.confirm_button_2] * 2,
        )
        self.assertEqual(len(clicks), 7)

    def test_blurred_check_and_lost_confirmation(self):
        checked = self.checked.copy()
        region = checked[537:575, 865:910]
        region[:] = cv2.GaussianBlur(region, (11, 11), 1.6)
        vars(self.task)["queue_context"] = ctx = Mock(pending_review="")
        self.task.active_time = Mock(side_effect=range(0, 100, 2))
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        self.replay(self.ready, self.ready, self.prompt, *([checked] * 6), self.started, self.started)
        _, free = self.inc._queue(after_start=4, egg=egg)
        self.assertEqual(free, 3)
        self.assertEqual(ctx.pending_review, "")
        self.assertEqual(
            [getattr(c.args[0], "name", c.args[0]) for c in self.click.call_args_list],
            [0.82, FeatureList.dialog_remember_uncheck, FeatureList.confirm_button_2, FeatureList.confirm_button_2],
        )

    def test_transient_unreadable_frame_after_uncheck_recovers(self):
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        unreadable = self.checked.copy()
        unreadable[470:545, :] = 0
        clicked = self.replay_tracked(
            self.ready, self.ready, self.prompt, unreadable, self.checked, self.started, self.started
        )
        _, free = self.inc._queue(after_start=4, egg=egg)
        self.assertEqual(free, 3)
        self.assertEqual(
            clicked,
            [(1, 0.82), (2, FeatureList.dialog_remember_uncheck), (4, FeatureList.confirm_button_2)],
        )

    def test_single_lost_frame_after_uncheck_recovers(self):
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        clicked = self.replay_tracked(
            self.ready, self.ready, self.prompt, None, self.checked, self.started, self.started
        )
        _, free = self.inc._queue(after_start=4, egg=egg)
        self.assertEqual(free, 3)
        self.assertEqual(
            clicked,
            [(1, 0.82), (2, FeatureList.dialog_remember_uncheck), (4, FeatureList.confirm_button_2)],
        )

    def test_one_frame_prompt_jitter_recovers_before_confirmation(self):
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        original = "本次孵化将消耗奇特的星结卡*1，是否确认孵化？"
        changed = original.replace("奇特", "普通")
        self.task.ocr = Mock(
            side_effect=[[Box(0, 0, 1, 1, name=line)] for line in ("开始孵化", original, changed, original)]
        )
        clicked = self.replay_tracked(
            self.ready, self.ready, self.prompt, self.checked, self.checked, self.started, self.started
        )
        _, free = self.inc._queue(after_start=4, egg=egg)
        self.assertEqual(free, 3)
        self.assertEqual(
            clicked,
            [(1, 0.82), (2, FeatureList.dialog_remember_uncheck), (4, FeatureList.confirm_button_2)],
        )

    def test_ambiguous_checkbox_frame_recovers_on_next_checked_frame(self):
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        ambiguous = self.checked.copy()
        region = (slice(537, 575), slice(865, 910))
        ambiguous[region] = cv2.addWeighted(self.checked[region], 0.5, self.prompt[region], 0.5, 0)
        dialog = self.inc._card_dialog(ambiguous)
        assert dialog is not None and dialog[0] is None and dialog[1]
        clicked = self.replay_tracked(
            self.ready, self.ready, self.prompt, ambiguous, self.checked, self.started, self.started
        )
        _, free = self.inc._queue(after_start=4, egg=egg)
        self.assertEqual(free, 3)
        self.assertEqual(
            clicked,
            [(1, 0.82), (2, FeatureList.dialog_remember_uncheck), (4, FeatureList.confirm_button_2)],
        )

    def test_first_readable_prompt_kept_when_checkbox_ambiguous(self):
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        ambiguous = self.checked.copy()
        region = (slice(537, 575), slice(865, 910))
        ambiguous[region] = cv2.addWeighted(self.checked[region], 0.5, self.prompt[region], 0.5, 0)
        dialog = self.inc._card_dialog(ambiguous)
        assert dialog is not None and dialog[0] is None and dialog[1]
        original = "本次孵化将消耗奇特的星结卡*1，是否确认孵化？"
        changed = original.replace("奇特", "普通")
        self.task.ocr = Mock(
            side_effect=[[Box(0, 0, 1, 1, name=line)] for line in ("开始孵化", original, changed, changed)]
        )
        clicked = self.replay_tracked(self.ready, self.ready, ambiguous, ambiguous, self.checked)
        with self.assertRaises(WaitFailedException):
            self.inc._queue(after_start=4, egg=egg)
        self.assertEqual(clicked, [(1, 0.82)])

    def test_card_dialog_with_single_and_wrapped_lines_at_game_resolutions(self):
        for size in ((1280, 720), (1600, 900), (1920, 1080), (2560, 1440), (3840, 2160)):
            self.task.executor.method.width, self.task.executor.method.height = size
            for unchecked, checked, center in (
                (self.prompt, self.checked, (889, 555)),
                (self.jp_prompt, self.jp_checked, (839, 568)),
            ):
                with self.subTest(size=size, center=center):
                    first = self.inc._card_dialog(cv2.resize(unchecked, size))
                    second = self.inc._card_dialog(cv2.resize(checked, size))
                    assert first and first[0] and second and second[0]
                    self.assertEqual(first[0].name, FeatureList.dialog_remember_uncheck)
                    x, y = first[0].center()
                    self.assertAlmostEqual(x * 1920 / size[0], center[0], delta=3)
                    self.assertAlmostEqual(y * 1080 / size[1], center[1], delta=3)
                    self.assertEqual(second[0].name, FeatureList.confirm_button_2)
                    self.assertEqual(first[1], second[1])

    def test_delayed_success_does_not_resend_confirmation(self):
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        self.task.active_time = Mock(return_value=0.0)
        self.replay(self.ready, self.ready, self.checked, self.checked, self.started, self.started)
        self.inc._queue(after_start=4, egg=egg)
        self.assertEqual(self.click.call_count, 2)
        self.assertEqual(self.click.call_args.args[0].name, FeatureList.confirm_button_2)

    def test_delayed_checkbox_and_loading_never_trigger_extra_inputs(self):
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        loading = self.jp_checked.copy()
        strips = cv2.imread(str(ROOT / "tests/fixtures/loading/ornaments.png"))
        assert strips is not None
        loading[915:985] = strips[:70]
        self.task.active_time = Mock(return_value=0.0)
        self.replay(self.ready, self.ready, self.jp_prompt, self.jp_prompt, loading, self.jp_checked)
        with self.assertRaises(WaitFailedException):
            self.inc._queue(after_start=4, egg=egg)
        self.assertEqual(self.click.call_count, 2)
        self.assertEqual(self.click.call_args.args[0].name, FeatureList.dialog_remember_uncheck)

    def test_rejected_confirmations_are_throttled_but_do_not_use_up_retries(self):
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        sent = []
        results = iter([True, False, False, True, True])
        clock = Mock()

        def frames(*args, **kwargs):
            for now, frame in enumerate([self.ready] * 2 + [self.checked] * 10 + [self.started] * 2):
                clock.return_value = now
                yield frame

        def click(*args, **kwargs):
            sent.append(self.task.active_time())
            return next(results)

        self.task.active_time = clock
        self.task.loop = frames
        self.click.side_effect = click
        _, free = self.inc._queue(after_start=4, egg=egg)
        self.assertEqual(free, 3)
        self.assertEqual(sent, [1, 2, 4, 6, 8])

    def test_unreadable_first_dialog_blocks_restart_and_recovers_when_readable(self):
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        vars(self.task)["queue_context"] = ctx = Mock(pending_review="")
        self.task.active_time = Mock(side_effect=range(0, 100, 2))
        unreadable = self.prompt.copy()
        unreadable[470:545, :] = 0
        self.replay(
            self.ready,
            self.ready,
            unreadable,
            self.ready,
            self.ready,
            self.checked,
            self.started,
            self.started,
        )
        _, free = self.inc._queue(after_start=4, egg=egg)
        self.assertEqual(free, 3)
        self.assertEqual(
            [getattr(c.args[0], "name", c.args[0]) for c in self.click.call_args_list],
            [0.82, FeatureList.confirm_button_2],
        )
        self.assertEqual(ctx.pending_review, "")

    def test_unreadable_first_frame_can_become_legible_in_same_dialog(self):
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        unreadable = self.jp_prompt.copy()
        unreadable[470:545, :] = 0
        self.replay(self.ready, self.ready, unreadable, self.jp_prompt, self.jp_checked, self.started, self.started)
        _, free = self.inc._queue(after_start=4, egg=egg)
        self.assertEqual(free, 3)
        self.assertEqual(
            [getattr(c.args[0], "name", c.args[0]) for c in self.click.call_args_list],
            [0.82, FeatureList.dialog_remember_uncheck, FeatureList.confirm_button_2],
        )

    def test_ambiguous_checkbox_never_confirms(self):
        with patch.object(self.task, "find_one", side_effect=[Mock(), Mock(confidence=0.72), Mock(confidence=0.69)]):
            dialog = self.inc._card_dialog(self.checked)
            assert dialog is not None
            self.assertIsNone(dialog[0])

    def test_confirmation_stops_on_lost_dialog_or_slot_change(self):
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        for gap in (None, self.started, self.ready, self.prompt, np.zeros_like(self.checked)):
            with self.subTest(gap=type(gap)):
                self.click.reset_mock()
                vars(self.task)["queue_context"] = ctx = Mock(pending_review="")
                self.task.active_time = Mock(side_effect=range(0, 100, 2))
                self.replay(self.ready, self.ready, self.checked, gap, self.checked, self.checked)
                with self.assertRaises(WaitFailedException):
                    self.inc._queue(after_start=4, egg=egg)
                self.assertEqual(self.click.call_count, 2)
                self.assertTrue(ctx.pending_review)

    def test_slot_change_behind_visible_dialog_stops_confirming_before_result_is_counted(self):
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        overlap = self.started.copy()
        overlap[470:706, 515:1405] = self.jp_checked[470:706, 515:1405]
        self.assertTrue(self.inc.nav.on_building(overlap, self.inc.building))
        self.assertEqual(count_idle_slots(self.task, overlap), 3)
        self.task.active_time = Mock(side_effect=range(0, 100, 2))
        self.replay(
            self.ready, self.ready, self.jp_checked, overlap, overlap, self.jp_checked, self.started, self.started
        )
        frame, free = self.inc._queue(after_start=4, egg=egg)
        self.assertIs(frame, self.started)
        self.assertEqual(free, 3)
        self.assertEqual(self.click.call_count, 2)
        self.assertEqual(self.click.call_args.args[0].name, FeatureList.confirm_button_2)

    def test_changed_card_and_invalid_cost_are_not_confirmed(self):
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        original = "本次孵化将消耗奇特的星结卡*1，是否确认孵化？"
        for text in (original.replace("奇特", "普通"), original.replace("*1", "*10"), original.replace("确认", "更换")):
            with self.subTest(text=text):
                self.click.reset_mock()
                self.task.active_time = Mock(side_effect=range(0, 100, 2))
                self.task.ocr = Mock(
                    side_effect=[[Box(0, 0, 1, 1, name=line)] for line in ("开始孵化", original, text, text)]
                )
                self.replay(self.ready, self.ready, self.prompt, self.checked, self.checked)
                with self.assertRaises(WaitFailedException):
                    self.inc._queue(after_start=4, egg=egg)
                self.assertEqual(self.click.call_count, 2)
                self.assertEqual(self.click.call_args.args[0].name, FeatureList.dialog_remember_uncheck)

    def test_special_option_preserves_order_and_never_includes_busy_eggs(self):
        for enabled, expected in ((False, (586, 392)), (True, (1094, 244))):
            with self.subTest(enabled=enabled):
                inc = HatchIncubator(self.task, include_special=enabled)
                inc._preview = Mock(return_value=True)
                self.assertTrue(inc._select_next(self.claim, 1))
                egg = inc._preview.call_args.args[0]
                self.assertEqual((egg.x, egg.y), expected)

    def test_scrolled_row_can_start_partway_down_book(self):
        frame = self.empty.copy()
        frame[193:455, 1200:1203] = 181
        scrolled = paste(self.empty.copy(), "scrolled", 530, 227)
        scrolled[336:600, 1200:1203] = 181
        self.assertEqual(scroll_position(frame), 0)
        self.assertGreater(scroll_position(scrolled) or 0, 100)
        self.inc._preview = Mock(return_value=True)
        self.replay(frame, frame, scrolled)
        self.assertTrue(self.inc._select_next(frame, 4))
        egg = self.inc._preview.call_args.args[0]
        self.assertEqual((egg.x, egg.y), (713, 286))
        self.assertEqual(self.scroll.call_count, 2)

    def test_end_of_list_and_no_eggs_stop_without_click(self):
        self.assertFalse(self.inc._select_next(self.empty, 4))
        frame = self.empty.copy()
        frame[193:455, 1200:1203] = 181
        self.replay(*[frame] * 4)
        self.assertFalse(self.inc._select_next(frame, 4))
        self.assertEqual(self.scroll.call_count, 3)
        self.click.assert_not_called()

    def test_new_placement_skips_across_stations_and_refreshes_after_reordering(self):
        inc = self.inc
        inc.started = 1
        inc._queue = Mock(side_effect=[(self.other, 2), (self.other, 1), (self.claim, 0)])
        inc._preview = Mock(side_effect=[False, True, True])
        with patch.object(HatchCollector, "process_building") as claim:
            inc.process_building()
        claim.assert_called_once()
        self.assertEqual([c.kwargs.get("after_start") for c in inc._queue.call_args_list], [None, 2, 1])
        self.assertEqual([c.args[0].x for c in inc._preview.call_args_list], [840, 967, 967])
        self.assertEqual(inc.started, 3)

    def test_full_station_and_failed_placement_do_not_retry(self):
        with patch.object(HatchCollector, "process_building"):
            self.replay(self.claim, self.claim)
            self.inc.process_building()
            self.click.assert_not_called()
            self.replay(
                self.other, self.other, self.other, self.queued, self.queued, self.ready, self.ready, self.ready
            )
            with self.assertRaisesRegex(WaitFailedException, "未能确认孵化已开始"):
                self.inc.process_building()
        self.assertEqual(self.inc.started, 0)
        self.assertEqual(sum(c.args[0] == 0.82 for c in self.click.call_args_list), 1)

    def test_rejects_changed_selection_cancel_and_ambiguous_buttons(self):
        target = visible_eggs(self.ready)[3]
        for text in ("取消孵化", "完成孵化", "确认", ""):
            with self.subTest(text=text):
                self.task.ocr = Mock(return_value=[Mock(name="button")])
                self.task.ocr.return_value[0].name = text
                self.replay(self.ready, self.ready)
                with self.assertRaises(WaitFailedException):
                    self.inc._preview(target, 4)
        self.click.assert_not_called()

    def test_unrelated_popup_never_confirmed_even_when_checked(self):
        story = cv2.imread(str(ROOT / "ok_templates/screenshot_20261126_123650.png"))
        egg = next(e for e in visible_eggs(self.ready) if e.selected)
        self.replay(self.ready, self.ready, story, self.ready, self.ready)
        with self.assertRaises(WaitFailedException):
            self.inc._queue(after_start=4, egg=egg)
        self.click.assert_called_once_with(0.82, 0.838, after_sleep=0)
        self.click.reset_mock()
        self.task.ocr = Mock(return_value=[])
        self.replay(self.checked)
        with self.assertRaises(WaitFailedException):
            self.inc._queue(after_start=4)
        self.click.assert_not_called()

    def test_japanese_card_confirmation_excludes_card_replacement(self):
        # ui_eggSelectCard_tip_text_1 和 _2 都包含「孵化」「ステラカード」「消費」。
        for lines, expected in (
            (("今回の孵化には", "普通のステラカード×1を消費します。", "孵化を確定しますか？"), True),
            (("今回の孵化には普通のステラカード×10を消費します。孵化を確定しますか？",), False),
            (("今回の孵化には普通のステラカードを消費します。孵化を確定しますか？",), False),
            (("今回の孵化には普通のステラカード×1を消費します。孵化を確定",), False),
            (
                (
                    "選択していたステラカードはゲーム内ですべて消費されました。",
                    "今回の孵化に使用するステラカードを変更しますか？",
                ),
                False,
            ),
            (("今回の孵化には普通のステラカード×1を消費します。",), False),
            (("孵化を確定しますか？",), False),
        ):
            with self.subTest(lines=lines):
                self.task.ocr = Mock(return_value=[Box(0, 0, 1, 1, name=line) for line in lines])
                card = self.inc._card_dialog(self.checked)
                action = card[0] if card else None
                self.assertEqual(getattr(action, "name", None), FeatureList.confirm_button_2 if expected else None)

    def test_only_explicit_single_card_costs_match_across_locales(self):
        for prompt in (
            "本次孵化将消耗普通的星结卡*1，是否确认孵化？",
            "本次孵化將消耗普通的星結卡x1，是否確認孵化？",
            "今回の孵化には普通のステラカード×1を消費します。孵化を確定しますか？",
            "Use Starbond Card x1 to hatch?",
            "부화에 성결 카드 ×1을 소모합니다.",
        ):
            for amount in ("1", "0", "2", "10", ""):
                text = prompt.replace("1", amount)
                with self.subTest(text=text):
                    self.task.ocr = Mock(return_value=[Box(0, 0, 1, 1, name=text)])
                    dialog = self.inc._card_dialog(self.checked)
                    assert dialog is not None
                    self.assertEqual(dialog[0] is not None, amount == "1")

    def test_confirmation_requires_fresh_check_and_pending_start(self):
        self.replay(self.checked)
        with self.assertRaises(WaitFailedException):
            self.inc._queue()
        self.click.assert_not_called()
        self.replay(self.prompt, self.prompt, None, self.prompt)
        with self.assertRaises(WaitFailedException):
            self.inc._queue(after_start=4)
        self.click.assert_not_called()
        self.replay(self.ready, self.ready, self.checked, self.started, self.started)
        self.inc._queue(after_start=4, egg=next(e for e in visible_eggs(self.ready) if e.selected))
        self.assertEqual(self.click.call_count, 2)
        self.assertEqual(self.click.call_args.args[0].name, FeatureList.confirm_button_2)
