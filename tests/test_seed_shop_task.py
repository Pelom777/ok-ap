import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from ok import WaitFailedException
from ok.feature.FeatureSet import FeatureSet

from src.config import config
from src.core.i18n import ensure_mo_compiled, mo_path_for, read_mo
from src.data.home_seeds import SHOP_SEEDS, SLOT_COUNT, SeedKind, SeedStack
from src.data.lang import SUPPORTED_LOCALES, get_lang_accessor
from src.home.reading import HomeReadError
from src.home.seed_shop import SEEDS, SeedShop
from src.image import seed_shop as shop
from src.tasks.onetime.home_daily_task import HomeDailyTask
from tests.test_home_fixtures import _recognizer

ROOT = Path(__file__).resolve().parents[1]
TOMATO, PIE = shop.SLOTS[4], shop.SLOTS[9]


def read_image(path):
    frame = cv2.imread(str(path))
    assert frame is not None, path
    return frame


def paste(frame, name, x, y):
    crop = read_image(ROOT / "tests/fixtures/seed_shop" / f"{name}.jpg")
    height, width = crop.shape[:2]
    frame[y : y + height, x : x + width] = crop
    return frame


class SeedShopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features = FeatureSet(debug=False, coco_json="", **config["template_matching"])
        cls.prompt = read_image(ROOT / "ok_templates/seed_shop_interact.png")
        cls.walking = cls.prompt.copy()
        cls.walking[540:600, 1140:1200] = 0
        cls.empty = read_image(ROOT / "ok_templates/seed_shop_list.png")
        cls.batch = read_image(ROOT / "ok_templates/seed_shop_batch.png")
        cls.receipt = paste(np.zeros_like(cls.empty), "receipt", 880, 375)
        cls.notice = cv2.resize(read_image(ROOT / "tests/fixtures/home_hatch/raid_notice.png"), (423, 159))

    def with_notice(self, frame):
        covered = frame.copy()
        covered[504:663, :423] = self.notice
        return covered

    def setUp(self):
        executor = Mock(config=config, locale="en_US", pause_start=None, feature_set=self.features)
        executor.method.width, executor.method.height = 1920, 1080
        executor.device_manager.supported_ratio = 16 / 9
        executor.ocr_lib.return_value = _recognizer()
        self.task = t = HomeDailyTask(executor, Mock())
        self.shop = SeedShop(t)
        t.config = dict(t.default_config)
        t.tr = lambda message: message
        t.click = self.click = Mock(return_value=True)
        t.send_key = self.send_key = Mock()
        t.send_key_down = self.key_down = Mock()
        t.send_key_up = self.key_up = Mock()
        t.info_set = self.info = Mock()
        t.log_info = Mock()
        t.sleep = Mock()
        t._arrival_hud = self.arrival = Mock()
        t.is_loading_screen = Mock(side_effect=lambda frame: isinstance(frame, str) and frame == "loading")

    def frames(self, *frames):
        sequence = iter(frames)
        self.task.next_frame = lambda: next(sequence)

        def loop(time_out, raise_if_time_out=True):
            yield from sequence
            if raise_if_time_out:
                raise raise_if_time_out if isinstance(raise_if_time_out, Exception) else TimeoutError()

        self.task.loop = Mock(side_effect=loop)

    def test_scan_base_grade_once_and_buy_max_even_one_below_limit(self):
        self.assertNotIn(["src.tasks.onetime.seed_shop_task", "SeedShopTask"], config["onetime_tasks"])
        self.assertEqual(len(SEEDS), 12)
        self.assertEqual(list(SEEDS), list(SHOP_SEEDS))
        self.assertTrue(all(self.task.default_config[k] == 1000 for k in SEEDS))
        self.task.ui_ensure = Mock(return_value=True)
        limits = dict.fromkeys(SEEDS, 1000)
        counts = dict.fromkeys((s.value for s in SHOP_SEEDS.values()), 1000)
        counts.update(
            {SeedKind.TOMATO.at(1): 999, SeedKind.TOMATO.at(2): 1000, SeedKind.PIE.value: 0, SeedKind.FLAX.value: 30}
        )
        limits["派派种子"] = 1
        with (
            patch("src.home.seed_shop.FarmHut.read_slots", return_value=(None,) * SLOT_COUNT) as hut_read,
            patch("src.home.seed_shop.HomeInventory.scan", return_value=counts) as scan,
            patch.object(self.shop, "_purchase") as buy,
        ):
            self.shop.buy(limits)
            hut_read.assert_called_once_with()
            scan.assert_called_once()
            self.assertEqual(set(scan.call_args.args[0]), {k.value for k in SHOP_SEEDS.values()})
            buy.assert_called_once_with(["红茄种子", "派派种子", "月麻种子"])
            limits.update({"红茄种子": 998, "派派种子": 0, "月麻种子": 30})
            self.shop.buy(limits)
            self.assertEqual(hut_read.call_count, 2)
            buy.assert_called_once()
            self.task.ui_ensure.assert_called_once()

    def test_adds_farm_hut_base_grade_slots_to_backpack_counts(self):
        self.task.ui_ensure = Mock(return_value=True)
        limits = dict.fromkeys(SEEDS, 1000)
        hut_slots = (
            SeedStack(SeedKind.WHEAT.at(1), 1000),
            SeedStack(SeedKind.TOMATO.at(1), 400),
            SeedStack(SeedKind.POTATO.at(1), 400),
            SeedStack(SeedKind.CORN.at(2), 1000),
            SeedStack(SeedKind.FLAX.value, 970),
            SeedStack(SeedKind.FACTOR_TREE.at(1), 500),
            *([None] * (SLOT_COUNT - 6)),
        )
        bag_counts = dict.fromkeys((s.value for s in SHOP_SEEDS.values()), 1000)
        bag_counts.update(
            {
                SeedKind.WHEAT.at(1): 0,
                SeedKind.TOMATO.at(1): 600,
                SeedKind.POTATO.at(1): 599,
                SeedKind.CORN.at(1): 999,
                SeedKind.FLAX.value: 30,
            }
        )
        with (
            patch("src.home.seed_shop.FarmHut.read_slots", return_value=hut_slots) as hut_read,
            patch("src.home.seed_shop.HomeInventory.scan", return_value=bag_counts) as scan,
            patch.object(self.shop, "_purchase") as buy,
        ):
            self.shop.buy(limits)
        hut_read.assert_called_once_with()
        scan.assert_called_once()
        # 金麦种子在耕作小屋中已达上限，不需要再扫描背包。
        self.assertEqual(set(scan.call_args.args[0]), {k.value for k in SHOP_SEEDS.values()} - {SeedKind.WHEAT.value})
        buy.assert_called_once_with(["新月薯种子", "丰盈玉米种子"])
        self.task.ui_ensure.assert_called_once()

    def test_farm_hut_meeting_all_limits_skips_backpack_scan_and_zero_limits_skip_all(self):
        self.task.ui_ensure = Mock(return_value=True)
        hut_slots = (
            SeedStack(SeedKind.WHEAT.at(1), 500),
            SeedStack(SeedKind.FLAX.value, 250),
            *([None] * (SLOT_COUNT - 2)),
        )
        with (
            patch("src.home.seed_shop.FarmHut.read_slots", return_value=hut_slots) as hut_read,
            patch("src.home.seed_shop.HomeInventory.scan") as scan,
            patch.object(self.shop, "_purchase") as buy,
        ):
            self.shop.buy(dict.fromkeys(SEEDS, 0))
            hut_read.assert_not_called()
            scan.assert_not_called()
            buy.assert_not_called()

            self.shop.buy(dict.fromkeys(SEEDS, 0) | {"金麦种子": 500, "月麻种子": 200})
            hut_read.assert_called_once_with()
            scan.assert_not_called()
            buy.assert_not_called()
            self.task.ui_ensure.assert_not_called()

    def test_farm_hut_read_error_stops_before_scanning_backpack_or_buying(self):
        self.task.ui_ensure = Mock(return_value=True)
        with (
            patch("src.home.seed_shop.FarmHut.read_slots", side_effect=HomeReadError("Could not read seed slots")),
            patch("src.home.seed_shop.HomeInventory.scan") as scan,
            patch.object(self.shop, "_purchase") as buy,
            self.assertRaises(HomeReadError),
        ):
            self.shop.buy(dict.fromkeys(SEEDS, 1000))
        scan.assert_not_called()
        buy.assert_not_called()
        self.task.ui_ensure.assert_not_called()

    def test_translated_options(self):
        ensure_mo_compiled()
        for locale in SUPPORTED_LOCALES:
            catalog = read_mo(mo_path_for(locale, ROOT / "i18n"))
            for key in (self.task.name, self.task.description, *SEEDS):
                self.assertTrue(catalog.get(key), (locale, key))

    def test_enter_or_reenter_before_moving(self):
        t = self.task
        t.find_one = Mock(side_effect=lambda *a, frame, **kw: frame != "hud")
        t._map_hud = Mock(side_effect=lambda frame: frame == "hud")
        self.shop._interact = Mock()
        for directions in (["enter_home"], ["leave_home", "enter_home"]):
            with self.subTest(directions=directions):
                self.send_key.reset_mock()
                self.arrival.reset_mock()
                t._map_text = Mock(side_effect=lambda frame, key, region: frame == key)
                self.frames(*(f for direction in directions for f in ("hud", direction, "old_hud", "loading")), "shop")
                self.shop._open_shop()
                self.assertEqual(self.send_key.call_args_list, [call("h", down_time=0.09)] * len(directions))
                self.assertEqual(self.arrival.call_count, len(directions))

    def test_lost_h_and_prompt_confirmation_both_retry_until_loading(self):
        t = self.task
        t.find_one = Mock(side_effect=lambda *a, frame, **kw: frame == "prompt")
        t._map_hud = Mock(side_effect=lambda frame: frame == "hud")
        t._map_text = Mock(side_effect=lambda _, key, __: key == "enter_home")
        self.walk_frames("hud", "hud", None, "hud", "prompt", "prompt", "prompt", "hud", "loading")
        self.assertTrue(self.shop._switch_home())
        self.assertEqual(self.send_key.call_args_list, [call("h", down_time=0.09)] * 2)
        self.assertEqual(self.click.call_count, 2)
        self.arrival.assert_called_once_with()

    def test_old_hud_after_confirmation_never_starts_movement(self):
        t = self.task
        t.find_one = Mock(return_value=True)
        t._map_text = Mock(return_value=True)
        self.frames("enter_home", "old_hud", "old_hud")
        with self.assertRaisesRegex(WaitFailedException, "加载画面"):
            self.shop._open_shop()
        self.arrival.assert_not_called()
        self.key_down.assert_not_called()

    def test_unrelated_confirmation_is_never_clicked(self):
        self.task.find_one = Mock(return_value=True)
        self.task._map_text = Mock(return_value=False)
        self.frames(self.empty)
        with self.assertRaises(WaitFailedException):
            self.shop._switch_home()
        self.click.assert_not_called()

    def test_home_prompts_can_differ_from_app_language(self):
        t = self.task
        t.lang = get_lang_accessor("en_US")
        t.find_one = Mock(return_value=True)
        t.ocr = Mock(side_effect=lambda *args, frame, match: [m for m in match if m.search(frame)])
        for enter, leave in (
            ("是否要进入家园", "是否要离开家园"),
            ("是否要進入家園", "是否要離開家園"),
            ("Enter your home?", "Leave your home?"),
            ("農園に入りますか", "農園を出ますか"),
            ("홈에 입장", "홈에서 나가기"),
        ):
            self.frames(leave, "loading", enter, "loading")
            self.assertFalse(self.shop._switch_home())
            self.assertTrue(self.shop._switch_home(entering_only=True))

    def walk_frames(self, *frames):
        """每次取帧推进半秒，用实际的 loop 覆盖移动和停步后的两个时限。"""
        stream = iter(frames)
        self.now = 0.0

        def next_frame():
            self.now += 0.5
            return next(stream, self.walking)

        self.task.active_time = lambda: self.now
        self.task.next_frame = next_frame

    def test_prompt_after_stutter_is_used_without_walking_past_shop(self):
        self.shop._switch_home = Mock(return_value=True)
        self.walk_frames(self.walking, None, self.walking, self.walking, None, self.walking, self.prompt, self.empty)
        events = []
        self.key_up.side_effect = lambda key: events.append((self.now, key))
        self.send_key.side_effect = lambda key, **kwargs: events.append((self.now, key))
        self.shop._open_shop()
        self.shop._switch_home.assert_called_once_with()
        self.assertEqual(events, [(2, "d"), (2, "w"), (3.5, "f")])

    def test_missing_prompt_restarts_from_spawn_and_rechecks_before_pressing_f(self):
        self.shop._switch_home = Mock(side_effect=[True, False, True])
        self.walk_frames(*([self.walking] * 10), self.prompt, self.walking, self.prompt, self.empty)
        self.shop._open_shop()
        self.assertEqual(self.shop._switch_home.call_args_list, [call(), call(), call(entering_only=True)])
        # The second arrival already shows the prompt. Do not walk past the shop.
        self.assertEqual(self.key_down.call_args_list, [call("w"), call("d")])
        self.assertEqual(self.key_up.call_args_list, [call("d"), call("w")])
        self.send_key.assert_called_once_with("f", down_time=0.09)

    def test_partial_direction_chord_releases_before_retry_on_field(self):
        self.key_down.side_effect = [True, False, True, True]
        self.walk_frames(self.walking, self.walking, self.prompt)
        self.shop._walk_to_shop()
        self.assertEqual(self.key_down.call_args_list, [call("w"), call("d")] * 2)
        self.assertEqual(self.key_up.call_args_list, [call("w"), call("d"), call("w")])

    def test_missing_interaction_releases_both_keys_and_limits_retries(self):
        self.shop._switch_home = Mock(side_effect=[True, False, True, False, True])
        self.walk_frames()
        with self.assertRaisesRegex(WaitFailedException, "未找到栗栗花小铺"):
            self.shop._open_shop()
        self.assertEqual(self.key_down.call_args_list, [call("w"), call("d")] * 3)
        self.assertEqual(self.key_up.call_args_list, [call("d"), call("w")] * 3)
        self.send_key.assert_not_called()

    def test_no_reentry_after_pressing_f_or_losing_hud(self):
        for frames, error, expected_keys in [
            ([self.prompt, self.prompt], "未能打开小铺", [call("f", down_time=0.09)]),
            ([None] * 25, "未找到栗栗花小铺", []),
            ([np.zeros_like(self.walking)] * 25, "未找到栗栗花小铺", []),
        ]:
            with self.subTest(error=error, missing_frames=frames[0] is None):
                self.send_key.reset_mock()
                self.shop._switch_home = Mock(return_value=True)
                self.walk_frames(*frames)
                with self.assertRaisesRegex(WaitFailedException, error):
                    self.shop._open_shop()
                self.shop._switch_home.assert_called_once_with()
                self.assertEqual(self.send_key.call_args_list, expected_keys)

    def test_stale_hud_during_loading_does_not_trigger_reentry(self):
        self.shop._switch_home = Mock(return_value=True)
        self.task.is_loading_screen = Mock(side_effect=lambda frame: frame is self.walking)
        self.walk_frames(*([self.walking] * 11), self.prompt, self.empty)
        self.shop._open_shop()
        self.shop._switch_home.assert_called_once_with()
        self.send_key.assert_called_once_with("f", down_time=0.09)

    def test_capture_error_releases_keys_without_reentering(self):
        self.shop._switch_home = Mock(return_value=True)
        self.task.next_frame = Mock(side_effect=[self.walking, RuntimeError("capture failed")])
        with self.assertRaisesRegex(RuntimeError, "capture failed"):
            self.shop._open_shop()
        self.assertEqual(self.key_up.call_args_list, [call("d"), call("w")])
        self.shop._switch_home.assert_called_once_with()

    def test_all_icons_and_selection_at_both_sizes(self):
        for width, height in ((1920, 1080), (2560, 1440)):
            self.task.executor.method.width, self.task.executor.method.height = width, height
            frame = cv2.resize(self.batch, (width, height))
            self.assertTrue(self.shop._shop_visible(frame))
            self.assertIs(shop.batch_enabled(frame), True)
            self.assertEqual(self.shop._selected(frame), {TOMATO, PIE})
            self.assertTrue(self.shop._buy_button(frame))
            for name, expected in zip(SEEDS, shop.SLOTS, strict=True):
                self.assertEqual([s for s in shop.SLOTS if self.shop._matches_seed(frame, s, name)], [expected])

    def test_reordered_sold_out_and_batch_switch(self):
        off = paste(self.empty.copy(), "reordered", 90, 250)
        self.assertIs(shop.batch_enabled(off), False)
        self.assertTrue(self.shop._matches_seed(off, TOMATO, "糖心包菜种子"))
        self.assertFalse(self.shop._matches_seed(off, TOMATO, "红茄种子"))
        # 免费金麦即使显示正常图标，也没有每日限购条。
        free = shop.SLOTS[10]
        off[780:862, 458:616] = self.empty[311:393, 100:258]
        self.assertFalse(self.shop._matches_seed(off, free, "金麦种子"))
        self.frames(off, off, self.empty, self.empty)
        self.shop._prepare_batch()
        self.click.assert_called_once()
        self.assertEqual(self.click.call_args.args[0].center(), (666, 1002))

    def test_refuse_existing_cart(self):
        self.frames(self.batch)
        with self.assertRaises(WaitFailedException):
            self.shop._prepare_batch()
        self.click.assert_not_called()

    def test_wait_for_cards_even_if_title_and_switch_are_ready(self):
        opening = self.empty.copy()
        opening[250:950, 90:810] = 220
        unknown = self.empty.copy()
        unknown[345:397, 160:245] = 0
        self.frames(opening, unknown, unknown, self.empty, self.empty)
        self.assertEqual(self.shop._prepare_batch(), dict(zip(SEEDS, shop.SLOTS, strict=True)))
        self.click.assert_not_called()

    def test_raid_notice_must_clear_before_two_stable_stock_frames(self):
        # 这条实拍通知能完全盖住两个限购条，读到的其余十格也不能当作完整库存。
        covered = self.with_notice(self.empty)
        self.walk_frames(self.empty, *([covered] * 40), self.empty, self.empty)
        self.assertEqual(self.shop._prepare_batch(), dict(zip(SEEDS, shop.SLOTS, strict=True)))
        self.assertEqual(self.now, 21.5)
        self.click.assert_not_called()

    def test_notice_never_toggles_batch_and_only_extends_timeout_in_shop(self):
        off = paste(self.empty.copy(), "reordered", 90, 250)
        for frame, limit in ((off, 15 + self.shop.NOTICE_GRACE_SECONDS), (np.zeros_like(off), 15)):
            with self.subTest(limit=limit):
                self.walk_frames(*([self.with_notice(frame)] * (2 * limit)))
                with self.assertRaises(WaitFailedException):
                    self.shop._prepare_batch()
                self.assertEqual(self.now, limit)
                self.click.assert_not_called()
                self.send_key.assert_not_called()

    def test_raid_notice_during_delayed_selection_never_replays_selected_card(self):
        # 派派在第三排，通知没有直接盖住它，也不能据此断定其余卡片未选中。
        selected = self.batch.copy()
        selected[485:710, 90:265] = self.empty[485:710, 90:265]
        one = paste(selected.copy(), "quantity_one", 1640, 880)
        self.walk_frames(
            self.with_notice(self.empty),
            *([self.empty] * 5),
            None,
            "loading",
            np.zeros_like(self.empty),
            *([self.with_notice(one)] * 24),
            one,
            self.with_notice(selected),
            selected,
            selected,
        )
        clicks = []
        self.click.side_effect = lambda box: clicks.append((self.now, box.center()))
        cart = {}
        card = self.shop._matches_seed(self.empty, PIE, "派派种子").center()
        self.shop._add_seed(PIE, "派派种子", cart)
        self.assertEqual(cart[PIE][0], "派派种子")
        self.assertEqual(clicks, [(1, card), (2, card), (3, card), (17, (1728, 916))])
        self.assertEqual(self.now, 18.5)

    def test_batch_replay_one_payment_and_receipt(self):
        t = self.task
        self.shop._open_shop = Mock()
        # 从实拍双选画面还原单选的左侧卡片，使用实拍未达上限的加号检查等待逻辑。
        first = self.batch.copy()
        first[715:950, 260:450] = self.empty[715:950, 260:450]
        one = paste(first.copy(), "quantity_one", 1640, 880)
        self.assertFalse(shop.at_maximum(one))
        self.frames(
            self.empty,
            self.empty,
            self.empty,
            one,
            one,
            first,
            first,
            first,
            self.batch,
            self.batch,
            self.batch,
            self.batch,
            self.receipt,
            self.receipt,
            self.empty,
            np.zeros_like(self.empty),
        )
        t._map_hud = Mock(return_value=True)
        self.shop._purchase(["红茄种子", "派派种子"])
        clicks = [c.args[0].center() for c in self.click.call_args_list]
        # 第二种露出时已是最大数量，不再点击 MAX。
        self.assertEqual(clicks.count((1728, 916)), 1)
        self.assertEqual(clicks.count((1661, 1006)), 1)
        self.info.assert_called_once_with("已购买种子", "红茄种子, 派派种子")
        self.send_key.assert_called_once_with("esc", after_sleep=0.6)

    def test_only_unavailable_seeds_leave_without_payment(self):
        t = self.task
        self.shop._open_shop = Mock()
        reordered = paste(self.empty.copy(), "reordered", 90, 250)
        reordered[980:1020] = self.empty[980:1020]
        self.frames(reordered, reordered, reordered, np.zeros_like(reordered))
        t._map_hud = Mock(return_value=True)
        self.shop._purchase(["红茄种子"])
        self.click.assert_not_called()
        self.info.assert_called_once_with("未找到可购买的种子", "红茄种子")
        self.send_key.assert_called_once_with("esc", after_sleep=0.6)

    def test_ignored_card_click_retries_but_active_plus_blocks_checkout(self):
        t = self.task
        first = self.batch.copy()
        first[715:950, 260:450] = self.empty[715:950, 260:450]
        one = paste(first, "quantity_one", 1640, 880)
        t.active_time = Mock(side_effect=range(0, 20, 2))
        self.frames(self.empty, self.empty, one, one)
        cart = {}
        with self.assertRaises(WaitFailedException):
            self.shop._add_seed(TOMATO, "红茄种子", cart)
        self.assertFalse(cart)
        clicks = [c.args[0].center() for c in self.click.call_args_list]
        self.assertEqual(clicks[0], clicks[1])
        self.assertNotIn((1661, 1006), clicks)

    def cart(self):
        return {s: (name, shop.quantity_mark(self.batch, s)) for s, name in ((TOMATO, "红茄种子"), (PIE, "派派种子"))}

    def test_changed_quantity_or_extra_selection_blocks_payment(self):
        changed = self.batch.copy()
        changed[502:531, 212:250] = 0
        extra = self.batch.copy()
        extra[255:303, 93:140] = self.batch[490:538, 93:140]
        under_max = paste(self.batch.copy(), "quantity_one", 1640, 880)
        for frame in (changed, extra, self.empty, under_max):
            self.frames(frame)
            with self.assertRaises(WaitFailedException):
                self.shop._checkout(self.cart())
        self.click.assert_not_called()

    def test_dropped_checkout_retries_until_receipt_without_replaying_an_old_cart(self):
        ctx = self.task.__dict__["queue_context"] = Mock(pending_review="")
        self.walk_frames(*([self.batch] * 10), self.receipt, self.batch)
        self.shop._checkout(self.cart())
        self.assertEqual(self.click.call_count, 3)
        self.assertFalse(ctx.pending_review)
        self.info.assert_called_once()

    def test_checkout_rechecks_cart_after_notice_and_only_waits_for_receipt_if_submitted(self):
        covered = self.with_notice(self.batch)
        receipt = paste(covered.copy(), "receipt", 880, 375)
        self.walk_frames(*([covered] * 34), self.batch, self.batch, covered, *([self.batch] * 5), receipt)
        clicks = []
        self.click.side_effect = lambda box: clicks.append((self.now, box.center()))
        self.shop._checkout(self.cart())
        self.assertEqual(clicks, [(18, (1661, 1006))])
        self.info.assert_called_once_with("已购买种子", "红茄种子, 派派种子")

    def test_cart_change_behind_notice_cancels_checkout(self):
        self.frames(self.with_notice(self.batch), self.empty, self.batch)
        with self.assertRaisesRegex(WaitFailedException, "已取消付款"):
            self.shop._checkout(self.cart())
        self.click.assert_not_called()

    def test_missing_receipt_never_retries_or_reports_success_after_cart_changes(self):
        ctx = self.task.__dict__["queue_context"] = Mock(pending_review="")
        self.frames(self.batch, self.batch, self.empty, self.batch)
        self.task.active_time = Mock(side_effect=range(0, 30, 3))
        with self.assertRaisesRegex(WaitFailedException, "未确认到账"):
            self.shop._checkout(self.cart())
        self.click.assert_called_once()
        self.assertIn("未确认到账", ctx.pending_review)
        self.info.assert_not_called()

    def test_dropped_max_retries_without_adjusting_quantity_or_reading_pack_count(self):
        first = self.batch.copy()
        first[715:950, 260:450] = self.empty[715:950, 260:450]
        one = paste(first.copy(), "quantity_one", 1640, 880)
        self.walk_frames(self.empty, one, one, one, None, self.with_notice(first), first, first)
        cart = {}
        with patch("src.home.seed_shop.recognize") as read:
            self.shop._add_seed(TOMATO, "红茄种子", cart)
        read.assert_not_called()
        self.assertIn(TOMATO, cart)
        self.assertEqual([c.args[0].center()[0] for c in self.click.call_args_list[1:]], [1728, 1728])

    def test_fading_in_plus_does_not_prove_the_new_card_is_at_max(self):
        first = self.batch.copy()
        first[715:950, 260:450] = self.empty[715:950, 260:450]
        fading = paste(first.copy(), "quantity_one", 1640, 880)
        fading[898:934, 1440:1750] = fading[898:934, 1440:1750] * 0.75
        self.assertFalse(shop.at_maximum(fading))
        self.walk_frames(self.empty, fading, fading, first, first)
        cart = {}
        self.shop._add_seed(TOMATO, "红茄种子", cart)
        self.assertIn(TOMATO, cart)
        self.assertIn((1728, 916), [c.args[0].center() for c in self.click.call_args_list])

    def test_rounded_balance_allows_payment_but_never_a_retry(self):
        self.walk_frames(*([self.batch] * 12), self.receipt)
        with patch("src.home.seed_shop.recognize", return_value=["1950", "2m"]):
            self.shop._checkout(self.cart())
        self.click.assert_called_once()
        self.info.assert_called_once()

    def test_rounded_balance_is_not_an_exact_spending_limit(self):
        for balance in ("", "2m?", "m", "0m", "1M"):
            self.walk_frames(*([self.batch] * 5))
            with (
                patch("src.home.seed_shop.recognize", return_value=["999999", balance]),
                self.assertRaisesRegex(WaitFailedException, "已取消付款"),
            ):
                self.shop._checkout(self.cart())
        self.click.assert_not_called()

    def test_changed_cost_or_balance_cannot_replay_checkout(self):
        for changed in (["1500", "440540"], ["1400", "439140"], ["1400", ""]):
            self.click.reset_mock()
            self.walk_frames(*([self.batch] * 6), self.receipt)
            with patch("src.home.seed_shop.recognize", side_effect=[["1400", "440540"]] * 2 + [changed]):
                self.shop._checkout(self.cart())
            self.click.assert_called_once()

    def test_insufficient_funds_do_not_submit(self):
        self.walk_frames(*([self.batch] * 5))
        with (
            patch("src.home.seed_shop.recognize", return_value=["1400", "1300"]),
            self.assertRaises(WaitFailedException),
        ):
            self.shop._checkout(self.cart())
        self.click.assert_not_called()
