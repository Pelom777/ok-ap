import json
import unittest
from collections import Counter
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from src.config import config
from src.data.home_buildings import HOME_DIR, HomeBuilding
from src.data.home_orders import (
    BACKPACK_ITEMS,
    FOOD_PRIORITIES,
    ITEM_RECIPES,
    ORDER_DEMANDS,
    PARTICLE_IDS,
    PARTICLE_TAB,
    output_ids,
)
from src.data.home_tabs import Order
from src.data.lang import get_lang_accessor
from src.home.buildings import BuildingNavigator
from src.home.inventory import COMPASS_NAMES, PARTICLE_DISMISS_POS, HomeInventory
from src.home.orders.board import BoardScan, OrderBoard
from src.home.planner import plan, preview_request
from src.home.production import ProductionPanel
from src.home.reading import HomeReadError
from src.home.scheduler import select_orders
from src.home.workshop import Workshop
from src.image.home_inventory import (
    PARTICLE_PILL,
    TABS,
    active_tab,
    backpack_tab,
    grid,
    particle_popup_visible,
    particle_slots,
)
from src.image.home_items import reference_frame
from src.image.home_order_board import board_row
from src.image.home_recipes import (
    find_recipe_cards,
    ingredient_grade,
    matches_recipe_detail,
    material_choice_info,
    material_slot_selected,
    product_grade,
)
from src.tasks.onetime.home_daily_task import HomeDailyTask
from tests.test_home_fixtures import fixture_frame, screen_executor


class OrderPlanningTests(unittest.TestCase):
    def test_catalog_covers_every_manufacturable_order_and_all_backpack_tabs(self):
        data = json.loads((HOME_DIR / "orders/orders.json").read_text(encoding="utf-8"))
        full = json.loads((HOME_DIR / "recipes/recipes.json").read_text(encoding="utf-8"))
        self.assertEqual((data["server"], data["version"]), (full["server"], full["version"]))
        self.assertTrue(any(tier == 1 and len(needs) == 2 for tier, needs in data["orders"].values()))
        self.assertEqual({backpack_tab(i) for i in BACKPACK_ITEMS}, set(TABS) | {PARTICLE_TAB})
        self.assertTrue(all(v.icon.is_file() for v in BACKPACK_ITEMS.values()))
        for tier, needs in data["orders"].values():
            for item, count in needs:
                self.assertIn(item, BACKPACK_ITEMS)
                if tier > 1:
                    self.assertIn(item, ORDER_DEMANDS[tier, count])
                    self.assertIn(item, ITEM_RECIPES)
        for item, recipe in ITEM_RECIPES.items():
            self.assertIn(item, BACKPACK_ITEMS)
            self.assertTrue(recipe.buildings)
            self.assertGreater(recipe.seconds, 0)
            self.assertIn(item, {p.item.item_id for p in recipe.products})
            for slot in recipe.ingredients:
                if len(slot.options) > 1 and slot.options[0].item.item_type == 3:
                    self.assertTrue(slot.affects_quality or slot.material_group in (5, 6, 18))
                for opt in slot.options:
                    self.assertIn(opt.item.item_id, BACKPACK_ITEMS)
                    if opt.item.item_type != 3:
                        self.assertEqual(opt.item.item_type, 10)
                        self.assertEqual(opt.count, 1)
        identities = Counter((v.tab, v.grade, v.rarity, v.icon) for v in BACKPACK_ITEMS.values())
        self.assertEqual(
            {i for i, v in BACKPACK_ITEMS.items() if identities[v.tab, v.grade, v.rarity, v.icon] > 1},
            set(COMPASS_NAMES),
        )
        task = Mock()
        self.assertEqual(HomeInventory(task).scan(items=[]), Counter())
        task.ui_ensure.assert_not_called()

    def test_choose_most_whole_orders_in_board_order(self):
        large, small = Order(350000, 7), Order(350000, 3)
        snapshot = {"revision": 0, "requests": [], "batches": [], "stock": {350000: {"last_count": 7, "consumed": 0}}}
        recipe = select_orders(snapshot, [large, small, small], False)
        self.assertEqual(recipe.ingredients, ((350000, 3), (350000, 3)))
        self.assertEqual(snapshot["requests"], [])


class BoardAndInventoryTests(unittest.TestCase):
    def test_ingredient_rows_and_chance_are_independent_of_the_output_stars(self):
        task = HomeDailyTask(screen_executor(), Mock())
        task.lang = get_lang_accessor("zh_CN")
        panel = ProductionPanel(BuildingNavigator(task), HomeBuilding.COOKING_POT)
        for name, grades, product, exact in (
            ("stew5345", "5345", 4, True),
            ("stew2453", "2453", 3, False),
            ("stew3524", "3524", 3, False),
            ("stew4232", "4232", 2, False),
            ("stew5111", "5111", 1, False),
            ("stew1111", "1111", 1, True),
            ("granary5554", "5554", 4, False),
        ):
            frame = fixture_frame(name + ".png", 1250, 350)
            with self.subTest(name=name):
                self.assertEqual(panel.no_upgrade_chance(frame), exact)
            for height in (720, 900, 1080, 1440, 2160):
                with self.subTest(name=name, height=height):
                    scaled = cv2.resize(
                        frame,
                        (height * 16 // 9, height),
                        interpolation=cv2.INTER_AREA if height < 1080 else cv2.INTER_LINEAR,
                    )
                    self.assertEqual([ingredient_grade(scaled, i) for i in range(4)], list(map(int, grades)))
                    self.assertEqual(product_grade(scaled), product)

    def test_backpack_retries_missed_click_only_on_a_fresh_menu_frame(self):
        task = Mock()
        menu = object()
        inventory = fixture_frame("inventory.jpg", 167, 160)
        task.loop.return_value = [menu, menu, None, menu, inventory]
        task._ui_page_appear_in_frame.side_effect = lambda page, frame: frame is menu
        task.active_time.side_effect = [0, 0.25, 0.5, 1.2, 1.45]
        self.assertEqual(HomeInventory(task)._open(), 33)
        self.assertEqual([c.args for c in task.click.call_args_list], [(0.598, 0.902)] * 2)

    def test_backpack_does_not_click_through_an_unknown_page_or_report_zero_stock(self):
        task = Mock()
        task.loop.return_value = [object(), None, object(), object()]
        task._ui_page_appear_in_frame.side_effect = [True, False, False]
        task.active_time.return_value = 10
        with (
            patch("src.home.inventory.reference_frame"),
            patch("src.home.inventory.active_tab", return_value=None),
            self.assertRaises(HomeReadError),
        ):
            HomeInventory(task).scan([300000])
        task.click.assert_called_once()
        task.send_key.assert_not_called()

    def test_backpack_repeated_animation_frame_is_not_a_settled_grid(self):
        final = fixture_frame("inventory.jpg", 167, 160)
        sliding = final.copy()
        sliding[241:912] = final[235:906]
        task = Mock()
        task.loop.return_value = [sliding, sliding, final, final, final]
        task.active_time.side_effect = [0, 0.04, 0.10, 0.20, 0.30]
        image = HomeInventory(task)._tab_frame(33)
        self.assertEqual(cv2.norm(image, final), 0)
        self.assertEqual(task.active_time.call_count, 5)
        task.click.assert_not_called()

    def test_backpack_retries_a_dropped_tab_click_from_the_previous_category(self):
        frame = fixture_frame("inventory.jpg", 167, 160)
        task = Mock()
        task.loop.return_value = [frame] * 6
        task.active_time.side_effect = [0, 0.3, 0.8, 1, 1.3, 1.5]
        with patch("src.home.inventory.active_tab", side_effect=[31, 31, None, 31, 33, 33]):
            HomeInventory(task)._tab_frame(33, select=True)
        self.assertEqual([c.args for c in task.click.call_args_list], [(879 / 1920, 190 / 1080)] * 2)

    def test_food_preview_grades_across_gold_and_blue_backgrounds(self):
        for grade in range(1, 6):
            frame = fixture_frame(f"food_grade_{grade}.png", 1492, 348)
            for height in (720, 900, 1080, 1440, 2160):
                with self.subTest(grade=grade, height=height):
                    scaled = cv2.resize(frame, (height * 16 // 9, height), interpolation=cv2.INTER_AREA)
                    self.assertEqual(product_grade(scaled), grade)

    def test_incomplete_star_row_is_not_a_lower_grade(self):
        frame = fixture_frame("food_grade_3.png", 1492, 348)
        for left in (1538, 1558):
            with self.subTest(left=left):
                partial = frame.copy()
                partial[356:394, left : left + 19] = 0
                self.assertEqual(product_grade(partial), 0)
        plain = cv2.imread("ok_templates/home_recipes_cooking_shop_all_recipes_4_retake.png")
        self.assertEqual(product_grade(plain), 0)

    def test_card_colors_without_language_or_title_matching(self):
        frame = fixture_frame("tier_badges.png", 747, 307)
        self.assertEqual([c.tier for c in board_row(frame)], [2, 1, 3, 2])
        ready = board_row(fixture_frame("ready_cards.jpg", 625, 430))
        self.assertEqual([(c.tier, c.ready) for c in ready], [(1, True), (1, True)])

    def test_visual_scanner_handles_scaled_frames_grade_rarity_and_bottom(self):
        for height in (720, 900, 1080, 1440):
            with self.subTest(height=height):

                def read(name, tab):
                    raw = fixture_frame(name + ".jpg", 167, 160)
                    f = reference_frame(cv2.resize(raw, (height * 16 // 9, height), interpolation=cv2.INTER_AREA))
                    self.assertEqual(active_tab(f), tab)
                    cells, more = grid(f, tab)
                    return [c.items[0] for c in cells], more

                ids, more = read("inventory", 33)
                self.assertEqual(more, 19)
                self.assertEqual(len(ids), 45)
                self.assertEqual(ids[:5], [300001, 300000, 317001, 301001, 301000])
                self.assertEqual(ids[19:24], list(range(400101, 400106)))
                ids, more = read("materials_end", 33)
                self.assertFalse(more)
                self.assertEqual(len(ids), 33)
                self.assertEqual(ids[3], 313011)  # The clamped first row has no selection outline.
                self.assertEqual(ids[16:22], [351001, 353002, 353016, 350000, 350006, 351000])
                ids, more = read("ingredients", 203)
                self.assertFalse(more)
                self.assertEqual(len(ids), 21)
                self.assertIn(307005, ids)
                self.assertIn(307014, ids)

    def test_small_icon_offset_does_not_drop_materials(self):
        # A two-pixel gap between the detected row and the artwork used to
        # drop four real stacks while leaving their neighbours readable.
        frame = fixture_frame("materials_end.jpg", 167, 160)
        baseline, _ = grid(frame, 33)
        self.assertEqual(len(baseline), 33)
        with patch("src.image.home_inventory._rows", return_value=sorted({c.y - 2 for c in baseline})):
            shifted, _ = grid(frame, 33)
        self.assertEqual([c.items for c in shifted], [c.items for c in baseline])

    def test_kiln_recipe_card_and_detail_use_backpack_art_without_new_menu_entries(self):
        f = fixture_frame("kiln.jpg", 445, 166)
        mirror = ITEM_RECIPES[303004]
        kiln = HomeBuilding.ELEMENTAL_KILN
        self.assertTrue(find_recipe_cards(f, mirror, kiln))
        self.assertTrue(matches_recipe_detail(f, mirror, kiln))
        self.assertFalse(matches_recipe_detail(f, ITEM_RECIPES[303007], kiln))

    def test_gold_potato_art_is_not_a_selection_border(self):
        picker = fixture_frame("potato_picker.png", 595, 350)
        for h in (720, 900, 1080, 1440, 2160):
            frame = reference_frame(cv2.resize(picker, (h * 16 // 9, h)))
            self.assertEqual(
                [material_slot_selected(frame, x) for x in (657, 805, 953, 1101, 1249)],
                [True, False, False, False, False],
            )

    def test_wood_picker_uses_the_intended_item(self):
        frame = fixture_frame("wood.jpg", 300, 246)
        self.assertIsNotNone(material_choice_info(frame))
        worker = Mock()
        worker._wood_matches.return_value = False
        worker._picker.return_value = frame
        for wood, x in [(300000, 879), (300001, 1027)]:
            Workshop._choose_wood(worker, None, ITEM_RECIPES[350006], wood)
            worker._select.assert_called_with(x, ITEM_RECIPES[350006], BACKPACK_ITEMS[wood].icon)

    def test_two_card_ordinary_toggle_and_submission_count(self):
        task = Mock()
        frame = fixture_frame("ready_cards.jpg", 625, 430)
        task.next_frame.return_value = frame
        board = OrderBoard(task)
        board._row = Mock(return_value=(frame, board_row(frame)))
        board._read_count = Mock(return_value=2)
        task.loop.return_value = [frame, frame]
        task.active_time.return_value = 0
        board._count = Mock(side_effect=[2, 1, 1, 0])
        self.assertEqual(board.scan(), BoardScan([], 0))
        task.click.assert_not_called()
        self.assertEqual(board.scan(ordinary=True), BoardScan([], 2))
        self.assertEqual(task.click.call_count, 2)

    def test_unconfirmed_submission_never_clicks_twice(self):
        task = Mock()
        frame = fixture_frame("ready_cards.jpg", 625, 430)
        task.next_frame.return_value = frame
        board = OrderBoard(task)
        board._row = Mock(return_value=(frame, board_row(frame)))
        board._read_count = Mock(return_value=2)
        task.loop.return_value = [frame, frame]
        task.active_time.return_value = 0
        board._count = Mock(side_effect=[2, None])
        report = Mock()
        with self.assertRaises(HomeReadError):
            board.scan(ordinary=True, on_submit=report)
        task.click.assert_called_once()
        report.assert_not_called()

    def test_one_row_per_scroll_and_no_production_for_ordinary(self):
        task = Mock()
        board = OrderBoard(task)
        first = fixture_frame("mixed_board.jpg", 618, 79)
        second = fixture_frame("second_row.jpg", 618, 79)
        board._row = Mock(side_effect=[(f, board_row(f)) for f in (first, second)])
        board._read_count = Mock(return_value=8)
        task.loop.return_value = [second, second]
        task.active_time.return_value = 0
        board._count = Mock(side_effect=[8, 7])
        task.next_frame.return_value = second
        with patch(
            "src.home.orders.board.recognize", side_effect=[["0/35", "3/21", "4/28"], ["0/73", "3/60", "280/280"]]
        ) as read:
            scan = board.scan()
        self.assertEqual([o.item for o in scan.orders], [1200007, 1200016, 1200025, 313002, 1200019, 351000])
        self.assertEqual(read.call_count, 2)
        self.assertEqual(board._row.call_count, 2)
        self.assertEqual(scan.submitted, 0)
        task.click.assert_not_called()

    def test_delivery_pass_stops_when_the_planned_count_is_reached(self):
        task = Mock()
        board = OrderBoard(task)
        image = fixture_frame("second_row.jpg", 618, 79)
        task.next_frame.return_value = image
        board._row = Mock(return_value=(image, board_row(image)))
        board._read_count = Mock(return_value=8)
        task.loop.return_value = [image, image]
        task.active_time.return_value = 0
        board._count = Mock(side_effect=[8, 7])
        confirmed = []
        with patch("src.home.orders.board.recognize", return_value=["280/280"]):
            scan = board.scan(planned=[Order(351000, 280)], on_delivery=confirmed.append)
        self.assertEqual(scan.submitted, 1)
        self.assertEqual(confirmed, [Order(351000, 280)])
        task.scroll_relative.assert_not_called()

    def test_delivery_does_not_spend_an_unrelated_or_unreadable_ready_card(self):
        image = fixture_frame("second_row.jpg", 618, 79)
        for order, text in (
            (Order(351000, 281), "280/280"),
            (Order(351000, 280), "?"),
            (Order(351000, 280), "0/280"),
            (Order(313002, 280), "280/280"),
        ):
            task = Mock()
            task.next_frame.return_value = image
            board = OrderBoard(task)
            board._row = Mock(return_value=(image, board_row(image)))
            board._read_count = Mock(return_value=4)
            task.loop.return_value = [image]
            task.active_time.return_value = 0
            board._count = Mock(return_value=4)
            confirmed = []
            with patch("src.home.orders.board.recognize", return_value=[text]):
                scan = board.scan(planned=[order], on_delivery=confirmed.append)
            self.assertFalse(scan.submitted)
            self.assertFalse(confirmed)
            task.click.assert_not_called()

    def test_delivery_requires_the_count_to_drop_before_acknowledgement(self):
        task = Mock()
        image = fixture_frame("second_row.jpg", 618, 79)
        task.next_frame.return_value = image
        board = OrderBoard(task)
        board._row = Mock(return_value=(image, board_row(image)))
        board._read_count = Mock(return_value=4)
        task.loop.return_value = [image, image]
        task.active_time.return_value = 0
        board._count = Mock(side_effect=[4, None])
        confirmed = []
        with patch("src.home.orders.board.recognize", return_value=["280/280"]), self.assertRaises(HomeReadError):
            board.scan(planned=[Order(351000, 280)], on_delivery=confirmed.append)
        task.click.assert_called_once()
        self.assertFalse(confirmed)

    def test_row_retries_wheel_before_returning_a_settled_new_row(self):
        task = Mock()
        first = fixture_frame("mixed_board.jpg", 618, 79)
        second = fixture_frame("second_row.jpg", 618, 79)
        task.loop.return_value = [first, None, first, first, second, second]
        _, row = OrderBoard(task)._row(1, 4, board_row(first)[0].y)
        self.assertEqual(row, board_row(second))
        self.assertEqual(task.scroll_relative.call_count, 3)

    def test_same_order_retries_until_the_count_drops_but_never_clicks_a_replacement(self):
        frame = fixture_frame("ready_cards.jpg", 625, 430)
        card = board_row(frame)[0]
        changed = frame.copy()
        x, y = card.x, card.y + 141
        changed[y - 24 : y + 24, x - 24 : x + 24] = 255 - changed[y - 24 : y + 24, x - 24 : x + 24]
        for second, expected in [(frame, 3), (changed, 1)]:
            task = Mock()
            task.loop.return_value = [frame, second, frame, frame]
            task.active_time.side_effect = range(10)
            board = OrderBoard(task)
            board._count = Mock(side_effect=[2, 2, 2, 1])
            self.assertEqual(board._submit(card, 2, None), (True, None))
            self.assertEqual(task.click.call_count, expected)

    def test_a_stuck_wheel_cannot_duplicate_four_orders(self):
        task = Mock()
        image = fixture_frame("mixed_board.jpg", 618, 79)
        task.loop.return_value = [image, image]
        with self.assertRaises(HomeReadError):
            OrderBoard(task)._row(1, 4, board_row(image)[0].y)

    def test_unknown_icon_or_unlisted_quantity_is_not_a_recipe(self):
        frame = fixture_frame("mixed_board.jpg", 618, 79)
        board = OrderBoard(Mock())
        with (
            patch("src.home.orders.board.recognize", return_value=["0/36", "3/21", "4/28"]),
            self.assertRaises(HomeReadError),
        ):
            list(board._orders(frame, board_row(frame)))


class ScheduleTests(unittest.TestCase):
    def test_dropped_ingredient_click_retries_only_on_the_open_picker(self):
        picker = fixture_frame("ja_material_choice.jpg", 300, 246)
        task = Mock()
        panel = ProductionPanel(BuildingNavigator(task), HomeBuilding.COOKING_SHOP)
        task.active_time.side_effect = [0, 0.6, 1.5]
        task.loop.side_effect = [[picker, picker, picker, picker, picker]]
        panel.on_recipe = Mock(return_value=True)
        with (
            patch("src.home.production.material_choice_info", side_effect=[None, True, True, True, None]),
            patch("src.home.production.material_slot_selected", side_effect=[False, False, True]),
        ):
            Workshop(panel)._select(805, ITEM_RECIPES[9004202])
        self.assertEqual([c.args for c in task.click.call_args_list], [(805 / 1920, 420 / 1080)] * 2 + [(0.729, 0.694)])

    def test_fixed_batch_checks_every_slot_and_product_grade(self):
        frame = fixture_frame("stew1111.png", 1250, 350)
        changed = fixture_frame("stew5111.png", 1250, 350)
        panel = Mock()
        panel.refresh_quality.return_value = frame
        inputs = ((1400501, 2), (1400401, 4), (1400301, 2), (400601, 2))
        verify = Workshop(panel).select_materials(frame, ITEM_RECIPES[9001401], 9001401, inputs)
        self.assertFalse(verify(changed))
        self.assertTrue(verify(frame))

    def test_priority_accepts_promotion_without_rechecking_switch(self):
        frame = fixture_frame("stew5111.png", 1250, 350)
        panel = Mock()
        panel.refresh_quality.return_value = frame
        high = next(k for k, v in FOOD_PRIORITIES.items() if v == "high" and 9001401 in output_ids(k))
        inputs = ((1400505, 2), (1400401, 4), (1400301, 2), (400601, 2))
        verify = Workshop(panel).select_materials(frame, ITEM_RECIPES[9001401], high, inputs)
        panel.refresh_quality.assert_called_once_with(ITEM_RECIPES[9001401], "high")
        panel._quality_control.return_value = "low", 0, 0
        self.assertTrue(verify(frame))
        panel._quality_control.assert_not_called()
        with patch("src.home.workshop.product_grade", return_value=0):
            self.assertFalse(verify(frame))

    def test_stew_priority_plan_corrects_live_prefill_before_quantity_preview(self):
        high = next(k for k, v in FOOD_PRIORITIES.items() if v == "high" and 9001401 in output_ids(k))
        for cabbage, wip, slot, grade in ((2, False, 3, 4), (4, False, 1, 2), (4, True, 1, 2)):
            with self.subTest(cabbage=cabbage, wip=wip):
                stock = {1400503: 4, 1400404: 4, 1400402: 8, 1400303: 4, 400605: cabbage, 400604: 4}
                batches = []
                if wip:
                    # The mill finishes more high-grade sauce after the plan is made.
                    del stock[1400404]
                    batches.append({"id": 2, "item": 1400404, "remaining": 4, "eta_at": 150})
                snapshot = {
                    "stock": {k: {"last_count": n, "consumed": 0} for k, n in stock.items()},
                    "revision": 0,
                    "requests": [],
                    "batches": batches,
                }
                result = plan(preview_request(snapshot, high, 2), now=100, executing=True)
                self.assertFalse(result.missing)
                step = next(s for s in result.steps if BACKPACK_ITEMS[s.inputs[slot][0]].grade == grade)
                self._check_stew_preview(step, slot, grade)

    def _check_stew_preview(self, step, slot, grade):
        prefill = (3, 4, 3, 5)
        selected = list(prefill)
        selected[slot] = grade
        panel = Mock()
        panel.refresh_quality.return_value = prefill
        panel._quality_control.return_value = ("low", 0, 0)
        panel.task.loop.return_value = [prefill, selected, selected]
        panel.has_red_ingredient_count.return_value = False
        panel._quantity.return_value = step.runs
        workshop = Workshop(panel)
        with (
            patch("src.home.workshop.ingredient_grade", side_effect=lambda frame, i: frame[i]),
            patch("src.home.workshop.product_grade", return_value=3),
            patch("src.home.workshop.detail_area"),
            patch("src.home.workshop.item_score", return_value=1),
            patch.object(workshop, "_picker") as picker,
            patch.object(workshop, "_select", return_value=selected) as select,
        ):
            verify = workshop.select_materials(prefill, step.recipe, step.item, step.inputs)
            picker.assert_called_once_with(step.recipe, slot)
            icon = BACKPACK_ITEMS[step.inputs[slot][0]].icon
            select.assert_called_once_with(1101 if grade == 4 else 805, step.recipe, icon)
            self.assertFalse(verify(prefill))
            self.assertTrue(verify(selected))
            self.assertEqual(ProductionPanel._quantity_preview(panel, verify, step.runs), (selected, step.runs))

    def test_no_double_count_on_overlapping_backpack_pages(self):
        f = fixture_frame("inventory.jpg", 167, 160)
        other = f.copy()
        other[650:850] = 0
        task = Mock()
        task.loop.return_value = range(2)
        bag = HomeInventory(task)
        bag._tab_frame = Mock(return_value=other)
        stock = Counter()
        with patch("src.home.inventory.recognize", side_effect=[["121969"], []]):
            bag._read_tab(33, f, {300000, 351000}, stock)
        self.assertEqual(stock, {300000: 121969})
        task.scroll_relative.assert_called_once()

    def test_particle_popup_color_classification_and_invariants(self):
        popup = fixture_frame("particles_popup.png", 1010, 100)
        closed = fixture_frame("inventory.jpg", 167, 160)
        self.assertTrue(particle_popup_visible(popup))
        self.assertFalse(particle_popup_visible(closed))
        self.assertFalse(particle_popup_visible(np.zeros((1080, 1920, 3), np.uint8)))
        self.assertFalse(particle_popup_visible(np.full((1080, 1920, 3), 255, np.uint8)))
        self.assertFalse(particle_popup_visible(None))
        self.assertIsNone(particle_slots(closed))

        expected = list(range(700, 709))
        for height in (720, 900, 1080, 1440, 2160):
            with self.subTest(height=height):
                scaled = cv2.resize(popup, (height * 16 // 9, height), interpolation=cv2.INTER_AREA)
                self.assertTrue(particle_popup_visible(scaled))
                slots = particle_slots(scaled)
                assert slots is not None
                self.assertEqual([slot.item for slot in slots], expected)

        # Horizontally shifted popups (as coin/particle digit widths change in the top-right bar)
        # must still anchor cleanly and classify all nine slots without falling outside the search pad.
        for x0 in (940, 1017, 1080, 1200):
            with self.subTest(popup_x=x0):
                shifted = fixture_frame("particles_popup.png", x0, 100)
                self.assertTrue(particle_popup_visible(shifted))
                shifted_slots = particle_slots(shifted)
                assert shifted_slots is not None
                self.assertEqual([slot.item for slot in shifted_slots], expected)

        # Simulated cloud WebRTC JPEG compression still separates all nine particles cleanly.
        _, encoded = cv2.imencode(".jpg", popup, [cv2.IMWRITE_JPEG_QUALITY, 55])
        compressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        assert compressed is not None
        compressed_slots = particle_slots(compressed)
        assert compressed_slots is not None
        self.assertEqual([slot.item for slot in compressed_slots], expected)

        # Swapping two visually close icons (705 thunder vs 708 dark; 700 earth vs 707 light)
        # swaps their classified IDs, confirming classification uses icon color rather than slot index.
        swapped = popup.copy()
        s_base = particle_slots(popup)
        assert s_base is not None
        for a_idx, b_idx in ((5, 8), (0, 7)):
            a, b = s_base[a_idx], s_base[b_idx]
            patch_a = swapped[a.y : a.y + 80, a.x : a.x + 80].copy()
            patch_b = swapped[b.y : b.y + 80, b.x : b.x + 80].copy()
            swapped[a.y : a.y + 80, a.x : a.x + 80] = patch_b
            swapped[b.y : b.y + 80, b.x : b.x + 80] = patch_a
        swapped_slots = particle_slots(swapped)
        assert swapped_slots is not None
        self.assertEqual(
            [slot.item for slot in swapped_slots],
            [707, 701, 702, 703, 704, 708, 706, 700, 705],
        )

        # Duplicate particle icons, mid-fade ambiguous tinting, or occluded occupied slots are rejected.
        dup = popup.copy()
        s0, s7 = s_base[0], s_base[7]
        dup[s7.y : s7.y + 80, s7.x : s7.x + 80] = popup[s0.y : s0.y + 80, s0.x : s0.x + 80]
        self.assertIsNone(particle_slots(dup))

        faded = popup.copy()
        faded[s0.y : s0.y + 80, s0.x : s0.x + 80] = (
            faded[s0.y : s0.y + 80, s0.x : s0.x + 80].astype(np.float32) * 0.45 + 125
        ).astype(np.uint8)
        self.assertIsNone(particle_slots(faded))

        # Occluding only fire (slot 2) with dark or white patches must fail rather than silently zero 702.
        s2 = s_base[2]
        for fill in (0, 245):
            occluded = popup.copy()
            occluded[s2.y : s2.y + 80, s2.x : s2.x + 80] = fill
            self.assertIsNone(particle_slots(occluded))

        # A blank hole in the middle of the grid is also rejected.
        empty_card = popup[574:654, 1332:1567]
        holed = popup.copy()
        holed[s2.y : s2.y + 80, s2.x : s2.x + 235] = empty_card
        self.assertIsNone(particle_slots(holed))

        # Trailing unowned/absent slots cleared to the uniform card backdrop are cleanly skipped.
        partial = popup.copy()
        for idx in (7, 8):
            slot = s_base[idx]
            partial[slot.y : slot.y + 80, slot.x : slot.x + 235] = empty_card
        partial_slots = particle_slots(partial)
        assert partial_slots is not None
        self.assertEqual([slot.item for slot in partial_slots], list(range(700, 707)))

    def test_particle_scan_ignores_non_backpack_screens(self):
        non_bag = [
            cv2.imread("ok_templates/home_buildings_idle.png"),
            cv2.imread("ok_templates/home_hatch_list.png"),
        ]
        self.assertTrue(all(img is not None for img in non_bag))
        task = Mock()
        task.loop.return_value = non_bag
        task.active_time.side_effect = [0.0, 1.0]
        with self.assertRaises(HomeReadError):
            HomeInventory(task)._read_particles(set(PARTICLE_IDS), Counter())
        task.click.assert_not_called()

    def test_particle_scan_retries_swallowed_click_settles_and_dismisses(self):
        bag_closed = fixture_frame("inventory.jpg", 167, 160)
        popup = fixture_frame("particles_popup.png", 1010, 100)
        animating = popup.copy()
        animating[150:650, 1040:1580] = (animating[150:650, 1040:1580].astype(np.float32) * 0.85).astype(np.uint8)
        unknown = np.zeros((1080, 1920, 3), np.uint8)
        menu = object()

        task = Mock()
        # _open loop, _read_particles loop (swallowed click -> unknown -> retry click -> animating ->
        # unstable/OCR retry -> settled read), _dismiss_particles_popup loop (4 open frames -> closed),
        # _close_backpack loop.
        task.loop.side_effect = [
            [menu, bag_closed],
            [bag_closed, None, unknown, bag_closed, animating, popup, popup, popup, popup],
            [popup, popup, popup, popup, bag_closed],
            [bag_closed, menu],
        ]
        task._ui_page_appear_in_frame.side_effect = lambda page, frame: frame is menu
        task.active_time.side_effect = [
            0.0,  # _open menu >= next_click
            0.0,  # _open menu next_click update
            0.0,  # _read_particles: closed -> click #1
            0.3,  # unknown -> no click
            0.8,  # closed -> click #2 (retry after throttle)
            1.0,  # animating -> baseline set
            1.1,  # popup -> baseline reset
            1.3,  # popup settled -> OCR fails once -> baseline reset
            1.4,  # popup -> baseline set
            1.6,  # popup settled -> OCR succeeds
            1.7,  # _dismiss #1 -> move
            2.2,  # _dismiss #2 -> retry move
            2.7,  # _dismiss #3 -> retry move
            3.2,  # _dismiss #4 -> retry move
        ]
        ocr_bad = ["17113/23000"] * 8 + [""]
        ocr_good = [
            "17113/23000",
            "19294/23000",
            "0/23000",
            "3446/23000",
            "19930/23000",
            "18504/23000",
            "18540/23000",
            "9786/23000",
            "3574/23000",
        ]
        with patch("src.home.inventory.recognize", side_effect=[ocr_bad, ocr_good]):
            stock = HomeInventory(task).scan(items=sorted(PARTICLE_IDS))

        self.assertEqual(
            stock,
            Counter(
                {
                    700: 17113,
                    701: 19294,
                    703: 3446,
                    704: 19930,
                    705: 18504,
                    706: 18540,
                    707: 9786,
                    708: 3574,
                }
            ),
        )
        pill_clicks = [c for c in task.click.call_args_list if c.kwargs.get("keep_cursor")]
        self.assertEqual(
            pill_clicks,
            [call(PARTICLE_PILL[0] / 1920, PARTICLE_PILL[1] / 1080, after_sleep=0.2, keep_cursor=True)] * 2,
        )
        dismiss = call(PARTICLE_DISMISS_POS[0] / 1920, PARTICLE_DISMISS_POS[1] / 1080)
        self.assertEqual(task.move_relative.call_args_list, [dismiss] * 4)
        task.scroll_relative.assert_not_called()

    def test_particle_scan_dismiss_cleans_up_on_timeout_and_resends_cloud_moves(self):
        from types import SimpleNamespace

        from src.interaction.cloud_game import CloudInteraction

        bag_closed = fixture_frame("inventory.jpg", 167, 160)
        popup = fixture_frame("particles_popup.png", 1010, 100)
        unknown = np.zeros((1080, 1920, 3), np.uint8)

        # Unknown/blank frames must neither complete dismissal early nor trigger blind cursor moves.
        blank_then_open = Mock()
        blank_then_open.loop.return_value = [unknown, popup, unknown, bag_closed]
        blank_then_open.active_time.side_effect = [0.0]
        HomeInventory(blank_then_open)._dismiss_particles_popup()
        blank_then_open.move_relative.assert_called_once_with(
            PARTICLE_DISMISS_POS[0] / 1920, PARTICLE_DISMISS_POS[1] / 1080
        )

        only_unknown = Mock()
        only_unknown.loop.return_value = [unknown, unknown]
        with self.assertRaises(HomeReadError):
            HomeInventory(only_unknown)._dismiss_particles_popup()
        only_unknown.move_relative.assert_not_called()

        # CloudInteraction.move() always sends mouseMoved on every dismiss retry (never short-circuited by cache).
        session = Mock()
        session.call.return_value = True
        cloud = CloudInteraction(SimpleNamespace(session=session, connected=lambda: True), None)
        cloud_task = Mock()
        cloud_task.move_relative.side_effect = lambda rx, ry: cloud.move(int(rx * 1920), int(ry * 1080))
        cloud_task.loop.return_value = [popup, popup, popup, popup, bag_closed]
        cloud_task.active_time.side_effect = [0.0, 0.5, 1.0, 1.5]
        HomeInventory(cloud_task)._dismiss_particles_popup()
        moved = [c.kwargs for c in session.call.call_args_list if c.kwargs.get("type") == "mouseMoved"]
        self.assertEqual(len(moved), 4)

        # Timeout still moves cursor away in finally so the popup is never left open.
        timeout_task = Mock()
        timeout_task.loop.return_value = [popup, popup]
        timeout_task.active_time.side_effect = [0.0, 0.25]
        with (
            patch("src.home.inventory.recognize", return_value=[""]),
            self.assertRaises(HomeReadError),
        ):
            HomeInventory(timeout_task)._read_particles({700}, Counter())
        timeout_task.move_relative.assert_called_once_with(
            PARTICLE_DISMISS_POS[0] / 1920, PARTICLE_DISMISS_POS[1] / 1080
        )

    def test_orders_are_part_of_home_daily(self):
        self.assertNotIn(["src.tasks.onetime.home_order_task", "HomeOrderTask"], config["onetime_tasks"])


class JapaneseOrderScreenTests(unittest.TestCase):
    def setUp(self):
        self.task = HomeDailyTask(screen_executor(), Mock())
        self.task.lang = get_lang_accessor("en_US")

    def test_board_counter_and_four_insufficient_orders(self):
        frame = fixture_frame("ja_board.jpg", 615, 77)
        self.assertEqual(OrderBoard(self.task)._count(frame), 4)
        self.assertEqual([(c.tier, c.ready) for c in board_row(frame)], [(1, False)] * 4)

    def test_material_picker_confirms_only_the_highlighted_slot(self):
        picker = fixture_frame("ja_material_choice.jpg", 300, 246)
        worker = Workshop(ProductionPanel(BuildingNavigator(self.task), HomeBuilding.FURNACE))
        self.task.click = Mock()
        self.task.sleep = Mock()
        worker.panel.on_recipe = Mock(return_value=True)
        recipe = ITEM_RECIPES[350006]
        for size in ((1920, 1080), (1280, 720)):
            with self.subTest(size=size):
                frame = cv2.resize(picker, size)
                self.task.loop = Mock(return_value=[frame])
                self.task.click.reset_mock()
                # The first slot stays highlighted even after clicking the second one.
                with self.assertRaises(HomeReadError):
                    worker._select(1027, recipe)
                self.task.click.assert_called_once_with(1027 / 1920, 420 / 1080, after_sleep=0.35)
                self.task.loop = Mock(return_value=[frame, np.zeros_like(frame)])
                worker._select(879, recipe)
                self.task.click.assert_called_with(0.729, 0.694, after_sleep=0.4)

    def test_two_material_ordinary_order_is_not_sent_to_text_recognition(self):
        frame = fixture_frame("mixed_board.jpg", 618, 79)
        board = OrderBoard(self.task)
        self.assertEqual(board._count(frame), 9)
        self.assertEqual(
            list(board._orders(frame, board_row(frame))),
            [Order(1200007, 35), Order(1200016, 21), Order(1200025, 28)],
        )

    def test_real_inventory_quantity_ocr_and_default_switches(self):
        for key in ("提交普通订单", "使用元素石炉转换", "家园订单"):
            self.assertIs(self.task.default_config[key], False)
        bag = HomeInventory(self.task)
        frame = fixture_frame("inventory.jpg", 167, 160)
        self.task.loop = Mock(return_value=[None])
        stock = Counter()
        bag._read_tab(33, frame, {300000, 300001, 303004}, stock)
        self.assertEqual(stock, {300000: 121969, 300001: 20489, 303004: 10392})

    def test_real_particle_popup_ocr(self):
        bag = HomeInventory(self.task)
        frame = fixture_frame("particles_popup.png", 1010, 100)
        slots = particle_slots(frame)
        assert slots is not None
        counts = bag._parse_particle_counts(frame, slots, set(PARTICLE_IDS))
        self.assertEqual(
            counts,
            {
                700: 17113,
                701: 19294,
                702: 9001,
                703: 3446,
                704: 19930,
                705: 18504,
                706: 18540,
                707: 9786,
                708: 3574,
            },
        )
