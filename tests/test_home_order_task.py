import json
import unittest
from collections import Counter
from unittest.mock import ANY, Mock, patch

import cv2

from src.config import config
from src.data.home_buildings import HOME_DIR, HomeBuilding
from src.data.home_orders import BACKPACK_ITEMS, ORDER_DEMANDS, ORDER_RECIPES
from src.data.lang import get_lang_accessor
from src.home.buildings import BuildingNavigator
from src.home.inventory import COMPASS_NAMES, HomeInventory
from src.home.orders.board import BoardScan, OrderBoard
from src.home.orders.planner import PARTICLES, Batch, Order, inventory_items, plan_orders
from src.home.orders.scheduler import OrderProduction
from src.home.orders.workshop import OrderWorkshop, Running
from src.home.production import BatchUnconfirmed, ProductionPanel
from src.home.reading import HomeReadError
from src.image.home_inventory import TABS, active_tab, backpack_tab, grid
from src.image.home_items import reference_frame
from src.image.home_order_board import board_row
from src.image.home_recipes import find_recipe_cards, matches_recipe_detail, material_choice_info
from src.tasks.onetime.home_order_task import HomeOrderTask
from tests.test_home_fixtures import fixture_frame, screen_executor


class OrderPlanningTests(unittest.TestCase):
    def test_catalog_covers_every_manufacturable_order_and_all_backpack_tabs(self):
        data = json.loads((HOME_DIR / "orders/orders.json").read_text(encoding="utf-8"))
        full = json.loads((HOME_DIR / "recipes/recipes.json").read_text(encoding="utf-8"))
        self.assertEqual((data["server"], data["version"]), (full["server"], full["version"]))
        self.assertTrue(any(tier == 1 and len(needs) == 2 for tier, needs in data["orders"].values()))
        self.assertEqual({backpack_tab(i) for i in BACKPACK_ITEMS}, set(TABS))
        self.assertTrue(all(v.icon.is_file() for v in BACKPACK_ITEMS.values()))
        for tier, needs in data["orders"].values():
            for item, count in needs:
                self.assertIn(item, BACKPACK_ITEMS)
                if tier > 1:
                    self.assertIn(item, ORDER_DEMANDS[tier, count])
                    self.assertIn(item, ORDER_RECIPES)
        for item, recipe in ORDER_RECIPES.items():
            self.assertIn(item, BACKPACK_ITEMS)
            self.assertTrue(recipe.buildings)
            self.assertGreater(recipe.seconds, 0)
            self.assertEqual(len(recipe.products), 1)
            for slot in recipe.ingredients:
                if len(slot.options) > 1 and slot.options[0].item.item_type == 3:
                    self.assertEqual(item, 350006)
                for opt in slot.options:
                    if opt.item.item_type == 3:
                        self.assertIn(opt.item.item_id, BACKPACK_ITEMS)
                    else:
                        self.assertEqual(opt.item.item_type, 10)
                        self.assertEqual(opt.count, 1)
        identities = Counter((v.tab, v.grade, v.rarity, v.icon) for v in BACKPACK_ITEMS.values())
        self.assertEqual(
            {i for i, v in BACKPACK_ITEMS.items() if identities[v.tab, v.grade, v.rarity, v.icon] > 1},
            set(COMPASS_NAMES),
        )

    def test_reserve_shared_intermediate_and_existing_finished_items_once(self):
        orders = [Order(1200007, 35), Order(313002, 73)]
        stock = {1200007: 2, 313002: 5, 302002: 501}
        accepted, jobs = plan_orders(orders, stock)
        self.assertEqual(accepted, orders)
        self.assertEqual({j.item: j.quantity for j in jobs}, {313002: 167, 1200007: 33})
        self.assertEqual(stock[313002], 5)

    def test_rollback_whole_orders_and_prefer_more_fulfillable_cards(self):
        large = Order(1200015, 29)
        smaller = [Order(1200001, 20), Order(1200015, 9)]
        accepted, jobs = plan_orders([large, *smaller], {350000: 145, 313001: 145})
        self.assertEqual(accepted, smaller)
        self.assertEqual(len(jobs), 2)
        self.assertEqual(plan_orders([large, *smaller], {350000: 145, 313001: 45})[0], smaller)
        self.assertEqual(plan_orders([large], {1200015: 29}), ([large], []))

    def test_wood_selection_reserves_mandatory_costs_before_alternative_slots(self):
        orders = [Order(350006, 4), Order(350000, 1), Order(350001, 1)]
        for sequence in [orders, orders[::-1]]:
            accepted, jobs = plan_orders(sequence, {300000: 4, 300001: 6})
            self.assertEqual(accepted, sequence)
            self.assertEqual(
                [(j.inputs, j.quantity) for j in jobs if j.item == 350006], [(((300000, 1),), 1), (((300001, 1),), 3)]
            )
        self.assertEqual(len(plan_orders(orders, {300000: 4, 300001: 5})[0]), 2)

    def test_kiln_requires_explicit_opt_in_and_all_resources(self):
        order = [Order(313002, 1)]
        self.assertNotIn(302011, inventory_items(order))
        self.assertIn(302011, inventory_items(order, kiln=True))
        self.assertFalse(plan_orders(order, {302001: 15, 302011: 3})[0])
        self.assertFalse(plan_orders(order, {302001: 15, 302011: 2}, kiln=True)[0])
        accepted, jobs = plan_orders(order, {302001: 15, 302011: 3}, kiln=True)
        self.assertEqual(accepted, order)
        self.assertEqual(jobs[0], Batch(302002, 3, ((302001, 5), (302011, 1))))
        self.assertEqual(jobs[0].seconds, ORDER_RECIPES[302002].seconds * 3)
        self.assertFalse(plan_orders(order, {302001: 15, 302011: 3}, kiln=True, buildings={HomeBuilding.TANNERY})[0])

    def test_three_ore_steps_share_currencies_without_circular_conversions(self):
        orders = [Order(353005, 1)]
        stock = {303000: 81, 350006: 1, PARTICLES: 39}
        self.assertFalse(plan_orders(orders, stock)[0])
        accepted, jobs = plan_orders(orders, stock, kiln=True)
        self.assertEqual(accepted, orders)
        self.assertEqual({j.item: j.quantity for j in jobs}, {303001: 27, 303004: 9, 303007: 3, 353005: 1})
        self.assertFalse(plan_orders(orders, {**stock, PARTICLES: 38}, kiln=True)[0])
        self.assertNotIn(PARTICLES, inventory_items(orders, kiln=True))

    def test_material_and_production_counts_never_include_preexisting_queue(self):
        orders = [Order(351000, 70), Order(351000, 90)]
        self.assertEqual(plan_orders(orders, {351000: 120, 301000: 120})[1], [Batch(351000, 40, ((301000, 3),))])
        self.assertEqual(plan_orders(orders, {301000: 210})[0], [orders[0]])


class BoardAndInventoryTests(unittest.TestCase):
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
                self.assertTrue(more)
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

    def test_kiln_recipe_card_and_detail_use_backpack_art_without_new_menu_entries(self):
        f = fixture_frame("kiln.jpg", 445, 166)
        mirror = ORDER_RECIPES[303004]
        kiln = HomeBuilding.ELEMENTAL_KILN
        self.assertTrue(find_recipe_cards(f, mirror, kiln))
        self.assertTrue(matches_recipe_detail(f, mirror, kiln))
        self.assertFalse(matches_recipe_detail(f, ORDER_RECIPES[303007], kiln))

    def test_wood_picker_uses_the_intended_item(self):
        frame = fixture_frame("wood.jpg", 300, 246)
        self.assertIsNotNone(material_choice_info(frame))
        worker = Mock()
        worker._wood_matches.return_value = False
        worker._picker.return_value = frame
        for wood, x in [(300000, 879), (300001, 1027)]:
            batch = Batch(350006, 3, ((wood, 1),))
            OrderWorkshop._choose_wood(worker, None, batch)
            worker._select.assert_called_with(x, batch.recipe)

    def test_two_card_ordinary_toggle_and_submission_count(self):
        task = Mock()
        frame = fixture_frame("ready_cards.jpg", 625, 430)
        task.next_frame.return_value = frame
        board = OrderBoard(task)
        board._row = Mock(return_value=(frame, board_row(frame)))
        board._wait_count = Mock(side_effect=[2, 2, 1, 0])
        self.assertEqual(board.scan(), BoardScan([], {}, 0))
        task.click.assert_not_called()
        self.assertEqual(board.scan(ordinary=True), BoardScan([], {}, 2))
        self.assertEqual(task.click.call_count, 2)

    def test_unconfirmed_submission_never_clicks_twice(self):
        task = Mock()
        frame = fixture_frame("ready_cards.jpg", 625, 430)
        task.next_frame.return_value = frame
        board = OrderBoard(task)
        board._row = Mock(return_value=(frame, board_row(frame)))
        board._wait_count = Mock(side_effect=[2, HomeReadError("no acknowledgement")])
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
        board._wait_count = Mock(side_effect=[8, 7])
        task.next_frame.return_value = second
        with patch("src.home.orders.board.recognize", side_effect=[["0/35", "3/21", "4/28"], ["0/73", "3/60"]]) as read:
            scan = board.scan()
        self.assertEqual([o.item for o in scan.orders], [1200007, 1200016, 1200025, 313002, 1200019])
        self.assertEqual(read.call_count, 2)
        task.scroll_relative.assert_called_once()
        self.assertEqual(scan.submitted, 1)
        self.assertFalse(scan.known_stock)

    def test_delivery_pass_stops_when_the_planned_count_is_reached(self):
        task = Mock()
        board = OrderBoard(task)
        image = fixture_frame("second_row.jpg", 618, 79)
        task.next_frame.return_value = image
        board._row = Mock(return_value=(image, board_row(image)))
        board._wait_count = Mock(side_effect=[8, 7])
        board._orders = Mock(side_effect=AssertionError("Do not OCR order requirements twice"))
        scan = board.scan(deliver_limit=1)
        self.assertEqual(scan.submitted, 1)
        task.scroll_relative.assert_not_called()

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
            list(board._orders(frame, board_row(frame), {}))


class ScheduleTests(unittest.TestCase):
    def test_one_claim_one_snapshot_and_delivery_only_pass(self):
        task = Mock(config={"提交普通订单": False})
        board = Mock()
        orders = [Order(351000, 70)]
        board.scan.side_effect = [BoardScan(orders, {}, 0), BoardScan([], {}, 1)]
        production = Mock()
        production.prepare.return_value = (orders, [Batch(351000, 1, ((301000, 3),))])
        with (
            patch("src.tasks.onetime.home_order_task.claim_home") as harvest,
            patch("src.tasks.onetime.home_order_task.OrderBoard", return_value=board),
            patch("src.tasks.onetime.home_order_task.HomeInventory") as bag,
            patch("src.tasks.onetime.home_order_task.OrderProduction", return_value=production),
        ):
            HomeOrderTask.run(task)
        harvest.assert_called_once_with(task)
        task.get_task_by_class.assert_not_called()
        bag.return_value.scan.assert_called_once_with({351000, 301000})
        self.assertEqual(board.scan.call_count, 2)
        board.scan.assert_called_with(deliver_limit=1, on_submit=ANY)
        production.run.assert_called_once()

    def test_empty_board_never_opens_inventory_or_building_management(self):
        task = Mock(config={"提交普通订单": True})
        with (
            patch("src.tasks.onetime.home_order_task.claim_home") as harvest,
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
            patch("src.tasks.onetime.home_order_task.HomeInventory") as inventory,
        ):
            board.return_value.scan.return_value = BoardScan([], {}, 0)
            HomeOrderTask.run(task)
            board.return_value.scan.assert_called_once_with(ordinary=True, on_submit=ANY)
            inventory.assert_not_called()
        harvest.assert_called_once_with(task)
        task.get_task_by_class.assert_not_called()

    def test_disabled_kiln_never_looks_at_particles(self):
        production = OrderProduction(Mock())
        production._open = Mock()
        production._index = Mock()
        self.assertEqual(production.prepare([Order(353005, 1)], Counter({303004: 9, 350006: 1}), False), ([], []))
        production._open.assert_not_called()
        production._index.assert_not_called()

    def test_preparation_checks_available_particles_and_drops_unfunded_order(self):
        production = OrderProduction(Mock())
        production._open = Mock()
        production._open.return_value.particle_stock.return_value = 2
        production._index = Mock()
        production.finish = Mock()
        production.locations.update({HomeBuilding.ELEMENTAL_KILN: [1], HomeBuilding.SMELTERY: [1]})
        self.assertEqual(production.prepare([Order(353005, 1)], Counter({303004: 9, 350006: 1}), True), ([], []))
        production._open.return_value.particle_stock.assert_called_once_with(ORDER_RECIPES[303007], 3)
        production.finish.assert_called_once()

    def test_index_once_and_claim_only_own_new_slots_even_with_capped_batches(self):
        task = Mock()
        task.loop.return_value = range(20)
        task.active_time.return_value = 1.0
        production = OrderProduction(task)
        production.locations.update({HomeBuilding.FURNACE: [1], HomeBuilding.WORKBENCH: [1]})
        production._index = Mock()
        production.finish = Mock()
        worker = Mock()
        production._open = Mock(return_value=worker)
        worker.enqueue.side_effect = [
            Running(Batch(351000, 3, ((301000, 3),)), 2, 0),
            Running(Batch(351000, 2, ((301000, 3),)), 2, 1),
            Running(Batch(1200002, 1, ((351000, 5),)), 0, 2),
        ]
        worker.collect.return_value = 0
        stock = Counter({301000: 15})
        _, jobs = production.prepare([Order(1200002, 1)], stock, False)
        production.run(jobs, stock)
        production._index.assert_called_once()
        self.assertEqual([call.args[0].quantity for call in worker.enqueue.call_args_list], [5, 2, 1])
        self.assertEqual([call.args[0].slot for call in worker.collect.call_args_list], [2, 2, 0])
        production.finish.assert_called_once()

    def test_full_queue_is_skipped_without_opening_recipes(self):
        panel = Mock()
        panel.wait_queue.return_value = (None, 0)
        self.assertIsNone(OrderWorkshop(panel).enqueue(Batch(351000, 70, ((301000, 3),))))
        panel.open_recipe.assert_not_called()
        panel.start_batch.assert_not_called()
        panel.claim_finished.assert_not_called()

    def test_retry_collection_only_when_same_complete_slot_is_still_present(self):
        panel = Mock()
        panel.task.loop.return_value = [object(), object(), object()]
        panel.count_idle_slots.side_effect = [3, 3, 4]
        panel.slot_progress.return_value = ("1", 1)
        panel.task.active_time.side_effect = [0, 0, 2, 2]
        job = Running(Batch(350006, 1, ((300000, 1),)), 0, 0.0)
        self.assertEqual(OrderWorkshop(panel).collect(job), 0)
        self.assertEqual(panel.task.click.call_count, 2)
        panel.wait_queue.assert_called_once()

    def test_partial_batch_is_never_counted_as_full_output(self):
        panel = Mock()
        panel.task.loop.return_value = [object()]
        panel.slot_progress.return_value = ("2", 8)
        panel.task.active_time.return_value = 3
        job = Running(Batch(350006, 8, ((300000, 1),)), 0, 0.0)
        self.assertEqual(OrderWorkshop(panel).collect(job), 6)
        panel.task.click.assert_not_called()

    def test_order_start_is_never_retried_after_unconfirmed_click(self):
        task = Mock()
        task.loop.return_value = range(4)
        job = Batch(351000, 3, ((301000, 3),))
        panel = ProductionPanel(BuildingNavigator(task), HomeBuilding.FURNACE)
        panel.wait_queue = Mock(side_effect=[(object(), 3), HomeReadError("missing acknowledgement")])
        panel.open_recipe = Mock()
        panel._wait_quantity_preview = Mock(return_value=(object(), 3))
        panel.count_idle_slots = Mock(return_value=3)
        production = OrderProduction(task)
        production.locations[HomeBuilding.FURNACE] = [1]
        production._open = Mock(return_value=OrderWorkshop(panel))
        with self.assertRaises(BatchUnconfirmed):
            production.run([job], Counter({301000: 9}))
        self.assertEqual([c.args for c in task.click.call_args_list], [(0.765, 0.762), (0.820, 0.839)])
        self.assertEqual(production._open.call_count, 1)

    def test_order_records_actual_batch_and_active_clock_after_slot_confirmation(self):
        task = Mock()
        task.active_time.return_value = 81.5
        task.loop.side_effect = [
            [object(), object()],  # empty slots before selection
            [object(), object()],  # capped quantity preview
            [object(), object()],  # new slot appeared
        ]
        panel = ProductionPanel(BuildingNavigator(task), HomeBuilding.FURNACE)
        panel.on_building = Mock(return_value=True)
        panel.open_recipe = Mock()
        panel.on_recipe = Mock(return_value=True)
        panel.has_red_ingredient_count = Mock(return_value=False)
        panel._quantity = Mock(return_value=3)
        panel.count_idle_slots = Mock(side_effect=[3, 3, 3, 2, 2])
        panel.slot_quantity = Mock(return_value=3)
        job = Batch(351000, 5, ((301000, 3),))
        result = OrderWorkshop(panel).enqueue(job)
        self.assertEqual(result, Running(Batch(351000, 3, job.inputs), 1, 81.5))
        panel.slot_quantity.assert_called_once_with(ANY, 1)
        self.assertEqual([c.args[0] for c in task.send_key.call_args_list], ["5", "enter"])

    def test_order_rechecks_empty_slot_count_before_start(self):
        task = Mock()
        panel = ProductionPanel(BuildingNavigator(task), HomeBuilding.FURNACE)
        panel.wait_queue = Mock(return_value=(object(), 3))
        panel.open_recipe = Mock()
        panel._wait_quantity_preview = Mock(return_value=(object(), 3))
        panel.count_idle_slots = Mock(return_value=2)
        with self.assertRaisesRegex(HomeReadError, "queue changed"):
            OrderWorkshop(panel).enqueue(Batch(351000, 3, ((301000, 3),)))
        task.click.assert_called_once_with(0.765, 0.762)

    def test_two_runs_discard_inventory_hints_and_building_state(self):
        task = Mock(config={})
        orders = [Order(351000, 3)]
        with (
            patch("src.tasks.onetime.home_order_task.claim_home") as claim,
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
            patch("src.tasks.onetime.home_order_task.HomeInventory") as bag,
            patch.object(OrderProduction, "prepare", autospec=True, return_value=([], [])) as prepare,
        ):
            board.return_value.scan.side_effect = [BoardScan(orders, {351000: 2}, 0), BoardScan(orders, {}, 0)]
            bag.return_value.scan.side_effect = [Counter({301000: 3}), Counter({301000: 9})]
            HomeOrderTask.run(task)
            HomeOrderTask.run(task)
        self.assertEqual(claim.call_count, 2)
        self.assertEqual([c.args[0] for c in bag.return_value.scan.call_args_list], [{301000}, {301000, 351000}])
        first, second = [c.args for c in prepare.call_args_list]
        self.assertIsNot(first[0], second[0])
        self.assertEqual(first[2], {301000: 3, 351000: 2})
        self.assertEqual(second[2], {301000: 9})

    def test_no_double_count_on_overlapping_backpack_pages(self):
        f = fixture_frame("inventory.jpg", 167, 160)
        other = f.copy()
        other[650:850] = 0
        task = Mock()
        task.loop.return_value = range(2)
        bag = HomeInventory(task)
        bag._wait = Mock(return_value=other)
        stock = Counter()
        with patch("src.home.inventory.recognize", side_effect=[["121969"], []]):
            bag._read_tab(33, f, {300000, 351000}, stock)
        self.assertEqual(stock, {300000: 121969})
        task.scroll_relative.assert_called_once()

    def test_registered_as_independent_one_time_task(self):
        self.assertIn(["src.tasks.onetime.home_order_task", "HomeOrderTask"], config["onetime_tasks"])


class JapaneseOrderScreenTests(unittest.TestCase):
    def setUp(self):
        self.task = HomeOrderTask(screen_executor(), Mock())
        self.task.lang = get_lang_accessor("en_US")

    def test_board_counter_and_four_insufficient_orders(self):
        frame = fixture_frame("ja_board.jpg", 615, 77)
        self.assertEqual(OrderBoard(self.task)._count(frame), 4)
        self.assertEqual([(c.tier, c.ready) for c in board_row(frame)], [(1, False)] * 4)

    def test_material_picker_confirms_only_the_highlighted_slot(self):
        picker = fixture_frame("ja_material_choice.jpg", 300, 246)
        worker = OrderWorkshop(ProductionPanel(BuildingNavigator(self.task), HomeBuilding.FURNACE))
        self.task.click = Mock()
        self.task.sleep = Mock()
        worker.panel.on_recipe = Mock(return_value=True)
        recipe = ORDER_RECIPES[350006]
        for size in ((1920, 1080), (1280, 720)):
            with self.subTest(size=size):
                frame = cv2.resize(picker, size)
                self.task.loop = Mock(return_value=[frame])
                self.task.click.reset_mock()
                # The first slot stays highlighted even after clicking the second one.
                with self.assertRaises(HomeReadError):
                    worker._select(1027, recipe)
                self.task.click.assert_called_once_with(1027 / 1920, 420 / 1080, after_sleep=0.12)
                worker._select(879, recipe)
                self.task.click.assert_called_with(0.729, 0.694, after_sleep=0.15)

    def test_two_material_ordinary_order_is_not_sent_to_text_recognition(self):
        frame = fixture_frame("mixed_board.jpg", 618, 79)
        board = OrderBoard(self.task)
        self.assertEqual(board._count(frame), 9)
        stock = {}
        self.assertEqual(
            list(board._orders(frame, board_row(frame), stock)),
            [Order(1200007, 35), Order(1200016, 21), Order(1200025, 28)],
        )
        self.assertEqual(stock, {1200007: 0, 1200016: 3, 1200025: 4})

    def test_real_inventory_quantity_ocr_and_default_switches(self):
        self.assertEqual(self.task.default_config, {"提交普通订单": False, "使用元素石炉转换": False})
        bag = HomeInventory(self.task)
        frame = fixture_frame("inventory.jpg", 167, 160)
        self.task.loop = Mock(return_value=[None])
        stock = Counter()
        bag._read_tab(33, frame, {300000, 300001, 303004}, stock)
        self.assertEqual(stock, {300000: 121969, 300001: 20489, 303004: 10392})
