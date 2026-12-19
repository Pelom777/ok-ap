import json
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, patch

import cv2
import polib
from ok import og
from ok.core.start_controller import StartController
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.dialogs import Dialog
from ok.ui.qt.kit.inputs import NumberBox
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.kit.table import Table
from ok.ui.qt.tasks.tasks_page import task_status, visible_tasks
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QRect, Qt
from PySide6.QtGui import QFocusEvent, QKeyEvent, QPixmap
from PySide6.QtWidgets import QApplication, QCheckBox, QLineEdit, QListView, QMenu

from src.config import config
from src.data.home_forging import (
    EQUIPMENT_OPTION_GROUPS,
    EQUIPMENT_OPTION_LABELS,
    EQUIPMENT_RARITIES,
    EQUIPMENT_SLOTS,
    EQUIPMENT_TARGETS,
    EQUIPMENT_TARGETS_BY_ID,
    FORGING_OPTION_GROUPS,
    FORGING_OPTION_LABELS,
    UNSET_EQUIPMENT_GROUPS,
    EquipmentTarget,
)
from src.data.home_orders import (
    BACKPACK_ITEMS,
    FOOD_PRIORITIES,
    ITEM_BAG_CATEGORIES,
    ITEM_RARITIES,
    ITEM_RECIPES,
    TERMINAL_BUILDINGS,
    TERMINAL_RECIPES,
    output_ids,
)
from src.gui.home_item_grid import (
    KEY,
    SearchableChoiceBox,
    backpack_item_name,
    format_graded_name,
    icon_path,
    icon_store,
    item_icon,
    matches_item,
)
from src.gui.home_terminal_tab import HomeTerminalTab
from src.home.forge import ForgeRunner, ForgeRunResult, ForgeStatus
from src.home.orders.board import BoardScan
from src.home.planner import PARTICLES, Batch, Order, plan_items
from src.home.production import BatchUnconfirmed
from src.home.reading import HomeReadError
from src.home.scheduler import TerminalRunner
from src.home.terminal import (
    MAX_EQUIP_QUANTITY,
    EquipRequest,
    Rule,
    TerminalState,
    TerminalStore,
    terminal_store,
)
from src.home.workshop import Running, Workshop
from src.image.home_recipes import product_grade
from src.patches.cascade_dropdown_patch import GroupedDropDownEditor
from src.super_queue.model import Member, Plan
from src.super_queue.scheduler import Scheduler, State
from src.tasks.onetime.home_inventory_task import HomeInventoryTask, HomeProductionTask
from src.tasks.onetime.home_order_task import HomeOrderTask
from src.tasks.queue_members import MemberSession

WOOD, BOARD, CARVING = 300000, 350000, 1200001
STONE, BRICK = 301000, 351000
MEATBALLS = 9004201
HIGH, LOW = (
    next(k for k, v in FOOD_PRIORITIES.items() if v == mode and MEATBALLS in output_ids(k)) for mode in ("high", "low")
)
SWORD, CLOUD_RING, GOLD_BLADE = 50016, 50045, 50144


class TerminalPlanningTests(unittest.TestCase):
    def test_only_graded_recipes_offer_two_priorities_without_creating_stacks(self):
        recipes = {r.recipe_id for r in ITEM_RECIPES.values() if len(r.products) > 1}
        self.assertEqual(len(FOOD_PRIORITIES), 2 * len(recipes))
        self.assertEqual(set(FOOD_PRIORITIES).intersection(BACKPACK_ITEMS), set())
        for mode in ("high", "low"):
            self.assertEqual({TERMINAL_RECIPES[k].recipe_id for k, v in FOOD_PRIORITIES.items() if v == mode}, recipes)
        for key in FOOD_PRIORITIES:
            self.assertTrue(all(ITEM_RECIPES[k] is TERMINAL_RECIPES[key] for k in output_ids(key)))

    def test_exact_weighted_average_prefers_matching_stacks_then_splits(self):
        same = {1400504: 2, 1400404: 4, 1400304: 2, 400604: 2}
        mixed = {1400505: 2, 1400403: 4, 1400304: 2, 400605: 2}
        stock = Counter(same) + Counter(mixed)
        self.assertEqual(plan_items([Order(9001404, 1)], stock).used, same)
        plan = plan_items([Order(9001404, 2)], stock)
        self.assertEqual(plan.jobs, [Batch(9001404, 1, tuple(row.items())) for row in (same, mixed)])
        self.assertEqual(plan.used, stock)
        self.assertFalse(plan.missing)
        # The panel shows three stars for 3.6, with a chance to promote.
        self.assertTrue(plan_items([Order(9001403, 1)], {1400502: 2, 1400404: 4, 1400305: 2, 400603: 2}).missing)

    def test_ungraded_sides_are_required_but_excluded_from_the_average(self):
        stock = {1400603: 4, 1400104: 6, 1400205: 4, 308000: 1}
        self.assertEqual(plan_items([Order(9002604, 1)], stock).used, stock)
        stock.pop(308000)
        self.assertEqual(plan_items([Order(9002604, 1)], stock).missing, {308000: 1})

    def test_two_complementary_mixtures_can_replace_a_stranded_same_grade_batch(self):
        stock = {400201: 1, 400202: 1, 400501: 1, 400502: 1, 400702: 1, 400703: 2}
        plan = plan_items([Order(9004202, 2)], stock)
        self.assertFalse(plan.missing)
        self.assertEqual(plan.used, Counter(stock) - Counter({400702: 1}))
        self.assertEqual(plan.production, {9004202: 2})

    def test_tight_four_slot_inventory_uses_all_twenty_exact_servings(self):
        # Each row is the count of full servings available per grade.
        stock = {}
        for base, cost, counts in (
            (1400500, 2, (3, 5, 5, 2, 5)),
            (1400400, 4, (1, 4, 10, 5, 0)),
            (1400300, 2, (3, 5, 9, 3, 0)),
            (400600, 2, (3, 3, 2, 6, 6)),
        ):
            stock.update({base + i: cost * n for i, n in enumerate(counts, 1) if n})
        plan = plan_items([Order(9001403, 20)], stock)
        self.assertFalse(plan.missing)
        self.assertEqual(plan.used, stock)
        self.assertEqual(plan.production, {9001403: 20})
        for batch in plan.jobs:
            self.assertEqual(sum(BACKPACK_ITEMS[k].grade * cost for k, cost in batch.inputs), 3 * 10)

    def test_game_priority_uses_ready_flour_before_requesting_more_from_the_mill(self):
        bread = next(k for k, v in FOOD_PRIORITIES.items() if v == "high" and 9000101 in output_ids(k))
        plan = plan_items([Order(bread, 2)], {1400105: 6, 1400102: 6, 400105: 18})
        self.assertEqual(plan.used, {1400105: 6, 1400102: 6})
        self.assertEqual(plan.production, {bread: 2})
        self.assertEqual(plan_items([Order(bread, 1)], {400103: 18}).production, {1400103: 6, bread: 1})

    def test_mixed_recipe_can_mill_and_must_reserve_raw_ingredients_once(self):
        stock = {400701: 6, 400204: 4}
        self.assertEqual(plan_items([Order(9001703, 1)], stock).production, {1400301: 2, 9001703: 1})
        self.assertFalse(plan_items([Order(9001703, 1)], stock).missing)
        stock = {400701: 6, 306000: 2, 360005: 1}
        self.assertEqual(plan_items([Order(9005801, 1)], stock).missing, {400701: 2})
        stock[400701] = 8
        self.assertFalse(plan_items([Order(9005801, 1)], stock).missing)

    def test_priority_consumes_ready_stacks_in_game_order(self):
        low = {400201: 1, 400501: 1, 400701: 1}
        high = {400205: 1, 400503: 1, 400704: 1}
        stock = low | high
        for key, first, second in [(HIGH, high, low), (LOW, low, high)]:
            plan = plan_items([Order(key, 2)], stock)
            self.assertEqual(plan.jobs, [Batch(key, 1, tuple(s.items())) for s in (first, second)])
            self.assertFalse(plan.missing)
            self.assertEqual(plan.used, stock)
        self.assertEqual(plan_items([Order(LOW, 1), Order(MEATBALLS, 1)], stock).jobs[-1].inputs, tuple(high.items()))
        state = TerminalState()
        state.snapshot(stock)
        for key in (LOW, CARVING, MEATBALLS):
            state.request(key, 1)
        self.assertEqual(state.schedule().production, {MEATBALLS: 1, LOW: 1})

    def test_mixed_grades_are_credited_only_once_to_the_active_priority(self):
        state = TerminalState()
        state.snapshot({MEATBALLS: 7})
        state.request(MEATBALLS, 1)
        state.request(HIGH, 3)
        state.request(LOW, 1)
        state.running[HIGH] = 3
        state.snapshot({MEATBALLS: 8, 9004204: 2})
        self.assertEqual([r.item for r in state.pending], [MEATBALLS, LOW])
        self.assertFalse(state.running)
        self.assertEqual(state.delta, {MEATBALLS: 1, 9004204: 2})
        state.snapshot({MEATBALLS: 9, 9004204: 3})
        self.assertEqual([r.item for r in state.pending], [LOW])
        state.uncertain[LOW] = 1
        state.snapshot({MEATBALLS: 9, 9004204: 4})
        self.assertFalse(state.pending or state.uncertain)

    def test_priority_threshold_uses_all_grades_but_resume_requires_exact_total(self):
        state = TerminalState()
        state.rules[HIGH] = Rule(5, 2)
        state.snapshot({MEATBALLS: 2, 9004205: 3})
        state.replenish(set())
        self.assertFalse(state.pending)
        state.snapshot({MEATBALLS: 1, 9004205: 3})
        state.replenish(set())
        self.assertEqual(state.pending[0].item, HIGH)
        state.running[HIGH] = 2
        state.snapshot({MEATBALLS: 2, 9004205: 5}, verified_only=True)
        self.assertEqual(state.running, {HIGH: 2})
        state.snapshot({MEATBALLS: 3, 9004205: 6}, verified_only=True)
        self.assertFalse(state.running or state.pending)

    def test_all_backpack_outputs_are_selectable_including_variants(self):
        self.assertEqual(len(ITEM_RECIPES), 324)
        for key, recipe in ITEM_RECIPES.items():
            with self.subTest(key=key):
                self.assertIn(key, BACKPACK_ITEMS)
                product = next(p for p in recipe.products if p.item.item_id == key)
                self.assertEqual(product.count, 1)
                plan = plan_items([Order(key, 3)], {})
                self.assertEqual(plan.production[key], 3)
                self.assertTrue(plan.missing)

    def test_exact_grade_does_not_spend_other_stacks(self):
        plan = plan_items([Order(9000102, 1)], {1400101: 100, 1400102: 4, 400102: 6})
        self.assertEqual(plan.used, {1400102: 4, 400102: 6})
        self.assertEqual(plan.production, {9000102: 1, 1400102: 2})
        self.assertFalse(plan.missing)
        frame = cv2.imread("ok_templates/home_recipes_cooking_shop_all_recipes_2_retake.png")
        assert frame is not None
        self.assertEqual(product_grade(frame), 1)
        self.assertEqual(product_grade(cv2.resize(frame, (1280, 720))), 1)

    def test_preview_is_extra_and_reserves_shared_materials(self):
        state = TerminalState()
        state.snapshot({CARVING: 50, BOARD: 3, WOOD: 6})
        self.assertEqual(state.preview(CARVING, 1).production, {CARVING: 1, BOARD: 2})
        self.assertEqual(state.preview(CARVING, 1).used, {WOOD: 6, BOARD: 3})
        self.assertFalse(state.requests)
        state.request(CARVING, 1)
        self.assertEqual(state.preview(BOARD, 1).missing, {WOOD: 3})
        self.assertEqual(state.stock, {CARVING: 50, BOARD: 3, WOOD: 6})

    def test_consume_each_gain_once_and_keep_negative_changes(self):
        state = TerminalState()
        state.snapshot({BOARD: 10, WOOD: 42})
        self.assertFalse(state.delta)
        state.request(BOARD, 3)
        state.request(BOARD, 4)
        state.running[BOARD] = 5
        state.snapshot({BOARD: 14})
        self.assertEqual(state.delta, {BOARD: 4, WOOD: -42})
        self.assertEqual(state.running, {BOARD: 1})
        self.assertEqual([(r.quantity, r.done) for r in state.requests], [(4, 1)])
        state.snapshot({BOARD: 11})
        self.assertEqual(state.delta, {BOARD: -3})
        self.assertEqual(state.running, {BOARD: 1})
        self.assertEqual([(r.quantity, r.done) for r in state.requests], [(4, 1)])
        state.snapshot({BOARD: 14})
        self.assertFalse(state.requests)
        self.assertFalse(state.running)

    def test_rules_use_strict_threshold_and_fixed_quantity_once_per_operation(self):
        state = TerminalState()
        state.rules = {BOARD: Rule(5, 2), BRICK: Rule(1, 3, False)}
        issued = set()
        state.replenish(issued)
        self.assertFalse(state.requests)
        state.snapshot({BOARD: 5})
        state.replenish(issued)
        self.assertFalse(state.requests)
        state.snapshot({BOARD: 1})
        state.replenish(issued)
        state.replenish(set())
        self.assertEqual([(r.item, r.quantity, r.source) for r in state.pending], [(BOARD, 2, "rule")])
        state.snapshot({BOARD: 3})
        state.replenish(issued)
        self.assertFalse(state.pending)
        state.replenish(set())
        self.assertEqual(len(state.pending), 1)

    def test_existing_requests_cover_order_deficit_and_keep_delivery_stock(self):
        state = TerminalState()
        state.snapshot({BOARD: 1, WOOD: 30})
        state.request(BOARD, 2)
        state.order({BOARD: 4}, kiln=False)
        self.assertEqual([(r.source, r.quantity) for r in state.pending], [("manual", 2), ("board", 1)])
        state.request(CARVING, 1)
        self.assertEqual(state.schedule().production, {BOARD: 8, CARVING: 1})
        state.snapshot({BOARD: 9, WOOD: 6})
        self.assertEqual(state.schedule().used, {BOARD: 5})
        self.assertEqual(state.stock[BOARD], 9)

    def test_board_recompute_preserves_only_current_deficit_and_other_owners(self):
        state = TerminalState()
        state.snapshot({BRICK: 3})
        state.request(BRICK, 2)
        state.request(BRICK, 1, "rule")
        state.queue_order("member", BRICK, 2)
        state.order({BRICK: 12}, kiln=True)
        self.assertEqual(state.pending[-1].remaining, 4)
        state.snapshot({BRICK: 4})
        state.order({BRICK: 9}, kiln=False)
        self.assertEqual(
            [(r.source, r.remaining) for r in state.pending], [("manual", 1), ("rule", 1), ("queue", 2), ("board", 1)]
        )
        self.assertFalse(state.pending[-1].kiln)
        state.order({}, kiln=False)
        self.assertEqual([r.source for r in state.pending], ["manual", "rule", "queue"])
        self.assertEqual(state.pending[-1].owner, "member")

    def test_cancel_clears_requests_and_reservations_preserving_rules(self):
        state = TerminalState()
        state.snapshot({})
        state.request(BOARD, 1)
        state.snapshot({BOARD: 1})
        state.rules[BRICK] = Rule(3, 5)
        state.order({BRICK: 3}, kiln=False)
        state.uncertain[BRICK] = 1
        state.running[BRICK] = 2
        state.cancel_pending()
        self.assertFalse(state.requests or state.uncertain or state.running or state.delivery)
        self.assertEqual(state.rules[BRICK].quantity, 5)
        self.assertTrue(state.stale)

    def test_chinese_only_phonetic_mixed_and_substring_search(self):
        for query in ("软木", "ruanmuban", "RMB", "ru木b", "rmuban", "mu b", "软m板"):
            self.assertTrue(matches_item("软木板", query, chinese=True), query)
        self.assertTrue(matches_item("軟木板", "rmb", chinese=True))
        self.assertTrue(matches_item("重建", "chongj", chinese=True))
        self.assertFalse(matches_item("软木板", "rmb", chinese=False))
        self.assertTrue(matches_item("Golden Wheat", "WHE", chinese=False))
        self.assertFalse(matches_item("软木板", "rmz", chinese=True))

    def test_equipment_requests_preserve_progress_decouple_snapshots_and_guard_rebind(self):
        state = TerminalState()
        state.equip_stock[CLOUD_RING] = 15
        state.request_equipment(CLOUD_RING, 2)
        self.assertEqual(len(state.equip_requests), 1)
        req = state.equip_requests[0]
        self.assertEqual(
            (req.item, req.quantity, req.done, req.baseline, req.current, req.checked),
            (CLOUD_RING, 2, 0, None, 15, True),
        )
        self.assertEqual(req.remaining, 2)

        # Regular backpack snapshot never clears or overwrites equip_stock / equip_requests
        state.snapshot({BOARD: 3})
        self.assertEqual(state.equip_stock[CLOUD_RING], 15)
        self.assertEqual(len(state.equip_requests), 1)

        # Updating quantity > done preserves baseline & done; quantity <= done starts a fresh +N cycle
        req.baseline = 15
        req.done = 1
        req.in_flight = 2
        req.status = "原材料不足"
        state.request_equipment(CLOUD_RING, 4)
        self.assertEqual((req.quantity, req.done, req.baseline, req.in_flight, req.status), (4, 1, 15, 0, ""))
        state.request_equipment(CLOUD_RING, 1)
        self.assertEqual((req.quantity, req.done, req.baseline), (1, 0, None))

        # Pending equipment requests block account rebind
        with self.assertRaisesRegex(ValueError, "Unsettled home requests"):
            state.rebind("account_b")

        # Cancel clears equip_requests while keeping observed equip_stock; rebind clears equip_stock
        state.cancel_pending()
        self.assertEqual(state.equip_requests, [])
        self.assertEqual(state.equip_stock, {CLOUD_RING: 15})
        state.rebind("account_b")
        self.assertEqual(state.equip_stock, {})
        self.assertEqual(state.account, "account_b")

    def test_particle_stock_counts_in_max_craftable_and_preview(self):
        state = TerminalState()
        # 303004 (镜铁矿) needs 3 x 303001 (闪锡矿) + 1 arbitrary elemental particle.
        state.snapshot({303001: 30, 700: 3, 701: 2})
        self.assertEqual(state.max_craftable(303004), 5)
        self.assertFalse(state.preview(303004, 5).missing)
        self.assertEqual(state.preview(303004, 6).missing, {PARTICLES: 1})

        # Existing pending kiln request consumes both ore and particle budget.
        state.request(303004, 2)
        self.assertEqual(state.max_craftable(303004), 3)

        # Multi-step kiln chain: 353005 (空铁锭) from 81 风铜矿 + 1 木炭 needs 39 particles with kiln=True.
        chain = TerminalState()
        chain.snapshot({303000: 81, 350006: 1, 700: 20, 705: 19})
        self.assertEqual(chain.max_craftable(353005, kiln=False), 0)
        self.assertEqual(chain.max_craftable(353005, kiln=True), 1)
        chain.snapshot({303000: 81, 350006: 1, 700: 20, 705: 18})
        self.assertEqual(chain.max_craftable(353005, kiln=True), 0)
        chain.snapshot({303000: 81, 350006: 1})
        self.assertEqual(chain.max_craftable(353005, kiln=True), 0)

    def test_max_forgeable_uses_highest_drop_rate_recipe_recursive_inputs_and_element_particles(self):
        # 50016 (历战勇士之剑): highest-drop-rate candidate is azure_thunder_guard_1:
        # 3 黄玉 (353007), 5 粗糙皮革 (313001), 10 青铜锭 (353016), 50 雷元素微粒 (705).
        # 2nd candidate uses 月麻布 (313013) instead of 粗糙皮革, so having only 月麻布 gives 0.
        state = TerminalState()
        state.snapshot({353007: 30, 313013: 50, 353016: 100, 705: 500})
        self.assertEqual(state.max_forgeable(SWORD), 0)

        # Wrong element particle (702 火 instead of 705 雷) gives 0.
        state.snapshot({353007: 30, 313001: 50, 353016: 100, 702: 500})
        self.assertEqual(state.max_forgeable(SWORD), 0)

        # Delivery reservation and pending item requests reduce forgeable stock.
        state.snapshot({353007: 30, 313001: 50, 353016: 35, 705: 500})
        self.assertEqual(state.max_forgeable(SWORD), 3)
        state.order({353016: 15}, kiln=False)
        self.assertEqual(state.max_forgeable(SWORD), 2)

        # 50137 (云啸风吟): top candidate gale_guard_4:
        # 5 云棉布 (313011 <- 3 云棉 305902), 400 风元素微粒 (703),
        # gems: 24 黄玉 (353007) / 12 蓝晶 (353012) / 12 白银 (303018),
        # ingots: 20 镜铁锭 (353002 <- 3 镜铁矿 303004 + 1 木炭 350006) / 10 空铁锭 (353005 <- 3 空铁矿 303007 + 1 木炭 350006).
        wind = TerminalState()
        wind.snapshot(
            {
                305902: 75,  # crafts 25 云棉布 -> 5 crafts
                703: 2000,  # 5 crafts
                353007: 48,  # 2 crafts
                353012: 24,  # 2 crafts
                303018: 12,  # 1 craft -> total 5 gem crafts
                353002: 40,  # 2 in-stock 镜铁锭 crafts
                353005: 10,  # 1 in-stock 空铁锭 craft
                303007: 60,  # + 20 空铁锭 = 2 crafts (needs 20 木炭)
                303004: 60,  # + 20 镜铁锭 = 1 craft (needs 20 木炭)
                350006: 20,  # shared 木炭 -> optimal allocates to 空铁锭 (+2) => 5 total
            }
        )
        self.assertEqual(wind.max_forgeable(50137), 5)

        # Partial in-stock ingot remainder (15 镜铁锭 needs only 5 more = 5 木炭).
        partial = TerminalState()
        partial.snapshot({313011: 5, 703: 400, 353007: 24, 353002: 15, 303004: 15, 303007: 30, 350006: 5})
        self.assertEqual(partial.max_forgeable(50137), 1)

        # preview_equipment aligns with max_forgeable: 0 missing at max, exact shortages above max.
        exact = wind.preview_equipment(50137, 5)
        self.assertEqual(exact.targets, Counter({50137: 5}))
        self.assertFalse(exact.missing)
        self.assertEqual(exact.used[703], 2000)
        self.assertEqual(exact.production[313011], 25)
        self.assertEqual(exact.production[353005], 20)
        over = wind.preview_equipment(50137, 6)
        self.assertEqual(over.missing[703], 400)
        self.assertGreater(over.missing[305902], 0)
        self.assertGreater(over.missing[353007], 0)


class StoreTests(unittest.TestCase):
    def test_store_persists_elemental_particle_stock_and_delta(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 6, 700: 100, 705: 250})
        loaded = self.store.read()
        self.assertEqual(loaded.stock[700], 100)
        self.assertEqual(loaded.stock[705], 250)
        with self.store.edit() as state:
            state.snapshot({WOOD: 6, 700: 140, 705: 200})
        self.assertEqual(self.store.read().delta, Counter({700: 40, 705: -50}))

    def test_priority_is_a_request_only_never_inventory_or_a_board_item(self):
        with self.store.edit() as state:
            state.snapshot({MEATBALLS: 4})
            state.rules[LOW] = Rule(8, 1)
            state.issued = [LOW]
            state.request(LOW, 1)
            state.uncertain[LOW] = 1
        self.assertEqual(self.store.read(), state)
        with self.assertRaises(ValueError):
            state.snapshot({HIGH: 1})
        with self.assertRaises(ValueError):
            state.request(HIGH, 1, "board")
        data = json.loads(self.store.path.read_text(encoding="utf-8"))
        for key in ("stock", "delta", "delivery"):
            self.store.path.write_text(json.dumps(data | {key: {HIGH: 1}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.store.read()

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = TerminalStore(Path(folder.name) / "home/terminal.json")

    def test_legacy_completed_requests_disappear_without_changing_partial_progress(self):
        with self.store.edit() as state:
            state.snapshot({BOARD: 8})
            state.rules[BOARD] = Rule(5, 2)
            state.request(BOARD, 4)
            state.snapshot({BOARD: 9})
        data = json.loads(self.store.path.read_text(encoding="utf8"))
        data["requests"].insert(0, {"item": BRICK, "quantity": 2, "source": "rule", "done": 2})
        self.store.path.write_text(json.dumps(data), encoding="utf8")
        self.assertEqual(self.store.read(), state)
        with self.store.edit() as update:
            update.snapshot({BOARD: 12})
        saved = json.loads(self.store.path.read_text(encoding="utf8"))
        self.assertEqual(saved["requests"], [])
        self.assertEqual(self.store.read().rules, state.rules)

    def test_legacy_delivery_count_is_not_permission_to_click_an_unknown_card(self):
        with self.store.edit() as state:
            state.order({BRICK: 70}, kiln=False, followup=[Order(BRICK, 70)])
        data = json.loads(self.store.path.read_text(encoding="utf8"))
        data.pop("delivery_orders")
        self.store.path.write_text(json.dumps(data), encoding="utf8")
        self.assertEqual(self.store.read().deliver_after, 0)
        self.assertEqual(self.store.read().delivery, {BRICK: 70})
        data["delivery_orders"] = [{"item": BRICK, "quantity": 71}]
        self.store.path.write_text(json.dumps(data), encoding="utf8")
        with self.assertRaises(ValueError):
            self.store.read()

    def test_atomic_roundtrip_and_failed_edit(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 26})
            state.snapshot({WOOD: 20})
            state.rules[BOARD] = Rule(15, 10)
            state.request(BOARD, 3)
            state.uncertain[BOARD] = 3
        self.assertEqual(TerminalStore(self.store.path).read(), state)
        with self.assertRaises(ValueError), self.store.edit() as update:
            update.snapshot({WOOD: -1})
        self.assertEqual(self.store.read(), state)
        self.store.path.write_text("broken", encoding="utf8")
        with self.assertRaises(ValueError), self.store.edit():
            self.fail("Corrupt state must not be overwritten")
        self.assertEqual(self.store.path.read_text(encoding="utf8"), "broken")

    def test_reject_invalid_persisted_inputs_before_triggering_production(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 21})
            state.rules[BOARD] = Rule(5, 4)
        valid = json.loads(self.store.path.read_text(encoding="utf8"))
        for invalid in (
            {"delta": {BOARD: "5"}},
            {"rules": {BOARD: {"threshold": 5, "quantity": 4, "enabled": "false"}}},
            {"updated": -1},
            {"equip_stock": {str(BOARD): 1}},
            {"equip_stock": {str(CLOUD_RING): -1}},
            {"equip_requests": [{"item": CLOUD_RING, "quantity": 0}]},
            {"equip_requests": [{"item": CLOUD_RING, "quantity": MAX_EQUIP_QUANTITY + 1}]},
            {"equip_requests": [{"item": CLOUD_RING, "quantity": 2, "done": 3}]},
            {"equip_requests": [{"item": CLOUD_RING, "quantity": 2, "baseline": -1}]},
            {"equip_requests": [{"item": CLOUD_RING, "quantity": 2, "in_flight": 5}]},
            {
                "equip_requests": [
                    {"item": CLOUD_RING, "quantity": 1},
                    {"item": CLOUD_RING, "quantity": 2},
                ]
            },
        ):
            with self.subTest(invalid=invalid):
                self.store.path.write_text(json.dumps(valid | invalid), encoding="utf8")
                with self.assertRaises(ValueError):
                    self.store.read()

    def test_equipment_roundtrip_and_legacy_file_compatibility(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 10})
            state.equip_stock[SWORD] = 3
            state.request_equipment(CLOUD_RING, 2)
            state.equip_requests[0].baseline = 15
            state.equip_requests[0].done = 1
            state.equip_requests[0].current = 16
            state.equip_requests[0].checked = True
            state.equip_requests[0].recipe = "blazing_flame_guard_3"
        loaded = self.store.read()
        self.assertEqual(loaded.equip_stock, {SWORD: 3})
        self.assertEqual(len(loaded.equip_requests), 1)
        self.assertEqual(loaded.equip_requests[0].baseline, 15)
        self.assertEqual(loaded.equip_requests[0].done, 1)
        self.assertEqual(loaded.equip_requests[0].remaining, 1)

        # Legacy v2 file without equip_stock / equip_requests keys loads cleanly
        raw = json.loads(self.store.path.read_text(encoding="utf8"))
        raw.pop("equip_stock")
        raw.pop("equip_requests")
        self.store.path.write_text(json.dumps(raw), encoding="utf8")
        legacy = self.store.read()
        self.assertEqual(legacy.equip_stock, {})
        self.assertEqual(legacy.equip_requests, [])


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = TerminalStore(Path(temp.name) / "state.json")
        self.task = Mock(config={}, tr=str)
        self.task.loop.side_effect = lambda *a, **k: range(100)
        self.task.active_time.return_value = 1.0
        self.runner = TerminalRunner(self.task, self.store)
        self.claim = self.enterContext(patch("src.home.scheduler.claim_home"))
        self.scan = self.enterContext(patch("src.home.scheduler.HomeInventory")).return_value.scan
        self.worker = Mock()
        self.worker.remaining.return_value = 0
        self.worker.enqueue.side_effect = self._enqueue
        self.runner._open = Mock(return_value=self.worker)
        self.nav = Mock(MAX_SCROLLS=1)
        self.nav.cards.return_value = {(1, 0): Mock()}
        self.runner.nav = self.nav
        self.started = []

    def _enqueue(self, job, before_start):
        job = replace(job, quantity=min(3, job.quantity))
        before_start(job.quantity)
        self.started.append((job.item, job.quantity))
        return Running(job, 0, 0.0)

    def test_dependent_waves_merge_parallel_outputs_and_capped_batches(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 15, STONE: 6})
            state.request(CARVING, 1)
            state.request(BRICK, 2)
        self.scan.side_effect = [Counter({BOARD: 5, BRICK: 2}), Counter({CARVING: 1, BRICK: 2})]
        self.worker.remaining.side_effect = [1, 0, 0, 0, 0]
        self.runner.run()
        self.assertCountEqual(self.started[:3], [(BOARD, 3), (BOARD, 2), (BRICK, 2)])
        self.assertEqual(self.started[3:], [(CARVING, 1)])
        self.assertEqual(self.claim.call_count, 2)
        self.assertEqual(self.scan.call_args_list, [call(), call()])
        result = self.store.read()
        self.assertFalse(result.pending)
        self.assertFalse(result.running)
        self.assertEqual(result.delta, {BOARD: -5, CARVING: 1})

    def test_replan_native_selection_after_fixed_batch_and_each_grade_change(self):
        with self.store.edit() as state:
            state.snapshot({400201: 2, 400501: 2, 400701: 2, 400205: 2, 400503: 2, 400704: 2})
            state.request(HIGH, 3)
            state.request(MEATBALLS, 1)
        self.scan.side_effect = [
            {400201: 1, 400501: 1, 400701: 1, 400205: 2, 400503: 2, 400704: 2, MEATBALLS: 1},
            {400201: 1, 400501: 1, 400701: 1, MEATBALLS: 1, 9004204: 2},
            {MEATBALLS: 2, 9004204: 2},
        ]
        self.runner.run()
        self.assertEqual(self.started, [(MEATBALLS, 1), (HIGH, 2), (HIGH, 1)])
        self.assertEqual(self.scan.call_count, 3)
        self.assertFalse(self.store.read().pending)

    def test_manual_refresh_collects_before_one_scan_and_applies_rules(self):
        with self.store.edit() as state:
            state.snapshot({BOARD: 51})
            state.rules[BOARD] = Rule(50, 1)
        events = []
        self.claim.side_effect = lambda task: events.append("claim")

        def scan():
            events.append("scan")
            return Counter({WOOD: 3}) if len(events) == 2 else Counter({BOARD: 1})

        self.scan.side_effect = scan
        task = HomeInventoryTask(Mock(), Mock(tr=str))
        with patch("src.tasks.onetime.home_inventory_task.TerminalRunner", return_value=self.runner) as runner:
            task.run()
        runner.assert_called_once_with(task)
        self.assertEqual(events, ["claim", "scan"])
        self.assertFalse(self.started)
        self.assertEqual(self.store.read().pending[0].item, BOARD)
        self.assertEqual(self.store.read().rules[BOARD], Rule(50, 1))

    def test_unconfirmed_click_survives_restart_and_never_fakes_credit(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 9})
            state.request(BOARD, 3)

        def fail(job, before_start):
            before_start(job.quantity)
            raise BatchUnconfirmed()

        self.worker.enqueue.side_effect = fail
        with self.assertRaises(BatchUnconfirmed):
            self.runner.run()
        state = self.store.read()
        self.assertEqual(state.stock, {WOOD: 9})
        self.assertEqual(state.uncertain, {BOARD: 3})
        self.scan.return_value = Counter({WOOD: 9})
        with self.assertRaises(HomeReadError):
            self.runner.run(refresh=True)
        self.worker.enqueue.assert_called_once()
        self.scan.return_value = Counter({BOARD: 3})
        self.runner.run(refresh=True)
        self.assertFalse(self.store.read().pending)
        self.worker.enqueue.assert_called_once()

    def test_ready_slot_without_positive_delta_stays_uncredited(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 9})
            state.request(BOARD, 3)
        self.scan.return_value = Counter({WOOD: 9})
        with self.assertRaises(HomeReadError):
            self.runner.run()
        self.assertEqual(self.store.read().running, {BOARD: 3})
        self.assertEqual(self.store.read().requests[0].done, 0)
        self.worker.enqueue.assert_called_once()

    def test_failed_scan_preserves_last_good_counts(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 18})
        self.scan.side_effect = HomeReadError()
        with self.assertRaises(HomeReadError):
            self.runner.run(refresh=True)
        self.assertEqual(self.store.read().stock, {WOOD: 18})
        self.assertTrue(self.store.read().stale)

    def test_order_issues_only_required_amount_and_shares_baseline(self):
        board = Mock()
        board.scan.side_effect = [BoardScan([Order(BRICK, 70)], 0), BoardScan([], 1)]
        self.scan.side_effect = [Counter({BRICK: 69, STONE: 3}), Counter({BRICK: 70})]
        with (
            patch("src.tasks.onetime.home_order_task.claim_home") as initial,
            patch("src.tasks.onetime.home_order_task.OrderBoard", return_value=board),
            patch("src.tasks.onetime.home_order_task.terminal_store", self.store),
            patch("src.tasks.onetime.home_order_task.TerminalRunner", return_value=self.runner),
        ):
            HomeOrderTask.run(self.task)
        initial.assert_called_once_with(self.task)
        self.claim.assert_not_called()
        self.assertEqual(self.scan.call_count, 1)
        self.assertFalse(self.started)
        self.assertEqual(self.store.read().pending[0].quantity, 1)
        board.scan.assert_called_once_with(ordinary=False, on_submit=ANY)
        self.assertFalse(self.store.read().stale)
        self.assertEqual(self.store.read().delivery, {BRICK: 70})

    def test_empty_board_replaces_previous_production_request_before_start(self):
        self.scan.return_value = Counter({BRICK: 69, STONE: 3})
        self.runner.fulfil_orders([Order(BRICK, 70)], kiln=False, followup=True)
        self.assertEqual(self.store.read().pending[0].remaining, 1)
        self.runner.fulfil_orders([], kiln=False, followup=True)
        self.runner.run()
        self.assertFalse(self.store.read().unsettled)
        self.assertFalse(self.started)

    def test_followup_reserves_full_accepted_cards_including_existing_stock(self):
        self.scan.return_value = Counter({BRICK: 69, STONE: 3})
        accepted = Order(BRICK, 70)
        self.runner.fulfil_orders([accepted, Order(BRICK, 900)], kiln=False, followup=True)
        state = self.store.read()
        self.assertEqual(state.delivery_orders, [accepted])
        self.assertEqual(state.deliver_after, 1)
        self.assertEqual(state.delivery, {BRICK: 70})
        self.assertEqual(state.pending[0].quantity, 1)

    def test_reopen_confirmed_wave_does_not_reissue(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 3})
            state.request(BOARD, 1)
        visit = self.runner.advance(threshold=0)
        self.assertGreater(visit.check_at, 0)
        self.assertEqual(len(self.store.read().slots), 1)
        self.worker.remaining.return_value = 1
        again = self.runner.advance(should_yield=lambda: False)
        self.assertGreater(again.check_at, 0)
        self.worker.remaining.return_value = 0
        self.scan.return_value = Counter({BOARD: 1})
        self.runner.advance(should_yield=lambda: False)
        self.assertFalse(self.store.read().pending)
        self.assertFalse(self.store.read().slots)
        self.assertEqual(self.started, [(BOARD, 1)])

    def test_ambiguous_delta_after_a_deferred_visit_needs_review(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 3})
            state.request(BOARD, 1)
        self.runner.advance(threshold=0)
        self.scan.return_value = Counter({BOARD: 2})
        with self.assertRaises(HomeReadError):
            self.runner.advance(should_yield=lambda: False)
        state = self.store.read()
        self.assertTrue(state.running)
        self.assertFalse(state.slots)
        self.assertEqual(len(state.pending), 1)
        self.assertEqual(self.started, [(BOARD, 1)])

    def test_revisit_identifies_the_second_workbench_without_reissuing(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 3})
            state.request(BOARD, 1)
        self.runner.advance(threshold=0)
        first, second = Mock(), Mock()
        self.nav.cards.return_value = {(0, 0): first, (1, 1): second}
        self.worker.matches_slots.side_effect = [False, True]
        self.scan.return_value = Counter({BOARD: 1})
        del self.runner._open
        with patch("src.home.scheduler.Workshop", return_value=self.worker):
            self.runner.advance()
        self.assertEqual([c.args[1] for c in self.nav.open.call_args_list], [first, second, second])
        self.assertFalse(self.store.read().pending)
        self.assertEqual(self.started, [(BOARD, 1)])

    def test_ambiguous_workbenches_do_not_collect_or_clear_the_receipt(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 3})
            state.request(BOARD, 1)
        self.runner.advance(threshold=0)
        before = self.store.read()
        self.nav.cards.return_value = {(0, 0): Mock(), (1, 1): Mock()}
        for match in (True, False):
            self.worker.matches_slots.return_value = match
            with self.subTest(match=match), self.assertRaises(HomeReadError):
                self.runner.advance()
            self.assertEqual(self.store.read(), before)
        self.claim.assert_not_called()
        self.scan.assert_not_called()
        self.assertEqual(self.started, [(BOARD, 1)])

    def test_slot_match_requires_same_product_and_quantity_in_every_slot(self):
        panel = Mock()
        worker = Workshop(panel)
        rows = [Running(Batch(BOARD, 2, ()), 0, 0), Running(Batch(CARVING, 1, ()), 1, 0)]
        frame = object()
        panel.read_queue.return_value = frame, 3
        self.assertFalse(worker.matches_slots(rows))
        panel.slot_quantity.assert_not_called()
        panel.read_queue.return_value = frame, 2
        panel.slot_quantity.return_value = None
        with self.assertRaises(HomeReadError):
            worker.matches_slots(rows)
        with patch("src.home.workshop.detail_area"), patch("src.home.workshop.item_score") as score:
            panel.slot_quantity.side_effect = [2, 3, 2, 1, 2, 1]
            score.side_effect = [0.91, 0.91, 0.15, 0.91, 0.91]
            self.assertFalse(worker.matches_slots(rows))
            self.assertFalse(worker.matches_slots(rows))
            self.assertTrue(worker.matches_slots(rows))
            self.assertEqual(score.call_args.args[1], BACKPACK_ITEMS[CARVING].icon)

    def test_queue_order_waits_only_for_an_actual_outstanding_request(self):
        with self.store.edit() as state:
            state.snapshot({})
            self.assertTrue(state.queue_order("x", BOARD, 1))
            self.assertFalse(state.queue_order("x", BOARD, 1))
            state.snapshot({BOARD: 1})
        with self.store.edit() as state:
            self.assertFalse(state.pending)
            self.assertTrue(state.queue_order("x", BOARD, 1))

    def test_empty_board_never_opens_inventory(self):
        with (
            patch("src.tasks.onetime.home_order_task.claim_home"),
            patch("src.tasks.onetime.home_order_task.OrderBoard") as board,
            patch("src.tasks.onetime.home_order_task.terminal_store", self.store),
        ):
            board.return_value.scan.return_value = BoardScan([], 0)
            HomeOrderTask.run(self.task)
        self.scan.assert_not_called()
        self.assertFalse(self.store.path.exists())

    def test_kiln_rechecks_actual_currency_before_consuming_anything(self):
        self.scan.return_value = Counter({303004: 9, 350006: 1})
        self.worker.particle_stock.return_value = 2
        self.assertEqual(self.runner.fulfil_orders([Order(353005, 1)], kiln=True), 0)
        self.worker.particle_stock.assert_called_once_with(ITEM_RECIPES[303007], 3)
        self.worker.enqueue.assert_not_called()
        self.claim.assert_not_called()

    def test_no_available_slots_do_not_trigger_another_scan(self):
        with self.store.edit() as state:
            state.snapshot({STONE: 3})
            state.request(BRICK, 1)
        self.worker.enqueue.side_effect = None
        self.worker.enqueue.return_value = None
        with self.assertRaises(HomeReadError):
            self.runner.run()
        self.scan.assert_not_called()
        self.assertEqual(self.store.read().pending[0].remaining, 1)

    def test_pure_equipment_run_skips_regular_scan_tracks_progress_and_removes_completed(self):
        with self.store.edit() as state:
            state.equip_requests.append(
                EquipRequest(item=CLOUD_RING, quantity=2, baseline=15, done=0, current=15, checked=True)
            )
            state.request_equipment(SWORD, 3)

        def fake_forge_run(
            _forge_self: ForgeRunner,
            target_equip: EquipmentTarget,
            _target_count: int = 0,
            *,
            additional: int | None = None,
            baseline: int | None = None,
            done: int = 0,
            previous_count: int | None = None,
            on_progress: object = None,
        ) -> ForgeRunResult:
            assert callable(on_progress)
            cand = target_equip.candidates[0]
            if target_equip.item.item_id == CLOUD_RING:
                self.assertEqual((additional, baseline, done), (2, 15, 0))
                self.assertEqual(previous_count, 15)
                res = ForgeRunResult(
                    equipment=target_equip,
                    target=17,
                    current_count=17,
                    checked=True,
                    baseline=15,
                    done=2,
                    active_recipe_key=cand.recipe_key,
                    active_recipe=cand.recipe,
                    status=ForgeStatus.COMPLETED,
                )
                on_progress(res)
                return res
            self.assertEqual((target_equip.item.item_id, additional, baseline, done), (SWORD, 3, None, 0))
            mid = ForgeRunResult(
                equipment=target_equip,
                target=5,
                current_count=2,
                checked=True,
                baseline=2,
                done=0,
                started=4,
                in_flight=4,
                active_recipe_key=cand.recipe_key,
                active_recipe=cand.recipe,
                status=ForgeStatus.IN_PROGRESS,
            )
            on_progress(mid)
            mid_state = self.store.read()
            self.assertEqual(mid_state.equip_requests[0].in_flight, 4)
            self.assertEqual(mid_state.equip_requests[0].baseline, 2)
            out = ForgeRunResult(
                equipment=target_equip,
                target=5,
                current_count=3,
                checked=True,
                baseline=2,
                done=1,
                started=4,
                in_flight=0,
                active_recipe_key=cand.recipe_key,
                active_recipe=cand.recipe,
                status=ForgeStatus.OUT_OF_MATERIALS,
            )
            on_progress(out)
            return out

        with patch.object(ForgeRunner, "run", autospec=True, side_effect=fake_forge_run):
            self.runner.run()

        self.scan.assert_not_called()
        self.claim.assert_not_called()
        after = self.store.read()
        self.assertEqual(after.equip_stock, {CLOUD_RING: 17, SWORD: 3})
        self.assertEqual(len(after.equip_requests), 1)
        remaining_req = after.equip_requests[0]
        self.assertEqual(
            (
                remaining_req.item,
                remaining_req.quantity,
                remaining_req.done,
                remaining_req.baseline,
                remaining_req.in_flight,
                remaining_req.status,
            ),
            (SWORD, 3, 1, 2, 0, ForgeStatus.OUT_OF_MATERIALS.value),
        )

    def test_mixed_queue_runs_equipment_even_when_regular_item_is_blocked(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 0})
            state.request(BOARD, 2)
            state.request_equipment(GOLD_BLADE, 1)

        target_blade = EQUIPMENT_TARGETS_BY_ID[GOLD_BLADE]
        cand = target_blade.candidates[0]
        done_res = ForgeRunResult(
            equipment=target_blade,
            target=1,
            current_count=1,
            checked=True,
            baseline=0,
            done=1,
            started=2,
            active_recipe_key=cand.recipe_key,
            active_recipe=cand.recipe,
            status=ForgeStatus.COMPLETED,
        )
        with patch.object(ForgeRunner, "run", return_value=done_res) as forge_mock:
            self.runner.run()

        forge_mock.assert_called_once()
        after = self.store.read()
        self.assertEqual(len(after.pending), 1)
        self.assertEqual(after.equip_requests, [])
        self.assertEqual(after.equip_stock[GOLD_BLADE], 1)


class TerminalGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["terminal-test", "-platform", "offscreen"])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = TerminalStore(Path(temp.name) / "state.json")
        with self.store.edit() as state:
            state.snapshot({WOOD: 60})
        self.tab = HomeTerminalTab(self.store)
        self.tab.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.tab.resize(860, 630)
        self.tab.show()
        self.addCleanup(self.close_tab)
        self.app.processEvents()

    def close_tab(self):
        self.tab.close()
        self.tab.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def inventory_task(self):
        # Keep the real task-page launch and cancellation paths, without starting the game.
        with patch("ok.core.start_controller.Handler"):
            controller = StartController({}, Event())
        app = SimpleNamespace(tr=str, start_controller=controller)
        executor = Mock(current_task=None, current_job=None, exclusive_owner=None, pause_start=None, paused=False)
        executor.trigger_tasks = []
        executor.waiting_for_task.return_value = None
        task = HomeInventoryTask(executor, app)
        executor.onetime_tasks = [task, HomeProductionTask(executor, app)]
        executor.get_task_by_class.side_effect = {type(t): t for t in executor.onetime_tasks}.__getitem__
        self.executor = executor
        self.tab.executor = executor
        self.enterContext(patch.object(og, "app", app))
        self.enterContext(patch.object(og, "executor", executor))
        self.enterContext(patch.object(terminal_store, "path", self.store.path))
        return task, controller

    def queue_pending_task(self, controller):
        # A running trigger lets the controller enqueue without accessing a real device.
        self.executor.current_task = object()
        controller.handler.post.call_args.args[0]()

    def test_update_button_queues_registered_task_once_and_stops_pending_launch(self):
        task, controller = self.inventory_task()
        self.assertIn([HomeInventoryTask.__module__, HomeInventoryTask.__name__], config["onetime_tasks"])
        self.assertIn(task, visible_tasks(self.tab.executor)[0])
        self.assertEqual(task.name, self.tab.refresh.text())
        self.executor.device_manager.capture_method = None
        self.tab.refresh.click()
        self.tab._launch(True)
        self.tab._tick()
        self.assertTrue(controller.is_task_pending(task))
        self.assertEqual(self.tab.message.text(), task_status(task, self.tab.executor)[0])
        self.assertTrue(self.tab.stop.isVisible())
        self.assertFalse(self.tab.refresh.isVisible())
        controller.handler.post.assert_called_once()
        self.executor.submit.assert_not_called()
        self.tab.stop.click()
        self.assertFalse(controller.is_task_pending(task))
        self.tab._tick()
        self.assertTrue(self.tab.refresh.isVisible())
        self.assertFalse(self.tab.stop.isVisible())

    def test_task_page_update_is_visible_and_stoppable_in_terminal(self):
        task, controller = self.inventory_task()
        controller.start(task)
        self.queue_pending_task(controller)
        self.assertTrue(task.enabled)
        self.tab._tick()
        self.assertTrue(self.tab.stop.isVisible())
        self.assertEqual(self.tab.message.text(), task_status(task, self.tab.executor)[0])
        task.running = True
        self.tab._tick()
        self.assertEqual(self.tab.message.text(), "正在收集并扫描背包…")
        self.tab.stop.click()
        self.assertFalse(task.enabled)
        task.running = False
        self.tab._tick()
        self.assertTrue(self.tab.refresh.isVisible())

    def test_continue_uses_existing_stock_without_forcing_a_scan(self):
        _, controller = self.inventory_task()
        production = self.executor.onetime_tasks[1]
        with (
            patch.object(production, "ensure_main") as ensure,
            patch("src.home.scheduler.claim_home") as collect,
        ):
            self.tab._launch(False)
            self.assertTrue(controller.is_task_pending(production))
            production.run()
            ensure.assert_called_once()
            collect.assert_not_called()
            with self.assertRaises(ValueError):
                production.run()
        self.tab.stop.click()
        self.assertFalse(controller.is_task_pending(production))
        self.executor.submit.assert_not_called()

    def test_registered_editor_grid_and_pinyin(self):
        self.assertIn(["src.gui.home_terminal_tab", "HomeTerminalTab"], config["custom_tabs"])
        self.assertIn("HomeProductionTask", [task[1] for task in config["onetime_tasks"]])
        self.assertEqual(self.tab.tabs.keys(), ["inventory", "equipment", "details", "rules"])
        self.assertEqual(
            [self.tab.tabs.item(k).text() for k in ("inventory", "equipment", "details", "rules")],
            ["道具", "装备", "制作详情", "请求管理"],
        )
        self.assertEqual(self.tab.refresh.variant, "secondary")
        self.assertEqual(self.tab.continue_button.variant, "primary")
        self.assertIs(self.tab.refresh.parentWidget(), self.tab.tabs)
        self.assertIs(self.tab.continue_button.parentWidget(), self.tab.tabs)
        self.assertIs(self.tab.stop.parentWidget(), self.tab.tabs)
        self.assertLess(self.tab.refresh.geometry().right(), self.tab.continue_button.geometry().left())
        self.assertLess(self.tab.tabs.geometry().bottom(), self.tab.search.mapTo(self.tab.view, QPoint(0, 0)).y())
        self.assertEqual(self.tab.names[MEATBALLS], "普通星临者素肉丸")
        self.assertEqual(self.tab._item_name(MEATBALLS), "普通星临者素肉丸  1★")
        self.assertEqual(self.tab.names[BOARD], "软木板")
        # Non-CJK locales without full prefixed entries fall back cleanly to the translated base name.
        en_widget = SimpleNamespace(tr=lambda s: {"派派粉": "Pie Flour"}.get(s, s))
        self.assertEqual(backpack_item_name(en_widget, 1400601), "Pie Flour")
        self.assertEqual(format_graded_name(backpack_item_name(en_widget, 1400601), 1), "Pie Flour  1★")
        jp_widget = SimpleNamespace(
            tr=lambda s: {"普通派派粉": "普通のペペパウダー", "派派粉": "ペペパウダー"}.get(s, s)
        )
        self.assertEqual(backpack_item_name(jp_widget, 1400601), "普通のペペパウダー")
        grid = self.tab.grid
        self.assertEqual(grid.filter_items("★", True), 0)
        grid.filter_items("", True)
        self.assertEqual(grid.count(), len(BACKPACK_ITEMS) + len(FOOD_PRIORITIES))
        self.assertGreaterEqual(grid.visualRect(grid.model().index(0, 0)).height(), 100)
        self.tab.search.setText("ruanmub")
        found = set(grid.visible_keys())
        self.assertIn(BOARD, found)
        self.assertNotIn(WOOD, found)

    def test_priority_entries_are_searchable_craftable_and_have_no_fake_stock(self):
        grid = self.tab.grid
        self.assertIn("优先高品质食材", self.tab.names[HIGH])
        self.assertIn("优先低品质食材", self.tab.names[LOW])
        self.assertEqual(grid.filter_items("星临者素肉丸", True, 1), 7)
        index = grid.index_for_key(HIGH)
        self.assertTrue(index.isValid())
        self.assertNotIn("★", index.data())
        self.assertEqual(grid.filter_items("星临者素肉丸", True, 2), 0)
        with patch.object(self.tab, "_choose_quantity") as choose:
            self.tab._choose(HIGH)
        choose.assert_called_once_with(HIGH, 1, False)
        with self.store.edit() as state:
            state.snapshot({MEATBALLS: 1, 9004204: 2})
            state.request(HIGH, 1)
            state.rules[HIGH] = Rule(4, 1)
        self.tab.tabs.set_current("details")
        self.tab._tick()
        self.assertEqual(self.tab.details.item(0, 1).text(), "3")
        self.tab.tabs.set_current("rules")
        self.assertEqual(self.tab.rules.item(0, 1).text(), "3")

    def test_terminal_preserves_tab_and_text_cursors(self):
        for key in ("inventory", "equipment", "details", "rules"):
            self.assertEqual(self.tab.tabs.item(key).cursor().shape(), Qt.CursorShape.PointingHandCursor)
        for widget in (
            self.tab.grid,
            self.tab.grid.viewport(),
            self.tab.equip_grid,
            self.tab.equip_grid.viewport(),
            self.tab.item_category,
            self.tab.item_building,
            self.tab.item_rarity,
            self.tab.equip_group,
            self.tab.equip_slot,
            self.tab.equip_rarity,
            self.tab.refresh,
        ):
            self.assertEqual(widget.cursor().shape(), Qt.CursorShape.ArrowCursor)
        self.assertEqual(self.tab.search.cursor().shape(), Qt.CursorShape.IBeamCursor)

    def test_only_unfinished_requests_remain_in_details(self):
        self.tab.tabs.set_current("details")
        with self.store.edit() as state:
            state.request(BOARD, 2)
            state.request(BOARD, 3)
            state.snapshot({BOARD: 3})
        self.tab._tick()
        self.assertEqual(self.tab.history.rowCount(), 1)
        self.assertEqual(self.tab.history.item(0, 2).text(), "1 / 3")
        with self.store.edit() as state:
            state.snapshot({BOARD: 5})
        self.tab._tick()
        self.assertEqual(self.tab.history.rowCount(), 0)
        self.assertEqual(self.tab.details.rowCount(), 0)
        self.assertFalse(self.tab.continue_button.isEnabled())

    def test_partial_delivery_shows_the_remaining_reservation_even_without_crafting_requests(self):
        card = Order(BOARD, 3)
        with self.store.edit() as state:
            state.snapshot({BOARD: 6})
            state.order({BOARD: 6}, kiln=False, followup=[card, card])
            state.confirm_delivery(card)
        self.tab.tabs.set_current("details")
        self.tab._tick()
        self.assertEqual(self.tab.history.rowCount(), 0)
        self.assertEqual(self.tab.details.rowCount(), 1)
        self.assertEqual(self.tab.details.item(0, 4).text(), "订单预留 3")
        self.assertIn("未全部确认交付", self.tab.caption.text())

    def test_single_page_item_dialog_links_quantity_and_plan_and_cancel(self):
        self.assertTrue(self.tab.grid.index_for_key(BOARD).isValid())
        opened = []

        def choose(dialog):
            opened.append(dialog.title_label.text())
            self.assertFalse(self.store.read().requests)
            self.assertEqual(dialog.cancel_button.text(), "取消")
            self.assertEqual(dialog.ok_button.text(), "确认")
            table = dialog.findChild(Table)
            assert table is not None
            self.assertEqual(
                [table.horizontalHeaderItem(c).text() for c in range(4)], ["物品", "使用库存", "需制作", "缺少"]
            )
            self.assertTrue(all(not table.item(r, 0).icon().isNull() for r in range(table.rowCount())))
            rows_before = {
                table.item(r, 0).data(KEY): [table.item(r, c).text() for c in range(1, 4)]
                for r in range(table.rowCount())
            }
            self.assertEqual(rows_before[BOARD], ["—", "1", "—"])
            self.assertEqual(rows_before[WOOD], ["3", "—", "—"])
            next(button for button in dialog.findChildren(Button) if button.text() == "+10").click()
            rows_after = {
                table.item(r, 0).data(KEY): [table.item(r, c).text() for c in range(1, 4)]
                for r in range(table.rowCount())
            }
            self.assertEqual(rows_after[BOARD], ["—", "11", "—"])
            self.assertEqual(rows_after[WOOD], ["33", "—", "—"])
            next(button for button in dialog.findChildren(Button) if button.text() == "+10").click()
            rows_over = {
                table.item(r, 0).data(KEY): [table.item(r, c).text() for c in range(1, 4)]
                for r in range(table.rowCount())
            }
            self.assertEqual(rows_over[BOARD], ["—", "21", "—"])
            self.assertEqual(rows_over[WOOD], ["60", "—", "3"])
            next(button for button in dialog.findChildren(Button) if button.text() == "-10").click()
            return True

        with (
            patch.object(Dialog, "exec", autospec=True, return_value=False),
            patch.object(self.tab, "_launch") as launch,
        ):
            self.tab._choose(BOARD)
            launch.assert_not_called()
            self.assertFalse(self.store.read().requests)
        with (
            patch.object(Dialog, "exec", autospec=True, side_effect=choose),
            patch.object(self.tab, "_ready", return_value=True),
            patch.object(self.tab, "_launch") as launch,
        ):
            self.tab._choose(BOARD)
            self.assertEqual(opened, ["道具制作"])
            self.assertEqual(self.store.read().pending[0].quantity, 11)
            launch.assert_not_called()
            self.assertEqual(self.tab.tabs.current_key(), "inventory")
            self.assertEqual(self.tab.tabs.item("details").count_label.text(), "1")
            self.tab.tabs.set_current("details")
            self.assertEqual(self.tab.history.rowCount(), 1)

    def test_missing_inputs_and_stock_change_still_allow_submission(self):
        def accept_missing(dialog):
            self.assertTrue(dialog.ok_button.isEnabled())
            self.assertEqual(dialog.ok_button.text(), "确认")
            self.assertEqual(dialog.cancel_button.text(), "取消")
            self.assertFalse(any(b.text() in ("下一页", "上一步", "更新背包库存") for b in dialog.findChildren(Button)))
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=accept_missing):
            self.tab._choose_quantity(BRICK, 1, False)
        self.assertEqual([(r.item, r.quantity) for r in self.store.read().pending], [(BRICK, 1)])

        with self.store.edit() as state:
            state.snapshot({WOOD: 3})
        with patch.object(self.tab, "_ready", return_value=True), patch.object(self.tab, "_launch") as launch:
            self.tab._submit(BOARD, 2)
            launch.assert_not_called()
        self.assertEqual([(r.item, r.quantity) for r in self.store.read().pending], [(BRICK, 1), (BOARD, 2)])

    def test_unupdated_and_uncertain_inventory_allows_direct_submission(self):
        with self.store.edit() as state:
            state.updated = 0
            state.stock.clear()
            state.stale = False
            state.uncertain[BRICK] = 1
        self.tab._tick(force=True)

        def accept_direct(dialog):
            self.assertTrue(dialog.ok_button.isEnabled())
            self.assertEqual(dialog.ok_button.text(), "确认")
            self.assertFalse(any(b.text() == "更新背包库存" for b in dialog.findChildren(Button)))
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=accept_direct):
            self.tab._choose_quantity(BOARD, 4, True)
        self.assertEqual([(r.item, r.quantity, r.kiln) for r in self.store.read().pending], [(BOARD, 4, True)])
        self.assertEqual(self.tab.tabs.current_key(), "inventory")

    def test_unified_item_and_equip_dialogs_link_recipe_icons_and_omit_equip_gray_hint(self):
        with self.store.edit() as state:
            state.snapshot({303000: 162, 350006: 2, 700: 78, 353007: 30, 313001: 50, 353016: 30, 705: 150})
        self.tab._tick(force=True)

        # Item dialog: kiln toggle refreshes both MAX and recipe rows, and generic PARTICLES row has an icon.
        def check_kiln_item(dialog):
            box = dialog.findChild(NumberBox)
            kiln = dialog.findChild(QCheckBox)
            table = dialog.findChild(Table)
            assert box is not None and kiln is not None and table is not None
            self.assertEqual((dialog.cancel_button.text(), dialog.ok_button.text()), ("取消", "确认"))
            self.assertNotIn(PARTICLES, [table.item(r, 0).data(KEY) for r in range(table.rowCount())])
            kiln.setChecked(True)
            box.plus_button.click()
            self.assertEqual(box.value(), 2)
            keys = [table.item(r, 0).data(KEY) for r in range(table.rowCount())]
            self.assertIn(PARTICLES, keys)
            for row in range(table.rowCount()):
                self.assertFalse(table.item(row, 0).icon().isNull())
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=check_kiln_item):
            self.tab._choose_quantity(353005, 1, False)

        # Equipment dialog: same 4-column table linked live to quantity, all rows have icons, no gray hint text.
        def check_equip(dialog):
            box = dialog.findChild(NumberBox)
            table = dialog.findChild(Table)
            assert box is not None and table is not None
            self.assertEqual((dialog.cancel_button.text(), dialog.ok_button.text()), ("取消", "确认"))
            self.assertEqual(
                [table.horizontalHeaderItem(c).text() for c in range(4)], ["物品", "使用库存", "需制作", "缺少"]
            )
            texts = [lbl.text() for lbl in dialog.findChildren(Label)]
            self.assertFalse(any("不消耗织造图谱" in t for t in texts))
            self.assertTrue(any("苍雷之卫 I" in t and "20%" in t for t in texts))
            box.plus_button.click()
            self.assertEqual(box.value(), 3)
            rows_max = {
                table.item(r, 0).data(KEY): [table.item(r, c).text() for c in range(1, 4)]
                for r in range(table.rowCount())
            }
            self.assertEqual(rows_max[SWORD], ["—", "3", "—"])
            self.assertEqual(rows_max[705], ["150", "—", "—"])
            self.assertTrue(all(vals[2] == "—" for vals in rows_max.values()))
            for row in range(table.rowCount()):
                self.assertFalse(table.item(row, 0).icon().isNull())
            box.setValue(4)
            rows_over = {
                table.item(r, 0).data(KEY): [table.item(r, c).text() for c in range(1, 4)]
                for r in range(table.rowCount())
            }
            self.assertEqual(rows_over[SWORD], ["—", "4", "—"])
            self.assertEqual(rows_over[705], ["150", "—", "50"])
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=check_equip):
            self.tab._equip_dialog(SWORD)

    def test_add_edit_disable_and_delete_rule(self):
        def create(dialog):
            dialog.findChild(QLineEdit).setText("ruanmub")
            fields = dialog.findChildren(NumberBox)
            fields[0].setValue(4)
            fields[1].setValue(32)
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=create):
            self.tab._rule_dialog()
        self.assertEqual(self.store.read().rules, {BOARD: Rule(4, 32)})

        def disable(dialog):
            from PySide6.QtWidgets import QCheckBox

            dialog.findChildren(QCheckBox)[0].setChecked(False)
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=disable):
            self.tab._rule_dialog(BOARD)
        self.assertFalse(self.store.read().rules[BOARD].enabled)

        def delete(dialog):
            dialog.choice = "delete"
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=delete):
            self.tab._rule_dialog(BOARD)
        self.assertEqual(self.store.read().rules, {})

    def test_quantity_dialogs_use_min_max_side_buttons_and_leave_rules_unchanged(self):
        with self.store.edit() as state:
            state.snapshot({WOOD: 36, 303000: 162, 350006: 2, 700: 78, 353007: 30, 313001: 50, 353016: 30, 705: 150})
        self.tab._tick(force=True)

        # Item dialog: MIN/MAX labels, MAX jumps to craftable max (12), MIN jumps to 1, and over-order resets via MAX.
        def check_item_dialog(dialog):
            box = dialog.findChild(NumberBox)
            self.assertIsNotNone(box)
            self.assertEqual((box.minus_button.text(), box.plus_button.text()), ("MIN", "MAX"))
            self.assertFalse(box.minus_button.autoRepeat())
            self.assertFalse(box.plus_button.autoRepeat())
            self.assertFalse(box.minus_button.isEnabled())
            self.assertTrue(box.plus_button.isEnabled())
            box.plus_button.click()
            self.assertEqual(box.value(), 12)
            self.assertTrue(box.minus_button.isEnabled())
            self.assertFalse(box.plus_button.isEnabled())
            box.setValue(50)
            self.assertTrue(box.plus_button.isEnabled())
            box.plus_button.click()
            self.assertEqual(box.value(), 12)
            box.minus_button.click()
            self.assertEqual(box.value(), 1)
            self.assertFalse(box.minus_button.isEnabled())
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=check_item_dialog):
            self.tab._choose_quantity(BOARD, 1, False)

        # Item dialog: toggling elemental kiln checkbox refreshes MAX live with particle stock included.
        def check_kiln_toggle(dialog):
            box = dialog.findChild(NumberBox)
            kiln = dialog.findChild(QCheckBox)
            self.assertIsNotNone(box)
            self.assertIsNotNone(kiln)
            self.assertFalse(box.plus_button.isEnabled())
            kiln.setChecked(True)
            self.assertTrue(box.plus_button.isEnabled())
            box.plus_button.click()
            self.assertEqual(box.value(), 2)
            kiln.setChecked(False)
            self.assertFalse(box.plus_button.isEnabled())
            box.minus_button.click()
            self.assertEqual(box.value(), 1)
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=check_kiln_toggle):
            self.tab._choose_quantity(353005, 1, False)

        # Equipment dialog: MIN/MAX uses highest-drop-rate recipe (50016 -> 3 crafts from stock + 150 thunder particles).
        def check_equip_dialog(dialog):
            box = dialog.findChild(NumberBox)
            self.assertIsNotNone(box)
            self.assertEqual((box.minus_button.text(), box.plus_button.text()), ("MIN", "MAX"))
            self.assertTrue(box.plus_button.isEnabled())
            box.plus_button.click()
            self.assertEqual(box.value(), 3)
            self.assertFalse(box.plus_button.isEnabled())
            box.minus_button.click()
            self.assertEqual(box.value(), 1)
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=check_equip_dialog):
            self.tab._equip_dialog(SWORD)

        # Rule dialog: keeps default -/+ icon buttons unchanged.
        def check_rule_dialog(dialog):
            boxes = dialog.findChildren(NumberBox)
            self.assertEqual(len(boxes), 2)
            for box in boxes:
                self.assertEqual((box.minus_button.text(), box.plus_button.text()), ("", ""))
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=check_rule_dialog):
            self.tab._rule_dialog()

    def test_inventory_category_and_building_filters(self):
        self.assertFalse(hasattr(self.tab, "mode"))
        self.assertEqual(
            [self.tab.item_category.itemText(i) for i in range(self.tab.item_category.count())],
            ["全部分类", "收藏品", "养成材料", "素材", "药剂", "料理"],
        )
        self.assertEqual(self.tab.item_building.count(), 1 + len(TERMINAL_BUILDINGS))
        self.assertEqual(
            [self.tab.item_rarity.itemText(i) for i in range(self.tab.item_rarity.count())],
            ["全部稀有度", "白色", "绿色", "蓝色", "紫色", "金色"],
        )
        self.assertLess(self.tab.item_category.geometry().right(), self.tab.item_building.geometry().left())
        self.assertLess(self.tab.item_building.geometry().right(), self.tab.item_rarity.geometry().left())
        material_idx = self.tab.item_category.findText("素材")
        self.tab.item_category.setCurrentIndex(material_idx)
        materials = set(self.tab.grid.visible_keys())
        self.assertIn(WOOD, materials)
        self.assertIn(BOARD, materials)
        self.assertIn(700, materials)
        self.assertIn(708, materials)
        self.assertNotIn(MEATBALLS, materials)
        self.assertNotIn(HIGH, materials)

        dish_idx = self.tab.item_category.findText("料理")
        self.tab.item_category.setCurrentIndex(dish_idx)
        dishes = set(self.tab.grid.visible_keys())
        self.assertIn(MEATBALLS, dishes)
        self.assertIn(HIGH, dishes)
        self.assertNotIn(WOOD, dishes)
        self.assertNotIn(BOARD, dishes)

        self.tab.item_category.setCurrentIndex(0)
        bench_idx = self.tab.item_building.findText("工作台")
        self.tab.item_building.setCurrentIndex(bench_idx)
        bench_items = set(self.tab.grid.visible_keys())
        self.assertIn(BOARD, bench_items)
        self.assertNotIn(WOOD, bench_items)
        self.assertNotIn(MEATBALLS, bench_items)

        self.tab.item_building.setCurrentIndex(0)
        white_idx = self.tab.item_rarity.findData(0)
        self.tab.item_rarity.setCurrentIndex(white_idx)
        white_items = set(self.tab.grid.visible_keys())
        self.assertIn(WOOD, white_items)
        self.assertTrue(all(BACKPACK_ITEMS[output_ids(k)[0]].rarity == 0 for k in white_items))
        gold_idx = self.tab.item_rarity.findData(4)
        self.tab.item_rarity.setCurrentIndex(gold_idx)
        gold_items = set(self.tab.grid.visible_keys())
        self.assertNotIn(WOOD, gold_items)
        self.assertTrue(gold_items and all(BACKPACK_ITEMS[output_ids(k)[0]].rarity == 4 for k in gold_items))

    def test_equipment_tab_filters_and_pinyin(self):
        self.tab.tabs.set_current("equipment")
        self.app.processEvents()
        self.assertTrue(self.tab.refresh.isVisible())
        self.assertFalse(self.tab.item_category.isVisible())
        self.assertFalse(self.tab.item_building.isVisible())
        self.assertFalse(self.tab.item_rarity.isVisible())
        self.assertTrue(self.tab.search.isVisible())
        self.assertTrue(self.tab.equip_group.isVisible())
        self.assertTrue(self.tab.equip_slot.isVisible())
        self.assertTrue(self.tab.equip_rarity.isVisible())
        self.assertLess(self.tab.equip_group.geometry().right(), self.tab.equip_slot.geometry().left())
        self.assertLess(self.tab.equip_slot.geometry().right(), self.tab.equip_rarity.geometry().left())
        self.assertIn("装备", self.tab.search.placeholderText())

        egrid = self.tab.equip_grid
        self.assertEqual(egrid.count(), 132)
        self.assertFalse(item_icon(CLOUD_RING).isNull())

        # Independent filters (no slot -> set reset): select "陷阵勇志", switch slot to "手饰" (5) then "武器" (1)
        all_group_count = self.tab.equip_group.count()
        valor_idx = next(
            i for i in range(self.tab.equip_group.count()) if self.tab.equip_group.itemData(i) == "陷阵勇志"
        )
        self.tab.equip_group.setCurrentIndex(valor_idx)
        hand_idx = next(i for i in range(self.tab.equip_slot.count()) if self.tab.equip_slot.itemData(i) == 5)
        self.tab.equip_slot.setCurrentIndex(hand_idx)
        self.assertEqual(self.tab.equip_group.currentData(), "陷阵勇志")
        visible_hand = set(egrid.visible_keys())
        self.assertIn(CLOUD_RING, visible_hand)
        self.assertTrue(
            all(
                EQUIPMENT_TARGETS_BY_ID[k].slot == 5 and EQUIPMENT_TARGETS_BY_ID[k].group_name == "陷阵勇志"
                for k in visible_hand
            )
        )

        weapon_idx = next(i for i in range(self.tab.equip_slot.count()) if self.tab.equip_slot.itemData(i) == 1)
        self.tab.equip_slot.setCurrentIndex(weapon_idx)
        self.assertEqual(self.tab.equip_group.currentData(), "陷阵勇志")
        self.assertEqual(self.tab.equip_group.count(), all_group_count)
        self.assertEqual(egrid.count(), 0)
        self.tab.equip_group.setCurrentIndex(0)

        # Rarity filter on weapons: Gold (4) vs Blue (2)
        gold_idx = self.tab.equip_rarity.findData(4)
        self.tab.equip_rarity.setCurrentIndex(gold_idx)
        gold_weapons = set(egrid.visible_keys())
        self.assertIn(GOLD_BLADE, gold_weapons)
        self.assertNotIn(SWORD, gold_weapons)
        self.assertTrue(all(EQUIPMENT_TARGETS_BY_ID[k].rarity == 4 for k in gold_weapons))
        blue_idx = self.tab.equip_rarity.findData(2)
        self.tab.equip_rarity.setCurrentIndex(blue_idx)
        blue_weapons = set(egrid.visible_keys())
        self.assertIn(SWORD, blue_weapons)
        self.assertNotIn(GOLD_BLADE, blue_weapons)
        self.tab.equip_rarity.setCurrentIndex(0)

        # Reset slot to All and test pinyin initials for both item name ("yxy" -> 云霞涌) and set name ("wtzxg" -> 无套装效果)
        self.tab.equip_slot.setCurrentIndex(0)
        self.tab.search.setText("yxy")
        found_item = set(egrid.visible_keys())
        self.assertIn(CLOUD_RING, found_item)
        self.tab.search.setText("wtzxg")
        found_group = set(egrid.visible_keys())
        self.assertIn(GOLD_BLADE, found_group)
        self.assertTrue(all(EQUIPMENT_TARGETS_BY_ID[k].group_name == "无套装效果" for k in found_group))

    def test_account_change_cancels_open_dialog_and_preserves_new_owners_requests(self):
        def change_owner():
            with self.store.edit() as ledger:
                ledger.rebind("other")
                ledger.snapshot({WOOD: 60})
                ledger.request(BOARD, 2)
            self.tab._tick(force=True)
            return True

        with patch.object(Dialog, "exec", side_effect=change_owner):
            self.tab._choose_quantity(BOARD, 1, False)
        self.assertEqual([req.quantity for req in self.store.read().pending], [2])
        self.assertEqual(self.store.read().account, "other")

    def test_equipment_edits_respect_active_production_and_recheck_after_dialog(self):
        self.inventory_task()
        with self.store.edit() as state:
            state.request_equipment(CLOUD_RING, 2)
        self.tab._tick(force=True)
        self.tab._track_update(self.executor.onetime_tasks[1])
        with patch.object(Dialog, "exec") as show:
            self.tab._equip_dialog(CLOUD_RING)
        show.assert_not_called()
        self.tab._updating = None

        def change_while_open():
            with self.store.edit() as state:
                state.request_equipment(CLOUD_RING, 20)
            return True

        with patch.object(Dialog, "exec", side_effect=change_while_open):
            self.tab._equip_dialog(CLOUD_RING)
        self.assertEqual(self.store.read().equip_requests[0].quantity, 20)
        self.assertIn("运行记录已变化", self.tab.message.text())
        self.tab._tick(force=True)

    def test_unknown_forge_click_requires_explicit_review_before_relaunch(self):
        _, controller = self.inventory_task()
        production = self.executor.onetime_tasks[1]
        with self.store.edit() as state:
            state.request_equipment(CLOUD_RING, 3)
            req = state.equip_requests[0]
            req.status = ForgeStatus.UNCONFIRMED.value
            req.baseline, req.current, req.checked, req.in_flight = 6, 7, True, 2
            req.done = 1
        self.tab._tick(force=True)
        self.assertEqual(self.tab._equip_status(req)[0], ForgeStatus.UNCONFIRMED.value)
        with patch.object(Dialog, "exec", return_value=False) as show:
            self.tab._equip_dialog(CLOUD_RING)
            show.assert_not_called()
            self.tab._launch(False)
            show.assert_called_once()
        self.assertFalse(controller.is_task_pending(production))
        self.assertEqual(self.store.read().equip_requests, [req])
        with patch.object(Dialog, "exec", return_value=True):
            self.tab._launch(False)
        self.assertTrue(controller.is_task_pending(production))
        saved = self.store.read().equip_requests[0]
        self.assertFalse(saved.needs_review)
        self.assertEqual((saved.in_flight, saved.baseline, saved.current, saved.done), (0, 6, 7, 1))
        self.tab._stop()

    def test_equipment_order_edit_delete_details_and_cancel(self):
        self.tab.tabs.set_current("equipment")
        self.assertTrue(self.tab.equip_grid.index_for_key(CLOUD_RING).isValid())

        def place_order(dialog: Dialog) -> bool:
            box = dialog.findChild(NumberBox)
            assert box is not None
            self.assertEqual(box.value(), 1)
            recipe_table = dialog.findChild(Table)
            assert recipe_table is not None
            headers = [recipe_table.horizontalHeaderItem(c) for c in range(4)]
            self.assertEqual([h.text() for h in headers if h is not None], ["物品", "使用库存", "需制作", "缺少"])

            def missing_by_key() -> dict[int, str]:
                out: dict[int, str] = {}
                for r in range(recipe_table.rowCount()):
                    key_cell = recipe_table.item(r, 0)
                    miss_cell = recipe_table.item(r, 3)
                    assert key_cell is not None and miss_cell is not None
                    out[key_cell.data(KEY)] = miss_cell.text()
                return out

            self.assertEqual(missing_by_key()[702], "200")
            next(btn for btn in dialog.findChildren(Button) if btn.text() == "+5").click()
            self.assertEqual(box.value(), 6)
            self.assertEqual(missing_by_key()[702], "1200")
            for r in range(recipe_table.rowCount()):
                icon_cell = recipe_table.item(r, 0)
                assert icon_cell is not None
                self.assertFalse(icon_cell.icon().isNull())
            self.assertTrue(any("%" in lbl.text() for lbl in dialog.findChildren(Label)))
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=place_order):
            self.tab.equip_grid.item_activated.emit(CLOUD_RING)

        self.assertEqual(self.tab.tabs.current_key(), "equipment")
        self.assertEqual(self.tab.tabs.item("details").count_label.text(), "1")
        self.assertTrue(self.tab.continue_button.isEnabled())
        self.tab.tabs.set_current("details")
        self.assertTrue(self.tab.cancel_button.isVisible())
        self.assertEqual(self.tab.details.rowCount(), 1)
        self.assertEqual(self.tab.details.item(0, 1).text(), "—")
        self.assertEqual(self.tab.details.item(0, 3).text(), "6")
        self.assertEqual(self.tab.history.rowCount(), 1)
        self.assertEqual(self.tab.history.item(0, 1).text(), "装备锻造")
        self.assertEqual(self.tab.history.item(0, 2).text(), "0 / 6")

        # Simulate mid-run progress persisted to store
        with self.store.edit() as state:
            req = state.equip_requests[0]
            req.baseline = 15
            req.current = 17
            req.checked = True
            req.done = 2
            req.in_flight = 3
            req.recipe = EQUIPMENT_TARGETS_BY_ID[CLOUD_RING].candidates[0].recipe_key
            req.status = ForgeStatus.IN_PROGRESS.value
            state.equip_stock[CLOUD_RING] = 17
        self.tab._tick()
        self.assertEqual(self.tab.details.item(0, 1).text(), "17")
        self.assertEqual(self.tab.details.item(0, 2).text(), "3")
        self.assertEqual(self.tab.details.item(0, 3).text(), "1")
        self.assertIn("制作中", self.tab.details.item(0, 4).text())
        self.assertEqual(self.tab.history.item(0, 2).text(), "2 / 6")
        # Equipment cards stay unified with item cards: no top-left pending badge and bottom shows stock.
        self.tab.tabs.set_current("equipment")
        active_card = self.tab.equip_grid.row_data(CLOUD_RING)
        self.assertIsNotNone(active_card)
        self.assertEqual(active_card[2], "")
        self.assertEqual(active_card[4], "17")
        self.tab.tabs.set_current("details")

        # Double-click in details to edit quantity from 6 -> 4 (preserving done=2); no delete button in dialog.
        def edit_order(dialog: Dialog) -> bool:
            box = dialog.findChild(NumberBox)
            assert box is not None
            self.assertEqual(box.value(), 6)
            self.assertFalse(any(btn.text() == "删除" for btn in dialog.findChildren(Button)))
            box.setValue(4)
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=edit_order):
            self.tab.details.cellDoubleClicked.emit(0, 0)
        self.assertEqual(self.store.read().equip_requests[0].quantity, 4)
        self.assertEqual(self.store.read().equip_requests[0].done, 2)
        self.assertEqual(self.tab.history.item(0, 2).text(), "2 / 4")

        # Clearing pending requests via cancel_button removes the equipment request while retaining stock "17".
        with patch.object(Dialog, "exec", autospec=True, return_value=True):
            self.tab._cancel()
        self.assertEqual(self.store.read().equip_requests, [])
        self.assertEqual(self.tab.details.rowCount(), 0)
        self.assertFalse(self.tab.continue_button.isEnabled())
        self.tab.tabs.set_current("equipment")
        updated_data = self.tab.equip_grid.row_data(CLOUD_RING)
        self.assertIsNotNone(updated_data)
        self.assertEqual(updated_data[0], 17)
        self.assertEqual(updated_data[2], "")
        self.assertEqual(updated_data[4], "17")

    def test_lazy_startup_and_per_tab_dirty_sync(self):
        fresh = HomeTerminalTab(self.store)
        fresh.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        try:
            self.assertFalse(fresh.grid.has_data)
            self.assertFalse(fresh.equip_grid.has_data)
            self.assertEqual(fresh.details.rowCount(), 0)
            self.assertEqual(fresh.rules.rowCount(), 0)
            fresh.resize(860, 630)
            fresh.show()
            self.app.processEvents()
            self.assertEqual(fresh.grid.count(), len(BACKPACK_ITEMS) + len(FOOD_PRIORITIES))
            self.assertFalse(fresh.equip_grid.has_data)
            fresh.tabs.set_current("equipment")
            self.assertEqual(fresh.equip_grid.count(), 132)
            with patch.object(fresh.grid, "populate") as repopulate:
                fresh.tabs.set_current("inventory")
                repopulate.assert_not_called()
        finally:
            fresh.close()
            fresh.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_virtual_model_updates_in_place_preserving_scroll_and_selection(self):
        grid = self.tab.grid
        sb = grid.verticalScrollBar()
        sb.setValue(480)
        self.app.processEvents()
        self.assertEqual(sb.value(), 480)
        visible_idx = grid.indexAt(QPoint(24, 24))
        self.assertTrue(visible_idx.isValid())
        selected_key = visible_idx.data(KEY)
        grid.setCurrentIndex(visible_idx)
        self.app.processEvents()
        scroll_before = sb.value()
        self.assertGreater(scroll_before, 0)
        resets = []
        changes = []
        grid.model().modelReset.connect(lambda: resets.append(1))
        grid.model().dataChanged.connect(lambda *_: changes.append(1))
        with self.store.edit() as state:
            state.snapshot({WOOD: 75})
        self.tab._tick()
        self.assertEqual(resets, [])
        self.assertEqual(len(changes), 1)
        self.assertEqual(sb.value(), scroll_before)
        self.assertEqual(grid.currentIndex().data(KEY), selected_key)
        self.assertEqual(grid.row_data(WOOD)[0], 75)

    def test_async_icon_store_deduplicates_paths_and_survives_widget_teardown(self):
        self.assertEqual(icon_path(MEATBALLS), icon_path(HIGH))
        self.assertEqual(icon_path(MEATBALLS), icon_path(LOW))
        self.assertIs(item_icon(MEATBALLS), item_icon(HIGH))
        store = icon_store()
        store.clear_cache()
        pm = QPixmap(self.tab.grid.viewport().size())
        self.tab.grid.viewport().render(pm)
        # First cold paint queues async decode without blocking to load all 229 files.
        self.assertLess(len(store._pixmaps), 10)
        import time

        deadline = time.monotonic() + 5.0
        while store.has_pending() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.app.processEvents()
        self.assertIsNotNone(store.pixmap(icon_path(WOOD), 54))

        # Destroying a tab while icons are decoding must not raise or crash.
        store.clear_cache()
        ephemeral = HomeTerminalTab(self.store)
        ephemeral.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        ephemeral.resize(860, 630)
        ephemeral.show()
        self.app.processEvents()
        ephemeral.grid.viewport().render(QPixmap(ephemeral.grid.viewport().size()))
        ephemeral.close()
        ephemeral.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        deadline = time.monotonic() + 5.0
        while store.has_pending() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.app.processEvents()

    def test_rule_dialog_model_combo_filters_and_avoids_full_icon_decode_on_popup(self):
        import time

        store = icon_store()
        store.clear_cache()

        def inspect_dialog(dialog: Dialog) -> bool:
            combo = dialog.findChild(SearchableChoiceBox)
            assert combo is not None
            self.assertTrue(combo.isEditable())
            edit = combo.lineEdit()
            assert edit is not None
            self.assertEqual(combo.count(), len(TERMINAL_RECIPES))
            combo_view = combo.view()
            self.assertIsInstance(combo_view, QListView)
            assert isinstance(combo_view, QListView)
            self.assertTrue(combo_view.uniformItemSizes())
            self.assertTrue(combo.popup_view().uniformItemSizes())
            combo.showPopup()
            self.app.processEvents()
            combo.hidePopup()
            # Only current selection + visible popup rows are queued, never all 424 icons.
            queued_total = len(store._pixmaps) + len(store._in_flight) + len(store._pending)
            self.assertLess(queued_total, 60)
            edit.setText("ruanmub")
            deadline = time.monotonic() + 5.0
            while store.has_pending() and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.app.processEvents()
            self.assertEqual(edit.text(), "ruanmub")
            self.assertEqual(combo.currentData(), BOARD)
            self.assertTrue(dialog.ok_button.isEnabled())
            combo._commit_popup_row(0)
            self.assertEqual(combo.currentData(), BOARD)
            self.assertEqual(combo.count(), len(TERMINAL_RECIPES))
            edit.setText("普通派派粉")
            self.assertEqual(combo.currentData(), 1400601)
            self.assertEqual(combo.currentData(Qt.ItemDataRole.DisplayRole), "普通派派粉  1★")
            self.assertEqual(combo.choice_model.item_at(combo.choice_model.find_key(1400601)).label, "普通派派粉")
            self.assertEqual(combo.choice_model.item_at(combo.choice_model.find_key(1400601)).grade, 1)
            edit.setText("★")
            self.assertEqual(combo.count(), 0)
            edit.setText("zzzz_nonexistent_item")
            self.assertEqual(combo.count(), 0)
            self.assertIsNone(combo.currentData())
            self.assertTrue(combo.isEnabled())
            self.assertFalse(dialog.ok_button.isEnabled())
            edit.setText("")
            self.assertIsNone(combo.currentData())
            self.assertFalse(dialog.ok_button.isEnabled())
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=inspect_dialog):
            self.tab._rule_dialog()

    def test_searchable_choice_box_keyboard_focus_highlight_and_geometry(self):
        from PySide6.QtWidgets import QScrollArea, QVBoxLayout, QWidget

        from src.gui.home_item_grid import ChoiceItem

        scroll = QScrollArea()
        scroll.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        container = QWidget()
        layout = QVBoxLayout(container)
        combo = SearchableChoiceBox(searchable=True, chinese=True, placeholder="搜索", empty_text="无匹配")
        rows = [
            ChoiceItem(
                key=f"k{i}",
                label=f"普通星临者素肉丸{i}" if i == 0 else f"优质星临者素肉丸{i}",
                norm_label=f"普通星临者素肉丸{i}" if i == 0 else f"优质星临者素肉丸{i}",
            )
            for i in range(12)
        ]
        combo.set_choices(rows, with_icons=False)
        combo.select_key("k1")
        layout.addWidget(combo)
        spacer = QWidget()
        spacer.setFixedHeight(800)
        layout.addWidget(spacer)
        scroll.setWidget(container)
        scroll.resize(400, 200)
        scroll.show()
        self.app.processEvents()
        self.addCleanup(scroll.close)

        edit = combo.lineEdit()
        assert edit is not None
        # 1. Preserve original committed highlight when still matching a non-empty query.
        edit.setText("星临者素肉丸")
        self.assertEqual(combo.currentData(), "k1")
        self.assertTrue(combo.is_popup_visible())

        # 2. Combo-level KeyPress (Down/Up/Enter/Esc) and FocusOut work via Qt's focus proxy.
        QCoreApplication.sendEvent(
            combo, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.NoModifier)
        )
        self.assertEqual(combo.currentData(), "k2")
        QCoreApplication.sendEvent(
            combo, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.NoModifier)
        )
        self.assertEqual(combo.currentData(), "k1")
        QCoreApplication.sendEvent(
            combo, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        )
        self.assertFalse(combo.is_popup_visible())
        self.assertEqual(combo.currentData(), "k1")
        self.assertEqual(edit.text(), "优质星临者素肉丸1")

        # Typing + Enter on combo commits highlighted item.
        edit.setText("素肉丸3")
        self.assertTrue(combo.is_popup_visible())
        self.assertEqual(combo.currentData(), "k3")
        QCoreApplication.sendEvent(
            combo, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
        )
        self.assertFalse(combo.is_popup_visible())
        self.assertEqual(combo.currentData(), "k3")
        self.assertEqual(edit.text(), "优质星临者素肉丸3")

        # Typing + FocusOut on combo closes popup and commits highlighted match.
        edit.setText("素肉丸4")
        self.assertTrue(combo.is_popup_visible())
        QCoreApplication.sendEvent(combo, QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.TabFocusReason))
        self.assertFalse(combo.is_popup_visible())
        self.assertEqual(combo.currentData(), "k4")
        self.assertEqual(edit.text(), "优质星临者素肉丸4")

        # 3. Scrolling an enclosing QScrollArea hides the open popup.
        combo.showPopup()
        self.assertTrue(combo.is_popup_visible())
        scroll.verticalScrollBar().setValue(40)
        self.assertFalse(combo.is_popup_visible())

        # 4. Constrained screen geometry shrinks popup to the larger side without overlapping anchor.
        fake_screen = SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 800, 600))
        with (
            patch.object(combo, "screen", return_value=fake_screen),
            patch.object(combo, "mapToGlobal", return_value=QPoint(100, 300)),
            patch.object(combo, "height", return_value=32),
            patch.object(combo, "width", return_value=240),
        ):
            self.assertTrue(combo._search_popup.sync_content(combo))
            pop_geo = combo._search_popup.geometry()
            anchor_geo = QRect(100, 300, 240, 32)
            self.assertFalse(pop_geo.intersects(anchor_geo))
            self.assertTrue(QRect(0, 0, 800, 600).contains(pop_geo))


class ForgeCascadeAndLocaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["terminal-test", "-platform", "offscreen"])

    def test_cascading_dropdown_supports_two_three_and_four_levels(self):
        three_cfg: dict[str, object] = {"equip": "equip_50016"}
        three_editor = GroupedDropDownEditor(
            {"equip": "desc"},
            three_cfg,
            "equip",
            EQUIPMENT_OPTION_GROUPS,
            EQUIPMENT_OPTION_LABELS,
        )
        self.addCleanup(three_editor.deleteLater)
        self.assertEqual(three_editor.button.text(), "历战勇士之剑")
        root_menu = three_editor.button.menu()
        assert isinstance(root_menu, QMenu)
        slot_menus = {action.text(): action.menu() for action in root_menu.actions()}
        self.assertEqual(list(slot_menus), ["武器", "上装", "下装", "头饰", "手饰"])
        leaf_actions = []
        for slot_name, slot_menu in slot_menus.items():
            assert isinstance(slot_menu, QMenu)
            group_menus = {action.text(): action.menu() for action in slot_menu.actions()}
            self.assertEqual(list(group_menus), list(EQUIPMENT_OPTION_GROUPS[slot_name]))
            for group_menu in group_menus.values():
                assert isinstance(group_menu, QMenu)
                leaf_actions.extend(group_menu.actions())
        self.assertEqual(len(leaf_actions), 132)
        self.assertEqual([action.data() for action in leaf_actions], list(EQUIPMENT_TARGETS))

        handwear_menu = slot_menus["手饰"]
        assert isinstance(handwear_menu, QMenu)
        valor_menu = next(a.menu() for a in handwear_menu.actions() if a.text() == "陷阵勇志")
        assert isinstance(valor_menu, QMenu)
        cloud_action = next(a for a in valor_menu.actions() if a.text() == "云霞涌")
        cloud_action.trigger()
        self.assertEqual(three_cfg["equip"], "equip_50045")
        self.assertEqual(three_editor.button.text(), "云霞涌")

        two_cfg: dict[str, object] = {"recipe": "azure_thunder_guard_1"}
        two_editor = GroupedDropDownEditor(
            {"recipe": "desc"},
            two_cfg,
            "recipe",
            FORGING_OPTION_GROUPS,
            FORGING_OPTION_LABELS,
        )
        self.addCleanup(two_editor.deleteLater)
        two_menu = two_editor.button.menu()
        assert isinstance(two_menu, QMenu)
        gale_sub = next(a.menu() for a in two_menu.actions() if a.text() == "长风之护")
        assert isinstance(gale_sub, QMenu)
        gale_sub.actions()[0].trigger()
        self.assertEqual(two_cfg["recipe"], "gale_guard_4")
        self.assertEqual(two_editor.button.text(), "长风之护 IV")

        four_cfg: dict[str, object] = {"k": "v1"}
        four_editor = GroupedDropDownEditor(
            None,
            four_cfg,
            "k",
            {"L1": {"L2": {"L3": ["v1", "v2"]}}},
            {"v1": "选项一", "v2": "选项二"},
        )
        self.addCleanup(four_editor.deleteLater)
        four_menu = four_editor.button.menu()
        assert isinstance(four_menu, QMenu)
        l1 = four_menu.actions()[0].menu()
        assert isinstance(l1, QMenu)
        l2 = l1.actions()[0].menu()
        assert isinstance(l2, QMenu)
        l3 = l2.actions()[0].menu()
        assert isinstance(l3, QMenu)
        l3.actions()[1].trigger()
        self.assertEqual(four_cfg["k"], "v2")
        self.assertEqual(four_editor.button.text(), "选项二")

    def test_forge_runner_notifies_super_queue_session_progress(self):
        member = Member("task", "dummy", stall_timeout=900)
        queue = Scheduler(State(Plan((member,), production=False)))
        run = queue.acquire(member.id, 10.0)
        clock = 0.0
        host = Mock(active_time=lambda: clock)
        session = MemberSession(host, queue, run)
        clock = 500.0
        session.check()
        self.assertEqual(run.idle, 500.0)
        task = HomeInventoryTask(Mock(), SimpleNamespace(tr=str))
        task.__dict__["queue_context"] = session
        ForgeRunner(task)._notify_queue_progress()
        self.assertEqual(run.idle, 0.0)
        self.assertEqual(run.active, 500.0)

    def test_all_six_locales_translate_terminal_equipment_ui_slots_groups_statuses_and_132_items(self):
        second_level_groups = {group for sub in EQUIPMENT_OPTION_GROUPS.values() for group in sub}
        required_msgids = (
            {
                "道具",
                "装备",
                "全部分类",
                "全部建筑",
                "全部部位",
                "全部套装",
                "全部稀有度",
                "搜索装备、套装、全拼或首字母",
                "搜索装备或套装",
                "共 {count} 件装备",
                "没有匹配的装备",
                "制作时按目标部位自动盘点",
                "上次盘点",
                "上次盘点 {count}",
                "首选配方",
                "道具制作",
                "装备制作",
                "编辑装备请求",
                "已入包 {done} / {quantity}",
                "在开工盘点的起始件数基础上新增制作，新入包满设定件数即停，不消耗织造图谱。",
                "配方",
                "掉率",
                "微粒消耗",
                "装备锻造",
                "正在盘点并锻造目标装备…",
                "正在锻造目标装备…",
                "已停止。未完成的装备请求已保留。",
                "{status}，已保留装备请求。",
                "部分装备未能完成，已保留请求。",
                "部分请求原料不足或未解锁，已保留请求。",
                "道具按背包净增量确认；装备在开工盘点的起始件数基础上按新增入包件数核销。",
                "装备在开工盘点的起始件数基础上按新增入包件数核销。双击装备行可修改数量。",
                "还没有制作请求。请在道具或装备页选择目标。",
                "锻造铺",
            }
            | {status.value for status in ForgeStatus}
            | set(EQUIPMENT_SLOTS.values())
            | set(EQUIPMENT_RARITIES.values())
            | set(ITEM_RARITIES.values())
            | set(UNSET_EQUIPMENT_GROUPS.values())
            | {name for name, _ in ITEM_BAG_CATEGORIES}
            | {building.display_name for building in TERMINAL_BUILDINGS}
            | second_level_groups
            | set(FORGING_OPTION_LABELS.values())
            | set(EQUIPMENT_OPTION_LABELS.values())
        )
        for locale in ("zh_CN", "zh_TW", "en_US", "es_ES", "ja_JP", "ko_KR"):
            with self.subTest(locale=locale):
                po = polib.pofile(f"i18n/{locale}/LC_MESSAGES/ok.po")
                catalog = {entry.msgid: entry.msgstr for entry in po if entry.msgid}
                missing = sorted(msgid for msgid in required_msgids if not catalog.get(msgid))
                self.assertEqual(missing, [], f"Missing or empty translations in {locale}: {missing[:5]}")

        ja_po = polib.pofile("i18n/ja_JP/LC_MESSAGES/ok.po")
        ja_catalog = {entry.msgid: entry.msgstr for entry in ja_po if entry.msgid}
        self.assertEqual(
            {slot: ja_catalog[slot] for slot in ("武器", "上装", "下装", "头饰", "手饰")},
            {
                "武器": "武器",
                "上装": "トップス",
                "下装": "ボトムス",
                "头饰": "ヘッドアクセサリー",
                "手饰": "腕飾り",
            },
        )
        self.assertEqual(
            {
                name: ja_catalog[name]
                for name in (
                    "长空协奏",
                    "星月齐音",
                    "藏锋破势",
                    "昂扬巡礼",
                    "行旅磨锋",
                    "陷阵勇志",
                    "摧锋",
                    "隙间锐影",
                    "愈伤的慈悲",
                    "复奏之章",
                )
            },
            {
                "长空协奏": "大空の調べ",
                "星月齐音": "星月の和音",
                "藏锋破势": "秘刃の破勢",
                "昂扬巡礼": "反復の楽章",
                "行旅磨锋": "旅路の錬磨",
                "陷阵勇志": "破陣の勇志",
                "摧锋": "鋒砕き",
                "隙间锐影": "隙をつく影",
                "愈伤的慈悲": "慈悲の光",
                "复奏之章": "反復の奏で",
            },
        )
