import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.data.home_buildings import HomeBuilding
from src.data.home_orders import BACKPACK_ITEMS, FOOD_PRIORITIES, ITEM_RECIPES, TERMINAL_RECIPES, output_ids
from src.data.home_tabs import Order, equip_tab_items
from src.home import scheduler
from src.home.forge import ForgeRecipeLockedError
from src.home.production import InsufficientMaterials, StartedBatch
from src.home.reading import HomeReadError
from src.home.scheduler import (
    max_craftable,
    plan_crafting,
    preview_request,
    refresh_inventory,
    required_items,
    run_once,
)
from src.home.terminal import CONSUMERS, HomeTerminal, RevisionChanged, VirtualRecipe, available_stock
from src.tasks.onetime.home_inventory_task import read_rules, save_rule, update_inventory
from src.tasks.onetime.home_order_task import HomeOrderTask


def snapshot(stock, *orders, kiln=False):
    data = {
        "revision": 0,
        "requests": [],
        "stock": {k: {"last_count": n, "consumed": 0} for k, n in stock.items()},
        "batches": [],
    }
    for item, quantity in orders:
        data = preview_request(data, item, quantity, kiln=kiln)
        data["revision"] += 1
    return data


class PlanTests(unittest.TestCase):
    def test_all_small_combinations_of_target_stock_batch_assignment_and_demand(self):
        checked = 0
        for requested in range(11):
            for producing in range(11):
                for assigned in range(min(requested, producing) + 1):
                    for demand in range(11):
                        state = snapshot({300000: 100, 350000: 0})
                        if assigned:
                            state["requests"].append(
                                {"item": 350000, "id": 1, "quantity": assigned, "remaining": assigned}
                            )
                        if producing:
                            state["batches"].append({"item": 350000, "id": 2, "remaining": producing})
                        if requested > assigned:
                            n = requested - assigned
                            state["requests"].append({"item": 350000, "id": 3, "quantity": n, "remaining": n})
                        state["revision"] = 3
                        if demand:
                            virtual = VirtualRecipe(((350000, demand),), "home.submit_orders")
                            state = preview_request(state, virtual, 1)
                        for stock in range(11):
                            state["stock"][350000]["last_count"] = stock
                            runs, missing = plan_crafting(state)
                            # Independent search for the smallest number satisfying both constraints.
                            n = next(
                                i for i in range(11) if i + assigned >= requested and stock + producing + i >= demand
                            )
                            self.assertEqual(runs[302001], n)
                            self.assertFalse(missing)
                            checked += 1
        self.assertEqual(checked, 61226)

    def plan(self, stock, *orders, kiln=False):
        steps, missing = scheduler._plan(snapshot(stock, *orders, kiln=kiln), True)
        self.assertFalse(missing)
        return steps

    def test_only_graded_recipes_offer_two_priorities_without_creating_stacks(self):
        recipes = {r.recipe_id for r in ITEM_RECIPES.values() if len(r.products) > 1}
        self.assertEqual(len(FOOD_PRIORITIES), 2 * len(recipes))
        self.assertFalse(FOOD_PRIORITIES.keys() & BACKPACK_ITEMS.keys())
        for mode in ("high", "low"):
            self.assertEqual({TERMINAL_RECIPES[k].recipe_id for k, v in FOOD_PRIORITIES.items() if v == mode}, recipes)
        for key in FOOD_PRIORITIES:
            self.assertTrue(all(ITEM_RECIPES[k] is TERMINAL_RECIPES[key] for k in output_ids(key)))

    def test_exact_weighted_average_prefers_matching_stacks_then_splits(self):
        same = {1400504: 2, 1400404: 4, 1400304: 2, 400604: 2}
        mixed = {1400505: 2, 1400403: 4, 1400304: 2, 400605: 2}
        stock = Counter(same) + Counter(mixed)
        self.assertEqual(self.plan(stock, (9001404, 1))[0].costs(), same)
        self.assertEqual([s.costs() for s in self.plan(stock, (9001404, 2))], [same, mixed])
        uncertain = {1400502: 2, 1400404: 4, 1400305: 2, 400603: 2}
        self.assertTrue(plan_crafting(snapshot(uncertain, (9001403, 1)))[1])

    def test_sides_and_milling_reserve_each_raw_stack_once(self):
        stock = {1400603: 4, 1400104: 6, 1400205: 4, 308000: 1}
        self.assertEqual(self.plan(stock, (9002604, 1))[0].costs(), stock)
        stock.pop(308000)
        self.assertEqual(plan_crafting(snapshot(stock, (9002604, 1)))[1], {308000: 1})
        self.assertEqual(
            {s.item: s.runs for s in self.plan({400701: 6, 400204: 4}, (9001703, 1))}, {1400301: 2, 9001703: 1}
        )
        crop = {400701: 6, 306000: 2, 360005: 1}
        self.assertEqual(plan_crafting(snapshot(crop, (9005801, 1)))[1], {400701: 2})
        self.plan({**crop, 400701: 8}, (9005801, 1))

    def test_two_complementary_mixtures_replace_a_stranded_same_grade_batch(self):
        stock = {400201: 1, 400202: 1, 400501: 1, 400502: 1, 400702: 1, 400703: 2}
        steps = self.plan(stock, (9004202, 2))
        self.assertEqual(sum((s.costs() for s in steps), Counter()), Counter(stock) - Counter({400702: 1}))

    def test_tight_four_slot_inventory_uses_all_twenty_exact_servings(self):
        stock = {}
        for base, cost, counts in (
            (1400500, 2, (3, 5, 5, 2, 5)),
            (1400400, 4, (1, 4, 10, 5, 0)),
            (1400300, 2, (3, 5, 9, 3, 0)),
            (400600, 2, (3, 3, 2, 6, 6)),
        ):
            stock.update({base + i: cost * n for i, n in enumerate(counts, 1) if n})
        steps = self.plan(stock, (9001403, 20))
        used = Counter()
        for step in steps:
            self.assertEqual(sum(BACKPACK_ITEMS[k].grade * n for k, n in step.inputs), 30)
            used.update({k: n * step.runs for k, n in step.inputs})
        self.assertEqual(used, stock)
        self.assertEqual(sum(step.runs for step in steps), 20)

    def test_game_priority_consumes_ready_flour_and_real_grades_in_order(self):
        bread = next(k for k, v in FOOD_PRIORITIES.items() if v == "high" and 9000101 in output_ids(k))
        self.assertEqual(
            [s.costs() for s in self.plan({1400105: 6, 1400102: 6, 400105: 18}, (bread, 2))],
            [{1400105: 6}, {1400102: 6}],
        )
        self.assertEqual({s.item: s.runs for s in self.plan({400103: 18}, (bread, 1))}, {1400103: 6, bread: 1})
        low, high = {400201: 1, 400501: 1, 400701: 1}, {400205: 1, 400503: 1, 400704: 1}
        for key, mode in FOOD_PRIORITIES.items():
            if 9004201 in output_ids(key):
                batches = self.plan(low | high, (key, 2))
                self.assertEqual([s.costs() for s in batches], [low, high] if mode == "low" else [high, low])
                split = self.plan(low | high, (key, 1), (9004201, 1))
                self.assertEqual(next(s.costs() for s in split if s.item == key), high)

    def test_reserve_wood_before_alternatives_regardless_of_order(self):
        orders = [(350006, 4), (350000, 1), (350001, 1)]
        for seq in (orders, orders[::-1]):
            steps = self.plan({300000: 4, 300001: 6}, *seq)
            self.assertEqual(
                [(s.inputs, s.runs) for s in steps if s.item == 350006], [(((300000, 1),), 1), (((300001, 1),), 3)]
            )

    def test_kiln_scoped_by_request_and_real_particle_stack(self):
        data = snapshot({302001: 30, 302011: 6}, (313002, 1))
        self.assertEqual(plan_crafting(data)[1], {302002: 3})
        both = preview_request(data, 313002, 1, kiln=True)
        self.assertEqual(plan_crafting(both), ({308002: 2, 307001: 3}, {302002: 3}))
        ore = {303000: 81, 350006: 1, 700: 18, 708: 21}
        self.assertTrue(plan_crafting(snapshot(ore, (353005, 1)))[1])
        steps = self.plan(ore, (353005, 1), kiln=True)
        costs = Counter()
        for step in steps:
            costs.update({k: n * step.runs for k, n in step.inputs})
        self.assertEqual((costs[700], costs[708], costs[-1]), (18, 21, 0))
        self.assertEqual(
            plan_crafting(snapshot(ore, (353005, 1), kiln=True))[0], {303001: 27, 303002: 9, 303003: 3, 304005: 1}
        )
        self.assertEqual(max_craftable(snapshot(ore), 353005, kiln=True), 1)
        self.assertEqual(max_craftable(snapshot({**ore, 700: 17}), 353005, kiln=True), 0)

    def test_existing_targets_supplied_as_materials_and_vice_versa(self):
        state = snapshot({350000: 4, 300000: 18}, (1200001, 2))
        self.assertEqual(max_craftable(state, 350000), 6)
        before = plan_crafting(state)
        self.assertEqual(before, ({302001: 6, 800001: 2}, {}))
        self.assertEqual(plan_crafting(preview_request(state, 350000, 6)), before)
        order = VirtualRecipe(((350000, 4), (350000, 3), (1200001, 1)), "home.submit_orders")
        state = snapshot({350000: 2, 300000: 30}, (350000, 3), (order, 1))
        virtual = state["requests"][-1]["item"]
        self.assertEqual(plan_crafting(state), ({302001: 10, 800001: 1, virtual: 1}, {}))
        self.assertEqual(required_items(state), {300000, 350000, 1200001})

    def test_forge_uses_batches_not_probability_and_expands_missing_intermediates(self):
        materials = {50045: 3, 353012: 16, 313011: 5, 353002: 10, 702: 400, 305902: 15}
        state = snapshot(materials, (50045, 2))
        self.assertEqual(plan_crafting(state), ({7: 2, 309001: 5}, {}))
        self.assertEqual(plan_crafting(state, include_equipment=False), ({}, {}))
        self.assertEqual(max_craftable(snapshot(materials), 50045), 2)
        abundant = {k: n * 5 for k, n in materials.items()}
        self.assertEqual(max_craftable(snapshot(abundant), 50045), 10)
        self.assertEqual(plan_crafting(snapshot(abundant, (50045, 10)))[0][7], 4)

    def test_capacity_splits_each_of_two_independent_forge_slots_only_once(self):
        # Recipe 16 alone produces 50133. Three gem stacks and both ingots can all contribute.
        stock = {313011: 50, 701: 4000, 353007: 48, 353012: 36, 303018: 12, 353002: 40, 353005: 40}
        self.assertEqual(max_craftable(snapshot(stock), 50133), 6)
        self.assertEqual(max_craftable(snapshot({**stock, 353005: 30}), 50133), 5)
        self.assertEqual(max_craftable(snapshot({**stock, 353012: 24}), 50133), 5)

    def test_single_forge_batch_covers_two_possible_targets(self):
        state = snapshot({313011: 10, 353002: 10, 702: 400, 353012: 16}, (50045, 2), (50028, 1))
        self.assertEqual(plan_crafting(state), ({7: 2}, {}))


class SchedulingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "terminal.json"
        self.enterContext(patch("src.home.terminal.HOME_TERMINAL_FILE", self.path))
        self.enterContext(
            patch("src.tasks.onetime.home_inventory_task.HOME_RULES_FILE", self.path.with_name("rules.json"))
        )
        self.consume = Mock()
        self.enterContext(patch.dict(CONSUMERS, test=self.consume))
        self.t = HomeTerminal("")
        self.task = Mock(current_account_id="", tr=str)
        self.task.loop.side_effect = lambda *a, **kw: iter(range(25))
        self.claim = self.enterContext(patch("src.home.scheduler.claim_home"))
        self.scan = self.enterContext(patch("src.home.scheduler.HomeInventory")).return_value.scan_tabs
        self.nav = self.enterContext(patch("src.home.scheduler.BuildingNavigator")).return_value
        self.nav.task = self.task
        self.nav.index_buildings.return_value = SimpleNamespace(
            locations={b: [(0, object())] for b in HomeBuilding}, page=0
        )
        self.panel = self.enterContext(patch("src.home.scheduler.ProductionPanel")).return_value
        self.panel.read_queue.return_value = (object(), 4)
        self.forge = self.enterContext(patch("src.home.scheduler.ForgePanel")).return_value
        self.forge.read_queue.return_value = (object(), 4, [])
        self.scanned = set()

    def load(self, counts):
        self.t.apply_scan(self.t.read()["revision"], counts, 1)
        self.scanned.update(counts)

    def once(self, **kwargs):
        return run_once(self.task, self.t, scanned=self.scanned, **kwargs)

    def test_empty_scope_and_wrong_account_never_touch_game(self):
        self.assertEqual(self.once(), ("done", None))
        self.t.add_request(50045, 1)
        self.assertEqual(self.once(include_equipment=False), ("done", None))
        with self.assertRaises(RuntimeError):
            run_once(self.task, HomeTerminal("named"))
        self.claim.assert_not_called()
        self.nav.index_buildings.assert_not_called()

    def test_previews_and_scans_never_call_consumer_and_duplicate_rows_need_sum(self):
        recipe = VirtualRecipe(((350000, 4), (350000, 3)), "test")
        self.assertEqual(plan_crafting(preview_request(self.t.read(), recipe, 1))[1], {300000: 21})
        self.assertFalse(self.path.exists())
        self.t.add_request(recipe, 1)
        self.scan.return_value = {300000: 0, 350000: 6}
        self.assertEqual(self.once()[1][0], "materials")
        self.consume.assert_not_called()
        self.nav.index_buildings.assert_not_called()
        self.scan.return_value = {300000: 0, 350000: 7}
        refresh_inventory(self.task, self.t, {350000}, scanned=self.scanned, collected_at=1)
        self.claim.assert_called_once()
        self.consume.assert_not_called()

        def deliver(task, inputs, confirm):
            self.assertEqual(inputs, {0: (350000, 4), 1: (350000, 3)})
            with self.assertRaises(TypeError):
                inputs[1] = (350000, 1)
            for bad in ([], [0, 0], [True], [-1], [2]):
                with self.assertRaises(ValueError):
                    confirm(bad)
            confirm([1, 0])
            with self.assertRaises(ValueError):
                confirm([0])

        self.consume.side_effect = deliver
        self.assertEqual(self.once(), ("done", None))
        self.assertFalse(self.scanned)
        self.t = HomeTerminal("")
        self.assertEqual(self.once(), ("done", None))
        self.assertEqual(available_stock(self.t.read())[350000], 0)
        self.consume.assert_called_once()
        with self.assertRaises(ValueError):
            self.consume.call_args.args[2]([0])

    def test_partial_consumer_restarts_with_only_original_pending_indices(self):
        self.load({300000: 0, 350000: 8})
        recipe = VirtualRecipe(((350000, 4), (350000, 4)), "test")
        rid = self.t.add_request(recipe, 1, owner="same")

        def first(task, inputs, confirm):
            confirm([0])
            raise RuntimeError("interrupted")

        self.consume.side_effect = first
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.once()
        self.assertFalse(self.scanned)
        self.t = HomeTerminal("")
        self.assertEqual(self.t.add_request(recipe, 1, owner="same"), rid)
        self.assertEqual(self.t.read()["requests"][0]["consumed_slots"], [0])
        self.scan.return_value = {300000: 0, 350000: 4}
        self.consume.side_effect = None
        self.assertEqual(self.once()[1][0], "consumption")
        self.assertEqual(self.consume.call_args.args[1], {1: (350000, 4)})
        self.consume.side_effect = lambda task, inputs, confirm: confirm([1])
        self.assertEqual(self.once(), ("done", None))
        self.assertEqual(available_stock(self.t.read())[350000], 0)

    def test_unregistered_after_restart_blocks_only_its_own_dependencies(self):
        self.t.add_request(VirtualRecipe(((350000, 2),), "test"), 1)
        del CONSUMERS["test"]
        self.assertEqual(plan_crafting(self.t.read()), ({}, {}))
        self.assertEqual(self.once()[1][0], "consumer")
        self.claim.assert_not_called()
        self.t.add_request(350000, 1)
        self.load({300000: 9, 350000: 0})
        self.panel.start_batch.return_value = StartedBatch(1, ((300000, 3),))
        self.assertEqual(self.once()[0], "waiting")
        self.assertEqual(self.panel.start_batch.call_args.args[1], 1)

    def test_scan_commit_retries_changed_revision_and_partial_read_preserves_unknown(self):
        self.load({300000: 8, 350000: 3})

        def change(*a, **kw):
            self.t.add_request(350000, 1, owner="test")
            return {350000: self.scan.call_count}

        self.scan.side_effect = change
        updated = refresh_inventory(self.task, self.t, {350000})
        self.assertEqual(updated["stock"][350000]["last_count"], 2)
        self.assertEqual(self.claim.call_count, 2)
        self.scan.side_effect = None
        self.scan.return_value = {350000: 0}
        with self.assertRaises(HomeReadError):
            refresh_inventory(self.task, self.t, {350000, 300000})
        self.assertEqual(available_stock(self.t.read()), {350000: 0, 300000: 8})

    def test_full_building_partial_start_wait_and_late_shortfall(self):
        self.t.add_request(350000, 5)
        self.scan.side_effect = [{300000: 18, 350000: 2}, {300000: 3, 350000: 6}]
        self.panel.read_queue.side_effect = [(None, 0), (object(), 4), (object(), 3)]
        self.panel.start_batch.side_effect = [StartedBatch(n, ((300000, 3),)) for n in (5, 1)]
        with patch("src.home.scheduler.time.time", return_value=100):
            self.assertEqual(self.once(), ("waiting", 115))
            self.assertEqual(
                [call.args[0] for call in self.nav.open.call_args_list], [HomeBuilding.WORKBENCH, HomeBuilding.WORKSHOP]
            )
        self.assertEqual(self.t.read()["requests"][0]["remaining"], 5)
        self.assertEqual(available_stock(self.t.read())[300000], 3)
        self.claim.assert_called_once()
        with patch("src.home.scheduler.time.time", return_value=115):
            self.assertEqual(self.once(), ("waiting", 118))
        self.assertEqual([c.args[1] for c in self.panel.start_batch.call_args_list], [5, 1])
        state = self.t.read()
        self.assertEqual(state["requests"][0]["remaining"], 1)
        self.assertEqual([b["eta_at"] for b in state["batches"]], [118])
        self.assertEqual(available_stock(state)[300000], 0)

    def test_unconfirmed_start_preserves_ledger_and_no_second_attempt(self):
        self.t.add_request(350000, 3)
        self.load({300000: 9, 350000: 0})
        before = self.path.read_bytes()
        self.panel.start_batch.return_value = StartedBatch(0, ())
        self.assertEqual(self.once()[1][0], "start")
        self.panel.start_batch.assert_called_once()
        self.assertEqual(self.path.read_bytes(), before)

    def test_cancel_during_selection_discards_preview(self):
        rid = self.t.add_request(350000, 1)
        self.load({300000: 3, 350000: 0})
        self.panel.open_recipe.side_effect = lambda *args: self.t.cancel_request(rid)
        self.assertEqual(self.once(), ("done", None))
        self.panel.start_batch.assert_not_called()

    def test_insufficient_rescans_once_and_keeps_request(self):
        self.t.add_request(350000, 1)
        self.load({300000: 3, 350000: 0})
        self.panel.start_batch.side_effect = InsufficientMaterials("red")
        self.scan.return_value = {300000: 0}
        self.assertEqual(self.once()[1][0], "materials")
        self.claim.assert_called_once()
        self.panel.start_batch.assert_called_once()
        self.assertTrue(self.t.read()["requests"])

    def test_actual_forge_consumption_and_overlapping_target_waits(self):
        self.t.add_request(50045, 2)
        self.t.add_request(50028, 1)
        stock = dict.fromkeys(required_items(self.t.read()), 0)
        self.load({**stock, 50045: 3, 50028: 1, 313011: 10, 353002: 10, 702: 400, 353012: 16})
        self.forge.start_batch.return_value = StartedBatch(1, ((313011, 5), (353002, 5), (702, 200), (353012, 8)))
        with patch("src.home.scheduler.time.time", return_value=100):
            self.assertEqual(self.once(), ("waiting", 160))
            self.assertEqual(self.forge.start_batch.call_args.args[2], 2)
        self.forge.start_batch.assert_called_once()
        state = self.t.read()
        self.assertEqual((state["batches"][0]["attempts"], state["batches"][0]["received"]), (1, 0))
        self.assertEqual(available_stock(state)[702], 200)
        self.assertEqual([r["remaining"] for r in state["requests"]], [2, 1])

    def test_rule_strict_threshold_per_account_and_once_per_round(self):
        rule = {"enabled": True, "threshold": 10, "quantity": 6, "kiln": False}
        save_rule("", 350000, rule)
        self.assertEqual(read_rules("other"), {})
        issued = set()

        def refresh(n):
            self.scan.return_value = {**dict.fromkeys(BACKPACK_ITEMS, 0), 350000: n}
            return update_inventory(self.task, self.t, issued, self.scanned)["requests"]

        self.assertFalse(refresh(10))
        (row,) = refresh(2)
        self.assertEqual((row["owner"], row["quantity"]), ("rule/350000", 6))
        self.t.cancel_request(row["id"])
        self.assertFalse(refresh(8))
        issued.clear()
        self.assertTrue(refresh(8))
        self.assertFalse(any(kind == "equip" for kind, _ in self.scan.call_args.args[0]))

    def test_no_intermediate_start_for_unaffordable_forge(self):
        self.t.add_request(50045, 1)
        stock = dict.fromkeys(required_items(self.t.read()), 0)
        self.load({**stock, 305902: 15, 353002: 5, 353012: 8})
        self.assertEqual(self.once()[1][0], "materials")
        self.nav.open.assert_not_called()

    def test_confirmed_locked_recipe_switches_candidates_once(self):
        self.t.add_request(50045, 1)
        self.load(dict.fromkeys(required_items(self.t.read()), 1000))
        self.forge.open_recipe.side_effect = ForgeRecipeLockedError("locked")
        self.assertEqual(self.once()[1][0], "locked")
        self.assertEqual([call.args[1].recipe_id for call in self.forge.open_recipe.call_args_list], [7, 8, 19, 6])
        self.forge.start_batch.assert_not_called()
        self.nav.index_buildings.assert_called_once()
        self.nav.open.assert_called_once()
        self.nav.close.assert_called_once()
        self.nav.leave_to_home.assert_called_once()
        self.assertFalse(self.t.read()["batches"])

    def test_ready_order_waits_for_production_and_confirmed_duplicate_cards_resume(self):
        self.task.config = {"自动开始制作并提交": False, "提交普通订单": True}
        stock = {**dict.fromkeys(BACKPACK_ITEMS, 0), 350000: 9}
        self.scan.side_effect = [stock, {**stock, 350000: 8}]
        card = Order(350000, 4)
        with patch("src.tasks.onetime.home_order_task.OrderBoard") as board:
            board.return_value.scan.side_effect = [SimpleNamespace(submitted=1), SimpleNamespace(orders=[card, card])]
            self.assertTrue(HomeOrderTask.run(self.task))
            self.assertTrue(HomeOrderTask.run(self.task))
            self.assertEqual(board.return_value.scan.call_count, 2)
        self.assertEqual(self.claim.call_count, 2)
        (request,) = self.t.read()["requests"]
        self.assertEqual(request["recipe"]["ingredients"], ((350000, 4), (350000, 4)))
        self.scanned.update(stock)

        def submit(*, planned, on_delivery):
            self.assertTrue(all(candidate == card for candidate in planned))
            on_delivery(card)

        with patch("src.home.orders.board.OrderBoard.scan", side_effect=submit) as send:
            self.assertEqual(self.once()[1][0], "consumption")
            self.assertEqual(self.t.read()["requests"][0]["consumed_slots"], [0])
            self.t = HomeTerminal("")
            self.scan.side_effect = None
            self.scan.return_value = {350000: 4, 300000: 0}
            self.assertEqual(self.once(), ("done", None))
            self.assertEqual([c.kwargs["planned"] for c in send.call_args_list], [[card, card], [card]])
        self.assertFalse(self.t.read()["requests"])
        self.assertEqual(available_stock(self.t.read())[350000], 0)

    def test_conflict_after_start_or_consumer_input_is_never_replayed(self):
        self.load({300000: 9, 350000: 4})
        rid = self.t.add_request(350000, 1)
        self.panel.start_batch.return_value = StartedBatch(1, ((300000, 3),))
        with patch.object(self.t, "confirm_start", side_effect=RevisionChanged), self.assertRaises(RevisionChanged):
            self.once()
        self.panel.start_batch.assert_called_once()
        self.t.cancel_request(rid)
        self.t.add_request(VirtualRecipe(((350000, 4),), "test"), 1)
        self.consume.side_effect = lambda task, inputs, confirm: confirm([0])
        with (
            patch.object(self.t, "confirm_consumption", side_effect=RevisionChanged),
            self.assertRaises(RevisionChanged),
        ):
            self.once()
        self.consume.assert_called_once()
        self.assertEqual(available_stock(self.t.read()), {300000: 9, 350000: 4})

    def test_first_relevant_request_excludes_already_covered_work(self):
        self.load({300000: 18, 350000: 0, 300001: 12, 350001: 0})
        rid = self.t.add_request(350000, 1)
        self.t.confirm_start(rid, 350000, TERMINAL_RECIPES[350000], HomeBuilding.WORKBENCH, 1, {300000: 3}, 2**32)
        self.t.add_request(350001, 1)
        self.t.add_request(350000, 1)
        self.panel.start_batch.side_effect = [StartedBatch(1, ((300001, 3),)), StartedBatch(1, ((300000, 3),))]
        self.assertEqual(self.once()[0], "waiting")
        self.assertEqual(
            [c.args[0] for c in self.panel.start_batch.call_args_list],
            [TERMINAL_RECIPES[350001], TERMINAL_RECIPES[350000]],
        )
        self.nav.index_buildings.assert_called_once()
        self.nav.leave_to_home.assert_called_once()

    def test_run_once_batches_same_and_cross_building_without_reindexing(self):
        self.load({300000: 1800, 350000: 0, 300001: 6, 350001: 0})
        self.t.add_request(350000, 600)
        self.t.add_request(350001, 2)
        self.panel.start_batch.side_effect = [
            StartedBatch(500, ((300000, 3),)),
            StartedBatch(100, ((300000, 3),)),
            StartedBatch(2, ((300001, 3),)),
        ]
        with patch("src.home.scheduler.time.time", return_value=100):
            status, eta = self.once()
        self.assertEqual(status, "waiting")
        self.assertGreater(eta, 100)
        self.assertEqual([c.args[1] for c in self.panel.start_batch.call_args_list], [500, 100, 2])
        self.assertEqual(
            [c.args[0] for c in self.nav.open.call_args_list], [HomeBuilding.WORKBENCH, HomeBuilding.WORKSHOP]
        )
        self.nav.index_buildings.assert_called_once()
        self.assertEqual(self.nav.close.call_count, 2)
        self.nav.leave_to_home.assert_called_once()
        self.assertEqual(len(self.t.read()["batches"]), 3)

    def test_run_once_runs_building_and_ready_consumer_in_one_visit(self):
        self.load({300000: 3, 350000: 0, 301000: 0, 351000: 2})
        self.t.add_request(350000, 1)
        self.t.add_request(VirtualRecipe(((351000, 2),), "test"), 1)
        self.panel.start_batch.return_value = StartedBatch(1, ((300000, 3),))
        self.consume.side_effect = lambda task, inputs, confirm: confirm([0])
        self.scan.return_value = {300000: 0, 350000: 0, 351000: 0}
        with patch("src.home.scheduler.time.time", return_value=100):
            self.assertEqual(self.once(), ("waiting", 100 + TERMINAL_RECIPES[350000].seconds))
        self.consume.assert_called_once()
        self.nav.leave_to_home.assert_called_once()
        self.assertEqual([r["item"] for r in self.t.read()["requests"]], [350000])

    def test_run_production_finishes_own_request_despite_unrelated_blocked_request(self):
        from src.tasks.onetime.home_inventory_task import run_production

        self.load({300000: 0, 350000: 0, 301000: 0, 351000: 2})
        self.t.add_request(350000, 1)
        rid = self.t.add_request(VirtualRecipe(((351000, 2),), "test"), 1)
        self.consume.side_effect = lambda task, inputs, confirm: confirm([0])
        self.scan.return_value = {300000: 0, 350000: 0}
        self.assertTrue(run_production(self.task, self.t, self.scanned, request_id=rid, include_equipment=False))
        self.assertEqual([r["item"] for r in self.t.read()["requests"]], [350000])

    def test_equipment_scan_reads_whole_slot_tab_and_reuses_sibling_stock(self):
        slot5 = equip_tab_items(5)
        self.t.add_request(50045, 1)
        mats = {k: 0 for k in required_items(self.t.read()) if k in BACKPACK_ITEMS}
        slot5_counts = {**dict.fromkeys(slot5, 0), 50045: 3, 50046: 2}
        self.scan.return_value = {**mats, **slot5_counts}
        self.assertEqual(self.once()[1][0], "materials")
        self.assertIn(("equip", 5), self.scan.call_args.args[0])
        self.assertTrue(slot5.issubset(self.scanned))
        self.assertEqual(available_stock(self.t.read())[50046], 2)
        # Adding a sibling request in the same slot does not re-open the backpack if its materials are already scanned.
        self.t.add_request(50046, 1)
        extra_mats = {k: 0 for k in required_items(self.t.read()) if k in BACKPACK_ITEMS and k not in self.scanned}
        if extra_mats:
            self.load(extra_mats)
        self.scan.reset_mock()
        self.assertEqual(self.once()[1][0], "materials")
        self.scan.assert_not_called()

    def test_claim_home_invalidates_unscanned_cross_slot_forge_outputs(self):
        # 1) Late request added AFTER batch B1 expires in the same scanned session must rescan its slot.
        slot4 = equip_tab_items(4)
        slot5 = equip_tab_items(5)
        self.t.add_request(50028, 1)  # slot 4 (头饰), primary target of recipe 7 (which also drops slot 5 50045)
        base_mats = dict.fromkeys(required_items(self.t.read()), 0)
        self.load(
            {
                **base_mats,
                **dict.fromkeys(slot4, 0),
                **dict.fromkeys(slot5, 0),
                50028: 1,
                50045: 3,
                313011: 10,
                353002: 10,
                702: 400,
                353012: 16,
            }
        )
        self.forge.start_batch.return_value = StartedBatch(1, ((313011, 5), (353002, 5), (702, 200), (353012, 8)))
        with patch("src.home.scheduler.time.time", return_value=100):
            self.assertEqual(self.once(), ("waiting", 160))

        # At t=160 B1 expires. claim_home collects a cross-slot 50045 drop, while scan_tabs only reads slot 4 + mats.
        self.scan.return_value = {
            313011: 5,
            353002: 5,
            702: 200,
            353012: 8,
            **dict.fromkeys(slot4, 0),
            50028: 2,
        }
        with patch("src.home.scheduler.time.time", return_value=160):
            self.assertEqual(self.once(), ("done", None))
        # 50045 was in recipe 7's drop pool and NOT rescanned -> must be evicted from scanned!
        self.assertNotIn(50045, self.scanned)
        self.assertTrue(slot4.issubset(self.scanned))

        # Now add a new request for 50045; run_once must rescan slot 5 (baseline 4) before starting B2.
        self.t.add_request(50045, 1)
        self.scan.reset_mock()
        self.scan.return_value = {
            **dict.fromkeys((k for k in required_items(self.t.read()) if k in BACKPACK_ITEMS), 0),
            313011: 5,
            353002: 5,
            702: 200,
            353012: 8,
            **dict.fromkeys(slot5, 0),
            50045: 4,
        }
        with patch("src.home.scheduler.time.time", return_value=170):
            self.assertEqual(self.once(), ("waiting", 230))
        self.assertIn(("equip", 5), self.scan.call_args.args[0])
        self.assertEqual(available_stock(self.t.read())[50045], 4)
        self.assertEqual(self.t.read()["requests"][0]["remaining"], 1)

    def test_due_forging_batch_rescans_late_cross_slot_request_without_crediting_it(self):
        # 2) Late request R3 (id > B1.id) already exists when B1 expires -> single backpack visit updates R3's baseline
        # without crediting B1's drop to R3.
        slot4 = equip_tab_items(4)
        slot5 = equip_tab_items(5)
        self.t.add_request(50028, 1)
        base_mats = dict.fromkeys(required_items(self.t.read()), 0)
        self.load(
            {
                **base_mats,
                **dict.fromkeys(slot4, 0),
                **dict.fromkeys(slot5, 0),
                50028: 1,
                50045: 3,
                313011: 10,
                353002: 10,
                702: 400,
                353012: 16,
            }
        )
        self.forge.start_batch.return_value = StartedBatch(1, ((313011, 5), (353002, 5), (702, 200), (353012, 8)))
        with patch("src.home.scheduler.time.time", return_value=100):
            self.assertEqual(self.once(), ("waiting", 160))

        # Add R3 for 50045 AFTER B1 started (50045 is already in self.scanned from slot5!).
        self.t.add_request(50045, 1)
        self.assertIn(50045, self.scanned)
        extra_mats = {k: 0 for k in required_items(self.t.read()) if k in BACKPACK_ITEMS and k not in self.scanned}
        if extra_mats:
            self.load(extra_mats)

        # B1 expires at t=160 and dropped 1x 50028 + 1x 50045; both slot 4 and slot 5 are scanned in one visit.
        self.scan.return_value = {
            313011: 5,
            353002: 5,
            702: 200,
            353012: 8,
            **dict.fromkeys(slot4, 0),
            50028: 2,
            **dict.fromkeys(slot5, 0),
            50045: 4,
        }
        with patch("src.home.scheduler.time.time", return_value=160):
            self.assertEqual(self.once(), ("waiting", 220))
        self.scan.assert_called_once()
        self.assertTrue({("equip", 4), ("equip", 5)}.issubset(self.scan.call_args.args[0]))
        state = self.t.read()
        self.assertEqual([(r["item"], r["remaining"]) for r in state["requests"]], [(50045, 1)])
        self.assertEqual(available_stock(state)[50045], 4)
