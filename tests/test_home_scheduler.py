import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.data.home_buildings import HomeBuilding
from src.data.home_orders import BACKPACK_ITEMS, FOOD_PRIORITIES, ITEM_RECIPES, TERMINAL_RECIPES, output_ids
from src.data.home_tabs import Order, equip_tab_items
from src.home import planner, scheduler
from src.home.forge import ForgeRecipeLockedError, ForgeTargetingOccupiedError
from src.home.production import InsufficientMaterials, RecipeNotFoundError, StartedBatch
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
from src.tasks.daily.daily_task_runner import DailyTaskRunner
from src.tasks.daily.home_config import HomeSettings
from src.tasks.home_production import ProductionJob, run_production
from src.tasks.onetime.home_daily_task import HomeDailyTask
from src.tasks.onetime.home_inventory_task import read_rules, save_rule, update_inventory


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
        result = planner.plan(snapshot(stock, *orders, kiln=kiln), lightweight=True)
        steps, missing = result.steps, result.missing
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

    def tight_stock(self):
        stock = {}
        for base, cost, counts in (
            (1400500, 2, (3, 5, 5, 2, 5)),
            (1400400, 4, (1, 4, 10, 5, 0)),
            (1400300, 2, (3, 5, 9, 3, 0)),
            (400600, 2, (3, 3, 2, 6, 6)),
        ):
            stock.update({base + i: cost * n for i, n in enumerate(counts, 1) if n})
        return stock

    def test_tight_four_slot_execution_preserves_remaining_mix(self):
        stock = Counter(self.tight_stock())
        building = TERMINAL_RECIPES[9001403].buildings[0]
        obs = {(building, 0): scheduler.BuildingObservation(building, 0, 0, Mock(), 4)}
        done = 0
        while done < 20:
            result = planner.plan(snapshot(stock, (9001403, 20 - done)), executing=True, observations=obs)
            self.assertFalse(result.missing)
            self.assertEqual(sum(s.runs for s in result.steps), 20 - done)
            cursor = 0
            for step in result.steps[:4]:
                self.assertEqual(step.item, 9001403)
                self.assertEqual(step.start, cursor)
                cursor = step.end
                stock.subtract({k: n * step.runs for k, n in step.costs().items()})
                self.assertTrue(all(n >= 0 for n in stock.values()))
                done += step.runs
        self.assertEqual(done, 20)
        self.assertFalse(stock.total())

    def test_tight_four_slot_inventory_uses_all_twenty_exact_servings(self):
        stock = self.tight_stock()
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

    def test_forge_fills_four_slots_with_single_combo_and_expands_missing_intermediates(self):
        materials = {50045: 3, 353012: 16, 313011: 5, 353002: 10, 702: 400, 305902: 15}
        state = snapshot(materials, (50045, 2))
        self.assertEqual(plan_crafting(state), ({7: 2, 309001: 5}, {}))
        self.assertEqual(plan_crafting(state, include_equipment=False), ({}, {}))
        self.assertEqual(max_craftable(snapshot(materials), 50045), 2)
        abundant = {k: n * 5 for k, n in materials.items()}
        self.assertEqual(max_craftable(snapshot(abundant), 50045), 10)
        self.assertEqual(plan_crafting(snapshot(abundant, (50045, 1)))[0][7], 4)
        self.assertEqual(plan_crafting(snapshot(abundant, (50045, 10)))[0][7], 4)
        # Post-processing expands the chosen single stack without switching stacks (353007 costs 24/run);
        # ready_forging picks best ready single stack (353012: 3 runs), while capacity mixes 1 + 3 = 4.
        split_stock = {313011: 20, 313002: 20, 704: 1600, 353007: 24, 353012: 36, 50139: 0}
        split_snap = snapshot(split_stock, (50139, 1))
        split_plan = planner.plan(split_snap, lightweight=True)
        self.assertFalse(split_plan.missing)
        self.assertEqual([(s.item, s.runs) for s in split_plan.steps], [(50139, 1)])
        self.assertEqual(next(planner.ready_forging(split_snap, set())).runs, 3)
        self.assertEqual(max_craftable(snapshot(split_stock), 50139), 4)
        # When the chosen stack (353007) has surplus for 2 runs (48), post-processing fills to 2 runs.
        self.assertEqual(plan_crafting(snapshot({**split_stock, 353007: 48}, (50139, 1)))[0][17], 2)

    def test_same_pool_equipment_fills_four_slots_and_preserves_max_craftable(self):
        stock = {313011: 500, 313002: 500, 704: 20000, 353012: 500, 50139: 0, 50138: 0}
        one = snapshot(stock, (50139, 1))
        self.assertEqual(plan_crafting(one), ({17: 4}, {}))
        self.assertEqual(plan_crafting(snapshot(stock, (50139, 1), (50138, 3))), ({17: 4}, {}))
        self.assertEqual(max_craftable(one, 50138), 37)
        self.assertEqual(max_craftable(one, 50139), 37)
        both_ab = snapshot(stock, (50139, 1), (50138, 1))
        both_ba = snapshot(stock, (50138, 1), (50139, 1))
        self.assertEqual(max_craftable(both_ab, 50138), 37)
        self.assertEqual(max_craftable(both_ab, 50139), 37)
        self.assertEqual(max_craftable(both_ba, 50138), 37)
        self.assertEqual(max_craftable(both_ba, 50139), 37)
        # In-flight forging batch already deducted its consumed stock; remaining capacity stays accurate.
        in_flight = snapshot(stock, (50139, 1))
        for key, cost in ((313011, 20), (313002, 20), (704, 1600), (353012, 48)):
            in_flight["stock"][key]["consumed"] = cost
        in_flight["revision"] += 1
        in_flight["batches"].append(
            {
                "id": in_flight["revision"],
                "item": 50139,
                "building": "forge",
                "recipe_id": 17,
                "attempts": 4,
                "received": 0,
                "eta_at": 1000.0,
            }
        )
        self.assertEqual(max_craftable(in_flight, 50138), 37)
        self.assertEqual(max_craftable(in_flight, 50139), 37)

    def test_execution_keeps_only_ordinary_intermediates(self):
        state = snapshot({353012: 16, 313011: 5, 353002: 10, 702: 400, 305902: 15}, (50045, 2))
        result = planner.plan(state, executing=True)
        self.assertEqual([(s.key, s.runs) for s in result.steps], [(309001, 5)])
        self.assertNotIn(HomeBuilding.FORGE, {s.building for s in result.steps})
        self.assertFalse(planner.production_steps(state, False, set()))
        self.assertFalse(planner.plan(state, False, executing=True).steps)

    def test_capacity_splits_each_of_two_independent_forge_slots_only_once(self):
        # Recipe 16 alone produces 50133. Three gem stacks and both ingots can all contribute.
        stock = {313011: 50, 701: 4000, 353007: 48, 353012: 36, 303018: 12, 353002: 40, 353005: 40}
        self.assertEqual(max_craftable(snapshot(stock), 50133), 6)
        self.assertEqual(max_craftable(snapshot({**stock, 353005: 30}), 50133), 5)
        self.assertEqual(max_craftable(snapshot({**stock, 353012: 24}), 50133), 5)

    def test_later_forge_runs_cannot_jump_an_intervening_order(self):
        stock = {313011: 10, 353002: 10, 702: 400, 353012: 16}
        state = snapshot(stock, (50045, 1), (1200019, 1), (50045, 1))
        self.assertEqual(next(planner.ready_forging(state, set())).runs, 1)
        # When surplus exceeds intervening 1200019's 5 ingots, ready_forging fills up to 4 slots from surplus.
        plenty = {313011: 25, 353002: 25, 702: 1000, 353012: 40}
        self.assertEqual(next(planner.ready_forging(snapshot(plenty, (50045, 1), (1200019, 1)), set())).runs, 4)
        self.assertEqual(next(planner.ready_forging(snapshot(plenty, (1200019, 1), (50045, 1)), set())).runs, 4)

    def test_single_forge_batch_covers_two_possible_targets(self):
        state = snapshot({313011: 10, 353002: 10, 702: 400, 353012: 16}, (50045, 2), (50028, 1))
        self.assertEqual(plan_crafting(state), ({7: 2}, {}))


class SchedulingTests(unittest.TestCase):
    def setUp(self):
        # 本组验证调度和账本状态。固定求解器每次检查的耗时，避免机器负载耗尽 150 ms 预算。
        self.enterContext(patch("src.home.optimization.limits.perf_counter_ns", count(step=100).__next__))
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
        self.task.find_feature.return_value = []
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
        self.enterContext(patch("src.home.building_session.ProductionPanel", return_value=self.panel))
        self.enterContext(patch("src.home.building_session.ForgePanel", return_value=self.forge))
        self.scanned = set()

    def load(self, counts):
        self.t.apply_scan(self.t.read()["revision"], counts, 1)
        self.scanned.update(counts)

    def once(self, **kwargs):
        return run_once(self.task, self.t, scanned=self.scanned, **kwargs)

    def setup_wood(self, quantity=1, instances=1):
        building = HomeBuilding.WORKBENCH
        self.nav.index_buildings.return_value.locations = {building: [(0, i) for i in range(instances)]}
        self.t.add_request(350000, quantity)
        self.load({300000: quantity * 3, 350000: 0})
        self.panel.start_batch.side_effect = lambda recipe, runs, **kw: StartedBatch(runs, kw["inputs"])
        self.enterContext(patch("src.home.scheduler.time.time", return_value=100))
        return building

    def test_daily_starts_a_real_batch_then_settles_it_after_the_next_member(self):
        self.setup_wood()
        self.task.config = {"家园每日": True, "孵化奇波": True}
        self.task.iter_multi_account_context = None
        self.scan.return_value = {300000: 0, 350000: 1}
        submit = Mock(return_value=ProductionJob(self.t, self.scanned))
        now = 100

        def hatch():
            nonlocal now
            self.assertEqual([b["eta_at"] for b in self.t.read()["batches"]], [103])
            self.claim.assert_not_called()
            now += 4

        runner = DailyTaskRunner(self.task, [("家园每日", submit), ("孵化奇波", hatch)])
        with patch("src.home.scheduler.time.time", side_effect=lambda: now):
            runner.run()
        submit.assert_called_once()
        self.panel.start_batch.assert_called_once()
        self.claim.assert_called_once()
        self.task.sleep.assert_not_called()
        self.assertEqual(runner.final_summary["status"], "完成")
        self.assertFalse(self.t.read()["requests"])
        self.assertFalse(self.t.read()["batches"])
        self.assertEqual(available_stock(self.t.read())[350000], 1)

    def test_daily_orders_and_two_max_foods_dispatch_batches_when_scheduling_times_out(self):
        # 看板需要 230 个空铁锭。已有 16 个，另有 1 个在制，两种料理都有足量现货原料。
        self.t.add_request(
            VirtualRecipe(((1200005, 23), (350000, 280), (1200021, 23), (313002, 127)), "home.submit_orders"),
            1,
            owner="home.orders",
        )
        stock = dict.fromkeys(BACKPACK_ITEMS, 0)
        stock.update({350001: 115, 350000: 280, 353005: 16, 351001: 10, 301001: 315, 313002: 17, 302002: 330})
        stock.update({303007: 642, 350006: 214, 1400501: 1284, 1400401: 2568, 1400301: 1284, 400601: 1284})
        stock.update({1400601: 3472, 1400101: 5208, 1400201: 3472, 308000: 868})
        self.load(stock)
        settings = HomeSettings.read({"家园订单": True, "制作与出售": True})
        HomeDailyTask._crafts(self.task, settings, self.t, self.scanned, 1)
        self.assertEqual([r["quantity"] for r in self.t.read()["requests"]], [1, 642, 868])
        self.t.confirm_start(
            self.t.read()["revision"],
            353005,
            TERMINAL_RECIPES[353005],
            HomeBuilding.SMELTERY,
            1,
            {303007: 3, 350006: 1},
            124,
        )

        def queue(_):
            building = self.nav.open.call_args.args[0]
            return object(), 4 - sum(b["building"] == building for b in self.t.read()["batches"])

        self.panel.read_queue.side_effect = queue
        self.panel.start_batch.side_effect = lambda recipe, runs, **kw: StartedBatch(runs, kw["inputs"])
        with (
            patch("src.home.scheduler.time.time", return_value=100),
            patch("src.home.scheduler.Workshop.select_materials"),
            patch.object(planner, "_schedule", side_effect=planner._BudgetExpired),
        ):
            self.assertEqual(self.once()[0], "waiting")
        result = self.t.read()
        batches = [(b["item"], b["remaining"]) for b in result["batches"]]
        self.assertEqual([n for k, n in batches if k == 353005], [1, 213])
        self.assertIn((351001, 105), batches)
        self.assertIn((313002, 110), batches)
        self.assertEqual(sum(n for k, n in batches if k in (1200005, 1200021)), 3)
        self.assertEqual([n for k, n in batches if k == settings.crafts[0][0]], [50] * 4)
        self.assertEqual(result["stock"][303007]["consumed"], 642)
        self.assertEqual([b["eta_at"] for b in result["batches"] if b["item"] == 353005], [124, 124 + 213 * 24])
        self.scan.assert_not_called()
        self.claim.assert_not_called()

    def test_state_order_and_flattened_probe(self):
        building = self.setup_wood()
        self.t.add_request(VirtualRecipe(((350000, 1),), "test"), 1)
        self.load({350000: 1})
        self.scan.return_value = {300000: 3, 350000: 0}
        events = []
        self.consume.side_effect = lambda task, inputs, confirm: (events.append("consume"), confirm([0]))
        self.nav.index_buildings.side_effect = lambda *a, **kw: (
            events.append("probe") or self.nav.index_buildings.return_value
        )
        self.panel.start_batch.side_effect = lambda *a, **kw: events.append("start") or StartedBatch(1, kw["inputs"])
        with patch.object(scheduler, "plan", wraps=planner.plan) as solve:
            self.assertEqual(self.once(), ("waiting", 103))
        self.assertEqual(events, ["consume", "probe", "start"])
        options = solve.call_args.kwargs
        self.assertTrue(options["executing"])
        self.assertTrue(callable(options["limit"].cancel))
        self.assertEqual(list(options["observations"]), [(building, 0)])
        self.assertEqual(options["observations"][building, 0].free_slots, 4)
        self.nav.open.assert_called_once()

    def test_material_wake_uses_real_supply_for_one_run_and_full_delivery(self):
        building = HomeBuilding.WORKBENCH
        session = scheduler.ProductionSession(
            self.task, self.t, set(), True, Mock(), scheduler._ProductionMemory(self.t.account)
        )
        self.t.add_request(VirtualRecipe(((350000, 2), (350000, 1), (351000, 1)), "test"), 1)
        self.load({350000: 1})
        session.snapshot = self.t.read()
        session.snapshot["batches"] = [
            {"id": i, "item": item, "remaining": 1, "eta_at": eta, "building": building}
            for i, (item, eta) in enumerate([(350000, 400), (351000, 280), (350000, 130), (350000, 120)])
        ]
        self.assertEqual(min(session._wake_times([])), 280)
        session.snapshot["requests"].clear()
        step = planner.Step(351001, TERMINAL_RECIPES[350000], 5, ((350000, 3), (351000, 1)), 1)
        session.demand = [step]
        self.assertEqual(min(session._wake_times([])), 280)
        session.demand = [replace(step, inputs=((350000, 3),))]
        self.assertEqual(min(session._wake_times([])), 130)
        session.demand = [replace(step, inputs=((350000, 5),))]
        self.assertEqual(min(session._wake_times([])), 400)
        session.snapshot["batches"].append({"attempts": 1, "eta_at": 160})
        self.assertEqual(min(session._wake_times([])), 160)
        self.assertEqual(min(session._wake_times([110])), 110)

    def test_timed_out_schedule_still_wakes_for_an_earlier_dependency(self):
        self.t.add_request(1200001, 1)
        self.load({300000: 30, 350000: 0, 350001: 0, 1200001: 0, 300001: 15})
        for item, material, eta in ((350000, 300000, 150), (350001, 300001, 900)):
            self.t.confirm_start(
                self.t.read()["revision"],
                item,
                TERMINAL_RECIPES[item],
                HomeBuilding.WORKSHOP,
                5,
                {material: 15},
                eta,
            )
        with (
            patch("src.home.scheduler.time.time", return_value=100),
            patch.object(planner, "_schedule", side_effect=planner._BudgetExpired),
        ):
            self.assertEqual(self.once(), ("waiting", 150))
        self.panel.start_batch.assert_not_called()

    def test_mixed_queue_keeps_own_release_and_external_probe(self):
        building = self.setup_wood(5)
        session = scheduler.ProductionSession(
            self.task, self.t, set(), False, Mock(), scheduler._ProductionMemory(self.t.account)
        )
        session.snapshot = self.t.read()
        session.snapshot["batches"] = [
            {"id": 2, "item": 350000, "remaining": 1, "eta_at": 110, "building": building},
            {"id": 3, "item": 351000, "remaining": 1, "eta_at": 500, "building": HomeBuilding.FURNACE},
        ]
        session.observations[building, 0] = scheduler.BuildingObservation(building, 0, 0, Mock(), 0)
        session.demand = [planner.Step(350000, TERMINAL_RECIPES[350000], 1, ((300000, 3),), 1)]
        session.current_plan = planner.Plan((), Counter(), "optimal", None)
        with patch("src.home.scheduler.time.time", return_value=100):
            for eta, wake in ((110, 110), (300, 220)):
                session.memory.stall_count.clear()
                session.snapshot["batches"][0]["eta_at"] = eta
                self.assertEqual(session.wait(), scheduler.State.WAIT)
                self.assertEqual(session.wake_at, wake)

    def test_full_own_queue_wakes_on_first_slot(self):
        building = self.setup_wood(5)
        for eta in (130, 160, 190, 220):
            self.t.confirm_start(
                self.t.read()["revision"], 350000, TERMINAL_RECIPES[350000], building, 1, {300000: 3}, eta
            )
        self.panel.read_queue.return_value = (None, 0)
        self.assertEqual(self.once(), ("waiting", 130))
        self.panel.start_batch.assert_not_called()

    def test_manual_wait_rechecks_unsettled_batch_after_cooldown(self):
        now = [100]
        self.task.sleep.side_effect = lambda delay: now.__setitem__(0, now[0] + delay)
        batch = {"id": 7, "eta_at": 102}
        calls = []

        def advance(*args, **kwargs):
            calls.append(now[0])
            return ("done", None) if len(calls) == 3 else ("waiting", 150)

        with (
            patch.object(self.t, "read", return_value={"batches": [batch]}),
            patch("src.tasks.home_production.time.time", side_effect=lambda: now[0]),
            patch("src.tasks.home_production.run_once", side_effect=advance),
        ):
            self.assertTrue(run_production(self.task, self.t, set()))
        self.assertEqual(calls, [100, 102, 117])
        cooldowns = {7: 132}
        self.assertFalse(scheduler.due_for_collection([], 118, cooldowns))
        self.assertEqual(cooldowns, {})

    def test_parallel_instances_accumulate_independent_tails(self):
        self.setup_wood(2000, 2)
        self.assertEqual(self.once(), ("waiting", 3100))
        self.assertEqual([c.args[1] for c in self.nav.open.call_args_list], [0, 1, 0])
        self.assertCountEqual([b["eta_at"] for b in self.t.read()["batches"]], [1600, 1600, 3100, 3100])
        self.t.add_request(350000, 2)
        self.load({300000: 6})
        self.assertEqual(self.once(), ("waiting", 3103))
        self.assertEqual([b["eta_at"] for b in self.t.read()["batches"]][-2:], [3103, 3103])

    def test_preview_triggers_one_early_scan_without_expiring_partial_batch(self):
        self.setup_wood(10)
        self.panel.start_batch.side_effect = lambda recipe, runs, **kw: StartedBatch(runs, kw["inputs"], 20)
        self.assertEqual(self.once(), ("waiting", 120))
        self.assertEqual(self.t.read()["batches"][0]["eta_at"], 130)
        self.scan.return_value = {300000: 0, 350000: 9}
        with patch("src.home.scheduler.time.time", return_value=120):
            self.assertEqual(self.once(), ("waiting", 130))
            self.assertEqual(self.once(), ("waiting", 130))
        self.assertEqual(self.t.read()["batches"][0]["remaining"], 1)
        self.claim.assert_called_once()
        self.panel.start_batch.assert_called_once()
        self.scan.return_value = {300000: 0, 350000: 10}
        with patch("src.home.scheduler.time.time", return_value=130):
            self.assertEqual(self.once(), ("done", None))
        self.assertFalse(self.t.read()["requests"])
        self.panel.start_batch.assert_called_once()

    def test_preview_times_accumulate_per_building_and_disappear_after_collection(self):
        self.setup_wood(2000, 2)
        self.panel.start_batch.side_effect = lambda recipe, runs, **kw: StartedBatch(runs, kw["inputs"], 1000)
        self.assertEqual(self.once(), ("waiting", 1100))
        memory = scheduler._manual_memory[self.t]
        self.assertCountEqual(memory.early_checks.values(), [1100, 1100, 2100, 2100])
        self.assertCountEqual([b["eta_at"] for b in self.t.read()["batches"]], [1600, 1600, 3100, 3100])
        self.scan.return_value = {300000: 0, 350000: 2000}
        with patch("src.home.scheduler.time.time", return_value=1100):
            self.assertEqual(self.once(), ("done", None))
        self.assertFalse(memory.early_checks)
        self.claim.assert_called_once()

    def test_full_during_dispatch_replans_remaining_work(self):
        self.setup_wood(2, 2)
        self.panel.read_queue.side_effect = [(None, n) for n in (4, 4, 4, 0, 3)]
        with patch.object(scheduler, "plan", wraps=planner.plan) as solve:
            self.assertEqual(self.once(), ("waiting", 106))
        self.assertEqual(solve.call_count, 2)
        self.assertEqual([b["eta_at"] for b in self.t.read()["batches"]], [103, 106])
        self.assertEqual([c.args[1] for c in self.nav.open.call_args_list], [0, 1, 0, 1])

    def test_missing_recipe_excludes_only_failed_instance(self):
        self.setup_wood(2, 2)
        self.panel.open_recipe.side_effect = [RecipeNotFoundError("missing"), object()]
        self.assertEqual(self.once(), ("waiting", 106))
        self.panel.start_batch.assert_called_once()
        self.assertEqual(self.panel.start_batch.call_args.args[1], 2)
        self.assertEqual(self.nav.open.call_args.args[1], 0)

    def test_pre_input_revision_conflict_reprobes(self):
        self.setup_wood()
        self.panel.open_recipe.side_effect = [RevisionChanged(), object()]
        self.assertEqual(self.once(), ("waiting", 103))
        self.assertEqual(self.nav.index_buildings.call_count, 2)
        self.panel.start_batch.assert_called_once()

    def test_same_terminal_rescans_inventory_and_reprobes_full_building(self):
        building = self.setup_wood()
        self.scan.return_value = {300000: 3, 350000: 0}
        self.panel.read_queue.return_value = (None, 0)
        for eta in (220, 400):
            self.assertEqual(run_once(self.task, self.t), ("waiting", eta))
        memory = scheduler._manual_memory[self.t]
        self.assertEqual(memory.stall_count, {tuple(ITEM_RECIPES[350000].buildings): 2})
        self.panel.read_queue.return_value = (None, 1)
        self.assertEqual(run_once(self.task, self.t), ("waiting", 103))
        self.assertFalse(memory.stall_count)
        self.assertEqual(memory.locations, {self.t.read()["revision"]: (building, 0)})
        self.assertEqual(self.scan.call_count, 3)
        self.assertEqual(self.nav.index_buildings.call_count, 3)
        self.assertEqual(self.nav.leave_to_home.call_count, 3)

    def test_memory_changes_account_before_using_scan_or_locations(self):
        building = self.setup_wood()
        memory = scheduler._ProductionMemory("other", {42: (building, 0)}, {(building,): 2}, {"locked"})
        scheduler._manual_memory[self.t] = memory
        self.scan.return_value = {300000: 0, 350000: 0}
        self.assertEqual(self.once()[0], "blocked")
        self.assertEqual(memory, scheduler._ProductionMemory(""))
        self.scan.assert_called_once()
        self.panel.start_batch.assert_not_called()

    def test_completed_slots_in_full_production_queue_are_collected_before_backoff(self):
        self.setup_wood()
        full = object()
        self.panel.read_queue.side_effect = [(full, 0), (object(), 2), (object(), 2)]
        self.task.find_feature.return_value = [SimpleNamespace(y=y, height=36) for y in (550, 650)]
        self.scan.return_value = {300000: 3, 350000: 0}
        self.assertEqual(self.once(), ("waiting", 103))
        self.assertIs(self.task.find_feature.call_args.kwargs["frame"], full)
        self.claim.assert_called_once()
        self.panel.start_batch.assert_called_once()

    def test_persistent_basket_gets_one_collection_then_backoff(self):
        self.setup_wood()
        self.panel.read_queue.return_value = (object(), 0)
        self.task.find_feature.return_value = [SimpleNamespace(y=550, height=36)]
        self.scan.return_value = {300000: 3, 350000: 0}
        self.assertEqual(self.once(), ("waiting", 220))
        self.claim.assert_called_once()
        self.panel.start_batch.assert_not_called()

    def test_backoff_caps_and_resets_after_available_probe(self):
        self.setup_wood()
        self.panel.read_queue.return_value = (None, 0)
        for delay in (120, 300, 600, 600):
            self.assertEqual(self.once(), ("waiting", 100 + delay))
        self.panel.read_queue.side_effect = [(None, 1), (None, 0)]
        self.assertEqual(self.once(), ("waiting", 220))
        self.panel.start_batch.assert_not_called()

    def test_missing_wood_does_not_delay_ready_workbench_job(self):
        self.setup_wood()
        self.t.add_request(1200029, 1)
        self.load({300000: 0, 302026: 5, 1200029: 0})
        status, wake = self.once()
        self.assertEqual(status, "waiting")
        (batch,) = self.t.read()["batches"]
        self.assertEqual((batch["item"], batch["eta_at"]), (1200029, wake))
        self.panel.start_batch.assert_called_once()

    def test_unfunded_wake_falls_back_or_blocks(self):
        building = self.setup_wood(5)
        later = planner.Step(350000, TERMINAL_RECIPES[350000], 5, ((300000, 3),), 1, building, 0, 6, 21)
        with patch.object(scheduler, "plan", return_value=planner.Plan((later,), Counter(), "optimal", 106)):
            self.load({300000: 0})
            self.assertEqual(self.once()[0], "blocked")
            self.load({300000: 15})
            self.assertEqual(self.once(), ("waiting", 115))
        self.panel.start_batch.assert_called_once()
        self.assertEqual(self.panel.start_batch.call_args.args[1], 5)

    def test_wait_ignores_speculative_start_before_ledger_eta(self):
        building = self.setup_wood(2)
        step = planner.Step(350000, TERMINAL_RECIPES[350000], 1, ((300000, 3),), 1, building, 0, 0, 3)
        later = replace(step, start=2, end=5)
        result = planner.Plan((step, later), Counter(), "optimal", 100)
        with patch.object(scheduler, "plan", return_value=result):
            self.assertEqual(self.once(), ("waiting", 103))
        self.panel.start_batch.assert_called_once()
        self.panel.read_queue.return_value = (None, 0)
        self.assertEqual(self.once(), ("waiting", 103))

    def setup_shared_ingots(self, ingots):
        self.t.add_request(1200019, 1)  # Occupied workshop needs five ingots.
        self.t.add_request(50045, 1)
        stock = dict.fromkeys(required_items(self.t.read()), 0)
        self.load({**stock, 303004: 15, 300000: 5, 313011: 5, 353002: ingots, 702: 200, 353012: 8})
        self.panel.read_queue.return_value = (None, 0)
        self.forge.start_batch.return_value = StartedBatch(1, ((313011, 5), (353002, 5), (702, 200), (353012, 8)))

    def test_forge_gap_reserves_ingots_for_full_workshop(self):
        self.setup_shared_ingots(5)
        self.assertEqual(self.once()[0], "waiting")
        self.panel.read_queue.assert_called()
        self.forge.start_batch.assert_not_called()

    def test_forge_gap_uses_surplus_ingots(self):
        self.setup_shared_ingots(10)
        self.assertEqual(self.once()[0], "waiting")
        self.forge.start_batch.assert_called_once()
        self.assertEqual(available_stock(self.t.read())[353002], 5)

    def setup_gap(self):
        self.t.add_request(350000, 1)
        self.t.add_request(50045, 1)
        self.t.add_request(50133, 1)
        self.load(dict.fromkeys(required_items(self.t.read()), 1000))
        self.panel.start_batch.side_effect = lambda recipe, runs, **kw: StartedBatch(runs, kw["inputs"])
        self.forge.start_batch.return_value = StartedBatch(1, ((313011, 5), (353002, 5), (702, 200), (353012, 8)))
        self.now = 100
        self.enterContext(patch("src.home.scheduler.time.time", side_effect=lambda: self.now))

    def test_forge_returns_to_ordinary_deadline_after_first_commit(self):
        self.setup_gap()

        def submit(*args, **kwargs):
            self.assertEqual([b["eta_at"] for b in self.t.read()["batches"]], [103])
            self.now = 103
            return self.forge.start_batch.return_value

        self.forge.start_batch.side_effect = submit
        self.assertEqual(self.once(), ("waiting", 103))
        self.assertEqual(len(self.t.read()["batches"]), 2)
        self.forge.start_batch.assert_called_once()
        self.nav.leave_to_home.assert_called_once()

    def test_forge_refresh_preserves_ordinary_backoff(self):
        self.setup_gap()
        self.forge.read_queue.return_value = (None, 3, 1)
        self.scan.return_value = dict.fromkeys(required_items(self.t.read()), 1000)
        session = scheduler.ProductionSession(
            self.task,
            self.t,
            self.scanned,
            True,
            scheduler._BuildingSession(self.task),
            scheduler._ProductionMemory(""),
        )
        session._read()
        backoffs = [220]
        self.assertEqual(session.forge_gap(backoffs), scheduler.State.SYNC_INVENTORY)
        self.assertEqual(backoffs, [220])
        self.assertFalse(self.t.read()["batches"])
        self.claim.assert_called_once()

    def test_excluded_forge_recipe_does_not_hide_next_target(self):
        self.t.add_request(50133, 1)
        self.t.add_request(50045, 1)
        self.load(dict.fromkeys(required_items(self.t.read()), 1000))
        self.forge.open_recipe.side_effect = [RecipeNotFoundError("missing"), object()]
        self.forge.start_batch.return_value = StartedBatch(1, ((313011, 5), (353002, 5), (702, 200), (353012, 8)))
        self.assertEqual(self.once()[0], "waiting")
        self.assertEqual([c.args[1].recipe_id for c in self.forge.open_recipe.call_args_list], [16, 7])
        self.assertEqual([b["item"] for b in self.t.read()["batches"]], [50045])

    def test_repeated_forge_shortage_skips_to_next_target(self):
        self.t.add_request(50133, 1)
        self.t.add_request(50045, 1)
        counts = dict.fromkeys(required_items(self.t.read()), 1000)
        self.load(counts)
        self.scan.return_value = counts
        self.forge.open_recipe.side_effect = [InsufficientMaterials("red"), InsufficientMaterials("red"), object()]
        self.forge.start_batch.return_value = StartedBatch(1, ((313011, 5), (353002, 5), (702, 200), (353012, 8)))
        self.assertEqual(self.once()[0], "waiting")
        self.claim.assert_called_once()
        self.assertEqual([c.args[1].recipe_id for c in self.forge.open_recipe.call_args_list], [16, 16, 7])
        self.assertEqual([b["item"] for b in self.t.read()["batches"]], [50045])

    def test_forge_cleanup_preserves_original_error(self):
        self.setup_gap()
        self.forge.open_recipe.side_effect = ForgeTargetingOccupiedError("occupied")
        self.nav.leave_to_home.side_effect = TimeoutError("secondary")
        with self.assertRaisesRegex(ForgeTargetingOccupiedError, "occupied"):
            self.once()
        self.task.logger.exception.assert_called_once()

    def test_dispatch_cleanup_preserves_original_error(self):
        self.setup_wood()
        self.panel.start_batch.side_effect = RuntimeError("original")
        self.nav.close.side_effect = TimeoutError("secondary")
        with self.assertRaisesRegex(RuntimeError, "original"):
            self.once()
        self.task.logger.exception.assert_called_once()

    def test_forge_occupied_propagates_and_leaves(self):
        self.setup_gap()
        self.forge.open_recipe.side_effect = ForgeTargetingOccupiedError("occupied")
        with self.assertRaises(ForgeTargetingOccupiedError):
            self.once()
        self.nav.leave_to_home.assert_called_once()
        self.assertEqual(len(self.t.read()["batches"]), 1)

    def test_no_forge_building_and_isolated_orders(self):
        self.t.add_request(50045, 2)
        counts = dict.fromkeys(required_items(self.t.read()), 1000)
        self.load({**counts, 313011: 5})
        self.assertEqual(self.once(include_equipment=False), ("done", None))
        self.nav.index_buildings.assert_not_called()
        self.load(counts)
        self.nav.index_buildings.return_value.locations = {}
        self.assertEqual(self.once()[1][0], "building")
        self.forge.start_batch.assert_not_called()

    def test_forge_basket_during_dispatch_collects_and_replans(self):
        self.t.add_request(50045, 1)
        counts = dict.fromkeys(required_items(self.t.read()), 1000)
        self.load(counts)
        self.scan.return_value = counts
        self.forge.read_queue.side_effect = [(None, 4, n) for n in (0, 1, 0, 0)]
        self.forge.start_batch.return_value = StartedBatch(1, ((313011, 5), (353002, 5), (702, 200), (353012, 8)))
        self.assertEqual(self.once()[0], "waiting")
        self.claim.assert_called_once()
        self.assertEqual(self.nav.index_buildings.call_count, 2)
        self.forge.start_batch.assert_called_once()

    def test_cancel_during_probe_planning_never_opens_building(self):
        self.setup_wood()
        self.task.executor.check_enabled.side_effect = RuntimeError("cancel")
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            self.once()
        self.nav.open.assert_not_called()
        self.nav.leave_to_home.assert_not_called()

    def test_first_visit_verifies_inventory_before_delivery(self):
        self.t.add_request(VirtualRecipe(((350000, 1),), "test"), 1)
        self.load({350000: 1, 300000: 0})
        self.scanned.clear()
        self.scan.return_value = {350000: 0, 300000: 0}
        self.assertEqual(self.once()[0], "blocked")
        self.scan.assert_called_once()
        self.consume.assert_not_called()

    def test_cancellation_and_timeout_leave_open_panels(self):
        self.setup_wood()

        def cancel_after_open():
            if self.nav.open.called:
                raise RuntimeError("cancel")

        self.task.executor.check_enabled.side_effect = cancel_after_open
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            self.once()
        self.nav.leave_to_home.assert_called_once()
        self.task.executor.check_enabled.side_effect = None
        self.panel.open_recipe.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self.once()
        self.assertEqual(self.nav.leave_to_home.call_count, 2)
        self.panel.start_batch.assert_not_called()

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
        self.panel.read_queue.side_effect = [(None, 0), (object(), 4), (object(), 4)] * 2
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
        self.assertEqual(scheduler._manual_memory[self.t].locked, {7, 8, 19, 6})
        self.assertEqual([call.args[1].recipe_id for call in self.forge.open_recipe.call_args_list], [7, 8, 19, 6])
        self.forge.start_batch.assert_not_called()
        self.nav.index_buildings.assert_called_once()
        self.nav.open.assert_called_once()
        self.nav.close.assert_called_once()
        self.nav.leave_to_home.assert_called_once()
        self.assertFalse(self.t.read()["batches"])

    def test_ready_order_waits_for_production_and_confirmed_duplicate_cards_resume(self):
        from src.tasks.daily.home_config import HomeSettings

        settings = HomeSettings.read({"家园订单": True, "提交普通订单": True})
        stock = {**dict.fromkeys(BACKPACK_ITEMS, 0), 350000: 8}
        self.scan.return_value = stock
        card = Order(350000, 4)
        with patch("src.tasks.onetime.home_daily_task.OrderBoard") as board:
            board.return_value.scan.side_effect = [
                SimpleNamespace(submitted=1),
                SimpleNamespace(orders=[Order(350000, 8)]),
                SimpleNamespace(submitted=0),
                SimpleNamespace(orders=[card, card]),
            ]
            HomeDailyTask._orders(self.task, settings, self.t, set(), set(), 1)
            (old,) = self.t.read()["requests"]
            HomeDailyTask._orders(self.task, settings, self.t, set(), set(), 1)
            self.assertEqual(board.return_value.scan.call_count, 4)
        self.claim.assert_not_called()
        self.assertEqual(self.scan.call_count, 2)
        (request,) = self.t.read()["requests"]
        self.assertNotEqual(request["id"], old["id"])
        self.assertEqual(request["owner"], "home.orders")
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

    def test_empty_board_cancels_only_the_old_board_request_and_keeps_batches(self):
        from src.tasks.daily.home_config import HomeSettings

        settings = HomeSettings.read({"家园订单": True})
        self.t.add_request(VirtualRecipe(((350000, 4),), "home.submit_orders"), 1, owner="home.orders")
        keep = self.t.add_request(350000, 1, owner="rule/350000")
        recipe = TERMINAL_RECIPES[350000]
        batch = self.t.confirm_start(keep, 350000, recipe, recipe.buildings[0], 1, {}, 100)
        self.scan.return_value = dict.fromkeys(BACKPACK_ITEMS, 0)
        with patch("src.tasks.onetime.home_daily_task.OrderBoard") as board:
            board.return_value.scan.return_value.orders = []
            HomeDailyTask._orders(self.task, settings, self.t, set(), set(), 1)
        self.assertEqual([r["id"] for r in self.t.read()["requests"]], [keep])
        self.assertEqual([b["id"] for b in self.t.read()["batches"]], [batch])

    def test_unreadable_board_and_revision_conflict_preserve_the_previous_request(self):
        from src.tasks.daily.home_config import HomeSettings

        settings = HomeSettings.read({"家园订单": True})
        old = self.t.add_request(VirtualRecipe(((350000, 4),), "home.submit_orders"), 1, owner="home.orders")
        self.scan.return_value = dict.fromkeys(BACKPACK_ITEMS, 0)

        def edit():
            self.t.add_request(350000, 1)
            return SimpleNamespace(orders=[])

        with patch("src.tasks.onetime.home_daily_task.OrderBoard") as board:
            board.return_value.scan.side_effect = HomeReadError("unreadable")
            with self.assertRaises(HomeReadError):
                HomeDailyTask._orders(self.task, settings, self.t, set(), set(), 1)
            board.return_value.scan.side_effect = edit
            with self.assertRaises(RevisionChanged):
                HomeDailyTask._orders(self.task, settings, self.t, set(), set(), 1)
        self.assertEqual(self.t.read()["requests"][0]["id"], old)
        self.assertEqual(len(self.t.read()["requests"]), 2)

    def test_conflict_after_start_or_consumer_input_is_never_replayed(self):
        self.load({300000: 9, 350000: 4})
        rid = self.t.add_request(350000, 1)
        self.panel.start_batch.return_value = StartedBatch(1, ((300000, 3),))
        with (
            patch.object(self.t, "confirm_start", side_effect=RevisionChanged),
            self.assertRaises(scheduler.CommitConflictError),
        ):
            self.once()
        self.panel.start_batch.assert_called_once()
        self.t.cancel_request(rid)
        self.t.add_request(VirtualRecipe(((350000, 4),), "test"), 1)
        self.consume.side_effect = lambda task, inputs, confirm: confirm([0])
        with (
            patch.object(self.t, "confirm_consumption", side_effect=RevisionChanged),
            self.assertRaises(scheduler.CommitConflictError),
        ):
            self.once()
        self.consume.assert_called_once()
        self.assertEqual(available_stock(self.t.read()), {300000: 9, 350000: 4})

    def test_manual_conflict_requests_review(self):
        self.setup_wood()
        with patch.object(self.t, "confirm_start", side_effect=RevisionChanged):
            self.assertFalse(run_production(self.task, self.t, self.scanned))
        self.assertEqual(self.task.info_set.call_args.args[0], "待核对")
        self.assertIn("账本", self.task.log_warning.call_args.args[0])
        self.panel.start_batch.assert_called_once()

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
        self.panel.start_batch.side_effect = lambda recipe, runs, **kw: StartedBatch(runs, kw["inputs"])
        with patch("src.home.scheduler.time.time", return_value=100):
            status, eta = self.once()
        self.assertEqual(status, "waiting")
        self.assertGreater(eta, 100)
        calls = self.panel.start_batch.call_args_list
        self.assertCountEqual([c.args[1] for c in calls], [300, 300, 2])
        self.assertEqual(
            [c.args[0] for c in self.nav.open.call_args_list],
            [HomeBuilding.WORKBENCH, HomeBuilding.WORKSHOP, HomeBuilding.WORKBENCH],
        )
        self.nav.index_buildings.assert_called_once()
        self.assertEqual(self.nav.close.call_count, 3)
        self.nav.leave_to_home.assert_called_once()
        self.assertEqual(len(self.t.read()["batches"]), 3)

    def test_run_once_runs_building_and_ready_consumer_in_one_visit(self):
        self.load({300000: 3, 350000: 0, 301000: 0, 351000: 2})
        self.t.add_request(350000, 1)
        self.t.add_request(VirtualRecipe(((351000, 2),), "test"), 1)
        self.panel.start_batch.return_value = StartedBatch(1, ((300000, 3),))
        self.consume.side_effect = lambda task, inputs, confirm: confirm([0])
        self.scan.return_value = {300000: 3, 350000: 0, 351000: 0}
        with patch("src.home.scheduler.time.time", return_value=100):
            self.assertEqual(self.once(), ("waiting", 100 + TERMINAL_RECIPES[350000].seconds))
        self.consume.assert_called_once()
        self.nav.leave_to_home.assert_called_once()
        self.assertEqual([r["item"] for r in self.t.read()["requests"]], [350000])

    def test_run_production_finishes_own_request_despite_unrelated_blocked_request(self):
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
