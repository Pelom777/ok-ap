import unittest
from collections import Counter
from time import perf_counter
from unittest.mock import patch

from ok.feature.Box import Box

from src.data.home_buildings import HomeBuilding
from src.data.home_orders import FOOD_PRIORITIES, TERMINAL_RECIPES, output_ids
from src.data.home_tabs import Order
from src.home import optimization as opt
from src.home import planner
from src.home.building_session import BuildingObservation
from src.home.optimization.balance import BalanceResult
from src.home.planner import plan
from src.home.scheduler import max_craftable, preview_request, select_orders


def state(stock, *requests):
    snapshot = {
        "stock": {k: {"last_count": v, "consumed": 0} for k, v in stock.items()},
        "revision": 0,
        "requests": [],
        "batches": [],
    }
    for item, count in requests:
        snapshot = preview_request(snapshot, item, count)
        snapshot["revision"] += 1
    return snapshot


class PlanningTests(unittest.TestCase):
    def test_stew_priority_when_either_grade_covers_the_whole_batch(self):
        stock = {1400503: 4, 1400404: 8, 1400402: 8, 1400303: 4, 400605: 4, 400604: 4}
        for priority, sauce, cabbage in (("high", 1400404, 400605), ("low", 1400402, 400604)):
            with self.subTest(priority=priority):
                item = next(k for k, v in FOOD_PRIORITIES.items() if v == priority and 9001401 in output_ids(k))
                (step,) = plan(state(stock, (item, 2)), executing=True).steps
                self.assertEqual(step.runs, 2)
                self.assertEqual(step.inputs, ((1400503, 2), (sauce, 4), (1400303, 2), (cabbage, 2)))

    def test_timed_inventory_and_slack(self):
        snapshot = state({300000: 8}, (1200001, 1))
        snapshot["batches"].append({"item": 350000, "id": 2, "remaining": 2, "eta_at": 150})
        with patch.object(opt, "solve", wraps=opt.solve) as solve:
            result = plan(snapshot, now=100)
        solve.assert_called_once()
        problem = solve.call_args.args[0]
        self.assertTrue(any(t.optional and t.reward == (0, -1) for t in problem.tasks))
        self.assertFalse(result.degraded)
        self.assertEqual(result.missing, {300000: 1})
        material, product = result.steps
        self.assertEqual(material.runs, 3)
        self.assertGreaterEqual(product.start, max(50, material.end))
        self.assertEqual(product.first_request, 1)
        snapshot["stock"][350000] = {"last_count": 3, "consumed": 0}
        self.assertEqual(plan(snapshot, now=100).next_ready_at, 100)
        snapshot["stock"][300000]["last_count"] = 0
        self.assertEqual(plan(snapshot, now=100).next_ready_at, 150)

    def test_distant_brick_batches_do_not_hide_faster_supply(self):
        data = state({351000: 0, 350000: 3227, 301000: 52344}, (1200022, 11))
        data["revision"] = 56
        data["batches"] = [{"id": 54 + i, "item": 351000, "remaining": 335, "eta_at": 355 + 5 * i} for i in range(3)]
        for slots in (1, 0):
            with self.subTest(slots=slots):
                observations = {
                    (b, 0): BuildingObservation(b, 0, 0, Box(0, 0, 1, 1), 1 if b == HomeBuilding.WORKBENCH else slots)
                    for b in (HomeBuilding.FURNACE, HomeBuilding.SMELTERY, HomeBuilding.WORKBENCH)
                }
                with patch.object(opt, "solve", wraps=opt.solve) as solve:
                    result = plan(data, now=100, executing=True, observations=observations)
                self.assertFalse(result.degraded)
                self.assertFalse(result.missing)
                problem = solve.call_args.args[0]
                reservoir = next(r for r in problem.reservoirs if r.arrivals)
                self.assertEqual(reservoir.arrivals, {255: 335, 260: 335, 265: 335})
                bricks = [s for s in result.steps if s.item == 351000]
                (box,) = [s for s in result.steps if s.item == 1200022]
                if slots:
                    self.assertEqual(sum(s.runs for s in bricks), 55)
                    self.assertTrue(
                        all(problem.tasks[i].optional and not problem.tasks[i].reward for i in reservoir.ends)
                    )
                    self.assertEqual(box.start, max(s.end for s in bricks))
                    self.assertLess(box.start, 165)
                else:
                    self.assertFalse(bricks)
                    self.assertEqual(box.start, 255)
                    self.assertEqual(result.next_ready_at, 355)

    def test_partial_arrival_and_redundant_producer(self):
        data = state({350000: 3227, 301000: 52344}, (1200022, 11))
        data["batches"] = [
            {"id": 2, "item": 351000, "remaining": 20, "eta_at": 100.1},
            {"id": 3, "item": 351000, "remaining": 335, "eta_at": 355},
        ]
        result = plan(data, now=100, executing=True)
        self.assertEqual([(s.item, s.runs, s.start) for s in result.steps], [(351000, 35, 0), (1200022, 11, 105)])
        data["batches"][0]["remaining"] = 55
        result = plan(data, now=100, executing=True)
        self.assertEqual([(s.item, s.start) for s in result.steps], [(1200022, 1)])
        data["batches"][0]["eta_at"] = 100
        self.assertEqual(plan(data, now=100, executing=True).next_ready_at, 100)

    def test_workshop_can_start_with_bricks_on_hand_before_the_last_batch_arrives(self):
        data = state({351001: 75, 353005: 133}, (1200021, 21))
        data["batches"] = [{"id": 2, "item": 351001, "remaining": 30, "eta_at": 1822}]
        b = HomeBuilding.WORKSHOP
        observations = {(b, 0): BuildingObservation(b, 0, 0, Box(0, 0, 1, 1), 1)}
        result = plan(data, now=100, executing=True, observations=observations)
        self.assertFalse(result.degraded)
        self.assertEqual([(s.item, s.runs, s.start) for s in result.steps], [(1200021, 15, 0), (1200021, 6, 1722)])
        data["stock"][351001]["last_count"] = 105
        result = plan(data, now=100, executing=True, observations=observations)
        self.assertEqual([(s.item, s.runs, s.start) for s in result.steps], [(1200021, 21, 0)])

    def test_licensed_production_cannot_fund_restricted_share(self):
        data = preview_request(state({302001: 30, 302011: 6}, (313002, 1)), 313002, 1, kiln=True)
        result = plan(data, executing=True)
        self.assertEqual(result.missing, {302002: 3})
        self.assertEqual([(s.item, s.runs, s.first_request) for s in result.steps], [(302002, 3, 2), (313002, 1, 2)])
        preview = plan(data)
        self.assertFalse(preview.degraded)
        self.assertEqual(preview.missing, result.missing)

    def test_instances_and_limits(self):
        snapshot = state({300000: 2400}, (350000, 800))
        b = HomeBuilding.WORKBENCH
        observations = {(b, i): BuildingObservation(b, i, 0, Box(0, 0, 1, 1), 1) for i in range(2)}
        parallel = plan(snapshot, observations=observations)
        self.assertEqual({s.number for s in parallel.steps}, {0, 1})
        self.assertEqual([s.runs for s in parallel.steps], [400, 400])
        serial = plan(snapshot, observations={(b, 0): observations[b, 0]})
        self.assertEqual([s.runs for s in serial.steps], [500, 300])
        self.assertEqual(max(s.end for s in serial.steps), 2 * max(s.end for s in parallel.steps))

    def test_prefix_then_local_fallback(self):
        snapshot = state({300000: 12}, (350000, 2), (350001, 1))
        original = opt.solve
        for status in ("unknown", "infeasible"):
            failed = opt.Solution(status, (), (), 0)

            def fail_full(problem, **kwargs):
                return failed if len(problem.tasks) > 1 else original(problem, **kwargs)

            with patch.object(opt, "solve", side_effect=fail_full):
                result = plan(snapshot)
            self.assertEqual(result.degradation, 1)
            self.assertEqual([s.first_request for s in result.steps], [1])
            with patch.object(opt, "solve", return_value=failed):
                self.assertEqual(plan(snapshot).degradation, 2)
        for limit in (opt.TimeLimit(0), opt.TimeLimit(cancel=lambda: True)):
            result = plan(snapshot, limit=limit)
            self.assertEqual(result.degradation, 2)
            self.assertEqual([(s.item, s.runs) for s in result.steps], [(350000, 2)])
        self.assertFalse(plan(snapshot, observations={}).steps)

    def test_execution_timeout_retains_funded_batch_and_accounts_for_running_output(self):
        building = HomeBuilding.SMELTERY
        obs = {(building, 0): BuildingObservation(building, 0, 0, Box(0, 0, 1, 1), 2)}
        for ore, requested, started, expected in ((900, 230, 17, 213), (302, 230, 17, 100), (2100, 690, 0, 500)):
            with self.subTest(ore=ore, requested=requested, started=started):
                data = state({303007: ore, 350006: 800}, (353005, requested))
                if started:
                    data["batches"] = [{"id": 2, "item": 353005, "remaining": started, "eta_at": 120}]
                with patch.object(planner, "_finalize", side_effect=planner._BudgetExpired):
                    result = plan(data, observations=obs, executing=True, now=100)
                self.assertTrue(result.degraded)
                step = result.steps[0]
                self.assertEqual((step.item, step.runs, step.number, step.start), (353005, expected, 0, 0))
                self.assertEqual(step.end, expected * TERMINAL_RECIPES[353005].seconds)

    def test_direct_execution_fallback_respects_existing_batches_and_real_stock(self):
        data = state({300000: 24}, (350000, 16))
        data["batches"] = [{"id": 2, "item": 350000, "remaining": 10, "eta_at": 120}]
        result = plan(data, executing=True, now=100, limit=opt.TimeLimit(0))
        self.assertEqual([s.runs for s in result.steps], [6])
        data["batches"][0]["remaining"] = 16
        self.assertFalse(plan(data, executing=True, limit=opt.TimeLimit(0)).steps)

    def test_timeout_respects_free_slots_and_excluded_instances(self):
        data = state({300000: 5400}, (350000, 1800))
        building = HomeBuilding.WORKBENCH
        observations = {
            (building, i): BuildingObservation(building, i, 0, Box(0, 0, 1, 1), free)
            for i, free in enumerate((0, 4, 2, 1))
        }
        excluded = {(TERMINAL_RECIPES[350000].recipe_id, building, 1)}
        with patch.object(planner, "_schedule", side_effect=planner._BudgetExpired):
            result = plan(data, observations=observations, excluded=excluded, executing=True)
        self.assertEqual(
            [(s.number, s.runs, s.start) for s in result.steps], [(2, 500, 0), (3, 500, 0), (2, 500, 1500)]
        )

    def test_order_graph_timeout_preserves_cause(self):
        with (
            patch.object(planner, "_graph", side_effect=planner._BudgetExpired),
            self.assertRaisesRegex(TimeoutError, "Order selection timed out") as error,
        ):
            select_orders(state({}), [Order(350000, 1)], False)
        self.assertIsInstance(error.exception.__cause__, planner._BudgetExpired)

    def test_order_solver_timeout_requires_feasible_selection(self):
        def stop_solver(groups, stock, limit, **kwargs):
            limit.stopped = True
            return result

        for result in (
            None,
            BalanceResult({}, Counter(), (), "optimal"),
            BalanceResult({}, Counter({300000: 1}), (0,), "optimal"),
        ):
            with (
                self.subTest(result=result),
                patch.object(opt, "solve_balance", side_effect=stop_solver),
                self.assertRaisesRegex(TimeoutError, "Order selection timed out"),
            ):
                select_orders(state({}), [Order(350000, 1)], False)

        result = BalanceResult({}, Counter(), (0,), "feasible")
        with patch.object(opt, "solve_balance", side_effect=stop_solver):
            selected = select_orders(state({350000: 1}), [Order(350000, 1)], False)
            self.assertEqual(selected.ingredients, ((350000, 1),))

    def test_order_selection_without_available_stock(self):
        with patch.object(opt, "TimeLimit", return_value=opt.TimeLimit()):
            self.assertIsNone(select_orders(state({}), [Order(350000, 1)], False))

    def test_order_balance_tie_and_existing_reservations(self):
        snapshot = state({300000: 9}, (350000, 1))
        with patch.object(opt, "solve_balance", wraps=opt.solve_balance) as solve:
            selected = select_orders(snapshot, [Order(350000, 2), Order(350000, 1), Order(350000, 2)], False)
        solve.assert_called_once()
        self.assertTrue(solve.call_args.kwargs["balance_only"])
        self.assertEqual(selected.ingredients, ((350000, 2), (350000, 1)))
        self.assertIsNone(select_orders(state({300000: 3}, (1200001, 1)), [Order(350000, 1)], False))

    def test_order_kiln_permission_and_alternative_inputs(self):
        ore = state({303000: 81, 350006: 1, 700: 18, 708: 21})
        cards = [Order(353005, 1)]
        self.assertIsNone(select_orders(ore, cards, False))
        self.assertEqual(select_orders(ore, cards, True).ingredients, ((353005, 1),))
        mixed = select_orders(state({300000: 1}), [Order(350000, 1), Order(350006, 1)], False)
        self.assertEqual(mixed.ingredients, ((350006, 1),))

    def test_order_variants_after_rejecting_middle_card(self):
        cards = [Order(350000, 1), Order(350001, 2), Order(350006, 4)]
        selected = select_orders(state({300000: 4, 300001: 4}), cards, False)
        self.assertEqual(selected.ingredients, ((350000, 1), (350006, 4)))

    def test_execution_uses_only_real_supply(self):
        data = state({302026: 5}, (350000, 1), (1200029, 1))
        result = plan(data, executing=True)
        self.assertEqual(result.missing, {300000: 3})
        self.assertEqual([(s.item, s.start) for s in result.steps], [(1200029, 0)])
        data = state({350000: 3}, (1200001, 1))
        data["batches"].append({"item": 350000, "id": 2, "remaining": 2, "eta_at": 150})
        self.assertEqual(plan(data, now=100, executing=True).next_ready_at, 150)

    def test_cancel_during_forge_enumeration(self):
        data = state({}, (50133, 4))
        with patch.object(planner, "_variants", wraps=planner._variants) as expand:
            limit = opt.TimeLimit(cancel=lambda: expand.call_count >= 2)
            result = plan(data, limit=limit)
            self.assertTrue(limit.stopped)
            self.assertTrue(result.degraded)
            self.assertFalse(result.steps)
            self.assertLessEqual(expand.call_count, 3)
        with patch.object(planner, "_forge_parts") as parts:
            self.assertFalse(plan(data, limit=opt.TimeLimit(0)).steps)
            self.assertFalse(list(planner.ready_forging(data, set(), limit=opt.TimeLimit(0))))
            parts.assert_not_called()

    def test_trim_bricks_to_actual_box_demand(self):
        data = state({350000: 5, 301000: 52344}, (1200022, 11))
        data["batches"] = [{"id": 2, "item": 351000, "remaining": 335, "eta_at": 355}]
        obs = {
            (b, 0): BuildingObservation(b, 0, 0, Box(0, 0, 1, 1), 1)
            for b in (HomeBuilding.FURNACE, HomeBuilding.SMELTERY, HomeBuilding.WORKBENCH)
        }
        result = plan(data, now=100, executing=True, observations=obs)
        self.assertEqual([(s.item, s.runs) for s in result.steps], [(351000, 5), (1200022, 1)])
        bricks, box = result.steps
        self.assertEqual(bricks.end, 15)
        self.assertEqual(bricks.end, box.start)
        self.assertLess(box.start, 255)

    def test_capacity_cut_reserves_only_unsettled_inputs(self):
        for settled in (True, False):
            with self.subTest(settled=settled):
                reserved = opt.BalanceGroup("B", 0, (), restricted=True)
                choice = opt.BalanceGroup("C", 2, (Counter(X=1), Counter(B=1)))
                groups = [
                    opt.BalanceGroup("A", 1, (Counter(B=1, Z=1),), restricted=True),
                    *([reserved, choice] if settled else [choice, reserved]),
                    opt.BalanceGroup("B", 0, ()),
                    opt.BalanceGroup("X", 0, ()),
                    opt.BalanceGroup("Z", 0, (), restricted=True),
                ]
                # Z forces the non-exact pass. One B and one X remain for C.
                result = opt.solve_balance(groups, Counter(B=2, X=1), opt.TimeLimit())
                assert result is not None
                self.assertEqual(result.missing, {"Z": 1})

    def test_balance_minimizes_runs_and_reports_truncation(self):
        groups = [
            opt.BalanceGroup("A", 1, (Counter(B=1), Counter(C=1))),
            opt.BalanceGroup("B", 0, (Counter(E=1),)),
            opt.BalanceGroup("C", 0, (Counter(D=1),)),
            opt.BalanceGroup("E", 0, (Counter(D=1),)),
            opt.BalanceGroup("D", 0, ()),
        ]
        result = opt.solve_balance(groups, Counter(D=1), opt.TimeLimit())
        assert result is not None
        self.assertEqual(result.counts, {(0, 1): 1, (2, 0): 1})
        self.assertEqual(result.status, "optimal")
        with patch("src.home.optimization.balance.BalanceResult", wraps=type(result)) as create:
            limit = opt.TimeLimit(cancel=lambda: create.called)
            partial = opt.solve_balance(groups, Counter(D=1), limit)
            assert partial is not None
            self.assertEqual(partial.status, "feasible")
            self.assertEqual(sum(partial.counts.values()), 3)

    def test_cancel_food_generation_does_not_cache_partial_choices(self):
        with patch.object(planner, "_food_cache", {}):
            checks = iter([False, False, True])
            with self.assertRaises(planner._BudgetExpired):
                planner._food_choices(9001403, opt.TimeLimit(cancel=lambda: next(checks)))
            self.assertNotIn(9001403, planner._food_cache)
            self.assertGreater(len(planner._food_choices(9001403)), 2)

    def test_cancel_during_producer_cleanup(self):
        data = state({350000: 5, 301000: 52344}, (1200022, 11))
        with patch.object(opt, "delays", wraps=opt.delays) as delays:
            limit = opt.TimeLimit(cancel=lambda: delays.called)
            result = plan(data, executing=True, limit=limit)
            self.assertTrue(limit.stopped)
            self.assertTrue(result.degraded)
            self.assertEqual(delays.call_count, 1)

    def test_capacity_latency(self):
        start = perf_counter()
        self.assertEqual(max_craftable(state({300000: 30000}), 350000), 10000)
        self.assertEqual(max_craftable(state({300000: 300000}), 350000), 99999)
        data = state({300000: 20000, 300001: 50000}, (350006, 99999))
        self.assertEqual(plan(data, lightweight=True).missing.total(), 29999)
        self.assertLess(perf_counter() - start, 1)

    def test_plan_incomplete_marks_unproven_shortfall_feasible(self):
        self.assertFalse(planner.Plan((), Counter(), "feasible", None).incomplete)
        self.assertTrue(planner.Plan((), Counter({300000: 1}), "feasible", None).incomplete)
        self.assertFalse(planner.Plan((), Counter({300000: 1}), "optimal", None).incomplete)
        self.assertTrue(planner.Plan((), Counter(), "unknown", None).incomplete)
        self.assertTrue(planner.Plan((), Counter(), "optimal", None, degradation=1).incomplete)

    def test_isolated_snapshot_and_component_decomposition_skip_unrelated_requests(self):
        stew = next(k for k, v in FOOD_PRIORITIES.items() if v == "high" and 9001401 in output_ids(k))
        data = state(
            {
                300000: 90,
                313011: 100,
                701: 2000,
                353007: 96,
                353012: 48,
                303018: 24,
                353002: 40,
                353005: 30,
                1400503: 40,
                1400403: 80,
                1400303: 40,
                400603: 40,
            },
            (stew, 15),
        )
        self.assertEqual(planner.isolated_snapshot(data, 350000)["requests"], [])
        self.assertEqual(planner.isolated_snapshot(data, 50133)["requests"], [])
        self.assertEqual(len(planner.isolated_snapshot(data, stew)["requests"]), 1)

        with patch.object(planner, "_food_choices", side_effect=AssertionError("Unrelated food must not expand")):
            self.assertEqual(max_craftable(data, 350000), 30)
            self.assertEqual(max_craftable(data, 50133), 5)
            sub_wood = planner.isolated_snapshot(data, 350000)
            self.assertEqual(plan(preview_request(sub_wood, 350000, 7), lightweight=True).recipe_runs(), {302001: 7})
            sub_equip = planner.isolated_snapshot(data, 50133)
            # Post-processing expands the chosen single combo (353002: 40 // 20 = 2) from surplus,
            # while ready_forging picks the best ready combo (353005: 30 // 10 = 3) and capacity mixes 2 + 3 = 5.
            self.assertEqual(plan(preview_request(sub_equip, 50133, 1), lightweight=True).recipe_runs(), {16: 2})
            self.assertEqual(next(planner.ready_forging(preview_request(sub_equip, 50133, 1), set())).runs, 3)

        # Disjoint components solve independently inside solve_balance while preserving exact totals.
        combined = preview_request(preview_request(data, 350000, 7), 50133, 1)
        result = plan(combined, lightweight=True)
        self.assertFalse(result.incomplete)
        self.assertFalse(result.missing)
        self.assertEqual(result.recipe_runs()[302001], 7)
        self.assertEqual(result.recipe_runs()[16], 2)

    def test_forge_fill_never_starves_coexisting_ordinary_request(self):
        # 50045 (recipe 7) and 1200019 share 353002 ingots (5 each).
        order_rid = TERMINAL_RECIPES[1200019].recipe_id
        base_stock = {313011: 25, 353002: 10, 702: 1000, 353012: 40}
        tight = state(base_stock, (50045, 1), (1200019, 1))
        tight_plan = plan(tight, lightweight=True)
        self.assertFalse(tight_plan.missing)
        self.assertEqual(tight_plan.recipe_runs()[7], 1)
        self.assertEqual(tight_plan.recipe_runs()[order_rid], 1)
        # Runtime ready_forging also respects the global allocation and protects later 1200019.
        self.assertEqual(next(planner.ready_forging(tight, set())).runs, 1)

        # Partial surplus (20 ingots -> 5 reserved for 1200019, 15 left for 50045) fills as much as possible (3 slots).
        partial = state({**base_stock, 353002: 20}, (50045, 1), (1200019, 1))
        partial_plan = plan(partial, lightweight=True)
        self.assertFalse(partial_plan.missing)
        self.assertEqual(partial_plan.recipe_runs()[7], 3)
        self.assertEqual(partial_plan.recipe_runs()[order_rid], 1)
        self.assertEqual(next(planner.ready_forging(partial, set())).runs, 3)

        # Full surplus (25 ingots) fills all 4 slots while keeping 5 ingots for 1200019.
        plenty = state({**base_stock, 353002: 25}, (50045, 1), (1200019, 1))
        plenty_plan = plan(plenty, lightweight=True)
        self.assertFalse(plenty_plan.missing)
        self.assertEqual(plenty_plan.recipe_runs()[7], 4)
        self.assertEqual(plenty_plan.recipe_runs()[order_rid], 1)
        self.assertEqual(next(planner.ready_forging(plenty, set())).runs, 4)

        # Under strict shortage (5 ingots total), earlier 50045 still gets its own requested 1 run.
        scarce = state({**base_stock, 353002: 5}, (50045, 1), (1200019, 1))
        self.assertEqual(next(planner.ready_forging(scarce, set())).runs, 1)

        # If the optional global fill plan times out, outer limit stays alive and ready_forging falls back to base_runs.
        outer_limit = opt.TimeLimit(150)
        with patch.object(planner, "_sub_limit", return_value=opt.TimeLimit(0)):
            fallback_ready = next(planner.ready_forging(plenty, set(), limit=outer_limit))
        self.assertFalse(outer_limit.stopped)
        self.assertEqual((fallback_ready.key, fallback_ready.runs), (7, 1))

        # Ordinary max_craftable lets existing 50045 keep its 1 guaranteed run and yield opportunistic fill slots.
        only_equip = state({**base_stock, 353002: 20}, (50045, 1))
        self.assertEqual(max_craftable(only_equip, 1200019), 3)

    def test_forge_fill_preserves_candidate_priority_over_fill_count(self):
        # 50045 candidates are [7, 8, 19, 6]. Give 2 runs for recipe 7 and 4 runs for recipe 8.
        stock = {
            313011: 10,
            353002: 10,
            702: 400,
            353012: 16,
            313001: 20,
            353001: 20,
            700: 800,
            353007: 32,
        }
        data = state(stock, (50045, 1))
        result = plan(data, lightweight=True)
        self.assertFalse(result.missing)
        self.assertEqual([(s.key, s.runs) for s in result.steps], [(7, 2)])
        ready = next(planner.ready_forging(data, set()))
        self.assertEqual((ready.key, ready.runs), (7, 2))

    def test_forge_fill_probes_intermediates_up_to_four_slots_without_starving(self):
        # 50045 qty=1 with 0 ready 313011 and raw 305902 for 4 runs expands 20x 313011 for 4 slots in execution.
        stock = {353012: 32, 313011: 0, 353002: 20, 702: 800, 305902: 60}
        result = plan(state(stock, (50045, 1)), executing=True)
        self.assertFalse(result.missing)
        self.assertEqual([(s.key, s.runs) for s in result.steps], [(309001, 20)])
        self.assertEqual(plan(state(stock, (50045, 1)), lightweight=True).recipe_runs(), {7: 4, 309001: 20})

        # Partial raw materials (305902 for 3 runs) fills as much as possible (3 slots -> 15x 313011).
        partial = state({**stock, 305902: 45}, (50045, 1))
        self.assertEqual(plan(partial, lightweight=True).recipe_runs(), {7: 3, 309001: 15})
        self.assertEqual([(s.key, s.runs) for s in plan(partial, executing=True).steps], [(309001, 15)])

        # Coexisting later 1200019 (needs 5x 353002) restricts 50045's intermediate upgrade to 3 slots (15 ingots left).
        shared = state(stock, (50045, 1), (1200019, 1))
        shared_plan = plan(shared, lightweight=True)
        self.assertFalse(shared_plan.missing)
        self.assertEqual(shared_plan.recipe_runs()[7], 3)
        self.assertEqual(shared_plan.recipe_runs()[309001], 15)
        self.assertEqual(shared_plan.recipe_runs()[TERMINAL_RECIPES[1200019].recipe_id], 1)

        # If the upgrade probe times out, the optimal baseline plan is preserved intact without becoming incomplete.
        with patch.object(planner, "_sub_limit", return_value=opt.TimeLimit(0)):
            fallback = plan(state(stock, (50045, 1)), lightweight=True)
            self.assertFalse(fallback.incomplete)
            self.assertEqual(fallback.status, "optimal")
            self.assertEqual(fallback.recipe_runs(), {7: 1, 309001: 5})

        # Unready earlier equipment's opportunistic 4-slot fill must not hide a later immediately ready equipment order.
        mixed = state(
            {313011: 0, 305902: 60, 353002: 100, 702: 800, 353012: 40, 313002: 5, 706: 400},
            (50045, 1),
            (50140, 1),
        )
        self.assertEqual([(s.item, s.key, s.runs) for s in planner.ready_forging(mixed, set())], [(50140, 18, 1)])
        locked_plan = plan(mixed, unavailable={8}, lightweight=True)
        self.assertFalse(locked_plan.missing)
        self.assertEqual(locked_plan.recipe_runs(), {7: 3, 18: 1, 309001: 15})
        self.assertEqual([(s.item, s.key, s.runs) for s in planner.ready_forging(mixed, {8})], [(50140, 18, 1)])
        # Even with extra non-shared inputs, 50140's opportunistic fill still respects 50045's global reservation.
        extra = state(
            {313011: 0, 305902: 60, 353002: 100, 702: 800, 353012: 40, 313002: 20, 706: 1600},
            (50045, 1),
            (50140, 1),
        )
        self.assertEqual([(s.item, s.key, s.runs) for s in planner.ready_forging(extra, {8})], [(50140, 18, 1)])

    def test_preview_materials_excludes_target_product_and_splits_covered_craft_missing(self):
        # CARVING (1200001) x2 needs 10 BOARD (350000); stock has 4 BOARD + 10 WOOD (300000) -> crafts 6 BOARD (needs 18 WOOD -> 10 covered + 8 missing).
        base_snapshot = state({300000: 10, 350000: 4})
        baseline = plan(base_snapshot, lightweight=True)
        trial = planner.preview_request(base_snapshot, 1200001, 2)
        result = plan(trial, lightweight=True)
        self.assertEqual(
            planner.preview_materials(result, baseline),
            (
                planner.MaterialNeed(300000, covered=10, craft=0, missing=8),
                planner.MaterialNeed(350000, covered=4, craft=6, missing=0),
            ),
        )
        # In-flight batches also count under covered (existing stock + in-flight supply), never as missing or new craft.
        in_flight_snapshot = {
            **state({300000: 0, 350000: 0}),
            "batches": [{"id": 1, "item": 350000, "recipe_id": 302001, "remaining": 5, "eta_at": 100}],
        }
        base_if = plan(in_flight_snapshot, lightweight=True)
        res_if = plan(planner.preview_request(in_flight_snapshot, 1200001, 1), lightweight=True)
        self.assertEqual(
            planner.preview_materials(res_if, base_if),
            (planner.MaterialNeed(350000, covered=5, craft=0, missing=0),),
        )
