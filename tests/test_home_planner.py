import unittest
from collections import Counter
from time import perf_counter
from unittest.mock import patch

from ok.feature.Box import Box

from src.data.home_buildings import HomeBuilding
from src.data.home_orders import FOOD_PRIORITIES, output_ids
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
            self.assertEqual([s.runs for s in result.steps], [1])
        self.assertFalse(plan(snapshot, observations={}).steps)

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
