import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from src.data.home_orders import (
    BACKPACK_ITEMS,
    FOOD_PRIORITIES,
    MARKET_EVENTS,
    SELLABLE_RECIPES,
    TERMINAL_RECIPES,
    output_ids,
)
from src.home import market, scheduler
from src.home.market import MARKET_ZONE, SaleWindow
from src.home.sales import HomeSales
from src.home.scheduler import process_sales, run_once
from src.home.terminal import HomeTerminal, VirtualRecipe, available_stock
from src.tasks.daily.home_config import HOME_DEFAULTS, HomeSettings
from src.tasks.home_production import run_production
from src.tasks.onetime.home_daily_task import HomeDailyTask

HIGH, LAYERS = (row["item"] for row in HOME_DEFAULTS["制作清单"])
LOW = next(k for k, mode in FOOD_PRIORITIES.items() if mode == "low" and output_ids(k) == output_ids(HIGH))
WOOD, BOARD, CARVING = 300000, 350000, 1200001


class DailySalesTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("src.home.terminal.HOME_TERMINAL_FILE", root / "terminal.json"))
        self.enterContext(patch("src.home.market.HOME_MARKET_FILE", root / "market.json"))
        self.enterContext(patch("src.home.market.HOME_SALE_PENDING_FILE", root / "pending.json"))
        self.enterContext(patch("src.tasks.onetime.home_inventory_task.HOME_RULES_FILE", root / "rules.json"))
        self.terminal = HomeTerminal("")
        self.task = HomeDailyTask(Mock(pause_start=None), Mock(tr=str))
        self.task.tr = lambda message: message
        self.task.config = dict(self.task.default_config)
        self.task.loop = Mock(side_effect=lambda *a, **kw: iter(range(20)))
        self.ensure = self.task.ui_ensure = Mock(return_value=True)
        self.task.executor.device_manager.hwnd_window.exe_full_path = "AzurPromilia.exe"
        self.sell = Mock(return_value=30)

        def sell_max(sales, items, **kwargs):
            income = self.sell(items, **kwargs)
            stock = available_stock(self.terminal.read())
            sales.last_sold = {k: stock[k] for k in items}
            return income

        self.enterContext(patch.object(HomeSales, "sell_max", sell_max))
        self.event = self.enterContext(patch.object(HomeSales, "open"))
        self.event.return_value = SimpleNamespace(increased=frozenset())
        self.claim = self.enterContext(patch("src.home.scheduler.claim_home"))
        self.inventory = self.enterContext(patch("src.home.scheduler.HomeInventory")).return_value.scan_tabs

    def scan(self, counts, at=1):
        return self.terminal.apply_scan(self.terminal.read()["revision"], counts, at)

    def start(self, key, n, mode="always"):
        rid = self.terminal.add_request(key, n, owner=f"home.daily/{key}", sale=mode)
        recipe = TERMINAL_RECIPES[key]
        self.terminal.confirm_start(rid, key, recipe, recipe.buildings[0], n, {}, 100)
        return rid

    def test_queue_order_and_craft_use_one_inventory_and_leave_both_for_host(self):
        host = SimpleNamespace(home_terminal=self.terminal, trial=False)
        vars(self.task)["queue_context"] = SimpleNamespace(host=host)
        self.task.config.update(
            {
                "家园订单": True,
                "制作与出售": True,
                "制作清单": [{"item": BOARD, "reserve": 5}],
                "定时收菜出售": True,
                "提前出售分钟数": 1440,
            }
        )
        self.inventory.return_value = {**dict.fromkeys(BACKPACK_ITEMS, 0), WOOD: 30}
        with (
            patch("src.tasks.onetime.home_daily_task.claim_home") as initial,
            patch("src.tasks.onetime.home_daily_task.OrderBoard") as board,
            patch("src.tasks.onetime.home_daily_task.run_production") as production,
        ):
            board.return_value.scan.return_value.orders = [SimpleNamespace(item=WOOD, quantity=6)]
            self.assertTrue(self.task.run())
        initial.assert_called_once()
        self.claim.assert_not_called()
        self.inventory.assert_called_once()
        self.assertEqual(host.sale_window.items, (BOARD,))
        self.assertTrue(host.sale_window.attempted)
        requests = self.terminal.read()["requests"]
        self.assertEqual(requests[0]["recipe"]["ingredients"], ((WOOD, 6),))
        self.assertEqual((requests[1]["item"], requests[1]["quantity"]), (BOARD, 3))
        production.assert_not_called()
        self.sell.assert_not_called()

    def test_manual_run_sells_receipt_from_initial_collection_once(self):
        self.scan(dict.fromkeys(output_ids(HIGH), 0))
        self.start(HIGH, 3)
        self.task.config.update({"制作与出售": True, "制作清单": [{"item": HIGH, "reserve": 0}]})
        self.inventory.return_value = {**dict.fromkeys(BACKPACK_ITEMS, 0), 9001401: 1, 9001403: 2}
        with patch("src.tasks.onetime.home_daily_task.claim_home") as initial:
            self.assertTrue(self.task.run())
        initial.assert_called_once()
        self.claim.assert_not_called()
        self.inventory.assert_called_once()
        self.sell.assert_called_once_with((9001401, 9001403), require_increase=frozenset())
        self.assertFalse(self.terminal.read()["sales"])

    def test_defaults_and_reject_invalid_configuration_before_input(self):
        settings = HomeSettings.read({"制作与出售": True})
        self.assertEqual(settings.crafts, ((HIGH, 0), (LAYERS, 0)))
        self.assertEqual(settings.policy, "increased")
        self.assertEqual([FOOD_PRIORITIES[k] for k, _ in settings.crafts], ["high", "high"])
        self.assertEqual([output_ids(k)[0] for k, _ in settings.crafts], [9001401, 9002601])
        for bad in (
            {"制作清单": [{"item": WOOD, "reserve": 0}]},
            {"制作清单": [{"item": BOARD, "reserve": -1}]},
            {"提前出售分钟数": 0},
            {"提前出售分钟数": 1441},
            {"提前出售分钟数": True},
            {"提前出售分钟数": "03:30"},
            {"红茄种子": False},
        ):
            self.task.config.update({"制作与出售": True, "定时收菜出售": True, **bad})
            with self.assertRaises(ValueError), patch("src.tasks.onetime.home_daily_task.claim_home") as claim:
                self.task.run()
            claim.assert_not_called()
            self.task.config = dict(self.task.default_config)

    def test_reserve_applies_per_row_after_earlier_requests_and_can_be_zero(self):
        self.scan({WOOD: 30, BOARD: 0, CARVING: 0})
        self.terminal.add_request(VirtualRecipe(((WOOD, 6),), "home.submit_orders"), 1, owner="home.orders")
        settings = HomeSettings.read(
            {"制作与出售": True, "制作清单": [{"item": BOARD, "reserve": 5}, {"item": CARVING, "reserve": 0}]}
        )
        for _ in range(2):
            self.task._crafts(settings, self.terminal, {WOOD, BOARD, CARVING}, 1)
        orders = self.terminal.read()["requests"][1:]
        self.assertEqual(
            [(r["item"], r["quantity"], r["sale"]) for r in orders],
            [(BOARD, 3, "increased"), (CARVING, 1, "increased")],
        )
        self.terminal.cancel_request(orders[0]["id"])
        reserved = HomeSettings.read({"制作与出售": True, "制作清单": [{"item": BOARD, "reserve": 8}]})
        self.task._crafts(reserved, self.terminal, {WOOD, BOARD, CARVING}, 1)
        self.assertEqual(len(self.terminal.read()["requests"]), 2)
        self.assertFalse(self.terminal.read().get("sales"))

    def test_sale_is_created_by_verified_completion_only_and_survives_restart(self):
        counts = dict.fromkeys(output_ids(HIGH), 0)
        self.scan(counts)
        self.start(HIGH, 5)
        counts[9001402] = 2
        self.assertFalse(self.scan(counts, 20).get("sales"))
        counts[9001404] = 3
        self.assertFalse(self.scan(counts, 100)["requests"])
        self.terminal = HomeTerminal("")
        self.inventory.return_value = counts
        self.assertEqual(run_once(self.task, self.terminal), ("done", None))
        self.sell.assert_called_once_with((9001402, 9001404), require_increase=frozenset())
        self.assertFalse(self.terminal.read()["sales"])
        self.assertEqual(available_stock(self.terminal.read())[9001402], 0)
        self.assertEqual(run_once(self.task, self.terminal), ("done", None))
        self.sell.assert_called_once()
        self.event.assert_not_called()

    def test_bonus_finishes_request_before_the_last_cooking_slot(self):
        counts = dict.fromkeys(output_ids(HIGH), 0)
        self.scan(counts)
        recipe = TERMINAL_RECIPES[HIGH]
        rid = self.terminal.add_request(HIGH, 5, owner=f"home.daily/{HIGH}", sale="always")
        first = self.terminal.confirm_start(rid, HIGH, recipe, recipe.buildings[0], 4, {}, 60)
        last = self.terminal.confirm_start(first, HIGH, recipe, recipe.buildings[0], 1, {}, 100)
        memory = scheduler._ProductionMemory("", early_checks={first: 50, last: 80})
        scheduler._manual_memory[self.terminal] = memory
        scanned = scheduler.required_items(self.terminal.read())
        self.inventory.return_value = {**counts, 9001401: 5}
        with patch("src.home.scheduler.time.time", return_value=50):
            self.assertEqual(run_once(self.task, self.terminal, scanned=scanned), ("waiting", 80))
            self.assertEqual(run_once(self.task, self.terminal, scanned=scanned), ("waiting", 80))
        self.assertEqual(self.terminal.read()["sales"][0]["id"], rid)
        self.assertFalse(self.terminal.read()["batches"])
        self.claim.assert_called_once()
        self.sell.assert_not_called()
        self.inventory.return_value = {**counts, 9001401: 5, 9001402: 1}
        with patch("src.home.scheduler.time.time", return_value=80):
            self.assertEqual(run_once(self.task, self.terminal, scanned=scanned), ("done", None))
            self.assertEqual(run_once(self.task, self.terminal, scanned=scanned), ("done", None))
        self.assertEqual(self.claim.call_count, 2)
        self.sell.assert_called_once_with((9001401, 9001402), require_increase=frozenset())
        self.assertFalse(self.terminal.read()["sales"])
        self.assertFalse(available_stock(self.terminal.read())[9001402])

    def test_deferred_sale_does_not_hold_another_sale_or_its_own_deadline(self):
        counts = {**dict.fromkeys(output_ids(HIGH), 0), BOARD: 0}
        self.scan(counts)
        rid = self.start(HIGH, 2)
        self.start(BOARD, 3)
        self.start(LAYERS, 1)
        self.scan({**counts, 9001401: 2, BOARD: 3}, 20)
        scheduler._manual_memory[self.terminal] = scheduler._ProductionMemory("", sale_checks={rid: 80})
        scanned = scheduler.required_items(self.terminal.read()) | counts.keys()
        with patch("src.home.scheduler.time.time", return_value=50):
            self.assertEqual(run_once(self.task, self.terminal, scanned=scanned), ("waiting", 80))
        self.sell.assert_called_once_with((BOARD,), require_increase=frozenset())
        self.assertEqual([row["id"] for row in self.terminal.read()["sales"]], [rid])
        self.claim.assert_not_called()

    def test_filters_variable_prices_exempts_fixed_and_never_sells_unselected_grades(self):
        sales = HomeSales(self.task)
        self.assertEqual(sales.eligible({353006: "increased"}), [353006])
        self.event.assert_not_called()
        self.event.return_value = SimpleNamespace(increased={9001401})
        self.assertEqual(
            sales.eligible({9001401: "increased", 9001402: "increased", 353006: "increased"}), [9001401, 353006]
        )
        self.scan({9001401: 0, 9001402: 20})
        self.start(9001401, 1, "increased")
        self.scan({9001401: 1, 9001402: 20}, 100)
        process_sales(self.task, self.terminal, {9001401, 9001402})
        self.sell.assert_called_once_with((9001401,), require_increase={9001401})

    def test_cached_prices_exclude_finished_goods_before_any_repeat_visit(self):
        item = 9001401
        event = next(e for e in MARKET_EVENTS.values() if item not in e.increased)
        market.remember_event("cn:", market.market_day(), event)
        self.scan({item: 0})
        for n, scanned in enumerate(({item}, set()), 1):
            self.start(item, 1, "increased")
            self.assertTrue(self.scan({item: n}, 100)["sales"])
            process_sales(self.task, self.terminal, scanned)
            self.assertFalse(self.terminal.read()["sales"])
            self.assertEqual(available_stock(self.terminal.read())[item], n)
        self.ensure.assert_not_called()
        self.event.assert_not_called()
        self.inventory.assert_not_called()
        self.claim.assert_not_called()
        self.sell.assert_not_called()

    def test_cached_prices_keep_timed_harvest_but_skip_the_sales_page(self):
        item = 9001401
        event = next(e for e in MARKET_EVENTS.values() if item not in e.increased)
        market.remember_event("cn:", market.market_day(), event)
        window = SaleWindow("cn:", (item,), "increased", 1440)
        self.inventory.return_value = {item: 8}
        for _ in range(2):
            process_sales(self.task, self.terminal, set(), window=window)
        self.claim.assert_called_once()
        self.inventory.assert_called_once()
        self.ensure.assert_not_called()
        self.event.assert_not_called()
        self.sell.assert_not_called()

    def test_cached_prices_do_not_skip_eligible_unscanned_goods(self):
        item = 9001401
        event = next(e for e in MARKET_EVENTS.values() if item in e.increased)
        market.remember_event("cn:", market.market_day(), event)
        self.scan({item: 0})
        self.start(item, 1, "increased")
        self.scan({item: 1}, 100)
        self.inventory.return_value = {item: 1}
        process_sales(self.task, self.terminal, set())
        self.inventory.assert_called_once()
        self.event.assert_not_called()
        self.sell.assert_called_once_with((item,), require_increase={item})
        self.assertFalse(self.terminal.read()["sales"])

    def test_previous_market_day_requires_new_journal_before_shipping_and_debiting(self):
        with patch("src.home.market.market_day", return_value="2026-12-23"):
            market.remember_event("cn:", "2026-12-23", MARKET_EVENTS[20001])
        self.event.return_value = MARKET_EVENTS[20006]
        self.scan({9002601: 0, 9001401: 0})
        self.start(9002601, 1, "increased")
        self.start(9001401, 1, "increased")
        self.scan({9002601: 2, 9001401: 3}, 100)
        with patch("src.home.market.market_day", return_value="2026-12-24"):
            process_sales(self.task, self.terminal, {9002601, 9001401})
        self.event.assert_called_once_with(need_market=True)
        self.sell.assert_called_once_with((9001401,), require_increase={9001401})
        stock = available_stock(self.terminal.read())
        self.assertEqual((stock[9002601], stock[9001401]), (2, 0))

    def test_partial_timed_sale_keeps_remainder_and_credits_later_receipts(self):
        keys = output_ids(LOW)
        counts = dict.fromkeys(keys, 0)
        self.scan(counts)
        self.start(LOW, 6)
        counts[keys[0]] = 1
        counts[keys[2]] = 2
        self.inventory.return_value = counts
        window = SaleWindow("cn:", keys, "always", 1440)
        with (
            patch("src.home.scheduler.time.time", return_value=50),
            patch.object(SaleWindow, "claim", return_value=True),
        ):
            process_sales(self.task, self.terminal, set(), window=window)
        self.claim.assert_called_once()
        self.sell.assert_called_once_with((keys[0], keys[2]), require_increase=frozenset())
        self.assertEqual(self.terminal.read()["requests"][0]["remaining"], 3)
        self.scan({**dict.fromkeys(keys, 0), keys[0]: 3}, 100)
        process_sales(self.task, self.terminal, set(keys))
        self.assertEqual(
            self.sell.call_args_list,
            [call((keys[0], keys[2]), require_increase=frozenset()), call((keys[0],), require_increase=frozenset())],
        )
        self.assertFalse(self.terminal.read()["requests"])

    def test_weekly_or_unknown_sale_failure_keeps_sales_and_stock(self):
        self.scan({BOARD: 0})
        self.start(BOARD, 5)
        self.scan({BOARD: 5}, 100)
        self.sell.side_effect = RuntimeError("unconfirmed")
        with self.assertRaisesRegex(RuntimeError, "unconfirmed"):
            process_sales(self.task, self.terminal, {BOARD})
        self.assertTrue(self.terminal.read()["sales"])
        self.assertEqual(available_stock(self.terminal.read())[BOARD], 5)

    def test_weekly_fill_only_debits_sold_units_and_stops_following_batches(self):
        items = (BOARD, *[i for i in SELLABLE_RECIPES if i > 0 and i != BOARD][:16])
        self.scan({BOARD: 0})
        self.start(BOARD, 5)
        self.inventory.return_value = dict.fromkeys(items, 5)
        window = SaleWindow("cn:", items, "always", 1440)

        def fill(sales, group, **kwargs):
            self.sell(group, **kwargs)
            sales.last_sold = {BOARD: 2}
            market.remember_weekly_full(sales.account(), market.market_day())
            return 30

        with patch.object(HomeSales, "sell_max", fill), patch.object(SaleWindow, "claim", return_value=True):
            process_sales(self.task, self.terminal, set(), window=window)
        self.sell.assert_called_once_with(items[:16], require_increase=frozenset())
        snapshot = self.terminal.read()
        self.assertFalse(snapshot["sales"])
        self.assertEqual(available_stock(snapshot), {**self.inventory.return_value, BOARD: 3})

    def test_full_week_skips_sale_checks_but_keeps_harvest_and_clears_completed_work(self):
        market.remember_weekly_full("cn:", market.market_day())
        self.scan({BOARD: 0})
        self.start(BOARD, 5, "increased")
        self.scan({BOARD: 5}, 100)
        process_sales(self.task, self.terminal, set())
        self.claim.assert_not_called()
        self.assertFalse(self.terminal.read()["sales"])
        window = SaleWindow("cn:", (BOARD,), "increased", 1440)
        scanned = {BOARD}
        for _ in range(2):
            process_sales(self.task, self.terminal, scanned, window=window)
        self.claim.assert_called_once()
        self.assertFalse(scanned)
        self.assertEqual(available_stock(self.terminal.read())[BOARD], 5)
        self.inventory.assert_not_called()
        self.event.assert_not_called()
        self.sell.assert_not_called()

    def test_default_window_follows_market_reset_in_both_local_time_zones(self):
        settings = HomeSettings.read({"制作与出售": True})
        self.assertEqual(settings.minutes_before_reset, 30)
        assert settings.minutes_before_reset is not None
        for account, local in (
            ("cn:a", datetime(2026, 12, 31, 23, 30, tzinfo=MARKET_ZONE)),
            ("jp:a", datetime(2027, 1, 1, 0, 30, tzinfo=timezone(timedelta(hours=9)))),
        ):
            window = SaleWindow(account, (BOARD,), settings.policy, settings.minutes_before_reset)
            start = local.timestamp()
            self.assertEqual(window.next_at(start - 1), start)
            self.assertEqual(window.next_at(start + 1799), start)
            self.assertEqual(window.next_at(start + 1800), start + 86400)
            self.assertEqual(window.next_at(start + 4 * 3600), start + 86400)
        self.assertIsNone(HomeSettings.read({"制作与出售": True, "定时收菜出售": False}).minutes_before_reset)

    def test_one_window_per_server_account_and_market_day(self):
        def window(account="cn:a", minutes=120):
            return SaleWindow(account, (BOARD,), "always", minutes)

        now = datetime(2026, 12, 23, 22, tzinfo=MARKET_ZONE)
        current = window()
        self.assertFalse(current.claim(now.timestamp() - 1))
        with patch("src.home.market.market_day", return_value="2026-12-23"):
            self.assertTrue(current.claim(now.timestamp()))
            self.assertFalse(window().claim((now + timedelta(hours=1)).timestamp()))
            self.assertTrue(window("jp:a").claim(now.timestamp()))
            self.assertTrue(window("cn:b").claim(now.timestamp()))
            self.assertFalse(window("cn:c", 30).claim((now + timedelta(hours=1)).timestamp()))
            self.assertTrue(window("cn:c", 30).claim((now + timedelta(minutes=90)).timestamp()))
        self.assertEqual(current.next_at(now.timestamp()), (now + timedelta(days=1)).timestamp())
        self.assertFalse(window().claim((now + timedelta(hours=2)).timestamp()))
        with patch("src.home.market.market_day", return_value="2026-12-24"):
            self.assertTrue(current.claim((now + timedelta(days=1)).timestamp()))

    def test_japan_market_cache_and_timed_attempt_roll_over_together(self):
        jst = timezone(timedelta(hours=9))
        reset = datetime(2026, 12, 24, 1, tzinfo=jst)
        window = SaleWindow("jp:a", (BOARD,), "increased", 30)
        with patch("src.home.market.datetime", wraps=datetime) as clock:
            clock.now.return_value = reset - timedelta(seconds=1)
            market.remember_event("jp:a", market.market_day(), MARKET_EVENTS[20001])
            self.assertTrue(window.claim(reset.timestamp() - 1))
            self.assertEqual(market.cached_event("jp:a"), MARKET_EVENTS[20001])
            clock.now.return_value = reset
            self.assertIsNone(market.cached_event("jp:a"))
            self.assertFalse(window.claim(reset.timestamp()))
            market.remember_event("jp:a", market.market_day(), MARKET_EVENTS[20006])
            clock.now.return_value = reset + timedelta(hours=4)
            self.assertEqual(market.cached_event("jp:a"), MARKET_EVENTS[20006])
            self.assertFalse(window.claim(clock.now.return_value.timestamp()))
            clock.now.return_value = reset + timedelta(hours=23, minutes=30)
            self.assertTrue(window.claim(clock.now.return_value.timestamp()))

    def test_timed_sale_reuses_collection_only_inside_window(self):
        now = datetime(2026, 12, 23, 22, 1, tzinfo=MARKET_ZONE).timestamp()
        self.scan({BOARD: 0})
        self.inventory.return_value = {BOARD: 1}
        with (
            patch("src.home.scheduler.time.time", return_value=now),
            patch.object(SaleWindow, "claim", return_value=True),
        ):
            window = SaleWindow("cn:", (BOARD,), "always", 120)
            process_sales(self.task, self.terminal, {BOARD}, window=window, collected_at=now - 1)
            self.claim.assert_not_called()
            process_sales(self.task, self.terminal, {BOARD}, window=window, collected_at=now - 120)
            self.claim.assert_called_once()
            self.sell.assert_called_once_with((BOARD,), require_increase=frozenset())

    def test_timed_sale_batches_whole_stacks_and_preserves_board_materials(self):
        items = (BOARD, *[i for i in SELLABLE_RECIPES if i > 0 and i != BOARD][:17])
        self.terminal.add_request(VirtualRecipe(((BOARD, 1),), "home.submit_orders"), 1, owner="home.orders")
        self.inventory.return_value = dict.fromkeys(items, 3)
        window = SaleWindow("cn:", items, "always", 1440)
        with patch.object(SaleWindow, "claim", return_value=True):
            process_sales(self.task, self.terminal, set(), window=window)
        self.assertEqual(
            self.sell.call_args_list,
            [call(items[1:17], require_increase=frozenset()), call(items[17:], require_increase=frozenset())],
        )
        self.assertEqual(available_stock(self.terminal.read())[BOARD], 3)

    def test_changed_server_does_not_claim_window_or_sell(self):
        window = SaleWindow("jp:", (BOARD,), "always", 1440)
        with self.assertRaisesRegex(RuntimeError, "account changed"):
            process_sales(self.task, self.terminal, set(), window=window)
        self.assertFalse(window.attempted)
        self.claim.assert_not_called()
        self.sell.assert_not_called()

    def test_inline_wait_checks_clock_before_production_eta(self):
        window = Mock()
        window.next_at.return_value = 110
        time = [100]
        self.task.sleep = Mock(side_effect=lambda delay: time.__setitem__(0, 110))
        with (
            patch("src.tasks.home_production.time.time", side_effect=lambda: time[0]),
            patch("src.tasks.home_production.run_once", side_effect=[("waiting", 500), ("done", None)]),
            patch("src.tasks.home_production.process_sales") as process,
        ):
            self.assertTrue(run_production(self.task, self.terminal, set(), sale_window=window))
        process.assert_called_once()
