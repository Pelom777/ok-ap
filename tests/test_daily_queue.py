"""一轮日常通过真实的超级队列调度器让位。游戏操作与时间用可观察的替身。"""

import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

from ok.task.exceptions import TaskDisabledException

from src.account.context import AccountScope
from src.home.scheduler import CommitConflictError
from src.home.terminal import HomeTerminal
from src.tasks.home_production import ProductionJob
from src.tasks.onetime.daily_task import DailyTask
from src.tasks.onetime.home_daily_task import HomeDailyTask
from src.tasks.onetime.home_inventory_task import HomeInventoryTask


class DailyQueueTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("src.home.terminal.HOME_TERMINAL_FILE", self.root / "terminal.json"))
        self.enterContext(patch("src.super_queue.store.QUEUE_TIMING_FILE", self.root / "timing.json"))
        self.now = 100.0
        clock = SimpleNamespace(time=lambda: self.now)
        for module in ("daily.daily_queue", "home_production"):
            self.enterContext(patch("src.tasks." + module + ".time", clock))
        self.advance = self.enterContext(patch("src.tasks.home_production.run_once"))
        self.terminal = HomeTerminal("")
        self.executor = Mock(pause_start=None)
        self.app = SimpleNamespace(tr=str)
        self.daily: Any = DailyTask(self.executor, self.app)
        self.home: Any = HomeDailyTask(self.executor, self.app)
        self.inventory = HomeInventoryTask(self.executor, self.app)
        self.executor.onetime_tasks = [self.daily, self.home, self.inventory]
        self.daily.config = {**self.daily.default_config, "生成汇总文件": False, "委托每日": True, "每日收菜": True}
        self.daily.ensure_main = Mock()
        self.daily.info_set = Mock()
        self.daily.screenshot = Mock()
        self.daily.log_info = Mock()
        self.daily.sleep = Mock(side_effect=self.tick)
        self.daily.loop = self.loop
        self.events = []
        self.home.config = {**self.home.default_config, "家园订单": True}
        self.inventory.config = dict(self.inventory.default_config)
        self.daily.incubate.run = lambda: self.events.append("hatch")
        self.daily.commission_daily.run = lambda: self.events.append("commission")
        self.daily.claim_daily.run = lambda: self.events.append("claim")
        self.claim = self.enterContext(patch("src.tasks.onetime.home_daily_task.claim_home"))
        self.home._orders = Mock(side_effect=self.order)
        self.manual = self.enterContext(patch("src.tasks.onetime.home_daily_task.run_production"))

    def loop(self, **kwargs):
        self.assertFalse(kwargs["yield_frame"])
        yield from range(50)
        self.fail("One-pass daily did not finish")

    def tick(self, delay):
        self.assertGreater(delay, 0)
        self.now += delay

    def order(self, _settings, terminal, issued, scanned, _collected_at):
        self.events.append("order")
        terminal.add_request(350000, 1)
        issued.add(350000)
        scanned.add(300000)

    @property
    def summary(self):
        assert self.daily.daily_runner is not None
        return self.daily.daily_runner.final_summary

    def test_starts_first_even_short_wait_yields_and_finished_tasks_never_repeat(self):
        scans = []

        def work(task, terminal, *, scanned, **kwargs):
            self.assertIs(task, self.daily)
            self.events.append(("visit", self.now))
            scans.append(set(scanned))
            return ("waiting", 102) if self.now < 102 else ("done", None)

        self.advance.side_effect = work
        self.daily.run()
        self.assertEqual(self.events, ["order", ("visit", 100), "hatch", "commission", "claim", ("visit", 102)])
        self.assertEqual(scans, [{300000}, set()])
        self.assertEqual(self.daily.sleep.call_count, 2)
        self.assertEqual(
            [c.args for c in self.daily.info_set.call_args_list],
            [("预计回访", datetime.fromtimestamp(102).strftime("%m-%d %H:%M:%S")), ("预计回访", "—")],
        )
        self.assertEqual(self.summary["status"], "完成")
        self.assertCountEqual(self.summary["per_round"][0]["success"], ["家园每日", "孵化奇波", "委托每日", "每日收菜"])
        self.claim.assert_called_once()
        self.manual.assert_not_called()
        self.assertFalse((self.root / "timing.json").exists())

    def test_long_wait_resumes_at_next_safe_boundary_and_no_second_round(self):
        def hatch():
            self.events.append("hatch")
            self.now += 3700

        self.daily.incubate.run = hatch

        def work(*args, **kwargs):
            self.events.append("visit")
            return ("waiting", 3700) if self.now < 3700 else ("done", None)

        self.advance.side_effect = work
        self.daily.run()
        self.assertEqual(self.events, ["order", "visit", "hatch", "visit", "commission", "claim"])
        self.daily.sleep.assert_not_called()
        self.assertEqual(self.home._orders.call_count, 1)

    def test_inventory_adds_work_to_waiting_job_without_duplicate_orders(self):
        self.daily.config["更新背包库存"] = True

        def refresh(task, terminal, issued, scanned):
            self.assertEqual(issued, {350000})
            self.events.append("inventory")
            scanned.add(351000)
            terminal.add_request(351000, 1)

        self.advance.side_effect = [("waiting", 600), ("waiting", 102), ("done", None)]
        with patch("src.tasks.onetime.home_inventory_task.update_inventory", side_effect=refresh) as update:
            self.daily.run()
        self.assertEqual(self.events, ["order", "hatch", "commission", "claim", "inventory"])
        update.assert_called_once()
        self.assertEqual(self.now, 102)
        self.assertEqual(len({id(c.args[1]) for c in self.advance.call_args_list}), 1)
        self.assertEqual(self.advance.call_args_list[1].kwargs["scanned"], {351000})
        self.assertCountEqual(self.summary["per_round"][0]["success"], [k for k, _ in self.daily.build_task_plan()])

    def test_no_production_if_harvest_only_and_inventory_autostart_disabled(self):
        self.home.config["家园订单"] = False
        self.inventory.config["自动开始制作"] = False
        self.daily.config["更新背包库存"] = True
        self.terminal.add_request(350000, 1)
        with patch("src.tasks.onetime.home_inventory_task.update_inventory") as refresh:
            self.daily.run()
        self.advance.assert_not_called()
        self.claim.assert_called_once()
        refresh.assert_called_once()
        self.daily.sleep.assert_not_called()

    def test_blocked_work_fails_its_source_without_repeating_or_stopping_later_steps(self):
        self.advance.return_value = ("blocked", ("materials", "missing"))
        self.daily.run()
        self.advance.assert_called_once()
        self.assertEqual(self.events, ["order", "hatch", "commission", "claim"])
        self.assertEqual(self.summary["per_round"][0]["failed"], ["家园每日"])
        self.assertEqual(self.summary["failure_details"][""]["家园每日"], "missing")
        self.assertEqual(self.summary["status"], "部分失败")
        self.assertEqual(len(self.terminal.read()["requests"]), 1)

    def test_uncertain_commit_stops_before_an_inventory_update_can_replay_it(self):
        self.daily.config["更新背包库存"] = True
        self.advance.side_effect = CommitConflictError("inspect first")
        with (
            patch("src.tasks.onetime.home_inventory_task.update_inventory") as refresh,
            self.assertRaises(CommitConflictError),
        ):
            self.daily.run()
        refresh.assert_not_called()
        self.advance.assert_called_once()
        self.assertEqual(self.summary["per_round"][0]["failed"], ["家园每日"])
        self.assertEqual(len(self.terminal.read()["requests"]), 1)

    def test_stop_during_wait_is_attributed_to_home_and_does_not_replay(self):
        self.advance.return_value = ("waiting", 200)
        self.daily.sleep.side_effect = TaskDisabledException()
        with self.assertRaises(TaskDisabledException):
            self.daily.run()
        self.assertEqual(self.summary["status"], "已中止")
        report = self.summary["per_round"][0]
        self.assertEqual(report["aborted"], ["家园每日"])
        self.assertEqual(report["success"], ["孵化奇波", "委托每日", "每日收菜"])
        self.assertFalse(report["failed"])
        self.advance.assert_called_once()

    def test_due_sale_wakes_during_production_but_not_after_all_work_finishes(self):
        window = Mock()
        window.next_at.return_value = 102
        self.home.prepare = Mock(return_value=ProductionJob(self.terminal, sale_window=window))
        self.advance.side_effect = [("waiting", 900), ("done", None)]

        def sell(*args, **kwargs):
            self.events.append(("sell", self.now))
            window.next_at.return_value = 86502

        with patch("src.tasks.home_production.process_sales", side_effect=sell) as sale:
            self.daily.run()
        sale.assert_called_once()
        self.assertEqual(self.events, ["hatch", "commission", "claim", ("sell", 102)])
        self.assertEqual(self.now, 102)

    def test_sale_crossed_by_a_later_task_does_not_restart_finished_production(self):
        window = Mock()
        window.next_at.return_value = 105
        self.home.prepare = Mock(return_value=ProductionJob(self.terminal, sale_window=window))
        self.advance.return_value = ("done", None)

        def hatch():
            self.events.append("hatch")
            self.now = 111

        def sell(*args, **kwargs):
            self.events.append("sell")
            window.next_at.return_value = 86505

        self.daily.incubate.run = hatch
        with patch("src.tasks.home_production.process_sales", side_effect=sell) as sale:
            self.daily.run()
        sale.assert_called_once()
        self.advance.assert_called_once()
        self.assertEqual(self.events, ["hatch", "sell", "commission", "claim"])
        self.daily.sleep.assert_not_called()

    def test_each_login_finishes_before_next_account_and_gets_a_fresh_queue(self):
        self.daily.config["多账户模式"] = True

        def rounds(**kwargs):
            for index, account in enumerate(("a", "b")):
                with self.daily.use_account(AccountScope(account)):
                    self.events.append(("login", account))
                    yield index, 2

        self.daily.iter_multi_account_context = rounds

        def work(task, terminal, **kwargs):
            self.assertEqual(terminal.account, task.current_account_id)
            self.events.append(("visit", terminal.account))
            return ("waiting", self.now + 1) if self.advance.call_count % 2 else ("done", None)

        self.advance.side_effect = work
        self.daily.run()
        self.assertEqual(
            self.events,
            [
                event
                for account in ("a", "b")
                for event in (
                    ("login", account),
                    "order",
                    ("visit", account),
                    "hatch",
                    "commission",
                    "claim",
                    ("visit", account),
                )
            ],
        )
        self.assertEqual([row["account_id"] for row in self.summary["per_round"]], ["a", "b"])
        self.assertIsNot(self.home._orders.call_args_list[0].args[2], self.home._orders.call_args_list[1].args[2])
