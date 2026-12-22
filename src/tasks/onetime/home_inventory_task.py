"""Update the home terminal from a fresh collection and backpack scan."""

import json
import time

from PySide6.QtCore import QLockFile

from src.core.base_game_task import BaseGameTask
from src.core.user_data import HOME_RULES_FILE
from src.data.home_orders import TERMINAL_RECIPES, output_ids
from src.home.scheduler import CommitConflictError, due_for_collection, refresh_inventory, run_once
from src.home.terminal import MAX_QUANTITY, HomeTerminal, available_stock, validate_request
from src.icons import Icons
from src.tasks.account_session import check_terminal_account, task_terminal
from src.workshop.store import atomic_write


def _rules_file():
    try:
        rules = json.loads(HOME_RULES_FILE.read_bytes())
    except FileNotFoundError:
        return {}
    if not isinstance(rules, dict):
        raise ValueError("Invalid replenishment rules")
    return rules


def _check_rule(item, rule):
    validate_request(item, rule["quantity"], rule["kiln"])
    if (
        item not in TERMINAL_RECIPES
        or type(rule["enabled"]) is not bool
        or type(rule["threshold"]) is not int
        or not 1 <= rule["threshold"] <= MAX_QUANTITY
    ):
        raise ValueError("Invalid replenishment rule")


def read_rules(account):
    rules = {int(k): v for k, v in _rules_file().get(account, {}).items()}
    for item, rule in rules.items():
        _check_rule(item, rule)
    return rules


def save_rule(account, item, rule):
    if rule is not None:
        _check_rule(item, rule)
    HOME_RULES_FILE.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(HOME_RULES_FILE) + ".lock")
    if not lock.tryLock(1000):
        raise BlockingIOError(str(HOME_RULES_FILE))
    try:
        accounts = _rules_file()
        rules = accounts.setdefault(account, {})
        if rule is None:
            rules.pop(str(item), None)
        else:
            rules[str(item)] = rule
        atomic_write(HOME_RULES_FILE, json.dumps(accounts, ensure_ascii=False).encode())
    finally:
        lock.unlock()


def update_inventory(task, terminal, issued, scanned):
    snapshot = refresh_inventory(task, terminal, scanned=scanned)
    stock = available_stock(snapshot)
    busy = {row["item"] for row in snapshot["requests"] + snapshot["batches"]}
    for item, rule in read_rules(terminal.account).items():
        if not rule["enabled"] or item in issued or item in busy:
            continue
        ids = output_ids(item)
        if scanned.issuperset(ids) and sum(stock[k] for k in ids) < rule["threshold"]:
            terminal.add_request(item, rule["quantity"], owner=f"rule/{item}", kiln=rule["kiln"])
            issued.add(item)
    return terminal.read()


def run_production(task, terminal, scanned, *, request_id=None, include_equipment=True):
    cooldowns = {}
    wake_at = 0
    for _ in task.loop(time_out=float("inf"), yield_frame=False):
        task.executor.check_enabled()
        if request_id is not None and not any(r["id"] == request_id for r in terminal.read()["requests"]):
            return False
        now = time.time()
        delay = wake_at - now
        if delay > 0 and not due_for_collection(
            terminal.read()["batches"], now, cooldowns, include_equipment=include_equipment
        ):
            task.sleep(min(delay, 1.0))
            continue
        try:
            status, detail = run_once(task, terminal, scanned=scanned, include_equipment=include_equipment)
        except CommitConflictError as exc:
            task.log_warning(str(exc))
            task.info_set(task.tr("待核对"), str(exc))
            return False
        if request_id is not None and not any(r["id"] == request_id for r in terminal.read()["requests"]):
            return True
        if status == "waiting":
            wake_at = detail
        elif status == "blocked":
            task.log_warning(detail[1])
            task.info_set(task.tr("Error"), detail[1])
            return False
        elif status == "done":
            return True
        else:
            raise ValueError(status)


class HomeInventoryTask(BaseGameTask):
    uses_home = True
    scroll_cursor_delay = 0.06
    once_sleep_time = 0.45
    queue_replay_safe = True
    sub_task_config_name = "HomeInventoryTask"
    sub_task_default_config = {"自动开始制作": True}
    queue_config_overrides = {"自动开始制作": False}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "更新背包库存"
        self.description = "一键收集家园并扫描背包，按补货规则下单。"
        self.icon = Icons.Task
        self.default_config.update(self.sub_task_default_config)
        self.config_description.update(
            {"自动开始制作": self.tr("更新库存后执行终端待办。家园终端和超级队列调用时自动关闭。")}
        )
        self.requested_terminal: HomeTerminal | None = None
        self.crafting = False
        self.completed_runs = 0

    def disable(self):
        self.requested_terminal = None
        super().disable()

    def run(self, *, issued=None):
        issued = set() if issued is None else issued
        ctx = vars(self).get("queue_context")
        if not ctx and not self.has_account_binding and self.requested_terminal is not None:
            terminal, self.requested_terminal = self.requested_terminal, None
            with self.use_account(self.account_scope, options=self.queue_config_overrides):
                completed = self._update(terminal, issued)
        else:
            completed = self._update(task_terminal(self), issued)
        if completed and not self.has_account_binding:
            self.completed_runs += 1
        return completed

    def _update(self, terminal, issued):
        check_terminal_account(self, terminal)
        scanned = set()
        update_inventory(self, terminal, issued, scanned)
        if vars(self).get("queue_context") or self._sub_task_cfg("自动开始制作") is not True:
            return True
        self.crafting = True
        try:
            return run_production(self, terminal, scanned)
        finally:
            self.crafting = False


class HomeProductionTask(BaseGameTask):
    """Only the terminal's explicit button can arm this hidden entry point."""

    scroll_cursor_delay = 0.06
    once_sleep_time = 0.45
    ensure_main_on_start = False
    owns_game = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = self.tr("制作")
        self.visible = False
        self.requested_terminal: HomeTerminal | None = None
        self.completed_runs = 0

    def disable(self):
        self.requested_terminal = None
        super().disable()

    def run(self):
        terminal, self.requested_terminal = self.requested_terminal, None
        if terminal is None:
            raise ValueError(self.tr("请从超级队列或家园终端启动。"))
        check_terminal_account(self, terminal)
        snapshot = terminal.read()
        if snapshot["requests"] or snapshot["batches"]:
            self._logged_in = False
            self.ensure_main()
        completed = run_production(self, terminal, set())
        if completed:
            self.completed_runs += 1
        return completed
