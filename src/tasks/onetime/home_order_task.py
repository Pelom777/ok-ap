from src.core.base_game_task import BaseGameTask
from src.home.orders.board import OrderBoard
from src.home.scheduler import select_orders as select_orders
from src.icons import Icons
from src.tasks.account_session import task_terminal
from src.tasks.onetime.home_inventory_task import run_production, update_inventory


class HomeOrderTask(BaseGameTask):
    uses_home = True
    submits_home_orders = True
    scroll_cursor_delay = 0.06
    once_sleep_time = 0.45
    sub_task_config_name = "HomeOrderTask"
    sub_task_default_config = {"提交普通订单": False, "使用元素石炉转换": False, "自动开始制作并提交": True}
    queue_config_overrides = {"自动开始制作并提交": False}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "一键家园订单"
        self.description = "将选中的家园订单加入终端，制作时消耗所需物品并交单。"
        self.icon = Icons.Task
        self.default_config.update(self.sub_task_default_config)
        self.config_description.update(
            {"自动开始制作并提交": self.tr("制作缺少的物品，确认入包后返回看板交单。超级队列调用时由随队制作接管。")}
        )

    def run(self, *, issued=None):
        terminal = task_terminal(self)
        config = self.config if self.config is not None else self.default_config
        self.info_set(self.tr("已提交订单"), 0)
        scanned = set()
        pending = next((r for r in terminal.read()["requests"] if r.get("owner") == "home.orders"), None)
        if pending:
            request_id = pending["id"]
        else:
            issued = set() if issued is None else issued
            snapshot = update_inventory(self, terminal, issued, scanned)
            board = OrderBoard(self)
            if config.get("提交普通订单", False):
                ordinary = board.scan(ordinary=True, on_submit=lambda n: self.info_set(self.tr("已提交订单"), n))
                if ordinary.submitted:
                    scanned.clear()
                    snapshot = update_inventory(self, terminal, issued, scanned)
            scan = board.scan()
            kiln = config.get("使用元素石炉转换", False)
            recipe = select_orders(snapshot, scan.orders, kiln)
            if recipe is None:
                return True
            request_id = terminal.add_request(recipe, 1, owner="home.orders", kiln=kiln)

        if vars(self).get("queue_context") or config.get("自动开始制作并提交", True) is not True:
            return True
        return run_production(self, terminal, scanned, request_id=request_id, include_equipment=False)
