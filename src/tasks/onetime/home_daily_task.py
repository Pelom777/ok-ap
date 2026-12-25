"""家园每日。收菜后按配置顺序执行，所有制作共用同一账号的终端。"""

import time
from copy import deepcopy

from src.core.base_game_task import BaseGameTask
from src.core.config_migration import legacy_sale_minutes, migrate_home_daily, migrate_home_options
from src.data.home_orders import output_ids
from src.home.farm_hut import FarmHut
from src.home.harvest import claim_home
from src.home.market import SaleWindow
from src.home.orders.board import OrderBoard
from src.home.sales import HomeSales
from src.home.scheduler import max_craftable, process_sales, refresh_inventory, select_orders
from src.home.seed_shop import SeedShop
from src.icons import Icons
from src.tasks.account_session import task_terminal
from src.tasks.daily.home_config import HOME_DEFAULTS, HomeSettings
from src.tasks.home_production import ProductionJob, run_production
from src.tasks.onetime.home_inventory_task import update_inventory


class HomeDailyTask(BaseGameTask):
    uses_home = True
    custom_account_editor = True
    scroll_cursor_delay = 0.06
    once_sleep_time = 0.45
    config_key_migrations = {"自动添加种子": "调整耕作小屋", "出售时间": "提前出售分钟数"}
    config_value_migrations = {"提前出售分钟数": legacy_sale_minutes}
    sub_task_config_name = "HomeDailyTask"
    sub_task_default_config = HOME_DEFAULTS

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "家园每日"
        self.icon = Icons.Task
        self.description = "先收菜，再按「家园每日」页的设置执行。"
        self.default_config.update(deepcopy(HOME_DEFAULTS))
        self.config_type.update({key: {"hidden": True} for key in HOME_DEFAULTS})

    @staticmethod
    def migrate_queue_options(options):
        # 旧队列可带已删除的选种字段，忽略它们，按当前产物比例运行。
        return migrate_home_options({k: v for k, v in options.items() if k not in ("固定全种", "填充空位")})

    def load_config(self):
        migrate_home_daily()
        super().load_config()

    def _orders(self, settings, terminal, issued, scanned, collected_at):
        self.info_set(self.tr("已提交订单"), 0)
        board = OrderBoard(self)
        if settings.ordinary:
            board.scan(ordinary=True, on_submit=lambda n: self.info_set(self.tr("已提交订单"), n))
        # 普通单先交，再盘点一次，确保虚拟配方与后面的 MAX 没有重复占用原料。
        snapshot = update_inventory(self, terminal, issued, scanned, collected_at=collected_at)
        # 旧订单不参与本轮原料分配。看板读取和选单都成功后才替换，空看板也会撤销旧请求。
        owner = "home.orders"
        other = [r for r in snapshot["requests"] if r.get("owner") != owner]
        recipe = select_orders({**snapshot, "requests": other}, board.scan().orders, settings.kiln)
        terminal.replace_virtual_request(snapshot["revision"], owner, recipe, kiln=settings.kiln)

    def _crafts(self, settings, terminal, scanned, collected_at):
        if not scanned:
            refresh_inventory(self, terminal, scanned=scanned, collected_at=collected_at)
        for item, reserve in settings.crafts:
            self.executor.check_enabled()
            snapshot = terminal.read()
            owner = f"home.daily/{item}"
            if any(row.get("owner") == owner for row in snapshot["requests"]):
                continue
            # 每次重新读取，先前的订单和清单项已经预留了材料。
            quantity = max_craftable(snapshot, item) - reserve
            if quantity > 0:
                terminal.add_request(item, quantity, owner=owner, sale=settings.policy, revision=snapshot["revision"])

    def prepare(self, *, issued=None) -> ProductionJob | None:
        """只做本次清单的操作与下单。返回后可多次回访制作，不重复下单。"""
        settings = HomeSettings.read(self.config)
        ctx = vars(self).get("queue_context")
        terminal = task_terminal(self) if settings.orders or settings.crafts else None
        if ctx:
            ctx.host.sale_window = None
            ctx.host.close_game_after = None
        collected_at = time.time()
        claim_home(self)
        if settings.limits:
            SeedShop(self).buy(settings.limits)
        if settings.ratios:
            FarmHut(self).adjust_daily(settings.ratios)
        if terminal is None:
            return None

        scanned = set()
        if settings.orders:
            self._orders(settings, terminal, issued if issued is not None else set(), scanned, collected_at)
        if settings.crafts:
            self._crafts(settings, terminal, scanned, collected_at)

        window = None
        if settings.minutes_before_reset is not None and not (ctx and ctx.host.trial):
            items = tuple(dict.fromkeys(k for item, _ in settings.crafts for k in output_ids(item)))
            window = SaleWindow(HomeSales(self).account(), items, settings.policy, settings.minutes_before_reset)
            process_sales(self, terminal, scanned, window=window, collected_at=collected_at)
        close_after = (
            settings.close_game_after_minutes * 60
            if settings.close_game_after_minutes is not None and not (ctx and ctx.host.trial)
            else None
        )
        if ctx:
            ctx.host.sale_window = window
            ctx.host.close_game_after = close_after
        return ProductionJob(terminal, scanned, window, close_after)

    def run(self):
        job = self.prepare()
        if job is None or vars(self).get("queue_context"):
            return True
        if job.close_game_after is not None:
            return run_production(
                self,
                job.terminal,
                job.scanned,
                sale_window=job.sale_window,
                close_game_after=job.close_game_after,
            )
        return run_production(self, job.terminal, job.scanned, sale_window=job.sale_window)
