"""闪亮奇珍独立采购入口。"""

from src.core.base_game_task import BaseGameTask
from src.home.shiny_treasure import ShinyTreasureShop
from src.icons import Icons


class ShinyTreasureTask(BaseGameTask):
    uses_home = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "闪亮奇珍"
        self.description = "按最大数量购买角色养成和奇波养成的折扣商品，星结卡只买幻彩"
        self.icon = Icons.Task

    def run(self):
        ShinyTreasureShop(self).run()
