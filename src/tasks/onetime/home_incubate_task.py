"""逐桩领取已孵化的奇波，并按列表顺序填充空位。"""

from src.core.base_game_task import BaseGameTask
from src.home.hatch import HatchCollector
from src.home.incubate import HatchIncubator
from src.icons import Icons


class HomeIncubateTask(BaseGameTask):
    uses_home = True
    sub_task_config_name = "HomeIncubateTask"
    sub_task_default_config = {"自动孵蛋": False, "孵化带特殊标志的蛋": False}
    sub_task_config_description = {
        "孵化带特殊标志的蛋": "关闭时跳过右上角带特殊标志的奇波蛋。开启后按列表顺序一起孵化。",
    }
    scroll_cursor_delay = 0.1

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "孵化奇波"
        self.description = "领取已孵化的奇波。开启自动孵蛋后，按顺序用星结卡补满空位。"
        self.icon = Icons.Task
        self.default_config.update(self.sub_task_default_config)
        self.config_description.update(self.sub_task_config_description)
        self.config_type["自动孵蛋"] = {"sub_configs": {True: ["孵化带特殊标志的蛋"]}}

    def _include_special(self) -> bool:
        return self._sub_task_cfg("孵化带特殊标志的蛋") is True

    def run(self):
        if self._sub_task_cfg("自动孵蛋") is not True:
            HatchCollector(self).run()
            return
        incubator = HatchIncubator(self, include_special=self._include_special())
        incubator.run()
        self.info_set(self.tr("本次放入的奇波蛋"), incubator.started)
