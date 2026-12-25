"""Backpack browser, crafting monitor and replenishment rules."""

from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import datetime

from ok import Icon
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.dialogs import Dialog
from ok.ui.qt.kit.icons import icon
from ok.ui.qt.kit.inputs import ComboBox, NumberBox
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.kit.table import Table
from ok.ui.qt.kit.tabs import TabStrip
from ok.ui.qt.kit.theme import theme
from ok.ui.qt.tasks.tasks_page import start_pending, start_task, stop_task, task_status
from ok.ui.qt.widget.CustomTab import CustomTab
from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QBoxLayout,
    QCheckBox,
    QCompleter,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QSizePolicy,
    QStackedWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.account.store import account_key, account_label, get_account_list_text, parse_account_list_text
from src.data.home_forging import (
    EQUIPMENT_OPTION_GROUPS,
    EQUIPMENT_RARITIES,
    EQUIPMENT_SLOTS,
    EQUIPMENT_TARGETS_BY_ID,
    forging_recipe_label,
)
from src.data.home_orders import (
    BACKPACK_ITEMS,
    FOOD_PRIORITIES,
    ITEM_BAG_CATEGORIES,
    ITEM_RARITIES,
    TERMINAL_BUILDINGS,
    TERMINAL_RECIPES,
    output_ids,
)
from src.data.home_recipes import FORGING_RECIPES_BY_ID, RECIPES_BY_ID, ForgingRecipe
from src.data.lang import get_lang_accessor
from src.gui.home_item_grid import (
    KEY,
    EquipmentGrid,
    ItemGrid,
    SearchableChoiceBox,
    backpack_item_names,
    build_recipe_choices,
    equipment_item_names,
    forging_recipe_icon,
    format_graded_name,
    item_grade,
    item_icon,
    priority_names,
    recipe_icon,
    warm_pinyin_async,
)
from src.home.planner import (
    isolated_snapshot,
    max_craftable,
    plan,
    preview_equipment_plan,
    preview_materials,
    preview_request,
)
from src.home.scheduler import required_items
from src.home.terminal import (
    CONSUMERS,
    MAX_EQUIP_QUANTITY,
    MAX_QUANTITY,
    HomeTerminal,
    allocate_batches,
    available_stock,
    batch_outputs,
    batch_remaining,
    remaining_inputs,
)
from src.tasks.onetime.home_inventory_task import HomeInventoryTask, HomeProductionTask, read_rules, save_rule


class _TerminalTable(Table):
    """Table that reserves overlay-scrollbar space for the last column."""

    def sizeHintForColumn(self, column: int) -> int:
        width = super().sizeHintForColumn(column)
        if width > 0 and self._is_last_column(column):
            width += self._scrollbar_overlay.sizeHint().width()
        return width


def _table(*headers):
    table = _TerminalTable(0, len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(46)
    table.setIconSize(QSize(32, 32))
    table.setWordWrap(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    header.setMinimumSectionSize(96)
    return table


def _row(table, key, name, *values, role=None, leading_icon=None):
    row = table.rowCount()
    table.insertRow(row)
    if leading_icon is None and (key in BACKPACK_ITEMS or key in FOOD_PRIORITIES or key in EQUIPMENT_TARGETS_BY_ID):
        leading_icon = item_icon(key)
    for column, value in enumerate((name, *values)):
        item = QTableWidgetItem(str(value))
        item.setData(KEY, key)
        item.setToolTip(str(value))
        if not column and leading_icon is not None and not leading_icon.isNull():
            item.setIcon(leading_icon)
        if column:
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        if role and column == len(values):
            item.setForeground(theme.color(role))
        table.setItem(row, column, item)


def _add_warning_row(table: Table, text: str) -> None:
    row = table.rowCount()
    table.insertRow(row)
    table.setSpan(row, 0, 1, table.columnCount())
    item = QTableWidgetItem(text)
    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
    item.setForeground(theme.color("warning"))
    item.setToolTip(text)
    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
    table.setItem(row, 0, item)


def _cell_button(button: Button) -> QWidget:
    cell = QWidget()
    layout = QHBoxLayout(cell)
    layout.setContentsMargins(6, 0, 6, 0)
    layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.addWidget(button)
    return cell


class _BoundNumberBox(NumberBox):
    """NumberBox whose side buttons jump to MIN and the currently craftable MAX."""

    bounds_applied = Signal()

    def __init__(
        self,
        value: int,
        minimum: int,
        maximum: int,
        max_value: Callable[[], int],
        *,
        before_max: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        self._max_value = max_value
        self._before_max = before_max
        self._target_max: int | None = None
        super().__init__(value, minimum, maximum, parent=parent)
        self._spin.setKeyboardTracking(True)
        self.minus_button.clicked.disconnect(self._spin.stepDown)
        self.plus_button.clicked.disconnect(self._spin.stepUp)
        for button, label, handler in (
            (self.minus_button, "MIN", self._set_min),
            (self.plus_button, "MAX", self._set_max),
        ):
            button.set_icon(None)
            button.setText(label)
            button.setAutoRepeat(False)
            button.clicked.connect(handler)
        self._sync_button_widths()
        self._sync_buttons()

    @property
    def target_max(self) -> int | None:
        return self._target_max

    def _sync_button_widths(self) -> None:
        if not hasattr(self, "minus_button") or not hasattr(self, "plus_button"):
            return
        side_width = max(64, self.minus_button.sizeHint().width(), self.plus_button.sizeHint().width())
        for button in (self.minus_button, self.plus_button):
            button.setFixedHeight(34)
            button.setMinimumWidth(side_width)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (
            QEvent.Type.FontChange,
            QEvent.Type.StyleChange,
            QEvent.Type.Polish,
            QEvent.Type.ParentChange,
        ):
            self._sync_button_widths()

    def _set_min(self) -> None:
        self.setValue(int(self._spin.minimum()))

    def _set_max(self) -> None:
        if self._before_max is not None:
            self._before_max()
        if self._target_max is None:
            self.refresh_bounds()
        previous = int(self._spin.value())
        if self._target_max is not None and self._target_max >= int(self._spin.minimum()):
            self.setValue(self._target_max)
        if int(self._spin.value()) == previous:
            self.bounds_applied.emit()

    def invalidate_bounds(self) -> None:
        self._target_max = None
        self._sync_buttons()

    def refresh_bounds(self) -> None:
        self._target_max = max(0, min(int(self._spin.maximum()), int(self._max_value())))
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        value = int(self._spin.value())
        minimum = int(self._spin.minimum())
        self.minus_button.setEnabled(self.isEnabled() and value > minimum)
        self.plus_button.setEnabled(
            self.isEnabled()
            and (self._target_max is None or (self._target_max >= minimum and value != self._target_max))
        )


class _QuantityDialog(Dialog):
    """Crafting quantity dialog that keeps panel and table geometry synced across content and window changes."""

    _MARGIN = 24
    _MIN_WIDTH = 320
    _MIN_TABLE_HEIGHT = 76

    def __init__(self, parent: QWidget, title: str, *, ok_text: str, cancel_text: str, width: int = 640) -> None:
        super().__init__(parent, title, ok_text=ok_text, cancel_text=cancel_text, width=width)
        self._target_width = width
        self._fitting = False
        self._table: Table | None = None
        self._note: Label | None = None
        self._desired_table_height = 120
        self._incomplete_row = False
        self.panel.installEventFilter(self)

    def bind_preview(self, table: Table, note: Label) -> None:
        self._table = table
        self._note = note

    def set_preview_layout(self, table_height: int, *, incomplete: bool = False) -> None:
        self._desired_table_height = table_height
        self._incomplete_row = incomplete
        self._fit()

    def _measure_panel_height(self, width: int) -> int:
        panel_layout = self.panel.layout()
        if panel_layout is not None:
            panel_layout.activate()
        height = self.panel.heightForWidth(width)
        if height < 0:
            height = self.panel.sizeHint().height()
        min_height = panel_layout.minimumSize().height() if panel_layout is not None else 0
        return max(height, min_height)

    def _sync_table_height(self, max_width: int, max_panel_height: int) -> int:
        table = self._table
        if table is None:
            return self._measure_panel_height(max_width)
        if table.minimumHeight() != table.maximumHeight():
            table.setFixedHeight(self._desired_table_height)
        current_table_h = table.minimumHeight()
        needed_current = self._measure_panel_height(max_width)
        chrome = needed_current - current_table_h
        table_height = self._desired_table_height
        if max_panel_height > 0 and chrome + table_height > max_panel_height:
            table_height = min(table_height, max(self._MIN_TABLE_HEIGHT, max_panel_height - chrome))
        if table_height != current_table_h:
            table.setFixedHeight(table_height)
            target_height = self._measure_panel_height(max_width)
        else:
            target_height = needed_current
        self._sync_incomplete_row_height(table, table_height)
        return target_height

    def _sync_incomplete_row_height(self, table: Table, table_height: int) -> None:
        if not self._incomplete_row or table.rowCount() != 1:
            return
        table.ensurePolished()
        header = table.horizontalHeader()
        header_h = header.height() if table.isVisible() and header.height() > 0 else header.sizeHint().height()
        body_h = max(24, table_height - table.frameWidth() * 2 - header_h)
        if table.rowHeight(0) != body_h:
            table.setRowHeight(0, body_h)

    def _fit(self) -> None:
        if self._fitting:
            return
        parent = self.parentWidget()
        if parent is None:
            return
        self._fitting = True
        try:
            parent_rect = parent.rect()
            if self.geometry() != parent_rect:
                self.setGeometry(parent_rect)
            margin = self._MARGIN
            max_width = min(self._target_width, max(self._MIN_WIDTH, self.width() - 2 * margin))
            if self.panel.minimumWidth() != max_width or self.panel.maximumWidth() != max_width:
                self.panel.setFixedWidth(max_width)
            if self._note is not None:
                self._note.ensurePolished()
                line_h = self._note.fontMetrics().lineSpacing()
                if self._note.minimumHeight() != line_h:
                    self._note.setMinimumHeight(line_h)
            max_panel_height = max(0, self.height() - 2 * margin)
            target_height = self._sync_table_height(max_width, max_panel_height)
            panel_layout = self.panel.layout()
            if max_panel_height > 0:
                min_h = panel_layout.minimumSize().height() if panel_layout is not None else 0
                target_height = max(min_h, min(target_height, max_panel_height))
            if self.panel.size() != QSize(max_width, target_height):
                self.panel.resize(max_width, target_height)
            if panel_layout is not None:
                panel_layout.activate()
            target_pos = (
                (self.width() - self.panel.width()) // 2,
                max(margin, (self.height() - self.panel.height()) // 2),
            )
            if (self.panel.x(), self.panel.y()) != target_pos:
                self.panel.move(*target_pos)
        finally:
            self._fitting = False

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._fit()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if self.isVisible() and event.type() in (
            QEvent.Type.FontChange,
            QEvent.Type.StyleChange,
            QEvent.Type.Polish,
            QEvent.Type.PaletteChange,
            QEvent.Type.DevicePixelRatioChange,
        ):
            self._fit()

    def eventFilter(self, watched, event) -> bool:
        if self.isVisible() and (
            (watched is self.parentWidget() and event.type() == QEvent.Type.WindowStateChange)
            or (watched is self.panel and event.type() == QEvent.Type.LayoutRequest)
        ):
            self._fit()
        return super().eventFilter(watched, event)


class HomeTerminalTab(CustomTab):
    name = "家园终端"
    icon = Icon.GAME
    add_after_default_tabs = False

    def __init__(self, *, terminal: HomeTerminal | None = None):
        super().__init__()
        self.terminal = terminal or HomeTerminal("")
        self.state: dict = {"revision": 0, "requests": [], "batches": [], "stock": {}}
        self._state_version = None
        self._dialog = None
        self._rules = {}
        self._updating = None
        self._was_task_active = False
        self._production_started = False
        self._completed_before_update = 0
        self._refresh_open_dialog: Callable[[], None] | None = None
        self._initialized = False
        self._pinyin_warmed = False
        self._dirty = {"inventory": True, "equipment": True, "details": True, "rules": True}
        self.names = backpack_item_names(self)
        self.names.update(priority_names(self))
        self.equip_names = equipment_item_names(self)
        self.vBoxLayout.setSpacing(12)
        self.tabs = TabStrip("underline")
        self.tabs.add_tab("inventory", self.tr("道具"))
        self.tabs.add_tab("equipment", self.tr("装备"))
        self.tabs.add_tab("details", self.tr("制作详情"))
        self.tabs.add_tab("rules", self.tr("请求管理"))
        self.refresh = Button(self.tr("更新背包库存"), icon="refresh")
        self.refresh.clicked.connect(lambda: self._launch(True))
        self.stop = Button(self.tr("停止"), variant="danger")
        self.stop.clicked.connect(self._stop)
        self.continue_button = Button(self.tr("制作"), variant="primary")
        self.continue_button.clicked.connect(lambda: self._launch(False))
        tabs_layout = self.tabs.layout()
        assert isinstance(tabs_layout, QBoxLayout)
        self.account = QLineEdit(account_label(self.terminal.account))
        self.account.setMaximumWidth(160)
        self.account.setPlaceholderText(self.tr("当前账号"))
        self.account.setToolTip(self.tr("账号标识"))
        names = [entry["username"] for entry in parse_account_list_text(get_account_list_text())]
        self.account.setCompleter(QCompleter(names, self.account))
        self.account.editingFinished.connect(self._select_account)
        tabs_layout.addWidget(self.account, 0, Qt.AlignmentFlag.AlignTop)
        for action_button in (self.refresh, self.stop, self.continue_button):
            tabs_layout.addWidget(action_button, 0, Qt.AlignmentFlag.AlignTop)
        self.add_widget(self.tabs)

        self.toolbar = QWidget()
        toolbar = QHBoxLayout(self.toolbar)
        toolbar.setContentsMargins(0, 0, 0, 0)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.addAction(icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        toolbar.addWidget(self.search, 1)
        self.item_category = ComboBox()
        self.item_category.addItem(self.tr("全部分类"), ())
        for category_name, category_tabs in ITEM_BAG_CATEGORIES:
            self.item_category.addItem(self.tr(category_name), category_tabs)
        toolbar.addWidget(self.item_category)
        self.item_building = ComboBox()
        self.item_building.addItem(self.tr("全部建筑"), "")
        for building in TERMINAL_BUILDINGS:
            self.item_building.addItem(self.tr(building.display_name), building.value)
        toolbar.addWidget(self.item_building)
        self.item_rarity = ComboBox()
        self.item_rarity.addItem(self.tr("全部稀有度"), None)
        for rarity_id, rarity_name in ITEM_RARITIES.items():
            self.item_rarity.addItem(self.tr(rarity_name), rarity_id)
        toolbar.addWidget(self.item_rarity)
        self.equip_group = ComboBox()
        self.equip_group.addItem(self.tr("全部套装"), "")
        for group_name in dict.fromkeys(g for sub in EQUIPMENT_OPTION_GROUPS.values() for g in sub):
            self.equip_group.addItem(self.tr(group_name), group_name)
        toolbar.addWidget(self.equip_group)
        self.equip_slot = ComboBox()
        self.equip_slot.addItem(self.tr("全部部位"), 0)
        for slot_id, slot_name in EQUIPMENT_SLOTS.items():
            self.equip_slot.addItem(self.tr(slot_name), slot_id)
        toolbar.addWidget(self.equip_slot)
        self.equip_rarity = ComboBox()
        self.equip_rarity.addItem(self.tr("全部稀有度"), 0)
        for rarity_id, rarity_name in EQUIPMENT_RARITIES.items():
            self.equip_rarity.addItem(self.tr(rarity_name), rarity_id)
        toolbar.addWidget(self.equip_rarity)
        self.add_rule = Button(self.tr("新增请求"), icon="plus")
        self.add_rule.clicked.connect(lambda: self._rule_dialog())
        toolbar.addWidget(self.add_rule)
        self.cancel_button = Button(self.tr("全部取消"), icon="x")
        self.cancel_button.clicked.connect(lambda: self._cancel())
        toolbar.addWidget(self.cancel_button)
        toolbar.addStretch(0)
        self.add_widget(self.toolbar)
        self.caption = Label("", "secondary", word_wrap=True)
        self.add_widget(self.caption)
        self.pages = QStackedWidget()
        self.add_widget(self.pages, 1)
        self.grid = ItemGrid()
        self.grid.item_activated.connect(self._choose)
        self.pages.addWidget(self.grid)
        self.equip_grid = EquipmentGrid()
        self.equip_grid.item_activated.connect(self._choose_quantity)
        self.pages.addWidget(self.equip_grid)
        self.search.textChanged.connect(self._on_search_changed)
        self.item_category.currentIndexChanged.connect(self._filter)
        self.item_building.currentIndexChanged.connect(self._filter)
        self.item_rarity.currentIndexChanged.connect(self._filter)
        self.equip_group.currentIndexChanged.connect(lambda _: self._filter_equip())
        self.equip_slot.currentIndexChanged.connect(lambda _: self._filter_equip())
        self.equip_rarity.currentIndexChanged.connect(lambda _: self._filter_equip())

        details = QWidget()
        layout = QVBoxLayout(details)
        layout.setContentsMargins(0, 0, 0, 0)
        self.history = _table(
            self.tr("请求项目"),
            self.tr("来源"),
            self.tr("需求"),
            self.tr("已完成"),
            self.tr("剩余"),
            "",
        )
        self.history.cellClicked.connect(self._show_batches)
        layout.addWidget(self.history, 2)
        self.details = _table(
            self.tr("计划项目"),
            self.tr("库存"),
            self.tr("待核对"),
            self.tr("待生产"),
            self.tr("状态"),
        )
        layout.addWidget(self.details, 3)
        self.pages.addWidget(details)
        self.rules = _table(self.tr("物品"), self.tr("库存"), self.tr("低于"), self.tr("下单数量"), self.tr("状态"), "")
        self.rules.cellDoubleClicked.connect(lambda row, _: self._rule_dialog(self.rules.item(row, 0).data(KEY)))
        self.pages.addWidget(self.rules)

        self.message = Label("", "secondary", word_wrap=True)
        self.add_widget(self.message)
        self.tabs.current_changed.connect(self._page)
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self._tick)

    @property
    def chinese(self):
        return get_lang_accessor(self).locale.startswith("zh")

    def _search_placeholder(self, key=None):
        if key == "equipment":
            return self.tr("搜索装备、套装、全拼或首字母") if self.chinese else self.tr("搜索装备或套装")
        return self.tr("搜索物品、全拼或首字母") if self.chinese else self.tr("搜索物品")

    def _warm_pinyin(self):
        if self._pinyin_warmed or not self.chinese:
            return
        self._pinyin_warmed = True
        warm_pinyin_async(
            (
                *self.names.values(),
                *(item.name for item in BACKPACK_ITEMS.values()),
                *self.equip_names.values(),
                *(target.item.name for target in EQUIPMENT_TARGETS_BY_ID.values()),
                *(target.group_name for target in EQUIPMENT_TARGETS_BY_ID.values()),
            )
        )

    def showEvent(self, event):
        super().showEvent(event)
        self.search.setPlaceholderText(self._search_placeholder(self.tabs.current_key()))
        self._tick(force=not self._initialized)
        if not self._pinyin_warmed and self.chinese:
            QTimer.singleShot(150, self, self._warm_pinyin)
        self.timer.start()

    def hideEvent(self, event):
        super().hideEvent(event)
        if not self._busy:
            self.timer.stop()

    @property
    def _busy(self):
        return self._updating is not None

    @property
    def _owned(self) -> bool:
        return bool(
            self.executor
            and any(getattr(t, "owns_game", False) is True and self._active(t) for t in self.executor.onetime_tasks)
        )

    @staticmethod
    def _active(task):
        return task.enabled or task.running or start_pending(task)

    def _track_update(self, task):
        self._updating = task
        self._production_started = isinstance(task, HomeProductionTask)
        self._completed_before_update = task.completed_runs
        self.message.setText(self.tr("排队中"))

    def _task_active(self) -> bool:
        return self._busy or bool(
            self.executor
            and (
                self.executor.current_job
                or self.executor.current_task
                or any(self._active(t) for t in self.executor.onetime_tasks)
            )
        )

    def _on_search_changed(self):
        current = self.tabs.current_key()
        if current == "equipment":
            self._filter_equip()
        elif current == "inventory":
            self._filter()

    def _sync_tab(self, key):
        if not self._dirty.get(key):
            return
        if key == "inventory":
            self.grid.populate(self.names, self.state, self.tr("可制作"), self.tr("库存"))
        elif key == "equipment":
            self.equip_grid.populate(self.equip_names, self.state, self.tr)
        elif key == "details":
            self._update_details()
        elif key == "rules":
            self._update_rules()
        self._dirty[key] = False

    def _select_account(self):
        try:
            selected = account_key(self.account.text())
            if selected == self.terminal.account:
                return
            if self._dialog is not None:
                self._dialog.reject()
                self._refresh_open_dialog = None
            self.terminal = HomeTerminal(selected)
            self.message.clear()
            self._tick(force=True)
        except (ValueError, OSError) as error:
            self.message.setText(str(error))
            self.account.setText(account_label(self.terminal.account))

    def _tick(self, force=False):
        if not self._busy and self.executor:
            for task in self.executor.onetime_tasks:
                if (
                    isinstance(task, (HomeInventoryTask, HomeProductionTask))
                    and self._active(task)
                    and not vars(task).get("queue_context")
                ):
                    self._track_update(task)
                    force = True
                    break
        if task := self._updating:
            if not self._active(task):
                self._updating = None
                task.requested_terminal = None
                if task.completed_runs != self._completed_before_update:
                    self.message.setText(self.tr("已完成"))
                else:
                    self.message.setText(
                        task.info_get(task.tr("待核对"))
                        or task.info_get(task.tr("Error"))
                        or self.tr("已停止。下次运行时会继续处理已开工的批次。")
                    )
                force = True
            elif task.running and not task.paused:
                self.message.setText(
                    self.tr("正在执行生产计划…")
                    if self._production_started or getattr(task, "crafting", False)
                    else self.tr("正在收集并扫描背包…")
                )
            elif status := task_status(task, self.executor):
                self.message.setText(status[0])
        if not self._busy and not self.isVisible():
            self.timer.stop()
        try:
            state = self.terminal.read()
            active = self._task_active()
            self._apply_state(state, force=force or active != self._was_task_active)
            self._was_task_active = active
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            self.message.setText(self.tr("无法读取家园终端数据。{error}").format(error=error))
            self.pages.setEnabled(False)
            self.refresh.setEnabled(False)
            self.continue_button.setEnabled(False)
            return
        owned = self._owned
        self.continue_button.setEnabled(
            bool(state["requests"] or state["batches"] or state.get("sales")) and not active
        )
        self.refresh.setEnabled(not owned)
        self.account.setEnabled(not self._busy)
        self.continue_button.setText(self.tr("队列运行中") if owned and not self._busy else self.tr("制作"))

    def _apply_state(self, state, *, force=False):
        version = self.terminal.account, state["revision"]
        if version == self._state_version and not force and self.pages.isEnabled():
            return
        if force or self._state_version is None or self._state_version[0] != version[0]:
            self._rules = read_rules(self.terminal.account)
            self._dirty["rules"] = True
        if self.state["stock"] != state["stock"] or self._state_version is None:
            self._dirty.update(inventory=True, equipment=True, rules=True)
        if self.state["requests"] != state["requests"]:
            self._dirty["equipment"] = True
        self._dirty["details"] = True
        self.state = state
        self._state_version = version
        self._initialized = True
        self.pages.setEnabled(True)
        self.tabs.set_count("details", len(state["requests"]) or None)
        self.tabs.set_count("rules", len(self._rules) or None)
        self._page(self.tabs.current_key())
        if self._refresh_open_dialog is not None:
            self._refresh_open_dialog()

    def _page(self, key):
        self.pages.setCurrentIndex(self.tabs.keys().index(key))
        self._sync_tab(key)
        self.search.setVisible(key in ("inventory", "equipment"))
        if key in ("inventory", "equipment"):
            self.search.setPlaceholderText(self._search_placeholder(key))
        self.item_category.setVisible(key == "inventory")
        self.item_building.setVisible(key == "inventory")
        self.item_rarity.setVisible(key == "inventory")
        self.equip_group.setVisible(key == "equipment")
        self.equip_slot.setVisible(key == "equipment")
        self.equip_rarity.setVisible(key == "equipment")
        self.add_rule.setVisible(key == "rules")
        self.cancel_button.setVisible(key == "details")
        cancel_blocked = self._task_active()
        self.cancel_button.setEnabled(bool(self.state["requests"]) and not cancel_blocked)
        if key == "details":
            for row in range(self.history.rowCount()):
                cell = self.history.cellWidget(row, 5)
                button = cell.findChild(Button) if cell is not None else None
                if button is not None:
                    button.setEnabled(not cancel_blocked)
        self.refresh.setVisible(not self._busy)
        self.stop.setVisible(self._busy)
        if key == "inventory":
            self._filter()
        elif key == "equipment":
            self._filter_equip()
        elif key == "rules":
            self.caption.setText(self.tr("更新库存时，低于阈值就按设定数量下单。同一物品有待办时不重复下单。"))
        elif self.state["batches"]:
            eta = min(b["eta_at"] for b in self.state["batches"])
            self.caption.setText(
                self.tr("预计核对背包时间 {time}").format(time=datetime.fromtimestamp(eta).strftime("%m-%d %H:%M:%S"))
            )
        elif self.state["requests"]:
            self.caption.setText(self.tr("按实际入包数量完成请求。制作时会消耗家园订单所列物品并交单。"))
        else:
            self.caption.setText(self.tr("还没有制作请求。请在道具或装备页选择目标。"))

    def _filter(self):
        category_tabs = self.item_category.currentData() or ()
        building = self.item_building.currentData() or ""
        rarity = self.item_rarity.currentData()
        count = self.grid.filter_items(self.search.text(), self.chinese, 0, category_tabs, building, rarity)
        status = self.tr("共 {count} 种物品").format(count=count) if count else self.tr("没有匹配的物品")
        if not self.state["stock"]:
            status += "   ·   " + self.tr("请先更新背包库存。")
        self.caption.setText(status + "   ·   + " + self.tr("可制作"))

    def _filter_equip(self, *, update_caption=True):
        slot_id = self.equip_slot.currentData() or 0
        group_name = self.equip_group.currentData() or ""
        rarity_id = self.equip_rarity.currentData() or 0
        count = self.equip_grid.filter_items(self.search.text(), self.chinese, slot_id, group_name, rarity_id)
        if not update_caption:
            return
        status = self.tr("共 {count} 件装备").format(count=count) if count else self.tr("没有匹配的装备")
        self.caption.setText("   ·   ".join((status, self.tr("制作时按目标部位自动盘点"), "+ " + self.tr("可制作"))))

    def _item_name(self, key):
        if key in self.equip_names:
            return self.equip_names[key]
        return format_graded_name(self.names[key], item_grade(key))

    def _recipe_name(self, key):
        if isinstance(key, str):
            return self.tr("家园订单")
        if key in FORGING_RECIPES_BY_ID:
            return self.tr(forging_recipe_label(FORGING_RECIPES_BY_ID[key]))
        return self.tr(RECIPES_BY_ID[key].name)

    def _request_name(self, row):
        return self._recipe_name(row["item"]) if "recipe" in row else self._item_name(row["item"])

    def _show_batches(self, row, column):
        if column == 5 or row >= len(self.state["requests"]):
            return
        request = self.state["requests"][row]
        lines = []
        for batch, count in self._assignments[request["id"]]:
            eta = datetime.fromtimestamp(batch["eta_at"]).strftime("%m-%d %H:%M:%S")
            lines.append(f"#{batch['id']}  × {count}   ·   {eta}")
        if "recipe" in request:
            lines.extend(
                f"#{slot + 1}  {self._item_name(key)} × {n}" for slot, (key, n) in remaining_inputs(request).items()
            )
        self.message.setText("    ".join(lines))

    def _update_details(self):
        self.details.setUpdatesEnabled(False)
        self.history.setUpdatesEnabled(False)
        try:
            self.details.clearSpans()
            self.details.setRowCount(0)
            self.history.setRowCount(0)
            stock = available_stock(self.state)
            requests = self.state["requests"]
            batches = {b["id"]: b for b in self.state["batches"]}
            allocations, _ = allocate_batches(requests, batches.values())
            self._assignments = defaultdict(list)
            for bid, rid, count in allocations:
                self._assignments[rid].append((batches[bid], count))
            result = plan(self.state, lightweight=True)

            ready_orders = []
            pending_orders = []
            for row in requests:
                rid, item = row["id"], row["item"]
                if item in EQUIPMENT_TARGETS_BY_ID:
                    self._assignments[rid].extend(
                        (b, batch_remaining(b))
                        for b in batches.values()
                        if "attempts" in b and rid < b["id"] and item in batch_outputs(b)
                    )
                if "recipe" in row:
                    target = len(row["recipe"]["ingredients"])
                    done = len(row.get("consumed_slots", ()))
                    remaining = target - done
                    costs = Counter()
                    for key, n in remaining_inputs(row).values():
                        costs[key] += n
                    can_consume = row["recipe"]["consumer"] in CONSUMERS
                    ready = can_consume and all(stock[k] >= n for k, n in costs.items())
                    if ready:
                        ready_orders.append((self._request_name(row), self.tr("可交付"), "success"))
                    elif not can_consume:
                        pending_orders.append((self._request_name(row), self.tr("未注册"), "warning"))
                    else:
                        pending_orders.append((self._request_name(row), self.tr("等待材料"), None))
                else:
                    target = row["quantity"]
                    remaining = row["remaining"]
                    done = target - remaining
                owner = row.get("owner", "")
                source = self.tr("手动")
                if owner.startswith("queue/"):
                    source = self.tr("超级队列")
                elif owner.startswith("rule/"):
                    source = self.tr("自动补货")
                elif owner.startswith("home.daily/"):
                    source = self.tr("家园每日")
                elif owner:
                    source = self.tr("家园订单") if owner == "home.orders" else owner
                _row(self.history, item, self._request_name(row), source, target, done, remaining, "")
                cancel = Button(self.tr("取消"), variant="subtle", size="small")
                cancel.clicked.connect(lambda _, request_id=rid: self._cancel(request_id))
                self.history.setCellWidget(self.history.rowCount() - 1, 5, _cell_button(cancel))

            pending_check: Counter[tuple[str, int]] = Counter()
            earliest_eta: dict[tuple[str, int], float] = {}
            for batch in sorted(self.state["batches"], key=lambda b: (b["eta_at"], b["id"])):
                entry_key = ("forge", batch["recipe_id"]) if "attempts" in batch else ("item", batch["item"])
                pending_check[entry_key] += batch_remaining(batch)
                earliest_eta[entry_key] = min(earliest_eta.get(entry_key, batch["eta_at"]), batch["eta_at"])

            to_produce: Counter[tuple[str, int]] = Counter()
            missing: Counter[tuple[str, int]] = Counter()
            if result.incomplete:
                _add_warning_row(self.details, self.tr("计划计算未完成，材料缺口未知。"))
            else:
                for step in result.steps:
                    if isinstance(step.recipe, dict):
                        continue
                    if isinstance(step.recipe, ForgingRecipe):
                        to_produce["forge", step.recipe.recipe_id] += step.runs
                    else:
                        assert isinstance(step.item, int)
                        to_produce["item", step.item] += step.runs * step.recipe.products[0].count
                for key, n in result.missing.items():
                    missing["item", key] = n

            def emit_plan_row(entry_key: tuple[str, int]) -> None:
                kind, target_id = entry_key
                if kind == "forge":
                    name = self._recipe_name(target_id)
                    leading = recipe_icon(target_id)
                    row_key = None
                    stock_cell: int | str = "—"
                else:
                    name = self._item_name(target_id)
                    leading = item_icon(target_id)
                    row_key = target_id
                    outs = output_ids(target_id)
                    stock_cell = sum(stock[i] for i in outs) if all(i in stock for i in outs) else "—"
                check_qty = pending_check.get(entry_key, 0)
                prod_qty = to_produce.get(entry_key, 0)
                miss_qty = missing.get(entry_key, 0)
                known_stock = kind == "item" and target_id in stock
                status_tooltip = None
                if miss_qty and not known_stock:
                    status_cell, status_role = self.tr("未盘点"), "warning"
                elif check_qty:
                    eta_dt = datetime.fromtimestamp(earliest_eta[entry_key])
                    status_cell, status_role = self.tr("预计核对 {time}").format(time=eta_dt.strftime("%H:%M")), None
                    status_tooltip = self.tr("预计核对 {time}").format(time=eta_dt.strftime("%m-%d %H:%M:%S"))
                elif prod_qty:
                    status_cell, status_role = self.tr("待生产"), None
                else:
                    status_cell, status_role = self.tr("缺少 {count}").format(count=miss_qty), "danger"
                _row(
                    self.details,
                    row_key,
                    name,
                    stock_cell,
                    check_qty or "—",
                    prod_qty or "—",
                    status_cell,
                    role=status_role,
                    leading_icon=leading,
                )
                if status_tooltip is not None:
                    status_item = self.details.item(self.details.rowCount() - 1, 4)
                    if status_item is not None:
                        status_item.setToolTip(status_tooltip)

            for name, status_text, role in ready_orders:
                _row(self.details, None, name, "—", "—", "—", status_text, role=role)
            emitted: set[tuple[str, int]] = set()
            for entry_key in (*pending_check, *to_produce):
                if entry_key not in emitted:
                    emitted.add(entry_key)
                    emit_plan_row(entry_key)
            for name, status_text, role in pending_orders:
                _row(self.details, None, name, "—", "—", "—", status_text, role=role)
            for entry_key in missing:
                if entry_key not in emitted:
                    emitted.add(entry_key)
                    emit_plan_row(entry_key)
        finally:
            self.details.setUpdatesEnabled(True)
            self.history.setUpdatesEnabled(True)

    def _update_rules(self):
        self.rules.setUpdatesEnabled(False)
        try:
            self.rules.setRowCount(0)
            stock = available_stock(self.state)
            for key, rule in self._rules.items():
                count = sum(stock[i] for i in output_ids(key)) if all(i in stock for i in output_ids(key)) else "—"
                _row(
                    self.rules,
                    key,
                    self._item_name(key),
                    count,
                    rule["threshold"],
                    rule["quantity"],
                    self.tr("启用") if rule["enabled"] else self.tr("停用"),
                    "",
                    role=None,
                )
                edit = Button(self.tr("编辑"), variant="subtle", size="small")
                edit.clicked.connect(lambda _, k=key: self._rule_dialog(k))
                self.rules.setCellWidget(self.rules.rowCount() - 1, 5, _cell_button(edit))
        finally:
            self.rules.setUpdatesEnabled(True)

    def _rule_dialog(self, key=None):
        account = self.terminal.account
        rule = self._rules.get(key, {"threshold": 10, "quantity": 10, "enabled": True, "kiln": False})
        dialog = Dialog(
            self,
            self.tr("编辑请求") if key else self.tr("新增请求"),
            ok_text=self.tr("保存"),
            cancel_text=self.tr("取消"),
            width=460,
        )
        choices: SearchableChoiceBox | None = None
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        if key is None:
            available = [k for k in TERMINAL_RECIPES if k not in self._rules]
            choices = SearchableChoiceBox(
                searchable=True,
                chinese=self.chinese,
                placeholder=self._search_placeholder("inventory"),
                empty_text=self.tr("没有匹配的物品"),
            )
            choices.set_choices(build_recipe_choices(self.names, available), with_icons=True)
            if choices.count():
                choices.setCurrentIndex(0)
            choices.selection_changed.connect(
                lambda box=choices: dialog.ok_button.setEnabled(box.currentData() is not None)
            )
            dialog.ok_button.setEnabled(choices.currentData() is not None)
            choices.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            form.addRow(self.tr("物品"), choices)
        else:
            dialog.body.addWidget(Label(self._item_name(key), "strong"))
            dialog.add_button("delete", self.tr("删除"), variant="danger")
        threshold = NumberBox(rule["threshold"], 1, MAX_QUANTITY)
        quantity = NumberBox(rule["quantity"], 1, MAX_QUANTITY)
        kiln = QCheckBox(self.tr("使用元素石炉转换"))
        kiln.setCursor(Qt.CursorShape.PointingHandCursor)
        kiln.setChecked(rule["kiln"])
        enabled = QCheckBox(self.tr("启用"))
        enabled.setCursor(Qt.CursorShape.PointingHandCursor)
        enabled.setChecked(rule["enabled"])
        form.addRow(self.tr("库存低于"), threshold)
        form.addRow(self.tr("下单数量"), quantity)
        form.addRow("", kiln)
        form.addRow("", enabled)
        dialog.body.addLayout(form)
        try:
            self._dialog = dialog
            accepted = dialog.exec()
            if account != self.terminal.account:
                return
            changed = False
            if accepted:
                selected = choices.currentData() if choices is not None else key
                if selected is not None:
                    save_rule(
                        account,
                        selected,
                        {
                            "threshold": int(threshold.value()),
                            "quantity": int(quantity.value()),
                            "enabled": enabled.isChecked(),
                            "kiln": kiln.isChecked(),
                        },
                    )
                    changed = True
            elif dialog.choice == "delete" and key is not None:
                save_rule(account, key, None)
                changed = True
            if changed:
                self._tick(force=True)
        except (OSError, ValueError) as error:
            self.message.setText(str(error))
        finally:
            self._dialog = None
            dialog.deleteLater()

    def _choose(self, key):
        if not isinstance(key, int):
            key = key.data(KEY)
        if key not in TERMINAL_RECIPES:
            self.message.setText(self._item_name(key) + "  ·  " + self.tr("此物品没有家园制作配方。"))
            return
        self._choose_quantity(key)

    def _choose_quantity(self, key):
        terminal = self.terminal
        equipment = EQUIPMENT_TARGETS_BY_ID.get(key)
        dialog = _QuantityDialog(
            self,
            self.tr("装备制作") if equipment else self.tr("道具制作"),
            ok_text=self.tr("确认下单"),
            cancel_text=self.tr("取消"),
            width=640,
        )
        heading = QHBoxLayout()
        art = Label()
        art.setPixmap(item_icon(key).pixmap(48, 48))
        heading.addWidget(art)
        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(0)
        title_row.addWidget(Label(self._item_name(key), "strong"), 0, Qt.AlignmentFlag.AlignVCenter)
        uncounted_sep = Label(" · ", "strong")
        uncounted_badge = Label(self.tr("未盘点"), "strong")
        uncounted_badge.setProperty("tone", "danger")
        for widget in (uncounted_sep, uncounted_badge):
            widget.setVisible(False)
            title_row.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)
        title_row.addStretch(1)
        heading.addLayout(title_row, 1)
        dialog.body.addLayout(heading)
        kiln = QCheckBox(self.tr("使用元素石炉转换"))
        if equipment:
            kiln.setEnabled(False)
        else:
            kiln.setCursor(Qt.CursorShape.PointingHandCursor)
        dialog.body.addWidget(kiln)
        qty_label = Label(self.tr("目标数量") if equipment else self.tr("制作数量"), "strong")
        qty_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        dialog.body.addWidget(qty_label)

        number = _BoundNumberBox(
            1,
            1,
            MAX_EQUIP_QUANTITY if equipment else MAX_QUANTITY,
            lambda: max_craftable(self.state, key, kiln=kiln.isChecked()),
            before_max=self._tick,
        )
        number.spin_box.setAccessibleName(qty_label.text())

        def step_quantity(step: int) -> None:
            if equipment:
                self._tick()
                if number.target_max is None:
                    number.refresh_bounds()
            number.setValue(int(number.value()) + step)

        for sign in (1, -1):
            line = QHBoxLayout()
            for n in (1, 5, 10, 50) if equipment else (1, 10, 100, 1000):
                button = Button(f"{n * sign:+}", size="small")
                button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                button.clicked.connect(lambda _, delta=n * sign: step_quantity(delta))
                line.addWidget(button, 1)
            dialog.body.addLayout(line)
            if sign == 1:
                dialog.body.addWidget(number)
        recipe_bar = QWidget()
        recipe_bar.setMinimumHeight(24)
        recipe_bar.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        recipe_row = QHBoxLayout(recipe_bar)
        recipe_row.setContentsMargins(0, 0, 0, 0)
        recipe_row.setSpacing(6)
        if equipment:
            best = equipment.candidates[0]
            rate = f"{best.weight_bps / 100:.2f}".rstrip("0").rstrip(".") + "%"
            recipe_art = Label()
            recipe_art.setFixedSize(24, 24)
            recipe_art.setPixmap(forging_recipe_icon(best.recipe.icon).pixmap(24, 24))
            recipe_row.addWidget(recipe_art, 0, Qt.AlignmentFlag.AlignVCenter)
            recipe_text = QHBoxLayout()
            recipe_text.setContentsMargins(0, 0, 0, 0)
            recipe_text.setSpacing(0)
            recipe_text.addWidget(
                Label(f"{self.tr(forging_recipe_label(best.recipe))} · ", "secondary"),
                0,
                Qt.AlignmentFlag.AlignVCenter,
            )
            recipe_rate = Label(rate, "secondary")
            recipe_rate.setProperty("tone", "warning")
            recipe_text.addWidget(recipe_rate, 0, Qt.AlignmentFlag.AlignVCenter)
            recipe_text.addStretch(1)
            recipe_row.addLayout(recipe_text, 1)
        else:
            strategy_text = ""
            if key in FOOD_PRIORITIES:
                strategy_text = (
                    self.tr("由游戏按高星优先选料。")
                    if FOOD_PRIORITIES[key] == "high"
                    else self.tr("由游戏按低星优先选料。")
                )
            elif len(TERMINAL_RECIPES[key].products) > 1:
                strategy_text = self.tr("优先使用同星食材，必要时精确混星。仅在预览星级符合要求时开工。")
            if strategy_text:
                strategy_label = Label(strategy_text, "secondary", word_wrap=True)
                strategy_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                recipe_row.addWidget(strategy_label, 1)
        dialog.body.addWidget(recipe_bar)
        table = _table(self.tr("材料"), self.tr("已满足"), self.tr("需制作"), self.tr("缺少"))
        dialog.body.addWidget(table)
        verify_messages = [self.tr("成品不限星级，各星级合计入包。")] if key in FOOD_PRIORITIES else []
        note = Label("", "secondary", word_wrap=True)
        note.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        dialog.body.addWidget(note)
        dialog.bind_preview(table, note)

        def refresh_plan():
            allow_kiln = kiln.isChecked()
            qty = int(number.value())
            uncounted_equip = bool(equipment and key not in self.state["stock"])
            uncounted_sep.setVisible(uncounted_equip)
            uncounted_badge.setVisible(uncounted_equip)
            if equipment and number.target_max is None:
                number.refresh_bounds()
            sub = isolated_snapshot(self.state, key, kiln=allow_kiln)
            trial = preview_request(sub, key, qty, kiln=allow_kiln)
            baseline = plan(sub, lightweight=True)
            result = (
                preview_equipment_plan(sub, key, qty, baseline=baseline, kiln=allow_kiln)
                if equipment
                else plan(trial, lightweight=True)
            )
            table.clearSpans()
            table.setRowCount(0)
            if result.incomplete or baseline.incomplete:
                _add_warning_row(table, self.tr("计划计算未完成，材料缺口未知。"))
                note.setText("\n".join(verify_messages))
                dialog.set_preview_layout(120, incomplete=True)
                return
            unknown = required_items(trial) - self.state["stock"].keys()
            messages = list(verify_messages)
            if equipment:
                if number.target_max is None:
                    messages.append(self.tr("每轮按空位最多排 4 次，实际获得件数以入包为准。"))
                else:
                    messages.append(
                        self.tr("材料可锻造 {count} 次，每轮按空位最多排 4 次，实际获得件数以入包为准。").format(
                            count=number.target_max
                        )
                    )
            note_unknown = unknown - EQUIPMENT_TARGETS_BY_ID.keys()
            if note_unknown:
                messages.append(self.tr("未盘点") + " · " + "、".join(self._item_name(i) for i in sorted(note_unknown)))
            note.setText("\n".join(messages))
            table.setUpdatesEnabled(False)
            try:
                for row in preview_materials(result, baseline):
                    missing_text = self.tr("未盘点") if row.missing and row.item in unknown else (row.missing or "—")
                    role = (
                        "warning"
                        if row.missing and row.item in unknown
                        else ("danger" if row.missing else "text_tertiary")
                    )
                    _row(
                        table,
                        row.item,
                        self._item_name(row.item),
                        row.covered or "—",
                        row.craft or "—",
                        missing_text,
                        role=role,
                    )
            finally:
                table.setUpdatesEnabled(True)
            dialog.set_preview_layout(min(240, max(120, table.rowCount() * 46 + 44)))

        def refresh_dialog():
            if equipment:
                number.refresh_bounds()
            else:
                number.invalidate_bounds()
            refresh_plan()

        kiln.stateChanged.connect(lambda _: refresh_dialog())
        number.valueChanged.connect(lambda _: refresh_plan())
        number.bounds_applied.connect(refresh_plan)
        refresh_plan()
        self._dialog = dialog
        self._refresh_open_dialog = refresh_dialog
        try:
            while dialog.exec() and terminal is self.terminal:
                with terminal.execution() as revision:
                    current = self.state["revision"] == revision
                    if current:
                        terminal.add_request(key, int(number.value()), kiln=kiln.isChecked())
                self._tick(force=True)
                if current:
                    break
                note.setText(self.tr("运行记录已变化，请重新核对。") + ("\n" + note.text() if note.text() else ""))
        except (ValueError, OSError) as error:
            self.message.setText(str(error))
        finally:
            self._refresh_open_dialog = None
            self._dialog = None
            dialog.deleteLater()

    def _cancel(self, request_id=None):
        terminal = self.terminal
        rows = [r for r in self.state["requests"] if request_id is None or r["id"] == request_id]
        if not rows or self._task_active():
            return
        name = "、".join(f"{self._request_name(r)} × {r['remaining']}" for r in rows)
        dialog = Dialog(
            self,
            self.tr("取消请求"),
            self.tr("取消「{name}」？游戏内已开工的批次会继续生产。").format(name=name),
            ok_text=self.tr("确认"),
            cancel_text=self.tr("取消"),
            danger=True,
        )
        self._dialog = dialog
        try:
            if dialog.exec() and terminal is self.terminal and not self._task_active():
                for row in rows:
                    terminal.cancel_request(row["id"])
                self._tick(force=True)
        except (ValueError, OSError) as error:
            self.message.setText(str(error))
        finally:
            self._dialog = None
            dialog.deleteLater()

    def _ready(self):
        executor = self.executor
        if executor is None or getattr(executor.device_manager, "capture_method", None) is None:
            self.message.setText(self.tr("请先连接游戏窗口。"))
            return False
        if (
            self._busy
            or executor.current_task
            or executor.current_job
            or executor.exclusive_owner
            or any(self._active(t) for t in executor.onetime_tasks)
        ):
            self.message.setText(self.tr("请先停止正在运行的任务。"))
            return False
        return True

    def _launch(self, refresh):
        if self.executor is None:
            self.message.setText(self.tr("请先连接游戏窗口。"))
            return
        if self._busy:
            return
        task = self.get_task(HomeInventoryTask if refresh else HomeProductionTask)
        try:
            if refresh:
                if (
                    self.executor.current_job
                    or self.executor.exclusive_owner
                    or any(
                        getattr(t, "owns_game", False) is True and self._active(t) for t in self.executor.onetime_tasks
                    )
                ):
                    self.message.setText(self.tr("请先停止正在运行的任务。"))
                    return
            elif not self._ready():
                return
            self._track_update(task)
            if not self._active(task):
                task.requested_terminal = self.terminal
                start_task(task, self)
            self._page(self.tabs.current_key())
            self.timer.start()
        except Exception as error:
            task.requested_terminal = None
            self._updating = None
            self.message.setText(str(error))

    def _stop(self):
        if self._updating:
            stop_task(self._updating)
