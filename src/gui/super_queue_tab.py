"""Queue plan editor and immutable runtime view. All game actions stay on TaskExecutor."""

import json
import time
from dataclasses import replace
from datetime import datetime

from ok import Icon
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.dialogs import Dialog
from ok.ui.qt.kit.icons import icon
from ok.ui.qt.kit.inputs import ComboBox, NumberBox, require_focus_for_wheel
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.kit.table import Table
from ok.ui.qt.kit.tabs import TabStrip
from ok.ui.qt.tasks.tasks_page import start_pending, start_task, stop_task
from ok.ui.qt.widget.CustomTab import CustomTab
from ok.util.config import Config
from ok.util.file import get_relative_path
from PySide6.QtCore import QDate, QEvent, QSignalBlocker, Qt, QTime, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QCompleter,
    QDateEdit,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPlainTextEdit,
    QScrollArea,
    QStackedWidget,
    QTableWidgetItem,
    QTimeEdit,
    QWidget,
)

from src.account.store import account_key, account_label, get_account_list_text, parse_account_list_text
from src.core.queue_plans import plan_names
from src.core.user_data import QUEUE_PLANS_FILE
from src.data.home_orders import BACKPACK_ITEMS, ITEM_RECIPES
from src.data.lang import get_lang_accessor
from src.gui.home_item_grid import (
    ChoiceItem,
    ChoiceListModel,
    attach_combo_icon_loader,
    build_recipe_choices,
    priority_names,
    warm_pinyin_async,
)
from src.gui.queue_plan_dialogs import choose_plan_name, confirm_overwrite
from src.home.terminal import terminal_store
from src.patrol.store import patrol_store
from src.route.registry import route_labels
from src.route.store import RouteStore, route_store
from src.super_queue.model import PRODUCTION, Member, Plan, Schedule, new_id
from src.super_queue.store import TimingStore, legacy_plans, load_plan, save_plan, select_plan, selected_plan
from src.tasks.account_session import resolve_ledger_accounts
from src.tasks.onetime.super_queue_task import SuperQueueTask
from src.tasks.queue_members import registered, task_options


def _number(value, minimum=0, maximum=2147483647):
    return NumberBox(value, minimum, maximum)


def _check(text, value):
    check = QCheckBox(text)
    check.setChecked(value)
    return check


def _choices(entries, key=None):
    box = ComboBox()
    for value, label in entries.items():
        box.addItem(label, value)
    if key in entries:
        box.setCurrentIndex(box.findData(key))
    return box


def _stamp(stamp):
    return datetime.fromtimestamp(stamp).strftime("%m-%d %H:%M:%S") if stamp else "—"


def _folders(store):
    choices = {}
    for key in store.folders():
        try:
            plan = store.load(key)
            if plan.runnable and (not isinstance(store, RouteStore) or plan.type_id in route_labels(plan)):
                choices[key] = plan.name
        except (OSError, ValueError, KeyError, SyntaxError):
            continue
    return choices


class _MemberPages(QScrollArea):
    """Keep the action buttons visible when the form outgrows the window."""

    def __init__(self):
        super().__init__()
        self.stack = QStackedWidget()
        self.setWidgetResizable(True)
        self.setWidget(self.stack)
        self.stack.setAutoFillBackground(False)

    def sizeHint(self):
        return self.stack.sizeHint()


class MemberDialog(Dialog):
    def __init__(self, page, member=None, *, timed=False):
        self.page = page
        self.member = member
        super().__init__(
            page,
            page.tr("编辑成员") if member else page.tr("添加成员"),
            ok_text=page.tr("确认"),
            cancel_text=page.tr("取消"),
            width=590,
        )
        m = member or Member("route", "-")
        self.tabs = TabStrip("underline")
        self.pages = _MemberPages()
        self.body.addWidget(self.tabs)
        self.body.addWidget(self.pages, 1)
        form = self.form = self._form("member", self.tr("成员"))
        self.kind = _choices(page.kinds, m.kind)
        self._chinese = get_lang_accessor(page).locale.startswith("zh")
        self.target_search = QLineEdit()
        self.target_search.setClearButtonEnabled(True)
        self.target_search.addAction(icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        self.target_search.setPlaceholderText(
            self.tr("搜索物品、全拼或首字母") if self._chinese else self.tr("搜索物品")
        )
        self.target = ComboBox()
        self.target_model = ChoiceListModel(self.target)
        attach_combo_icon_loader(self.target, self.target_model)
        self.target.setSizeAdjustPolicy(ComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.label = QLineEdit(m.label)
        self.enabled = _check(self.tr("启用"), m.enabled)
        self.quantity = _number(m.options.get("quantity", 1) if m.kind == "order" else 1, 1, 99999)
        self.kiln = _check(self.tr("使用元素石炉转换"), m.kind == "order" and m.options.get("kiln", False))
        self.options = QPlainTextEdit()
        self.options.setMaximumHeight(115)
        self.hint = Label("", "secondary", word_wrap=True)
        self.hint.setTextFormat(Qt.TextFormat.PlainText)
        form.addRow(self.tr("类型"), self.kind)
        form.addRow("", self.target_search)
        form.addRow(self.tr("目标"), self.target)
        form.addRow(self.tr("备注"), self.label)
        form.addRow(self.tr("下单数量"), self.quantity)
        form.addRow("", self.kiln)
        form.addRow(self.tr("参数覆盖（JSON）"), self.options)
        form.addRow("", self.enabled)
        form.addRow(self.hint)
        self.options.setPlainText(
            json.dumps(m.options, ensure_ascii=False, indent=2) if m.kind == "task" and m.options else ""
        )
        form = self._form("strategy", self.tr("执行策略"))
        self.cooldown = _number(m.cooldown)
        self.origin = _choices({0: self.tr("从结束起算"), 1: self.tr("从开始起算")}, int(m.from_start))
        self.retries = _number(m.retries, 0, 20)
        self.timeout = _number(m.stall_timeout)
        self.pause_error = _check(self.tr("重试耗尽后暂停队列"), m.pause_on_failure)
        form.addRow(self.tr("冷却（秒）"), self.cooldown)
        form.addRow(self.tr("冷却起点"), self.origin)
        form.addRow(self.tr("重试次数"), self.retries)
        form.addRow(self.tr("无进展超时（秒，0 关闭）"), self.timeout)
        form.addRow("", self.pause_error)
        form = self._form("schedule", self.tr("触发方式"))
        s = m.schedule or Schedule()
        self.mode = _choices(page.modes, s.mode if timed or m.schedule else "loop")
        self.date = QDateEdit(QDate.fromString(s.day, "yyyy-MM-dd") if s.day else QDate.currentDate())
        self.date.setCalendarPopup(True)
        self.date.setDisplayFormat("yyyy-MM-dd")
        self.date.setStyleSheet("QDateEdit::drop-down { border: 0; width: 26px; }")
        calendar = self.date.calendarWidget()
        calendar.setMinimumSize(320, 248)
        # The kit's table cell padding otherwise clips two-digit dates in Qt's calendar.
        calendar.setStyleSheet("QTableView { border: 0; border-radius: 0; } QTableView::item { padding: 0; }")
        self.clock = QTimeEdit(QTime.fromString(s.clock, "HH:mm"))
        self.clock.setDisplayFormat("HH:mm")
        for field in (self.date, self.clock):
            field.setAlignment(Qt.AlignmentFlag.AlignCenter)
            require_focus_for_wheel(field)
        self.weekday = _number(s.weekday + 1, 1, 7)
        self.interval = _number(s.interval, 1)
        self.grace = _number(s.grace)
        form.addRow(self.tr("触发方式"), self.mode)
        form.addRow(self.tr("开始日期"), self.date)
        form.addRow(self.tr("时刻"), self.clock)
        form.addRow(self.tr("星期（周一为 1）"), self.weekday)
        form.addRow(self.tr("间隔（秒）"), self.interval)
        form.addRow(self.tr("允许迟到（秒）"), self.grace)

        def adjust():
            mode = self.mode.currentData()
            form.setRowVisible(self.date, mode in ("once", "interval"))
            form.setRowVisible(self.weekday, mode == "weekly")
            form.setRowVisible(self.interval, mode == "interval")
            form.setRowVisible(self.grace, mode != "loop")
            form.setRowVisible(self.clock, mode != "loop")

        self.tabs.current_changed.connect(self._show_page)
        self.mode.currentIndexChanged.connect(adjust)
        adjust()
        self.error = Label("", "secondary", word_wrap=True)
        self.error.setProperty("tone", "danger")
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.hide()
        self.body.addWidget(self.error)
        self.kind.currentIndexChanged.connect(self._targets)
        self.target_search.textChanged.connect(self._filter_order_targets)
        self.target.currentIndexChanged.connect(self._hint)
        self.options.textChanged.connect(self._clear_error)
        self._targets()
        self.pages.stack.installEventFilter(self)

    def _form(self, key, title):
        self.tabs.add_tab(key, title)
        page = QWidget()
        self.pages.stack.addWidget(page)
        form = QFormLayout(page)
        form.setContentsMargins(0, 4, 0, 4)
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(10)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        return form

    def _show_page(self, key):
        self.pages.stack.setCurrentIndex(self.tabs.keys().index(key))
        self.pages.verticalScrollBar().setValue(0)

    def _fit(self):
        # The scroll area separates the form's layout requests from the dialog panel.
        self.pages.updateGeometry()
        self.body.activate()
        self.panel.setMaximumHeight(max(0, self.window().height() - 48))
        super()._fit()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.LayoutRequest and self.isVisible() and watched is self.pages.stack:
            self._fit()
        return super().eventFilter(watched, event)

    def tr(self, sourceText, /, disambiguation=None, n=-1):
        return self.page.tr(sourceText)

    def _targets(self):
        kind = self.kind.currentData()
        is_order = kind == "order"
        with QSignalBlocker(self.target_search):
            self.target_search.clear()
        with QSignalBlocker(self.target):
            if is_order:
                order_items = self.page.order_choices()
                self.target_model.set_choices(order_items, with_icons=True)
                if self._chinese:
                    warm_pinyin_async(item.label for item in order_items)
            else:
                choices = self.page.choices(kind)
                self.target_model.set_choices(
                    [ChoiceItem(key=key, label=label) for key, label in choices.items()],
                    with_icons=False,
                )
            if self.member and self.member.kind == kind:
                self.target.setCurrentIndex(self.target.findData(self.member.target))
            elif self.target_model.rowCount():
                self.target.setCurrentIndex(0)
            else:
                self.target.setCurrentIndex(-1)
        idx = self.target.currentIndex()
        if is_order and idx >= 0:
            self.target_model.request_row_range(idx, idx)
        self.target.setEnabled(bool(self.target_model.rowCount()))
        self.form.setRowVisible(self.target_search, is_order)
        self.form.setRowVisible(self.quantity, is_order)
        self.form.setRowVisible(self.kiln, is_order)
        self.form.setRowVisible(self.options, kind == "task")
        self._hint()

    def _filter_order_targets(self, text):
        if self.kind.currentData() != "order":
            return
        previous = self.target.currentData()
        with QSignalBlocker(self.target):
            count = self.target_model.filter_choices(text, chinese=self._chinese)
            if count:
                idx = self.target.findData(previous) if previous is not None else -1
                self.target.setCurrentIndex(idx if idx >= 0 else 0)
            else:
                self.target.setCurrentIndex(-1)
        idx = self.target.currentIndex()
        if idx >= 0:
            self.target_model.request_row_range(idx, idx)
        self.target.setEnabled(bool(count))
        self._hint()

    def _hint(self):
        key = self.target.currentData()
        kind = self.kind.currentData()
        self.ok_button.setEnabled(bool(key))
        self.target.setToolTip(key if key and kind in ("route", "patrol") else "")
        self._clear_error()
        self.hint.setToolTip("")
        self.form.setRowVisible(self.hint, not key or kind == "task")
        if not key:
            self.hint.setText(self.tr("没有可用目标，请检查配置。"))
        elif kind == "task":
            task = registered(self.page.executor)[key]
            self.options.setPlaceholderText(json.dumps(task.default_config, ensure_ascii=False, default=str))
            self.hint.setText(self.tr("只写需要覆盖的参数。"))
            self.hint.setToolTip(self.options.placeholderText())

    def _clear_error(self):
        if self.error.isVisible():
            self.error.hide()
            self._fit()

    def validate(self):
        target = self.target.currentData()
        if not target:
            return False
        try:
            mode = self.mode.currentData()
            kind = self.kind.currentData()
            options = {}
            if kind == "order":
                options = {"quantity": self.quantity.value(), "kiln": self.kiln.isChecked()}
            elif kind == "task":
                options = json.loads(self.options.toPlainText().strip() or "{}")
                if not isinstance(options, dict):
                    raise ValueError(self.tr("参数覆盖（JSON）"))
                task_options(registered(self.page.executor)[target], options, self.page.plan.account)
            schedule = (
                None
                if mode == "loop"
                else Schedule(
                    mode,
                    self.clock.time().toString("HH:mm"),
                    self.date.date().toString("yyyy-MM-dd"),
                    self.weekday.value() - 1,
                    self.interval.value(),
                    self.grace.value(),
                )
            )
            self.member = Member(
                kind,
                target,
                id=self.member.id if self.member else new_id(),
                enabled=self.enabled.isChecked(),
                label=self.label.text().strip(),
                schedule=schedule,
                options=options,
                cooldown=self.cooldown.value(),
                from_start=bool(self.origin.currentData()),
                retries=self.retries.value(),
                stall_timeout=self.timeout.value(),
                pause_on_failure=self.pause_error.isChecked(),
            )
        except (KeyError, TypeError, ValueError) as exc:
            self.error.setText(str(exc))
            self.error.show()
            self.tabs.set_current("member")
            self._fit()
            if self.options.isVisible():
                self.options.setFocus()
                self.pages.ensureWidgetVisible(self.options)
            return False
        return True


class SuperQueueTab(CustomTab):
    name = "超级队列"
    icon = Icon.SYNC
    add_after_default_tabs = False

    def __init__(self, plans=QUEUE_PLANS_FILE):
        super().__init__()
        self.plan = Plan()
        self.plans = plans
        self._restore_on_show = True
        self.host = None
        self.preview = None
        self._launching = False
        self._names = {}
        self.kinds = {
            "route": self.tr("路线"),
            "patrol": self.tr("巡游"),
            "order": self.tr("终端下单"),
            "task": self.tr("一次性任务"),
        }
        self.modes = {
            "loop": self.tr("循环"),
            "once": self.tr("一次"),
            "daily": self.tr("每日"),
            "weekly": self.tr("每周"),
            "interval": self.tr("固定间隔"),
        }
        self.states = {
            "running": self.tr("运行中"),
            "paused": self.tr("已暂停"),
            "stopped": self.tr("已停止"),
            "start": self.tr("运行中"),
            "wake": self.tr("正在复核"),
            "resume": self.tr("继续"),
            "waiting": self.tr("等待唤醒"),
            "yielded": self.tr("已让位"),
            "retry": self.tr("等待重试"),
            "cooldown": self.tr("冷却中"),
            "failed": self.tr("失败"),
            "skipped": self.tr("已跳过"),
            "overlap": self.tr("已合并"),
            "late": self.tr("已过期"),
            "pending": self.tr("已有待办"),
            "done": self.tr("已完成"),
            "materials": self.tr("原料不足，已保留请求。"),
        }
        self.vBoxLayout.setSpacing(10)
        row = QHBoxLayout()
        self.title = Label(self.tr("新方案"), "strong")
        row.addWidget(self.title, 1)
        self.addLayout(row)
        self._button(row, self.tr("新建"), lambda: self.set_plan(Plan()))
        self._button(row, self.tr("读取方案"), self._open)
        self._button(row, self.tr("保存方案"), self._save)
        self._button(row, self.tr("导入旧方案"), self._import)
        self._button(row, self.tr("队列设置"), self._settings)
        bar = QHBoxLayout()
        self.addLayout(bar)
        self.start = self._button(bar, self.tr("启动"), self._start, "primary")
        self.trial = self._button(bar, self.tr("试跑一轮"), lambda: self._start(trial=True))
        bar.addStretch()
        self.pause = self._button(bar, self.tr("暂停"), self._pause)
        self.skip = self._button(bar, self.tr("跳过当前"), self._skip)
        self.stop = self._button(bar, self.tr("停止"), self._stop, "danger")
        self.status = Label("", "secondary", word_wrap=True)
        self.add_widget(self.status)
        self.tabs = TabStrip("underline")
        for key, label in (
            ("loop", self.tr("循环队列")),
            ("timed", self.tr("定时队列")),
            ("active", self.tr("运行状态")),
            ("events", self.tr("最近记录")),
        ):
            self.tabs.add_tab(key, label)
        self.add_widget(self.tabs)
        self.table = Table(0, 6)
        self.table.setMinimumHeight(210)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        # Render row numbers as ordinary cells so the themed header spans the whole table.
        self.table.setCornerButtonEnabled(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(40)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.add_widget(self.table, 1)
        row = QHBoxLayout()
        self.addLayout(row)
        self.add = self._button(row, self.tr("添加成员"), lambda: self._edit(True), "primary")
        self.change = self._button(row, self.tr("编辑"), self._edit)
        self.copy = self._button(row, self.tr("复制"), lambda: self._move("copy"))
        self.up = self._button(row, self.tr("上移"), lambda: self._move(-1))
        self.down = self._button(row, self.tr("下移"), lambda: self._move(1))
        self.remove = self._button(row, self.tr("删除"), lambda: self._move("delete"))
        row.addStretch()
        self.details = Label("", "secondary", word_wrap=True)
        self.message = Label("", "secondary", word_wrap=True)
        for widget in (self.status, self.message, self.details, self.title):
            widget.setTextFormat(Qt.TextFormat.PlainText)
        self.add_widget(self.details)
        self.add_widget(self.message)
        self.tabs.current_changed.connect(lambda *_: self._render())
        self.table.cellDoubleClicked.connect(lambda *_: self._edit())
        self.table.itemSelectionChanged.connect(self._selected)
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self._tick)
        self._render()
        self._tick()

    def _button(self, row, text, fn, variant=None):
        button = Button(text, variant=variant) if variant else Button(text)

        def call():
            try:
                self.message.clear()
                fn()
            except (OSError, KeyError, TypeError, AttributeError, ValueError, RuntimeError) as exc:
                self.message.setText(str(exc))

        button.clicked.connect(call)
        row.addWidget(button)
        return button

    def order_choices(self):
        cached = getattr(self, "_order_choices", None)
        if cached is not None:
            return cached
        names = {key: f"{self.tr(BACKPACK_ITEMS[key].name)} · {key}" for key in ITEM_RECIPES}
        names.update(priority_names(self))
        cached = build_recipe_choices(names, names, key_transform=str, include_icons=True)
        self._order_choices = cached
        return cached

    def choices(self, kind):
        if kind == "task":
            return {key: self.tr(t.name) for key, t in registered(self.executor).items()} if self.executor else {}
        if kind == "order":
            return {item.key: item.label for item in self.order_choices()}
        return _folders(route_store if kind == "route" else patrol_store)

    def set_plan(self, plan, name=""):
        self._restore_on_show = False
        self.plan = plan
        self.title.setText(name or self.tr("新方案"))
        self._names = {}
        self._render()

    def _restore_plan(self):
        try:
            if name := selected_plan(self.plans):
                self.set_plan(load_plan(name, self.plans), name)
                return
        except (OSError, KeyError, TypeError, AttributeError, ValueError, RuntimeError, OverflowError) as exc:
            self.logger.warning(f"Could not restore the last queue plan: {exc}")
        self.set_plan(Plan())

    def _open(self):
        names = plan_names(self.plans)
        if not names:
            self.message.setText(self.tr("暂无方案。"))
            return
        name = choose_plan_name(self, names, saving=False, load_prompt=self.tr("读取方案"))
        if name:
            self.set_plan(load_plan(name, self.plans), name)
            select_plan(name, self.plans)

    def _save(self):
        names = plan_names(self.plans)
        name = choose_plan_name(self, names, saving=True, load_prompt="")
        if (
            name
            and (name not in names or confirm_overwrite(self, name))
            and save_plan(name, self.plan, self.plans, overwrite=name in names)
        ):
            self.title.setText(name)
            select_plan(name, self.plans)

    def _import(self):
        skipped = []
        plans = dict(legacy_plans(get_relative_path(Config.config_folder), skipped=skipped))
        warning = self.tr("已跳过无效的旧配置或空行：{items}").format(items="、".join(skipped)) if skipped else ""
        if not plans:
            self.message.setText(warning or self.tr("暂无方案。"))
            return
        self.message.setText(warning)
        name = choose_plan_name(self, list(plans), saving=False, load_prompt=self.tr("只读导入，原配置不会更改。"))
        if name:
            self.set_plan(plans[name], name)
            self.message.setText(self.tr("已导入草稿。试跑只执行一轮，启动后持续循环。") + warning)

    def _settings(self):
        plan = self.plan
        dialog = Dialog(
            self,
            self.tr("队列设置"),
            self.tr("重新启动会保留定时记录和冷却时间。运行中编辑的方案下次启动时生效。"),
            ok_text=self.tr("确认"),
            cancel_text=self.tr("取消"),
            width=580,
        )
        form = QFormLayout()
        dialog.body.addLayout(form)
        production = _check(self.tr("随队制作"), plan.production)
        threshold = _number(plan.threshold)
        account = QLineEdit(account_label(plan.account))
        names = [entry["username"] for entry in parse_account_list_text(get_account_list_text())]
        account.setCompleter(QCompleter(names, account))
        rebind = _check(self.tr("同时重新绑定家园终端"), False)
        offset = _number(plan.offset or 0, -720, 840)
        local = _check(self.tr("跟随系统时区"), plan.offset is None)
        offset.setDisabled(local.isChecked())
        local.toggled.connect(offset.setDisabled)
        limit = _number(plan.failure_limit, 1)
        delay = _number(plan.isolate_seconds, 1)
        form.addRow(production)
        form.addRow(self.tr("等待超过此秒数就挂起"), threshold)
        form.addRow(self.tr("账号标识"), account)
        form.addRow(rebind)
        form.addRow(local)
        form.addRow(self.tr("UTC 偏移（分钟）"), offset)
        form.addRow(self.tr("连续失败次数"), limit)
        form.addRow(self.tr("隔离时长（秒）"), delay)
        try:
            if dialog.exec():
                updated = replace(
                    plan,
                    production=production.isChecked(),
                    threshold=threshold.value(),
                    account=account_key(account.text()),
                    offset=None if local.isChecked() else offset.value(),
                    failure_limit=limit.value(),
                    isolate_seconds=delay.value(),
                )
                if rebind.isChecked() and not self._rebind(updated.account):
                    return
                self.plan = updated
                self._render()
        finally:
            dialog.deleteLater()

    def _require_idle(self):
        executor = self.executor
        if (
            self._launching
            or self._alive()
            or (
                executor
                and (
                    executor.current_job
                    or executor.exclusive_owner
                    or any(t.enabled or t.running or start_pending(t) for t in executor.onetime_tasks)
                )
            )
        ):
            raise ValueError(self.tr("请先停止正在运行的任务。"))

    def _rebind(self, account):
        self._require_idle()
        account = account_key(account)
        ledger = terminal_store.read()
        old = ledger.account
        if old == account:
            return True
        dialog = Dialog(
            self,
            self.tr("重新绑定家园终端"),
            self.tr(
                "请确认游戏账号。家园终端将从「{old}」切换到「{new}」。各账号使用独立补货规则，切换后请重新盘点。"
            ).format(old=account_label(old) or self.tr("当前账号"), new=account_label(account) or self.tr("当前账号")),
            ok_text=self.tr("确认"),
            cancel_text=self.tr("取消"),
            danger=True,
        )
        try:
            if not dialog.exec():
                return False
        finally:
            dialog.deleteLater()
        with terminal_store.edit() as current:
            try:
                resolve_ledger_accounts(current)
            except ValueError as exc:
                raise ValueError(self.tr("请核对账号与家园终端的归属。")) from exc
            try:
                current.rebind(account)
            except ValueError as exc:
                raise ValueError(self.tr("请先完成或取消家园待办再重新绑定。")) from exc
        return True

    def _key(self):
        item = self.table.item(self.table.currentRow(), 0)
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _edit(self, adding=False):
        if self.tabs.current_key() not in ("loop", "timed"):
            return
        current = next((m for m in self.plan.members if m.id == self._key()), None)
        if not adding and current is None:
            return
        dlg = MemberDialog(self, None if adding else current, timed=self.tabs.current_key() == "timed")
        try:
            if dlg.exec() and dlg.member:
                m = dlg.member
                rows = list(self.plan.members)
                if adding:
                    rows.append(m)
                else:
                    assert current is not None
                    rows[rows.index(current)] = m
                self.plan = replace(self.plan, members=tuple(rows))
                self._names = {}
                self.tabs.set_current("timed" if m.schedule else "loop")
                self._render(m.id)
        finally:
            dlg.deleteLater()

    def _move(self, op):
        rows = list(self.plan.members)
        key = self._key()
        for i, m in enumerate(rows):
            if m.id != key:
                continue
            if op == "copy":
                key = new_id()
                rows.insert(i + 1, replace(m, id=key))
            elif op == "delete":
                rows.pop(i)
            else:
                others = [
                    j for j, row in enumerate(rows) if bool(row.schedule) == bool(m.schedule) and (j - i) * op > 0
                ]
                if not others:
                    return
                j = min(others) if op == 1 else max(others)
                rows[i], rows[j] = rows[j], rows[i]
            self.plan = replace(self.plan, members=tuple(rows))
            self._render(key)
            break

    def _name(self, m):
        if m == PRODUCTION:
            return self.tr("随队制作")
        if m.kind not in self._names:
            self._names[m.kind] = self.choices(m.kind)
        label = self._names[m.kind].get(m.target, "⚠ " + m.target)
        return f"{m.label} · {label}" if m.label else label

    def _render(self, key=None):
        key = key or self._key()
        page = self.tabs.current_key()
        editing = page in ("loop", "timed")
        for button in (self.add, self.change, self.copy, self.remove, self.up, self.down):
            button.setVisible(editing)
        self.tabs.set_count("loop", sum(m.schedule is None for m in self.plan.members) or None)
        self.tabs.set_count("timed", sum(m.schedule is not None for m in self.plan.members) or None)
        active = self._alive()
        state = self.preview
        if editing:
            plan = replace(self.plan, account=account_key(self.plan.account))
            if not active or (state and state.plan != plan):
                state = None
            history = state.history if state else TimingStore(plan).load()
        else:
            plan = state.plan if state else self.plan
            history = state.history if state else {}
        members = {m.id: m for m in plan.members}
        if plan.production:
            members[PRODUCTION.id] = PRODUCTION
        rows = []
        if page == "events":
            headers = [self.tr("成员"), self.tr("时间"), self.tr("状态"), self.tr("详情")]
            if state:
                for stamp, uid, result, detail in reversed(state.events):
                    rows.append(
                        (uid, [self._name(members[uid]), _stamp(stamp), self.states.get(result, result), detail])
                    )
        else:
            headers = [self.tr("成员"), self.tr("类型"), self.tr("触发方式"), self.tr("下次运行"), self.tr("状态")]
            now = time.time()
            for uid, m in members.items():
                if editing and (m == PRODUCTION or bool(m.schedule) != (page == "timed")):
                    continue
                h = history.get(uid)
                run = state.runs.get(uid) if h and state else None
                result = run.phase if run else h.result if h else ""
                mode = self.modes["loop"]
                eligible = h.eligible_at(m) if h else 0
                due = eligible if eligible > now else None
                if s := m.schedule:
                    mode = f"{self.modes[s.mode]} · {s.clock}"
                    latest, due = s.window(max(now, eligible), plan.offset)
                    if (
                        latest is not None
                        and (eligible <= now or latest == eligible)
                        and not s.is_late(now, latest)
                        and (not h or h.last_slot < latest)
                    ):
                        due = latest
                if run:
                    due = run.due if run.phase in ("retry", "waiting") else None
                elif not active and not editing:
                    due = None
                status = self.states.get(result, "—") if m.enabled else self.tr("已禁用")
                if m.enabled and not result and h and h.start is not None:
                    status = self.tr("上次开始 {time}").format(time=_stamp(h.start))
                rows.append(
                    (
                        uid,
                        [
                            self._name(m),
                            self.kinds.get(m.kind, self.tr("制作")),
                            mode,
                            _stamp(due) if m.enabled else "—",
                            status,
                        ],
                    )
                )
        headers.insert(0, "#")
        self.table.setRowCount(0)
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(rows))
        for row, (uid, values) in enumerate(rows):
            for column, value in enumerate((str(row + 1), *values)):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, uid)
                if column == 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                else:
                    item.setToolTip(value)
                self.table.setItem(row, column, item)
            if uid == key:
                self.table.selectRow(row)
        if rows and self.table.currentRow() < 0:
            self.table.selectRow(0)
        self._selected()

    def _selected(self):
        key = self._key()
        for button in (self.change, self.copy, self.remove, self.up, self.down):
            button.setEnabled(bool(key))
        state = self.preview
        h = state.history.get(key) if state else None
        run = state.runs.get(key) if state else None
        parts = []
        if h and self.tabs.current_key() == "active":
            if h.detail:
                parts.append(h.detail)
            if run:
                parts.append(self.tr("重试次数") + f" {run.attempts} · {run.active:.0f} s")
        elif self.tabs.current_key() in ("loop", "timed"):
            m = next((m for m in self.plan.members if m.id == key), None)
            if m:
                parts.append(f"{self.tr('冷却（秒）')} {m.cooldown} · {self.tr('重试次数')} {m.retries}")
            if self.plan.production:
                parts.append(f"{self.tr('随队制作')} · {self.plan.threshold} s")
        self.details.setText("   |   ".join(parts))

    def _alive(self):
        t = self.host
        return bool(t and not t.single_kind and (start_pending(t) or t.enabled or t.running))

    def _start(self, *, trial=False):
        if not self.executor:
            return
        plan = self.plan
        if (trial or not plan.production) and not any(m.enabled and not (trial and m.schedule) for m in plan.members):
            raise ValueError(self.tr("请先添加并启用成员。"))
        self._require_idle()
        t = self.host = self.get_task(SuperQueueTask)
        # A pending editor request can be cancelled before its queued Qt notification arrives.
        t.single_kind = ""
        t.single_route_key = None
        self.preview = t.snapshot = None
        self._render()
        t.pending_plan = plan
        t.trial = trial
        self._launching = True
        try:
            start_task(t, self)
        finally:
            self.timer.start()
            self._tick()

    def _pause(self):
        t = self.host
        if self.executor and t and self._alive() and t.running:
            if t.paused or self.executor.paused:
                t.unpause()
            else:
                t.pause()
            self._tick()

    def _skip(self):
        if self.host and self._alive() and self.preview:
            for run in self.preview.runs.values():
                if run.phase == "running":
                    self.host.skip_id = run.id
                    self.message.setText(self.tr("已请求跳过，等待安全位置。"))

    def _stop(self):
        if self._alive():
            stop_task(self.host)
            self._tick()

    def _tick(self):
        if self.executor and self.host is None:
            self.host = self.get_task(SuperQueueTask)
        t = self.host
        active = self._alive()
        if t and self._launching and not active:
            self._launching = False
            t.pending_plan = None
            t.trial = False
            self.message.setText(t.info_get(t.tr("Error")) or self.tr("已停止"))
        if t and t.snapshot is not self.preview:
            self.preview = t.snapshot
            self._render()
        paused = bool(t and self.executor and active and (t.paused or self.executor.paused))
        self.start.setEnabled(not active)
        self.trial.setEnabled(not active)
        self.stop.setEnabled(active)
        self.pause.setEnabled(bool(t and active and t.running))
        self.pause.setText(self.tr("继续") if paused else self.tr("暂停"))
        s = self.preview
        current = next((k for k, r in s.runs.items() if r.phase == "running"), None) if s else None
        self.skip.setEnabled(bool(active and current))
        status = self.tr("已停止")
        if active and t:
            status = self.tr("排队中") if not t.running else self.tr("已暂停") if paused else self.tr("运行中")
        if active and t and s:
            m = next((m for m in s.plan.members if m.id == current), PRODUCTION)
            label = self._name(m) if current else "—"
            status += f"   ·   {s.plan.account or self.tr('当前账号')}   ·   {self.tr('轮次')} {s.cycle}   ·   {label}"
            if current and not paused:
                now = time.time()
                priority = 2 if s.runs[current].entry == "wake" else int(bool(m.schedule))
                if priority < 2 and any(r.phase == "waiting" and r.due <= now for r in s.runs.values()):
                    status += "   ·   " + self.tr("已到期，等待安全位置。")
                elif s.runs[current].entry != "start":
                    status += "   ·   " + self.states[s.runs[current].entry]
            if not current and t.wait_message:
                status += "   ·   " + t.wait_message
            if s.plan.production:
                status += "   ·   " + self.tr("随队制作")
            if not t.trial and s.plan != self.plan:
                status += "   ·   " + self.tr("当前方案已修改，下次启动时生效。")
        self.status.setText(status)
        if not active and not self.isVisible():
            self.timer.stop()

    def showEvent(self, event):
        super().showEvent(event)
        if self._restore_on_show:
            self._restore_plan()
        else:
            self._names = {}
            self._render()
        self._tick()
        self.timer.start()

    def hideEvent(self, event):
        super().hideEvent(event)
        if not self._alive():
            self.timer.stop()
