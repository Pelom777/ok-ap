import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ok import og
from ok.core.start_controller import StartController
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.dialogs import Dialog
from ok.ui.qt.kit.inputs import NumberBox
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.kit.table import Table
from ok.ui.qt.tasks.tasks_page import task_status, visible_tasks
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QRect, Qt
from PySide6.QtGui import QFocusEvent, QKeyEvent, QPixmap
from PySide6.QtWidgets import QApplication, QCheckBox, QLineEdit, QListView, QMenu, QSizePolicy

from src.config import config
from src.core.i18n import ensure_mo_compiled, load_catalogs, mo_path_for, read_mo
from src.data.home_forging import (
    EQUIPMENT_OPTION_GROUPS,
    EQUIPMENT_OPTION_LABELS,
    EQUIPMENT_RARITIES,
    EQUIPMENT_SLOTS,
    EQUIPMENT_TARGETS,
    EQUIPMENT_TARGETS_BY_ID,
    FORGING_OPTION_GROUPS,
    FORGING_OPTION_LABELS,
    UNSET_EQUIPMENT_GROUPS,
)
from src.data.home_orders import (
    BACKPACK_ITEMS,
    FOOD_PRIORITIES,
    ITEM_BAG_CATEGORIES,
    ITEM_RARITIES,
    ITEM_RECIPES,
    TERMINAL_BUILDINGS,
    TERMINAL_RECIPES,
    output_ids,
)
from src.gui.home_item_grid import (
    KEY,
    SearchableChoiceBox,
    backpack_item_name,
    format_graded_name,
    icon_path,
    icon_store,
    item_icon,
)
from src.gui.home_terminal_tab import HomeTerminalTab, _BoundNumberBox
from src.home.planner import Plan
from src.home.planner import max_craftable as real_max_craftable
from src.home.scheduler import CommitConflictError
from src.home.terminal import HomeTerminal, VirtualRecipe
from src.patches.cascade_dropdown_patch import GroupedDropDownEditor
from src.tasks.onetime.home_inventory_task import (
    HomeInventoryTask,
    HomeProductionTask,
    read_rules,
    run_production,
    save_rule,
)

WOOD, BOARD, CARVING = 300000, 350000, 1200001
STONE, BRICK = 301000, 351000
MEATBALLS = 9004201
HIGH, LOW = (
    next(k for k, v in FOOD_PRIORITIES.items() if v == mode and MEATBALLS in output_ids(k)) for mode in ("high", "low")
)
SWORD, CLOUD_RING, GOLD_BLADE = 50016, 50045, 50144


class TerminalGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["terminal-test", "-platform", "offscreen"])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(patch("src.home.terminal.HOME_TERMINAL_FILE", Path(temp.name) / "state.json"))
        self.enterContext(
            patch("src.tasks.onetime.home_inventory_task.HOME_RULES_FILE", Path(temp.name) / "rules.json")
        )
        self.terminal = HomeTerminal("")
        self.terminal.apply_scan(0, {WOOD: 60}, 1)
        self.tab = HomeTerminalTab(terminal=self.terminal)
        self.tab.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.tab.resize(860, 630)
        self.tab.show()
        self.addCleanup(self.close_tab)
        self.app.processEvents()

    def close_tab(self):
        self.tab.close()
        self.tab.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def inventory_task(self):
        # Keep the real task-page launch and cancellation paths, without starting the game.
        with patch("ok.core.start_controller.Handler"):
            controller = StartController({}, Event())
        app = SimpleNamespace(tr=str, start_controller=controller)
        executor = Mock(current_task=None, current_job=None, exclusive_owner=None, pause_start=None, paused=False)
        executor.trigger_tasks = []
        executor.waiting_for_task.return_value = None
        task = HomeInventoryTask(executor, app)
        executor.onetime_tasks = [task, HomeProductionTask(executor, app)]
        executor.get_task_by_class.side_effect = {type(t): t for t in executor.onetime_tasks}.__getitem__
        self.executor = executor
        self.tab.executor = executor
        self.enterContext(patch.object(og, "app", app))
        self.enterContext(patch.object(og, "executor", executor))
        return task, controller

    def queue_pending_task(self, controller):
        # A running trigger lets the controller enqueue without accessing a real device.
        self.executor.current_task = object()
        controller.handler.post.call_args.args[0]()

    def test_update_button_queues_registered_task_once_and_stops_pending_launch(self):
        task, controller = self.inventory_task()
        self.assertIn([HomeInventoryTask.__module__, HomeInventoryTask.__name__], config["onetime_tasks"])
        self.assertIn(task, visible_tasks(self.tab.executor)[0])
        self.assertEqual(task.name, self.tab.refresh.text())
        self.executor.device_manager.capture_method = None
        self.tab.refresh.click()
        self.tab._launch(True)
        self.tab._tick()
        self.assertTrue(controller.is_task_pending(task))
        self.assertEqual(self.tab.message.text(), task_status(task, self.tab.executor)[0])
        self.assertTrue(self.tab.stop.isVisible())
        self.assertFalse(self.tab.refresh.isVisible())
        controller.handler.post.assert_called_once()
        self.executor.submit.assert_not_called()
        self.tab.stop.click()
        self.assertFalse(controller.is_task_pending(task))
        self.assertIsNone(task.requested_terminal)
        self.tab._tick()
        self.assertTrue(self.tab.refresh.isVisible())
        self.assertFalse(self.tab.stop.isVisible())

    def test_terminal_refresh_overrides_the_switch_for_one_launch_only(self):
        task, _ = self.inventory_task()
        task.config = {"自动开始制作": True}
        task.requested_terminal = self.terminal
        with (
            patch("src.tasks.onetime.home_inventory_task.update_inventory") as update,
            patch("src.tasks.onetime.home_inventory_task.run_production") as run,
        ):
            self.assertTrue(task.run())
            self.assertIsNone(task.requested_terminal)
            self.assertIs(update.call_args.args[1], self.terminal)
            run.assert_not_called()
            task.run()
            run.assert_called_once()
        self.assertTrue(task.config["自动开始制作"])

    def test_daily_does_not_consume_a_pending_terminal_refresh(self):
        task, _ = self.inventory_task()
        task.requested_terminal = self.terminal
        with task.use_account(task.account_scope), patch.object(task, "_update", return_value=True):
            task.run()
        self.assertIs(task.requested_terminal, self.terminal)
        self.assertEqual(task.completed_runs, 0)

    def test_task_page_update_is_visible_and_stoppable_in_terminal(self):
        task, controller = self.inventory_task()
        controller.start(task)
        self.queue_pending_task(controller)
        self.assertTrue(task.enabled)
        self.tab._tick()
        self.assertTrue(self.tab.stop.isVisible())
        self.assertEqual(self.tab.message.text(), task_status(task, self.tab.executor)[0])
        task.running = True
        self.tab._tick()
        self.assertEqual(self.tab.message.text(), "正在收集并扫描背包…")
        self.tab.stop.click()
        self.assertFalse(task.enabled)
        task.running = False
        self.tab._tick()
        self.assertTrue(self.tab.refresh.isVisible())

    def test_manual_commit_conflict_shows_pending_reason(self):
        self.inventory_task()
        task = self.executor.onetime_tasks[1]
        self.tab._track_update(task)
        with (
            patch.object(task, "loop", return_value=[None]),
            patch("src.tasks.onetime.home_inventory_task.run_once", side_effect=CommitConflictError("请核对开工数量")),
        ):
            self.assertIs(run_production(task, self.terminal, set()), False)
        self.tab._tick()
        self.assertEqual(self.tab.message.text(), "请核对开工数量")

    def test_unknown_plan_warns_in_details_and_preview(self):
        self.terminal.add_request(BOARD, 21)
        self.tab._tick()
        unknown = Plan((), Counter(), "unknown", None, 2)
        known = Plan((), Counter({WOOD: 3}), "optimal", None)
        warning = "计划计算未完成，材料缺口未知。"
        with patch("src.gui.home_terminal_tab.plan", return_value=unknown):
            self.tab._update_details()
            self.assertEqual(self.tab.details.item(0, 0).text(), warning)
            self.assertEqual(self.tab.history.rowCount(), 1)

        def inspect_preview(dialog):
            self.assertIn(warning, [label.text() for label in dialog.findChildren(Label)])
            self.assertEqual(dialog.findChildren(Table)[0].rowCount(), 0)
            return False

        for plans in ((known, unknown), (unknown, known)):
            with (
                patch("src.gui.home_terminal_tab.plan", side_effect=plans),
                patch.object(Dialog, "exec", autospec=True, side_effect=inspect_preview),
            ):
                self.tab._choose_quantity(BOARD)

    def test_request_rows_and_cancellation_exclude_concurrent_new_requests(self):
        a = self.terminal.add_request(BOARD, 4)
        b = self.terminal.add_request(BOARD, 6)
        recipe = ITEM_RECIPES[BOARD]
        self.terminal.confirm_start(b, BOARD, recipe, recipe.buildings[0], 5, {WOOD: 15}, 100)
        self.tab._tick()
        self.tab.tabs.set_current("details")
        self.assertEqual([self.tab.history.item(i, 4).text() for i in range(2)], ["4", "1"])
        self.assertEqual([self.tab.history.item(i, 5).text() for i in range(2)], ["0", "5"])

        def confirm():
            self.terminal.add_request(BOARD, 3)
            return True

        with patch.object(Dialog, "exec", side_effect=confirm):
            self.tab._cancel()
        state = self.terminal.read()
        self.assertEqual([r["quantity"] for r in state["requests"]], [3])
        self.assertEqual(len(state["batches"]), 1)
        self.assertFalse(self.terminal.cancel_request(a))

    def test_switch_account_and_revision_during_dialog(self):
        def change_account():
            self.tab.account.setText("B")
            self.tab._select_account()
            return True

        with patch.object(Dialog, "exec", side_effect=change_account):
            self.tab._choose(BOARD)
        self.assertFalse(self.terminal.read()["requests"])
        self.assertFalse(self.tab.terminal.read()["requests"])
        with patch.object(Dialog, "exec", side_effect=[True, False]) as show:
            self.tab.terminal.apply_scan(0, {WOOD: 30}, 1)
            self.tab._choose(BOARD)
            self.assertEqual(show.call_count, 2)
        self.assertFalse(self.tab.terminal.read()["requests"])

    def test_choose_quantity_lazy_max_and_step_button_style(self):
        expected_steps = {"+1", "+10", "+100", "+1000", "-1", "-10", "-100", "-1000"}

        def interact(dialog: Dialog) -> bool:
            box = dialog.findChild(_BoundNumberBox)
            kiln = dialog.findChild(QCheckBox)
            assert box is not None and kiln is not None
            step_buttons = [b for b in dialog.findChildren(Button) if b.text() in expected_steps]
            self.assertEqual({b.text() for b in step_buttons}, expected_steps)
            for button in step_buttons:
                policy = button.sizePolicy()
                self.assertEqual(policy.horizontalPolicy(), QSizePolicy.Policy.Expanding)
                self.assertEqual(policy.verticalPolicy(), QSizePolicy.Policy.Fixed)
            # Opening the dialog does not compute max_craftable until MAX is clicked.
            self.assertEqual(mock_max.call_count, 0)
            self.assertIsNone(box.target_max)
            self.assertTrue(box.plus_button.isEnabled())
            # Clicking MAX computes once, sets the value, and disables MAX until invalidated or edited.
            box.plus_button.click()
            self.assertEqual(box.value(), 20)
            self.assertEqual(box.target_max, 20)
            self.assertEqual(mock_max.call_count, 1)
            self.assertFalse(box.plus_button.isEnabled())
            # Lowering the quantity re-enables MAX and reuses the cached value without recomputing.
            box.setValue(5)
            self.assertTrue(box.plus_button.isEnabled())
            box.plus_button.click()
            self.assertEqual(box.value(), 20)
            self.assertEqual(mock_max.call_count, 1)
            # Toggling kiln invalidates the cache lazily and re-enables MAX without recomputing.
            kiln.setChecked(True)
            self.assertEqual(mock_max.call_count, 1)
            self.assertIsNone(box.target_max)
            self.assertTrue(box.plus_button.isEnabled())
            box.plus_button.click()
            self.assertEqual(mock_max.call_count, 2)
            # A ledger update also invalidates lazily; clicking MAX computes once for the new stock.
            self.terminal.apply_scan(1, {WOOD: 90}, 2)
            self.tab._tick()
            self.assertEqual(mock_max.call_count, 2)
            self.assertIsNone(box.target_max)
            self.assertTrue(box.plus_button.isEnabled())
            box.plus_button.click()
            self.assertEqual(box.value(), 30)
            self.assertEqual(box.target_max, 30)
            self.assertEqual(mock_max.call_count, 3)
            return False

        with (
            patch("src.gui.home_terminal_tab.max_craftable", side_effect=real_max_craftable) as mock_max,
            patch.object(Dialog, "exec", autospec=True, side_effect=interact),
        ):
            self.tab._choose(BOARD)

    def test_equipment_quantity_dialog_lazy_max_updates_note_and_step_buttons(self):
        expected_steps = {"+1", "+5", "+10", "+50", "-1", "-5", "-10", "-50"}
        pre_max_note = "每轮按空位最多排 4 次，实际获得件数以入包为准。"
        sword_recipe = EQUIPMENT_TARGETS_BY_ID[SWORD].candidates[0].recipe
        three_attempts_stock = {
            slot.options[0].item.item_id: slot.options[0].count * 3 for slot in sword_recipe.ingredients
        }

        def note_texts(dialog: Dialog) -> list[str]:
            return [label.text() for label in dialog.findChildren(Label)]

        def interact(dialog: Dialog) -> bool:
            box = dialog.findChild(_BoundNumberBox)
            assert box is not None
            step_buttons = [b for b in dialog.findChildren(Button) if b.text() in expected_steps]
            self.assertEqual({b.text() for b in step_buttons}, expected_steps)
            for button in step_buttons:
                policy = button.sizePolicy()
                self.assertEqual(policy.horizontalPolicy(), QSizePolicy.Policy.Expanding)
                self.assertEqual(policy.verticalPolicy(), QSizePolicy.Policy.Fixed)
            self.assertEqual(mock_max.call_count, 0)
            self.assertIsNone(box.target_max)
            self.assertTrue(box.plus_button.isEnabled())
            texts = note_texts(dialog)
            self.assertTrue(any(pre_max_note in t for t in texts))
            self.assertFalse(any("None" in t or "材料可锻造" in t for t in texts))
            # Clicking MAX when 0 attempts are craftable leaves value at 1 yet still updates the note.
            box.plus_button.click()
            self.assertEqual(mock_max.call_count, 1)
            self.assertEqual(box.value(), 1)
            self.assertEqual(box.target_max, 0)
            self.assertFalse(box.plus_button.isEnabled())
            self.assertTrue(any(f"材料可锻造 0 次，{pre_max_note}" in t for t in note_texts(dialog)))
            # Scanning enough materials invalidates MAX lazily without eagerly recomputing.
            self.terminal.apply_scan(1, three_attempts_stock, 2)
            self.tab._tick()
            self.assertEqual(mock_max.call_count, 1)
            self.assertIsNone(box.target_max)
            self.assertTrue(box.plus_button.isEnabled())
            self.assertFalse(any("材料可锻造" in t for t in note_texts(dialog)))
            box.plus_button.click()
            self.assertEqual(mock_max.call_count, 2)
            self.assertEqual(box.value(), 3)
            self.assertEqual(box.target_max, 3)
            self.assertFalse(box.plus_button.isEnabled())
            self.assertTrue(any(f"材料可锻造 3 次，{pre_max_note}" in t for t in note_texts(dialog)))
            return False

        with (
            patch("src.gui.home_terminal_tab.max_craftable", side_effect=real_max_craftable) as mock_max,
            patch.object(Dialog, "exec", autospec=True, side_effect=interact),
        ):
            self.tab._choose(SWORD)

    def test_virtual_order_details_keep_original_lines(self):
        recipe = VirtualRecipe(((BOARD, 4), (BOARD, 3)), "home.submit_orders")
        self.terminal.apply_scan(1, {BOARD: 7}, 10)
        self.terminal.add_request(recipe, 1, owner="home.orders")
        self.tab._tick()
        self.tab.tabs.set_current("details")
        self.tab._show_batches(0, 0)
        self.assertIn("× 4", self.tab.message.text())
        self.assertIn("× 3", self.tab.message.text())
        self.assertEqual(self.tab.details.item(0, 4).text(), "可交付")
        self.assertEqual(self.tab.history.item(0, 2).text(), "1")

    def test_registered_editor_grid_and_pinyin(self):
        self.assertIn(["src.gui.home_terminal_tab", "HomeTerminalTab"], config["custom_tabs"])
        self.assertIn("HomeProductionTask", [task[1] for task in config["onetime_tasks"]])
        self.assertEqual(self.tab.tabs.keys(), ["inventory", "equipment", "details", "rules"])
        self.assertEqual(
            [self.tab.tabs.item(k).text() for k in ("inventory", "equipment", "details", "rules")],
            ["道具", "装备", "制作详情", "请求管理"],
        )
        self.assertEqual(self.tab.refresh.variant, "secondary")
        self.assertEqual(self.tab.continue_button.variant, "primary")
        self.assertIs(self.tab.refresh.parentWidget(), self.tab.tabs)
        self.assertIs(self.tab.continue_button.parentWidget(), self.tab.tabs)
        self.assertIs(self.tab.stop.parentWidget(), self.tab.tabs)
        self.assertLess(self.tab.refresh.geometry().right(), self.tab.continue_button.geometry().left())
        self.assertLess(self.tab.tabs.geometry().bottom(), self.tab.search.mapTo(self.tab.view, QPoint(0, 0)).y())
        self.assertEqual(self.tab.names[MEATBALLS], "普通星临者素肉丸")
        self.assertEqual(self.tab._item_name(MEATBALLS), "普通星临者素肉丸  1★")
        self.assertEqual(self.tab.names[BOARD], "软木板")
        # Non-CJK locales without full prefixed entries fall back cleanly to the translated base name.
        en_widget = SimpleNamespace(tr=lambda s: {"派派粉": "Pie Flour"}.get(s, s))
        self.assertEqual(backpack_item_name(en_widget, 1400601), "Pie Flour")
        self.assertEqual(format_graded_name(backpack_item_name(en_widget, 1400601), 1), "Pie Flour  1★")
        jp_widget = SimpleNamespace(
            tr=lambda s: {"普通派派粉": "普通のペペパウダー", "派派粉": "ペペパウダー"}.get(s, s)
        )
        self.assertEqual(backpack_item_name(jp_widget, 1400601), "普通のペペパウダー")
        grid = self.tab.grid
        self.assertEqual(grid.filter_items("★", True), 0)
        grid.filter_items("", True)
        self.assertEqual(grid.count(), len(BACKPACK_ITEMS) + len(FOOD_PRIORITIES))
        self.assertGreaterEqual(grid.visualRect(grid.model().index(0, 0)).height(), 100)
        self.tab.search.setText("ruanmub")
        found = set(grid.visible_keys())
        self.assertIn(BOARD, found)
        self.assertNotIn(WOOD, found)

    def test_priority_entries_are_searchable_craftable_and_have_no_fake_stock(self):
        grid = self.tab.grid
        self.assertIn("优先高品质食材", self.tab.names[HIGH])
        self.assertIn("优先低品质食材", self.tab.names[LOW])
        self.assertEqual(grid.filter_items("星临者素肉丸", True, 1), 7)
        index = grid.index_for_key(HIGH)
        self.assertTrue(index.isValid())
        self.assertNotIn("★", index.data())
        self.assertEqual(grid.filter_items("星临者素肉丸", True, 2), 0)
        with patch.object(self.tab, "_choose_quantity") as choose:
            self.tab._choose(HIGH)
        choose.assert_called_once_with(HIGH)
        stock = dict.fromkeys(output_ids(HIGH), 0)
        stock.update({MEATBALLS: 1, 9004204: 2})
        self.terminal.apply_scan(1, stock, 1)
        self.terminal.add_request(HIGH, 1)
        save_rule("", HIGH, {"threshold": 4, "quantity": 1, "enabled": True, "kiln": False})
        self.tab._tick(force=True)
        self.tab.tabs.set_current("rules")
        self.assertEqual(self.tab.rules.item(0, 1).text(), "3")

    def test_terminal_preserves_tab_and_text_cursors(self):
        for key in ("inventory", "equipment", "details", "rules"):
            self.assertEqual(self.tab.tabs.item(key).cursor().shape(), Qt.CursorShape.PointingHandCursor)
        for widget in (
            self.tab.grid,
            self.tab.grid.viewport(),
            self.tab.equip_grid,
            self.tab.equip_grid.viewport(),
            self.tab.item_category,
            self.tab.item_building,
            self.tab.item_rarity,
            self.tab.equip_group,
            self.tab.equip_slot,
            self.tab.equip_rarity,
            self.tab.refresh,
        ):
            self.assertEqual(widget.cursor().shape(), Qt.CursorShape.ArrowCursor)
        self.assertEqual(self.tab.search.cursor().shape(), Qt.CursorShape.IBeamCursor)

    def test_add_edit_disable_and_delete_rule(self):
        def create(dialog):
            dialog.findChild(QLineEdit).setText("ruanmub")
            fields = dialog.findChildren(NumberBox)
            fields[0].setValue(4)
            fields[1].setValue(32)
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=create):
            self.tab._rule_dialog()
        self.assertEqual(read_rules(""), {BOARD: {"threshold": 4, "quantity": 32, "enabled": True, "kiln": False}})

        def disable(dialog):
            next(c for c in dialog.findChildren(QCheckBox) if c.text() == "启用").setChecked(False)
            return True

        with patch.object(Dialog, "exec", autospec=True, side_effect=disable):
            self.tab._rule_dialog(BOARD)
        self.assertFalse(read_rules("")[BOARD]["enabled"])

        def delete(dialog):
            dialog.choice = "delete"
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=delete):
            self.tab._rule_dialog(BOARD)
        self.assertEqual(read_rules(""), {})

    def test_inventory_category_and_building_filters(self):
        self.assertFalse(hasattr(self.tab, "mode"))
        self.assertEqual(
            [self.tab.item_category.itemText(i) for i in range(self.tab.item_category.count())],
            ["全部分类", "收藏品", "养成材料", "素材", "药剂", "料理"],
        )
        self.assertEqual(self.tab.item_building.count(), 1 + len(TERMINAL_BUILDINGS))
        self.assertEqual(
            [self.tab.item_rarity.itemText(i) for i in range(self.tab.item_rarity.count())],
            ["全部稀有度", "白色", "绿色", "蓝色", "紫色", "金色"],
        )
        self.assertLess(self.tab.item_category.geometry().right(), self.tab.item_building.geometry().left())
        self.assertLess(self.tab.item_building.geometry().right(), self.tab.item_rarity.geometry().left())
        material_idx = self.tab.item_category.findText("素材")
        self.tab.item_category.setCurrentIndex(material_idx)
        materials = set(self.tab.grid.visible_keys())
        self.assertIn(WOOD, materials)
        self.assertIn(BOARD, materials)
        self.assertNotIn(MEATBALLS, materials)
        self.assertNotIn(HIGH, materials)

        dish_idx = self.tab.item_category.findText("料理")
        self.tab.item_category.setCurrentIndex(dish_idx)
        dishes = set(self.tab.grid.visible_keys())
        self.assertIn(MEATBALLS, dishes)
        self.assertIn(HIGH, dishes)
        self.assertNotIn(WOOD, dishes)
        self.assertNotIn(BOARD, dishes)

        self.tab.item_category.setCurrentIndex(0)
        bench_idx = self.tab.item_building.findText("工作台")
        self.tab.item_building.setCurrentIndex(bench_idx)
        bench_items = set(self.tab.grid.visible_keys())
        self.assertIn(BOARD, bench_items)
        self.assertNotIn(WOOD, bench_items)
        self.assertNotIn(MEATBALLS, bench_items)

        self.tab.item_building.setCurrentIndex(0)
        white_idx = self.tab.item_rarity.findData(0)
        self.tab.item_rarity.setCurrentIndex(white_idx)
        white_items = set(self.tab.grid.visible_keys())
        self.assertIn(WOOD, white_items)
        self.assertTrue(all(BACKPACK_ITEMS[output_ids(k)[0]].rarity == 0 for k in white_items))
        gold_idx = self.tab.item_rarity.findData(4)
        self.tab.item_rarity.setCurrentIndex(gold_idx)
        gold_items = set(self.tab.grid.visible_keys())
        self.assertNotIn(WOOD, gold_items)
        self.assertTrue(gold_items and all(BACKPACK_ITEMS[output_ids(k)[0]].rarity == 4 for k in gold_items))

    def test_equipment_tab_filters_and_pinyin(self):
        self.tab.tabs.set_current("equipment")
        self.app.processEvents()
        self.assertTrue(self.tab.refresh.isVisible())
        self.assertFalse(self.tab.item_category.isVisible())
        self.assertFalse(self.tab.item_building.isVisible())
        self.assertFalse(self.tab.item_rarity.isVisible())
        self.assertTrue(self.tab.search.isVisible())
        self.assertTrue(self.tab.equip_group.isVisible())
        self.assertTrue(self.tab.equip_slot.isVisible())
        self.assertTrue(self.tab.equip_rarity.isVisible())
        self.assertLess(self.tab.equip_group.geometry().right(), self.tab.equip_slot.geometry().left())
        self.assertLess(self.tab.equip_slot.geometry().right(), self.tab.equip_rarity.geometry().left())
        self.assertIn("装备", self.tab.search.placeholderText())

        egrid = self.tab.equip_grid
        self.assertEqual(egrid.count(), 132)
        self.assertFalse(item_icon(CLOUD_RING).isNull())

        # Independent filters (no slot -> set reset): select "陷阵勇志", switch slot to "手饰" (5) then "武器" (1)
        all_group_count = self.tab.equip_group.count()
        valor_idx = next(
            i for i in range(self.tab.equip_group.count()) if self.tab.equip_group.itemData(i) == "陷阵勇志"
        )
        self.tab.equip_group.setCurrentIndex(valor_idx)
        hand_idx = next(i for i in range(self.tab.equip_slot.count()) if self.tab.equip_slot.itemData(i) == 5)
        self.tab.equip_slot.setCurrentIndex(hand_idx)
        self.assertEqual(self.tab.equip_group.currentData(), "陷阵勇志")
        visible_hand = set(egrid.visible_keys())
        self.assertIn(CLOUD_RING, visible_hand)
        self.assertTrue(
            all(
                EQUIPMENT_TARGETS_BY_ID[k].slot == 5 and EQUIPMENT_TARGETS_BY_ID[k].group_name == "陷阵勇志"
                for k in visible_hand
            )
        )

        weapon_idx = next(i for i in range(self.tab.equip_slot.count()) if self.tab.equip_slot.itemData(i) == 1)
        self.tab.equip_slot.setCurrentIndex(weapon_idx)
        self.assertEqual(self.tab.equip_group.currentData(), "陷阵勇志")
        self.assertEqual(self.tab.equip_group.count(), all_group_count)
        self.assertEqual(egrid.count(), 0)
        self.tab.equip_group.setCurrentIndex(0)

        # Rarity filter on weapons: Gold (4) vs Blue (2)
        gold_idx = self.tab.equip_rarity.findData(4)
        self.tab.equip_rarity.setCurrentIndex(gold_idx)
        gold_weapons = set(egrid.visible_keys())
        self.assertIn(GOLD_BLADE, gold_weapons)
        self.assertNotIn(SWORD, gold_weapons)
        self.assertTrue(all(EQUIPMENT_TARGETS_BY_ID[k].rarity == 4 for k in gold_weapons))
        blue_idx = self.tab.equip_rarity.findData(2)
        self.tab.equip_rarity.setCurrentIndex(blue_idx)
        blue_weapons = set(egrid.visible_keys())
        self.assertIn(SWORD, blue_weapons)
        self.assertNotIn(GOLD_BLADE, blue_weapons)
        self.tab.equip_rarity.setCurrentIndex(0)

        # Reset slot to All and test pinyin initials for both item name ("yxy" -> 云霞涌) and set name ("wtzxg" -> 无套装效果)
        self.tab.equip_slot.setCurrentIndex(0)
        self.tab.search.setText("yxy")
        found_item = set(egrid.visible_keys())
        self.assertIn(CLOUD_RING, found_item)
        self.tab.search.setText("wtzxg")
        found_group = set(egrid.visible_keys())
        self.assertIn(GOLD_BLADE, found_group)
        self.assertTrue(all(EQUIPMENT_TARGETS_BY_ID[k].group_name == "无套装效果" for k in found_group))

    def test_lazy_startup_and_per_tab_dirty_sync(self):
        fresh = HomeTerminalTab(terminal=self.terminal)
        fresh.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        try:
            self.assertFalse(fresh.grid.has_data)
            self.assertFalse(fresh.equip_grid.has_data)
            self.assertEqual(fresh.details.rowCount(), 0)
            self.assertEqual(fresh.rules.rowCount(), 0)
            fresh.resize(860, 630)
            fresh.show()
            self.app.processEvents()
            self.assertEqual(fresh.grid.count(), len(BACKPACK_ITEMS) + len(FOOD_PRIORITIES))
            self.assertFalse(fresh.equip_grid.has_data)
            fresh.tabs.set_current("equipment")
            self.assertEqual(fresh.equip_grid.count(), 132)
            with patch.object(fresh.grid, "populate") as repopulate:
                fresh.tabs.set_current("inventory")
                repopulate.assert_not_called()
        finally:
            fresh.close()
            fresh.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_virtual_model_updates_in_place_preserving_scroll_and_selection(self):
        grid = self.tab.grid
        sb = grid.verticalScrollBar()
        sb.setValue(480)
        self.app.processEvents()
        self.assertEqual(sb.value(), 480)
        visible_idx = grid.indexAt(QPoint(24, 24))
        self.assertTrue(visible_idx.isValid())
        selected_key = visible_idx.data(KEY)
        grid.setCurrentIndex(visible_idx)
        self.app.processEvents()
        scroll_before = sb.value()
        self.assertGreater(scroll_before, 0)
        resets = []
        changes = []
        grid.model().modelReset.connect(lambda: resets.append(1))
        grid.model().dataChanged.connect(lambda *_: changes.append(1))
        self.terminal.apply_scan(1, {WOOD: 75}, 1)
        self.tab._tick()
        self.assertEqual(resets, [])
        self.assertEqual(len(changes), 1)
        self.assertEqual(sb.value(), scroll_before)
        self.assertEqual(grid.currentIndex().data(KEY), selected_key)
        self.assertIn("75", grid.index_for_key(WOOD).data(Qt.ItemDataRole.ToolTipRole))

    def test_async_icon_store_deduplicates_paths_and_survives_widget_teardown(self):
        self.assertEqual(icon_path(MEATBALLS), icon_path(HIGH))
        self.assertEqual(icon_path(MEATBALLS), icon_path(LOW))
        self.assertIs(item_icon(MEATBALLS), item_icon(HIGH))
        store = icon_store()
        store.clear_cache()
        pm = QPixmap(self.tab.grid.viewport().size())
        self.tab.grid.viewport().render(pm)
        # First cold paint queues async decode without blocking to load all 229 files.
        self.assertLess(len(store._pixmaps), 10)
        import time

        deadline = time.monotonic() + 5.0
        while store.has_pending() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.app.processEvents()
        self.assertIsNotNone(store.pixmap(icon_path(WOOD), 54))

        # Destroying a tab while icons are decoding must not raise or crash.
        store.clear_cache()
        ephemeral = HomeTerminalTab(terminal=self.terminal)
        ephemeral.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        ephemeral.resize(860, 630)
        ephemeral.show()
        self.app.processEvents()
        ephemeral.grid.viewport().render(QPixmap(ephemeral.grid.viewport().size()))
        ephemeral.close()
        ephemeral.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        deadline = time.monotonic() + 5.0
        while store.has_pending() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.app.processEvents()

    def test_rule_dialog_model_combo_filters_and_avoids_full_icon_decode_on_popup(self):
        import time

        store = icon_store()
        store.clear_cache()

        def inspect_dialog(dialog: Dialog) -> bool:
            combo = dialog.findChild(SearchableChoiceBox)
            assert combo is not None
            self.assertTrue(combo.isEditable())
            edit = combo.lineEdit()
            assert edit is not None
            self.assertEqual(combo.count(), len(TERMINAL_RECIPES))
            combo_view = combo.view()
            self.assertIsInstance(combo_view, QListView)
            assert isinstance(combo_view, QListView)
            self.assertTrue(combo_view.uniformItemSizes())
            self.assertTrue(combo.popup_view().uniformItemSizes())
            combo.showPopup()
            self.app.processEvents()
            combo.hidePopup()
            # Only current selection + visible popup rows are queued, never all 424 icons.
            queued_total = len(store._pixmaps) + len(store._in_flight) + len(store._pending)
            self.assertLess(queued_total, 60)
            edit.setText("ruanmub")
            deadline = time.monotonic() + 5.0
            while store.has_pending() and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.app.processEvents()
            self.assertEqual(edit.text(), "ruanmub")
            self.assertEqual(combo.currentData(), BOARD)
            self.assertTrue(dialog.ok_button.isEnabled())
            combo._commit_popup_row(0)
            self.assertEqual(combo.currentData(), BOARD)
            self.assertEqual(combo.count(), len(TERMINAL_RECIPES))
            edit.setText("普通派派粉")
            self.assertEqual(combo.currentData(), 1400601)
            self.assertEqual(combo.currentData(Qt.ItemDataRole.DisplayRole), "普通派派粉  1★")
            self.assertEqual(combo.choice_model.item_at(combo.choice_model.find_key(1400601)).label, "普通派派粉")
            self.assertEqual(combo.choice_model.item_at(combo.choice_model.find_key(1400601)).grade, 1)
            edit.setText("★")
            self.assertEqual(combo.count(), 0)
            edit.setText("zzzz_nonexistent_item")
            self.assertEqual(combo.count(), 0)
            self.assertIsNone(combo.currentData())
            self.assertTrue(combo.isEnabled())
            self.assertFalse(dialog.ok_button.isEnabled())
            edit.setText("")
            self.assertIsNone(combo.currentData())
            self.assertFalse(dialog.ok_button.isEnabled())
            return False

        with patch.object(Dialog, "exec", autospec=True, side_effect=inspect_dialog):
            self.tab._rule_dialog()

    def test_searchable_choice_box_keyboard_focus_highlight_and_geometry(self):
        from PySide6.QtWidgets import QScrollArea, QVBoxLayout, QWidget

        from src.gui.home_item_grid import ChoiceItem

        scroll = QScrollArea()
        scroll.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        container = QWidget()
        layout = QVBoxLayout(container)
        combo = SearchableChoiceBox(searchable=True, chinese=True, placeholder="搜索", empty_text="无匹配")
        rows = [
            ChoiceItem(
                key=f"k{i}",
                label=f"普通星临者素肉丸{i}" if i == 0 else f"优质星临者素肉丸{i}",
                norm_label=f"普通星临者素肉丸{i}" if i == 0 else f"优质星临者素肉丸{i}",
            )
            for i in range(12)
        ]
        combo.set_choices(rows, with_icons=False)
        combo.select_key("k1")
        layout.addWidget(combo)
        spacer = QWidget()
        spacer.setFixedHeight(800)
        layout.addWidget(spacer)
        scroll.setWidget(container)
        scroll.resize(400, 200)
        scroll.show()
        self.app.processEvents()
        self.addCleanup(scroll.close)

        edit = combo.lineEdit()
        assert edit is not None
        # 1. Preserve original committed highlight when still matching a non-empty query.
        edit.setText("星临者素肉丸")
        self.assertEqual(combo.currentData(), "k1")
        self.assertTrue(combo.is_popup_visible())

        # 2. Combo-level KeyPress (Down/Up/Enter/Esc) and FocusOut work via Qt's focus proxy.
        QCoreApplication.sendEvent(
            combo, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.NoModifier)
        )
        self.assertEqual(combo.currentData(), "k2")
        QCoreApplication.sendEvent(
            combo, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.NoModifier)
        )
        self.assertEqual(combo.currentData(), "k1")
        QCoreApplication.sendEvent(
            combo, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        )
        self.assertFalse(combo.is_popup_visible())
        self.assertEqual(combo.currentData(), "k1")
        self.assertEqual(edit.text(), "优质星临者素肉丸1")

        # Typing + Enter on combo commits highlighted item.
        edit.setText("素肉丸3")
        self.assertTrue(combo.is_popup_visible())
        self.assertEqual(combo.currentData(), "k3")
        QCoreApplication.sendEvent(
            combo, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
        )
        self.assertFalse(combo.is_popup_visible())
        self.assertEqual(combo.currentData(), "k3")
        self.assertEqual(edit.text(), "优质星临者素肉丸3")

        # Typing + FocusOut on combo closes popup and commits highlighted match.
        edit.setText("素肉丸4")
        self.assertTrue(combo.is_popup_visible())
        QCoreApplication.sendEvent(combo, QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.TabFocusReason))
        self.assertFalse(combo.is_popup_visible())
        self.assertEqual(combo.currentData(), "k4")
        self.assertEqual(edit.text(), "优质星临者素肉丸4")

        # 3. Scrolling an enclosing QScrollArea hides the open popup.
        combo.showPopup()
        self.assertTrue(combo.is_popup_visible())
        scroll.verticalScrollBar().setValue(40)
        self.assertFalse(combo.is_popup_visible())

        # 4. Constrained screen geometry shrinks popup to the larger side without overlapping anchor.
        fake_screen = SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 800, 600))
        with (
            patch.object(combo, "screen", return_value=fake_screen),
            patch.object(combo, "mapToGlobal", return_value=QPoint(100, 300)),
            patch.object(combo, "height", return_value=32),
            patch.object(combo, "width", return_value=240),
        ):
            self.assertTrue(combo._search_popup.sync_content(combo))
            pop_geo = combo._search_popup.geometry()
            anchor_geo = QRect(100, 300, 240, 32)
            self.assertFalse(pop_geo.intersects(anchor_geo))
            self.assertTrue(QRect(0, 0, 800, 600).contains(pop_geo))


class ForgeCascadeAndLocaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["terminal-test", "-platform", "offscreen"])

    def test_cascading_dropdown_supports_two_three_and_four_levels(self):
        three_cfg: dict[str, object] = {"equip": "equip_50016"}
        three_editor = GroupedDropDownEditor(
            {"equip": "desc"},
            three_cfg,
            "equip",
            EQUIPMENT_OPTION_GROUPS,
            EQUIPMENT_OPTION_LABELS,
        )
        self.addCleanup(three_editor.deleteLater)
        self.assertEqual(three_editor.button.text(), "历战勇士之剑")
        root_menu = three_editor.button.menu()
        assert isinstance(root_menu, QMenu)
        slot_menus = {action.text(): action.menu() for action in root_menu.actions()}
        self.assertEqual(list(slot_menus), ["武器", "上装", "下装", "头饰", "手饰"])
        leaf_actions = []
        for slot_name, slot_menu in slot_menus.items():
            assert isinstance(slot_menu, QMenu)
            group_menus = {action.text(): action.menu() for action in slot_menu.actions()}
            self.assertEqual(list(group_menus), list(EQUIPMENT_OPTION_GROUPS[slot_name]))
            for group_menu in group_menus.values():
                assert isinstance(group_menu, QMenu)
                leaf_actions.extend(group_menu.actions())
        self.assertEqual(len(leaf_actions), 132)
        self.assertEqual([action.data() for action in leaf_actions], list(EQUIPMENT_TARGETS))

        handwear_menu = slot_menus["手饰"]
        assert isinstance(handwear_menu, QMenu)
        valor_menu = next(a.menu() for a in handwear_menu.actions() if a.text() == "陷阵勇志")
        assert isinstance(valor_menu, QMenu)
        cloud_action = next(a for a in valor_menu.actions() if a.text() == "云霞涌")
        cloud_action.trigger()
        self.assertEqual(three_cfg["equip"], "equip_50045")
        self.assertEqual(three_editor.button.text(), "云霞涌")

        two_cfg: dict[str, object] = {"recipe": "azure_thunder_guard_1"}
        two_editor = GroupedDropDownEditor(
            {"recipe": "desc"},
            two_cfg,
            "recipe",
            FORGING_OPTION_GROUPS,
            FORGING_OPTION_LABELS,
        )
        self.addCleanup(two_editor.deleteLater)
        two_menu = two_editor.button.menu()
        assert isinstance(two_menu, QMenu)
        gale_sub = next(a.menu() for a in two_menu.actions() if a.text() == "长风之护")
        assert isinstance(gale_sub, QMenu)
        gale_sub.actions()[0].trigger()
        self.assertEqual(two_cfg["recipe"], "gale_guard_4")
        self.assertEqual(two_editor.button.text(), "长风之护 IV")

        four_cfg: dict[str, object] = {"k": "v1"}
        four_editor = GroupedDropDownEditor(
            None,
            four_cfg,
            "k",
            {"L1": {"L2": {"L3": ["v1", "v2"]}}},
            {"v1": "选项一", "v2": "选项二"},
        )
        self.addCleanup(four_editor.deleteLater)
        four_menu = four_editor.button.menu()
        assert isinstance(four_menu, QMenu)
        l1 = four_menu.actions()[0].menu()
        assert isinstance(l1, QMenu)
        l2 = l1.actions()[0].menu()
        assert isinstance(l2, QMenu)
        l3 = l2.actions()[0].menu()
        assert isinstance(l3, QMenu)
        l3.actions()[1].trigger()
        self.assertEqual(four_cfg["k"], "v2")
        self.assertEqual(four_editor.button.text(), "选项二")

    def test_all_six_locales_translate_terminal_equipment_ui_slots_groups_statuses_and_132_items(self):
        second_level_groups = {group for sub in EQUIPMENT_OPTION_GROUPS.values() for group in sub}
        required_msgids = (
            {
                "道具",
                "装备",
                "全部分类",
                "全部建筑",
                "全部部位",
                "全部套装",
                "全部稀有度",
                "搜索装备、套装、全拼或首字母",
                "搜索装备或套装",
                "共 {count} 件装备",
                "没有匹配的装备",
                "制作时按目标部位自动盘点",
                "上次盘点",
                "未盘点",
                "首选配方",
                "道具制作",
                "装备制作",
                "制作数量",
                "制作次数",
                "材料可锻造 {count} 次，每轮按空位最多排 4 次，实际获得件数以入包为准。",
                "每轮按空位最多排 4 次，实际获得件数以入包为准。",
                "预计回访",
                "优先使用同星食材，必要时精确混星。仅在预览星级符合要求时开工。",
                "全部取消",
                "取消请求",
                "请求",
                "待生产",
                "未确认开工，已停止本次制作。",
                "未注册配方的消耗函数。",
                "配方原料未全部确认消耗。",
                "已入包",
                "取消「{name}」？游戏内已开工的批次会继续生产。",
                "还没有制作请求。请在道具或装备页选择目标。",
                "锻造铺",
                "已完成",
                "制作中",
                "原材料不足",
                "该套装或难度尚未解锁",
                "未找到配方",
                "未找到建筑",
                "队列被占用",
                "锻造定向槽非空，请清空后再试。",
            }
            | set(EQUIPMENT_SLOTS.values())
            | set(EQUIPMENT_RARITIES.values())
            | set(ITEM_RARITIES.values())
            | set(UNSET_EQUIPMENT_GROUPS.values())
            | {name for name, _ in ITEM_BAG_CATEGORIES}
            | {building.display_name for building in TERMINAL_BUILDINGS}
            | second_level_groups
            | set(FORGING_OPTION_LABELS.values())
            | set(EQUIPMENT_OPTION_LABELS.values())
        )
        ensure_mo_compiled()
        all_catalogs = load_catalogs()
        for locale, catalog in all_catalogs.items():
            with self.subTest(locale=locale):
                compiled = read_mo(mo_path_for(locale))
                missing = sorted(msgid for msgid in required_msgids if not catalog.get(msgid))
                self.assertEqual(missing, [], f"Missing or empty translations in {locale}: {missing[:5]}")
                self.assertEqual(catalog, compiled)

        ja_catalog = all_catalogs["ja_JP"]
        self.assertEqual(
            {slot: ja_catalog[slot] for slot in ("武器", "上装", "下装", "头饰", "手饰")},
            {
                "武器": "武器",
                "上装": "トップス",
                "下装": "ボトムス",
                "头饰": "ヘッドアクセサリー",
                "手饰": "腕飾り",
            },
        )
        self.assertEqual(
            {
                name: ja_catalog[name]
                for name in (
                    "长空协奏",
                    "星月齐音",
                    "藏锋破势",
                    "昂扬巡礼",
                    "行旅磨锋",
                    "陷阵勇志",
                    "摧锋",
                    "隙间锐影",
                    "愈伤的慈悲",
                    "复奏之章",
                )
            },
            {
                "长空协奏": "大空の調べ",
                "星月齐音": "星月の和音",
                "藏锋破势": "秘刃の破勢",
                "昂扬巡礼": "反復の楽章",
                "行旅磨锋": "旅路の錬磨",
                "陷阵勇志": "破陣の勇志",
                "摧锋": "鋒砕き",
                "隙间锐影": "隙をつく影",
                "愈伤的慈悲": "慈悲の光",
                "复奏之章": "反復の奏で",
            },
        )
