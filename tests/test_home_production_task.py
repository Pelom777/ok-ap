import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from ok.feature.Box import Box
from ok.feature.FeatureSet import FeatureSet
from ok.ui.qt.tasks import config_form
from ok.ui.qt.tasks.config_editors import SwitchEditor
from ok.ui.qt.tasks.tasks_page import TaskDetail
from ok.util.config import Config
from PySide6.QtWidgets import QApplication, QSpinBox

from src.config import config
from src.data.feature_list import FeatureList
from src.data.home_products import (
    BUILDINGS,
    COOKING_POT,
    COOKING_SHOP,
    FURNACE,
    HOME_PRODUCTS,
    MAX_REQUESTED_QUANTITY,
    MILL,
    QUEUE_KEY,
    RESONANCE,
    SMELTERY,
    SPINNING_WHEEL,
    TANNING_TABLE,
    WEAVERY,
    WORKBENCH,
    WORKSHOP,
    empty_production_row,
)
from src.data.lang import get_lang_accessor
from src.data.page import PageNotFoundError, page_home_building
from src.gui import production_queue_editor
from src.patches import cascade_dropdown_patch
from src.tasks.home_orders.interface import OrderReadError
from src.tasks.home_production.buildings import (
    QUALITY_SWITCH,
    QUANTITY_ROW_Y,
    RECIPE_TAB_FEATURES,
    ProductionBuildingTask,
    ProductionEntry,
    ProductionStatus,
    RecipeNotFoundError,
)
from src.tasks.onetime import home_production_task
from src.tasks.onetime.home_building_task import HomeBuildingTask
from src.tasks.onetime.home_production_task import HomeProductionTask
from tests import test_home_order_task as order_fixtures

ORNAMENT = "spirit_horn_ornament"


class ProductionQueueTests(unittest.TestCase):
    def setUp(self):
        executor = Mock(config=config, locale="zh_CN", pause_start=None, text_fix={}, ocr_po_translation=None)
        executor.method.width, executor.method.height = 1920, 1080
        executor.device_manager.supported_ratio = 16 / 9
        self.task = HomeProductionTask(executor, Mock(tr=str))
        self.task.config = {}
        self.task.lang = get_lang_accessor("zh_CN")
        self.task.tr = lambda message: message
        self.info_updates = Mock()
        self.task.info_set = self.info_updates
        self.worker = self.building(WORKSHOP)

    def building(self, kind):
        worker = ProductionBuildingTask(self.task, kind)
        worker.lang = self.task.lang
        worker.tr = self.task.tr
        return worker

    @property
    def queue_config(self):
        return cast("dict[str, list[dict[str, str | int]]]", self.task.config)

    def test_independent_task_catalog_and_legacy_row(self):
        self.assertIn(["src.tasks.onetime.home_production_task", "HomeProductionTask"], config["onetime_tasks"])
        self.assertIsInstance(self.worker, HomeBuildingTask)
        self.assertEqual(ProductionBuildingTask.__bases__, (HomeBuildingTask,))
        self.assertFalse(self.task.default_config[self.task.repeat_config_key])
        self.assertEqual(self.task.default_config[QUEUE_KEY], [])
        self.assertEqual(len(BUILDINGS), 13)
        self.assertEqual(len(HOME_PRODUCTS), 107)
        self.assertEqual(HOME_PRODUCTS["charcoal"].buildings, (FURNACE, SMELTERY))
        self.assertEqual(HOME_PRODUCTS["void_iron_ingot"].buildings, (SMELTERY,))
        self.assertNotIn("elemental_kiln", BUILDINGS)
        self.assertNotIn("hardwood", HOME_PRODUCTS)
        self.assertEqual(HOME_PRODUCTS["wheat_flour"].buildings, (MILL,))
        self.assertEqual(HOME_PRODUCTS["golden_wheat_bread"].buildings, (COOKING_POT, COOKING_SHOP))
        self.assertIn(COOKING_POT, HOME_PRODUCTS["small_popo_cake"].buildings)
        self.assertNotIn("medium_popo_cake", HOME_PRODUCTS)
        self.assertNotIn("large_popo_cake", HOME_PRODUCTS)
        self.assertNotIn("tomato_baked_eggs", HOME_PRODUCTS)
        self.assertEqual(HOME_PRODUCTS["rolled_omelette"].buildings, (COOKING_SHOP,))
        for key, (_, feature) in BUILDINGS.items():
            worker = self.building(key)
            self.assertEqual(worker.building, key)
            self.assertEqual(worker.building_feature, feature)
        for key in HOME_PRODUCTS:
            self.assertIn(f"home_recipe_{key}", FeatureList.__members__)
        self.queue_config[QUEUE_KEY] = [{"product": ORNAMENT, "maximum": True, "quantity": 3}]
        self.assertEqual(self.task._configured_entries(), [ProductionEntry(WORKSHOP, ORNAMENT, 3)])

    def test_blank_and_incompatible_selections(self):
        rows = self.queue_config[QUEUE_KEY] = [empty_production_row()]
        with self.assertRaisesRegex(OrderReadError, "选择建筑"):
            self.task._configured_entries()
        rows[0].update(building=WORKBENCH, product=ORNAMENT)
        with self.assertRaisesRegex(OrderReadError, "选择产品"):
            self.task._configured_entries()
        rows[0].update(product="softwood_board")
        self.assertEqual(self.task._configured_entries()[0].quantity, 1)
        rows[0].update(quantity=MAX_REQUESTED_QUANTITY)
        self.assertEqual(self.task._configured_entries()[0].quantity, MAX_REQUESTED_QUANTITY)
        rows[0].update(quantity=MAX_REQUESTED_QUANTITY + 1)
        with self.assertRaisesRegex(OrderReadError, "无效"):
            self.task._configured_entries()

    def test_quality_switch_refreshes_without_changing_quantity(self):
        task = self.building(COOKING_POT)
        task.click = Mock()
        task.sleep = Mock()
        task._on_product = Mock(return_value=True)
        task._quantity = Mock(side_effect=AssertionError("Refreshing quality should leave the quantity alone"))
        high = [("优先高品质食材", 0.685, 0.510)]
        low = [("低品質食材を優先", 0.686, 0.510)]
        for target, frames, clicks in (
            ("high", [[low], [low, high]], [call(0.686, 0.510, after_sleep=0.30)]),
            (
                "high",
                [[high], [high, low], [low, high]],
                [call(0.685, 0.510, after_sleep=0.30), call(0.686, 0.510, after_sleep=0.30)],
            ),
            ("low", [[high], [high, low]], [call(0.685, 0.510, after_sleep=0.30)]),
            ("low", [[low]], []),
        ):
            with self.subTest(target=target, initial=frames[0]):
                task.click.reset_mock()
                task.loop = Mock(side_effect=frames)
                task._words = Mock(side_effect=lambda frame, region: frame if region == QUALITY_SWITCH else [])
                task._refresh_quality("golden_wheat_bread", target)
                self.assertEqual(task.click.call_args_list, clicks)

    def test_cooking_checks_red_before_reading_max(self):
        task = self.building(COOKING_SHOP)
        task._make_room = Mock(return_value=(object(), False))
        task._open_product = Mock()
        task._on_product = Mock(return_value=True)
        task._quality_control = lambda frame: (frame, 0.685, 0.510)

        for selections, maximum, failure in (
            ([("high", False)], 3, None),
            ([("high", True), ("low", False), ("high", False)], 3, None),
            ([("high", True), ("low", True)], None, None),
            ([("high", True), ("low", False), ("high", True)], None, "after restoring high quality"),
        ):
            with self.subTest(selections=selections, maximum=maximum):
                entry = ProductionEntry(COOKING_SHOP, "rolled_omelette", 10, scheduled=7)
                steps = Mock()
                red_checks = iter(red for _, red in selections)

                def refresh(_product, priority):
                    steps.switch(priority)
                    return priority

                def has_red(frame):
                    steps.check_red(frame)
                    return next(red_checks)

                task._refresh_quality = Mock(side_effect=refresh)
                task._has_red_ingredient_count = Mock(side_effect=has_red)

                def enqueue(remaining, *, verify, **_kwargs):
                    steps.enqueue(remaining)
                    self.assertTrue(verify("high"))
                    self.assertFalse(verify("low"))
                    assert maximum is not None
                    entry.scheduled += maximum
                    return maximum

                task._enqueue_batch = Mock(side_effect=enqueue)
                if failure:
                    with self.assertRaisesRegex(OrderReadError, failure):
                        task._schedule_in_building(entry)
                else:
                    task._schedule_in_building(entry)
                expected = []
                for priority, _ in selections:
                    expected.extend((call.switch(priority), call.check_red(priority)))
                if maximum is not None:
                    expected.append(call.enqueue(3))
                self.assertEqual(steps.mock_calls, expected)
                self.assertEqual(entry.scheduled, 7 + (maximum or 0))
                self.assertEqual(entry.status is ProductionStatus.OUT_OF_MATERIALS, maximum is None and failure is None)

    def test_next_cooking_batch_refreshes_after_the_previous_batch_is_queued(self):
        task = self.building(COOKING_SHOP)
        task._open_product = Mock()

        for colors, collections, shortage in (
            ([False, False, False], [False, False], False),
            ([False, True, True], [False, False], True),
            ([False, True, False], [False, False], False),
            ([False, True, True, False, False], [False, True, False], False),
        ):
            with self.subTest(colors=colors, collections=collections):
                entry = ProductionEntry(COOKING_SHOP, "rolled_omelette", 5)
                steps = Mock()
                red_checks = iter(colors)
                task._make_room = Mock(side_effect=[(object(), collected) for collected in collections])

                def refresh(_product, priority):
                    steps.switch(priority, entry.scheduled)
                    return priority

                def has_red(frame):
                    steps.check_red(frame, entry.scheduled)
                    return next(red_checks)

                def enqueue(remaining, **_kwargs):
                    actual = min(remaining, 3)
                    entry.scheduled += actual
                    steps.queued(actual)
                    return actual

                task._refresh_quality = Mock(side_effect=refresh)
                task._has_red_ingredient_count = Mock(side_effect=has_red)
                task._enqueue_batch = Mock(side_effect=enqueue)
                task._schedule_in_building(entry)

                expected = [
                    call.switch("high", 0),
                    call.check_red("high", 0),
                    call.queued(3),
                    call.switch("low", 3),
                    call.check_red("low", 3),
                    call.switch("high", 3),
                    call.check_red("high", 3),
                ]
                if len(colors) > 3:
                    expected.extend(
                        (
                            call.switch("low", 3),
                            call.check_red("low", 3),
                            call.switch("high", 3),
                            call.check_red("high", 3),
                        )
                    )
                if not shortage:
                    expected.append(call.queued(2))
                self.assertEqual(steps.mock_calls, expected)
                self.assertEqual(entry.scheduled, 3 if shortage else 5)
                self.assertEqual(entry.status is ProductionStatus.OUT_OF_MATERIALS, shortage)

    def test_station_stops_switching_quality_after_its_last_batch(self):
        task = self.building(COOKING_SHOP)
        entry = ProductionEntry(COOKING_SHOP, "rolled_omelette", task.QUEUE_CAPACITY + 1)
        task._make_room = Mock(return_value=(object(), False))
        task._open_product = Mock()
        task._refresh_quality = Mock()
        task._has_red_ingredient_count = Mock(return_value=False)

        def enqueue(entry):
            entry.scheduled += 1
            return 1

        task._enqueue_in_building = Mock(side_effect=enqueue)
        task._schedule_in_building(entry)

        expected = ["high", "low"] * (task.QUEUE_CAPACITY - 1) + ["high"]
        self.assertEqual(task._refresh_quality.call_args_list, [call(entry.product, mode) for mode in expected])
        self.assertEqual(entry.scheduled, task.QUEUE_CAPACITY)

    def test_ordinary_recipe_with_red_ingredients_skips_max(self):
        task = self.building(WORKSHOP)
        entry = ProductionEntry(WORKSHOP, ORNAMENT, 10)
        frame = object()
        task._make_room = Mock(return_value=(frame, False))
        task._open_product = Mock(return_value=frame)
        task._refresh_quality = Mock()
        task._has_red_ingredient_count = Mock(return_value=True)
        task._enqueue_batch = Mock()

        task._schedule_in_building(entry)
        task._open_product.assert_called_once_with(frame, ORNAMENT)
        task._has_red_ingredient_count.assert_called_once_with(frame)
        task._refresh_quality.assert_not_called()
        task._enqueue_batch.assert_not_called()
        self.assertIs(entry.status, ProductionStatus.OUT_OF_MATERIALS)

    def test_red_ingredients_after_max_use_the_shortage_flow(self):
        for building, product, qualities in (
            (WEAVERY, "cloud_cotton_cloth", []),
            (COOKING_SHOP, "warming_stew", ["high", "low"]),
        ):
            with self.subTest(building=building):
                task = self.building(building)
                frame, low = object(), object()
                entry = ProductionEntry(building, product, 1)
                task._entry = entry
                task._make_room = Mock(return_value=(frame, False))
                task._open_product = Mock(return_value=frame)
                task._refresh_quality = Mock(side_effect=[frame, low])
                task._has_red_ingredient_count = Mock(side_effect=lambda value: value is low)
                task._wait_quantity_preview = Mock(return_value=(frame, 0))
                task.click = Mock()

                task.process_building()

                task.click.assert_called_once_with(0.865, QUANTITY_ROW_Y, after_sleep=0.4)
                self.assertEqual(
                    task._refresh_quality.call_args_list, [call(product, quality) for quality in qualities]
                )
                self.assertEqual(entry.scheduled, 0)
                self.assertIs(entry.status, ProductionStatus.OUT_OF_MATERIALS)

    def test_load_config_keeps_numbers_and_discards_legacy_mode_and_placeholders(self):
        saved = {"product": ORNAMENT, "quantity": 3, "maximum": True}
        partial = {**empty_production_row(), "building": WORKBENCH}
        retired = [
            {"building": WORKBENCH, "product": product, "quantity": 5}
            for product in ("shalulu_ritual_weapon", "shalulu_ritual_bonfire", "world_tree_wedge")
        ]
        retired.append({"building": COOKING_POT, "product": "tomato_baked_eggs", "quantity": 2})
        retired.extend(
            [
                {**empty_production_row(), "building": "elemental_kiln"},
                {"building": "elemental_kiln", "product": "void_iron_ore", "quantity": 9},
                {"product": "hard_stone", "quantity": 4},
            ]
        )
        with TemporaryDirectory() as folder, patch.object(Config, "config_folder", folder):
            path = Path(folder, "HomeProductionTask.json")
            legacy_rows = [
                {**saved, "continuous": True},
                *retired,
                {**empty_production_row(), "continuous": False},
                partial,
            ]
            path.write_text(json.dumps({QUEUE_KEY: legacy_rows}), encoding="utf-8")
            self.task.load_config()
            self.assertEqual(self.queue_config[QUEUE_KEY], [saved, partial])
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                {QUEUE_KEY: [saved, partial], self.task.repeat_config_key: False},
            )

    def test_editor_removal_and_native_reset_clear_saved_queue_and_old_progress(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        with (
            TemporaryDirectory() as folder,
            patch.object(Config, "config_folder", folder),
            patch.object(config_form, "config_editor", config_form.config_editor),
            patch.object(cascade_dropdown_patch, "_PATCH_INSTALLED", False),
        ):
            cascade_dropdown_patch.install_cascade_dropdown_patch()
            self.task.load_config()
            row = {**empty_production_row(), "building": WORKSHOP, "product": ORNAMENT}
            self.queue_config[QUEUE_KEY] = [row]
            self.task._publish_progress([ProductionEntry(WORKSHOP, ORNAMENT, 1, scheduled=1)])
            self.task.info["1. 灵角摆饰"] = "1 / 1"
            detail = TaskDetail()
            detail.show_task(self.task, is_trigger=False)
            self.addCleanup(app.processEvents)
            self.addCleanup(detail.deleteLater)
            assert detail.form is not None
            editor = detail.form.config_widget_by_key[QUEUE_KEY]
            switch = detail.form.config_widget_by_key[self.task.repeat_config_key]
            self.assertIsInstance(switch, SwitchEditor)
            self.assertFalse(switch.switch_button.isChecked())
            switch.switch_button.click()
            self.assertTrue(self.task.config[self.task.repeat_config_key])
            self.assertEqual(editor._entries[0].quantity.value(), 1)
            editor.add_button.click()
            self.assertEqual(len(editor._entries), 2)
            self.assertEqual(self.queue_config[QUEUE_KEY], [row])
            self.assertFalse(editor.add_button.isEnabled())
            editor._entries[1].remove.click()
            self.assertEqual(self.task.info["1. 灵角摆饰"], "1 / 1")

            editor._entries[0].remove.click()
            self.assertEqual(self.queue_config[QUEUE_KEY], [])
            self.assertFalse(self.task.info)
            placeholder = editor._entries[0]
            submenu = {action.text(): action.menu() for action in placeholder.product.menu.actions()}
            workbench, workshop = submenu["工作台"], submenu["工作室"]
            self.assertEqual([workbench.title(), workshop.title()], ["工作台", "工作室"])
            self.assertEqual(len(submenu["磨坊"].actions()), 7)
            self.assertIn(
                (COOKING_POT, "golden_wheat_bread"), [action.data() for action in submenu["烹饪锅"].actions()]
            )
            self.assertIn((COOKING_SHOP, "rolled_omelette"), [action.data() for action in submenu["料理铺"].actions()])
            self.assertEqual(
                {action.data()[1] for action in submenu["熔炉"].actions()},
                {"charcoal", "wind_copper_ingot", "bronze_ingot", "dust_stone_brick"},
            )
            self.assertNotIn((WORKBENCH, ORNAMENT), [action.data() for action in workbench.actions()])
            ornament = next(action for action in workshop.actions() if action.data() == (WORKSHOP, ORNAMENT))
            workshop.menuAction().hover()
            self.assertEqual(self.queue_config[QUEUE_KEY], [])
            changes = []
            editor.value_changed.connect(changes.append)
            ornament.trigger()
            self.assertEqual(changes, [[row]])
            self.assertEqual(placeholder.product.currentText(), "工作室 / 灵角摆饰")
            self.assertTrue(ornament.isChecked())
            self.assertEqual(placeholder.quantity.buttonSymbols(), QSpinBox.ButtonSymbols.NoButtons)
            placeholder.quantity_field.plus_button.click()
            self.assertEqual(self.queue_config[QUEUE_KEY][0]["quantity"], MAX_REQUESTED_QUANTITY)
            placeholder.quantity_field.minus_button.click()
            self.assertEqual(self.queue_config[QUEUE_KEY][0]["quantity"], 1)
            self.task._publish_progress([ProductionEntry(WORKSHOP, ORNAMENT, 1, scheduled=1)])
            self.task.info["1. 灵角摆饰"] = "1 / 1"
            detail.reset_button.click()
            placeholder.quantity.setValue(2)
            path = Path(folder, "HomeProductionTask.json")
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")), {QUEUE_KEY: [], self.task.repeat_config_key: False}
            )
            self.assertFalse(switch.switch_button.isChecked())
            self.assertEqual(self.task.production_progress, ())
            self.assertFalse(self.task.info)
            self.assertEqual(len(editor._entries), 1)
            self.assertEqual(editor._entries[0].product.currentIndex(), -1)

    def test_named_plan_restores_priority_quantity_and_repeat_after_reset(self):
        app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
        with (
            TemporaryDirectory() as folder,
            patch.object(Config, "config_folder", folder),
            patch.object(production_queue_editor, "PRODUCTION_PLANS_FILE", Path(folder, "production_plans.json")),
            patch.object(production_queue_editor, "choose_plan_name", return_value="常用"),
            patch.object(config_form, "config_editor", config_form.config_editor),
            patch.object(cascade_dropdown_patch, "_PATCH_INSTALLED", False),
        ):
            cascade_dropdown_patch.install_cascade_dropdown_patch()
            self.task.load_config()
            self.queue_config[QUEUE_KEY] = [
                {"building": WORKSHOP, "product": ORNAMENT, "quantity": 2},
                {"building": WORKBENCH, "product": "softwood_board", "quantity": 5},
            ]
            detail = TaskDetail()
            detail.show_task(self.task, is_trigger=False)
            self.addCleanup(app.processEvents)
            self.addCleanup(detail.deleteLater)
            assert detail.form is not None
            editor = detail.form.config_widget_by_key[QUEUE_KEY]
            switch = detail.form.config_widget_by_key[self.task.repeat_config_key]
            editor.load_button.click()
            self.assertEqual(editor.message.text(), "尚未保存生产方案。")
            editor._entries[1].more_menu.actions()[0].trigger()
            saved = list(self.queue_config[QUEUE_KEY])
            self.assertEqual(saved[0]["product"], "softwood_board")
            switch.switch_button.click()
            editor.save_button.click()
            saved_plan = {"常用": {"queue": saved, "repeat": True}}
            self.assertEqual(json.loads(editor.plans_file.read_text(encoding="utf-8")), saved_plan)

            editor._entries[0].quantity.setValue(10)
            with patch.object(production_queue_editor, "confirm_overwrite", return_value=False) as confirm:
                editor.save_button.click()
                confirm.assert_called_once_with(editor, "常用")
            self.assertEqual(json.loads(editor.plans_file.read_text(encoding="utf-8")), saved_plan)
            detail.reset_button.click()
            self.assertEqual(self.queue_config[QUEUE_KEY], [])
            self.assertFalse(switch.switch_button.isChecked())
            editor.load_button.click()
            self.assertEqual(self.queue_config[QUEUE_KEY], saved)
            self.assertTrue(switch.switch_button.isChecked())

            legacy_rows = [{**row, "continuous": True} for row in saved]
            legacy_rows.insert(1, {"building": WORKBENCH, "product": "world_tree_wedge", "quantity": 1})
            editor.plans_file.write_text(json.dumps({"常用": {"queue": legacy_rows}}), encoding="utf-8")
            editor.load_button.click()
            self.assertEqual(self.queue_config[QUEUE_KEY], saved)
            self.assertFalse(switch.switch_button.isChecked())
            self.assertEqual(editor._entries[0].quantity.value(), 5)
            self.assertEqual(editor._entries[1].quantity.value(), 2)
            self.task._publish_progress([ProductionEntry(WORKBENCH, "softwood_board", 5, scheduled=5)])
            editor.load_button.click()
            self.assertEqual(self.task.production_progress, ())
            self.assertEqual(editor._entries[0].quantity.value(), 5)

            editor.plans_file.write_text('{"常用":{"queue":[]}}', encoding="utf-8")
            editor.load_button.click()
            self.assertIn("格式有误", editor.message.text())
            self.assertEqual(self.queue_config[QUEUE_KEY], saved)

    def test_recipe_location_uses_the_icon_and_verifies_each_candidate(self):
        task = self.building(COOKING_SHOP)
        frame = object()
        weaker = Box(560, 350, 52, 40, confidence=0.82)
        stronger = Box(688, 350, 52, 40, confidence=0.96)
        task.box_of_screen = Mock()
        task.find_feature = Mock(return_value=[weaker, stronger])
        task._words = Mock(side_effect=AssertionError("Recipe locations must not use OCR"))
        task.click_box = Mock()
        task._wait_view = Mock(side_effect=[OrderReadError("Different recipe"), frame])

        self.assertIs(task._select_visible_recipe(frame, "small_popo_cake", tabbed=True), frame)

        task.box_of_screen.assert_called_once_with(0.245, 0.225, 0.627, 0.861)
        task.find_feature.assert_called_once_with(
            FeatureList.home_recipe_small_popo_cake,
            box=task.box_of_screen.return_value,
            frame=frame,
            threshold=0.70,
            use_gray_scale=True,
        )
        self.assertEqual(task.click_box.call_args_list, [call(stronger, after_sleep=0), call(weaker, after_sleep=0)])

    def test_cooking_searches_the_open_page_before_looking_for_the_all_tab(self):
        task = self.building(COOKING_SHOP)
        product = "wheat_and_thigh_layers"
        initial, all_recipes, selected = np.zeros((1080, 1920, 3), dtype=np.uint8), object(), object()
        tab = Box(688, 165, 32, 34)
        all_click = call(704 / 1920, 182 / 1080, after_sleep=0.45)
        task._on_product = Mock(return_value=False)
        task.find_one = Mock(return_value=tab)
        task._words = Mock(side_effect=AssertionError("Tab locations must not use OCR"))
        task.click = Mock()
        task._next_production_frame = Mock(return_value=all_recipes)
        task._search_recipe_panel = Mock(return_value=selected)
        self.assertIs(task._open_product(initial, product), selected)
        task.find_one.assert_not_called()
        task.click.assert_not_called()
        task._search_recipe_panel.assert_called_once_with(initial, product, tabbed=True, selection_checked=True)

        task._search_recipe_panel.reset_mock()
        task._search_recipe_panel.side_effect = [None, selected]
        self.assertIs(task._open_product(initial, product), selected)
        self.assertEqual(task.find_one.call_args.args, (RECIPE_TAB_FEATURES["all_recipes"],))
        self.assertEqual(task.click.call_args_list, [all_click])
        self.assertEqual(
            task._search_recipe_panel.call_args_list,
            [call(initial, product, tabbed=True, selection_checked=True), call(all_recipes, product, tabbed=True)],
        )

        task.click.reset_mock()
        task.find_one.return_value = None
        task._search_recipe_panel.side_effect = [None]
        with self.assertRaisesRegex(RecipeNotFoundError, "all_recipes"):
            task._open_product(initial, product)
        task.click.assert_not_called()

    def test_recipe_search_scrolls_by_visible_rows_and_checks_the_bottom_page(self):
        first = np.full((64, 96, 3), 40, dtype=np.uint8)
        middle = first.copy()
        middle[13:28, 28:52] = 170
        last = first.copy()
        last[30:52, 26:43] = 200
        initial = object()
        for building, product, tabbed, page_scroll in (
            (COOKING_SHOP, "small_popo_cake", True, -18),
            (MILL, "salt", False, -16),
            (RESONANCE, "unopened_special_memory", True, -16),
            (SMELTERY, "charcoal", False, -21),
        ):
            with self.subTest(building=building):
                task = self.building(building)
                task._on_product = Mock(return_value=False)
                task._select_visible_recipe = Mock(return_value=None)
                task._next_production_frame = Mock(
                    side_effect=[last, middle, first, first.copy(), first, last, last.copy()]
                )
                task.scroll_relative = Mock()

                self.assertIsNone(task._search_recipe_panel(initial, product, tabbed=tabbed))
                up = call(0.46, 0.49, 90, after_sleep=0.35)
                down = call(0.46, 0.49, page_scroll, after_sleep=0.30)
                self.assertEqual(task.scroll_relative.call_args_list, [up, up, up, down, down])
                self.assertEqual(task._select_visible_recipe.call_count, 3)
                self.assertIs(task._select_visible_recipe.call_args.args[0], last)

    def test_resonance_searches_the_open_all_page_without_switching_tabs(self):
        task = self.building(RESONANCE)
        product = "precious_starbond_card"
        initial, selected = object(), object()
        task._on_product = Mock(return_value=False)
        task._words = Mock()
        task.click = Mock()
        task._search_recipe_panel = Mock(return_value=selected)
        self.assertIs(task._open_product(initial, product), selected)
        task._search_recipe_panel.assert_called_once_with(initial, product, tabbed=True, selection_checked=True)

        task._search_recipe_panel.reset_mock()
        task._search_recipe_panel.return_value = None
        with self.assertRaisesRegex(RecipeNotFoundError, "Recipe details"):
            task._open_product(initial, product)
        task._search_recipe_panel.assert_called_once_with(initial, product, tabbed=True, selection_checked=True)
        task._words.assert_not_called()
        task.click.assert_not_called()

    def test_cooking_quantity_retries_with_more_margin_when_ocr_misses_the_digit(self):
        self.worker._text = Mock(side_effect=["", "1"])
        self.assertEqual(self.worker._quantity(None), 1)
        self.assertEqual(
            self.worker._text.call_args_list,
            [call(None, (0.730, 0.747, 0.797, 0.789)), call(None, (0.730, 0.735, 0.798, 0.789))],
        )

    def test_busy_building_icons_are_matched_once_per_visible_cell(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        for kind, feature in (
            (COOKING_POT, FeatureList.home_building_pot),
            (COOKING_SHOP, FeatureList.home_building_kitchen),
        ):
            with self.subTest(building=kind):
                task = self.building(kind)
                first = Box(270, 259, 54, 53)
                second = Box(270, 592, 54, 53)
                area = Box(154, 216, 1382, 626)
                task.box_of_screen = Mock(return_value=area)
                task.loop = Mock(return_value=[frame, frame])
                task.find_feature = Mock(side_effect=[[first, second], [first, second]])
                task._words = Mock(side_effect=AssertionError("A visible icon needs no building name"))
                self.assertEqual(task._find_row_buildings(), {(0, 0): first, (1, 0): second})
                task.find_feature.assert_called_with(feature, box=area, frame=frame, threshold=0.8)

    def test_unchanged_queue_cannot_confirm_a_new_batch(self):
        task = self.building(WORKSHOP)
        task._open_product = Mock()
        task._has_red_ingredient_count = Mock(return_value=False)
        task._make_room = Mock(return_value=(object(), False))
        task._require_building = Mock()
        task._count_idle_slots = Mock(return_value=3)
        task._new_slot_quantity = Mock(return_value=2)
        task.loop = Mock(return_value=[object(), object()])
        task.sleep = Mock()

        def enqueue(amount, *, queue_ready, before_start, after_start, **kwargs):
            self.assertEqual(amount, 2)
            self.assertTrue(queue_ready(None))
            before_start(amount)
            after_start(amount)

        task._enqueue_batch = Mock(side_effect=enqueue)
        entry = ProductionEntry(WORKSHOP, ORNAMENT, 2)
        task._schedule_in_building(entry)
        self.assertIs(entry.status, ProductionStatus.UNCONFIRMED)
        self.assertFalse(entry.needs_batch)
        self.assertEqual(entry.scheduled, 0)
        task._enqueue_batch.assert_called_once()
        task._new_slot_quantity.assert_not_called()

    def test_new_batch_reads_only_the_newly_occupied_slot(self):
        task = self.building(MILL)
        entry = ProductionEntry(MILL, "tomato_sauce", 1)
        preview, unchanged, transitioning, stable = (object() for _ in range(4))
        task._require_building = Mock()
        task._count_idle_slots = Mock(side_effect=[3, 3, 2, 2])
        task._new_slot_quantity = Mock(return_value=1)
        task.loop = Mock(return_value=[unchanged, transitioning, stable])
        task.sleep = Mock()

        def enqueue(amount, *, queue_ready, before_start, after_start, **kwargs):
            self.assertTrue(queue_ready(preview))
            before_start(amount)
            after_start(amount)
            return amount

        task._enqueue_batch = Mock(side_effect=enqueue)
        self.assertTrue(task._enqueue_in_building(entry))
        self.assertEqual(entry.scheduled, 1)
        task._new_slot_quantity.assert_called_once_with(stable, 1)

    def test_waits_for_a_preexisting_batch_to_finish_when_the_queue_is_full(self):
        task = self.building(WORKSHOP)
        frame = object()
        task._wait_queue = Mock(return_value=(frame, 0))
        task.wait_click_feature = Mock(return_value=False)
        task.box_of_screen = Mock()
        self.assertEqual(task._make_room(), (None, False))
        task._wait_queue.assert_called_once_with("production queue slots")
        task.wait_click_feature.assert_called_once_with(
            FeatureList.home_hatch_collect,
            box=task.box_of_screen.return_value,
            time_out=2,
            raise_if_not_found=False,
            after_sleep=0,
        )

    def test_one_click_confirms_multiple_finished_batches_collected_at_the_cooking_shop(self):
        task = self.building(COOKING_SHOP)
        frames = [object() for _ in range(5)]
        task.loop = Mock(side_effect=[frames[:2], frames[2:]])
        task._require_building = Mock()
        task._count_idle_slots = Mock(side_effect=[0, 0, 0, 2, 2])
        task.wait_click_feature = Mock(return_value=True)
        task.box_of_screen = Mock()
        task.sleep = Mock()
        task._new_slot_quantity = Mock()

        self.assertEqual(task._make_room(), (frames[-1], True))
        task.wait_click_feature.assert_called_once_with(
            FeatureList.home_hatch_collect,
            box=task.box_of_screen.return_value,
            time_out=2,
            raise_if_not_found=False,
            after_sleep=0,
        )
        task._new_slot_quantity.assert_not_called()

    def test_worker_tries_both_visible_buildings_when_the_first_is_busy(self):
        task = self.building(WORKBENCH)
        entry = ProductionEntry(WORKBENCH, "softwood_board", 2)
        first, next_tile, refreshed = (object() for _ in range(3))
        task._next_production_frame = Mock()
        task._on_building = Mock(return_value=False)
        task._return_to_building_list = Mock()
        task._scroll_building_list = Mock(return_value=True)
        task._find_row_buildings = Mock(side_effect=[{(1, 0): first, (0, 0): next_tile}, {(0, 0): refreshed}])
        task.wait_building_open = Mock()
        task.click_box = Mock()

        outcomes = iter((ProductionStatus.BUSY, None))

        def schedule():
            entry.status = next(outcomes)
            if entry.status is None:
                entry.scheduled = entry.quantity

        task.process_building = Mock(side_effect=schedule)
        task.produce(entry)
        self.assertFalse(entry.needs_batch)
        self.assertEqual(task.click_box.call_args_list, [call(first), call(refreshed)])
        self.assertEqual(task.wait_building_open.call_count, 2)
        self.assertEqual(task._find_row_buildings.call_count, 2)
        task._scroll_building_list.assert_not_called()
        self.assertIsNone(task._entry)

    def test_scan_falls_back_to_the_top_only_after_checking_the_current_page(self):
        task = self.worker
        entry = ProductionEntry(WORKSHOP, ORNAMENT, 1)
        task._next_production_frame = Mock()
        task._on_building = Mock(return_value=False)
        task._return_to_building_list = Mock()
        task.wait_building_open = Mock()
        target = object()
        calls = Mock()
        calls.tiles.side_effect = [{}, {}, {(1, 0): target}]
        calls.scroll.side_effect = [False, True, False]
        task._find_row_buildings = calls.tiles
        task._scroll_building_list = calls.scroll
        task.click_box = calls.open
        task.process_building = Mock(side_effect=lambda: setattr(entry, "scheduled", entry.quantity))

        task.produce(entry)
        self.assertFalse(entry.needs_batch)
        self.assertEqual(
            calls.mock_calls,
            [
                call.tiles(),
                call.scroll(down=False),
                call.scroll(down=False),
                call.tiles(),
                call.scroll(down=True),
                call.tiles(),
                call.open(target),
            ],
        )

    def test_scan_moves_down_without_rechecking_the_current_top_page(self):
        self.worker._find_row_buildings = Mock(side_effect=[{}, {}])
        self.worker._scroll_building_list = Mock(side_effect=[True, False, True])

        self.assertEqual(list(self.worker._building_scan_pages()), [{}, {}])
        self.assertEqual(
            self.worker._scroll_building_list.call_args_list, [call(down=False), call(down=True), call(down=True)]
        )

    def test_repeat_retries_missing_recipes_after_other_products_in_original_order(self):
        task = self.task
        first = ProductionEntry(COOKING_SHOP, "wheat_and_thigh_layers", 1)
        second = ProductionEntry(WORKSHOP, ORNAMENT, 1)
        task.config[task.repeat_config_key] = True
        task._configured_entries = Mock(return_value=[first, second])
        task.loop = Mock(return_value=[None, None, None])
        task.sleep = Mock()
        events = []

        def produce(entry):
            events.append(entry.product)
            if events == [first.product]:
                entry.status = ProductionStatus.RECIPE_NOT_FOUND
            else:
                entry.scheduled += 1
                entry.status = None

        cooking_shop = Mock(produce=produce)
        workshop = Mock(produce=produce)
        with patch.object(
            home_production_task, "ProductionBuildingTask", side_effect=[cooking_shop, workshop]
        ) as worker_class:
            task.run()

        self.assertEqual(worker_class.call_args_list, [call(task, COOKING_SHOP), call(task, WORKSHOP)])
        self.assertEqual(events, [first.product, second.product, first.product])
        task.sleep.assert_called_once_with(8)

    def test_disabled_repeat_checks_each_product_once_even_if_queues_are_busy(self):
        task = self.task
        first = ProductionEntry(COOKING_SHOP, "wheat_and_thigh_layers", 1)
        second = ProductionEntry(COOKING_SHOP, "warming_stew", 1)
        task._configured_entries = Mock(return_value=[first, second])
        task.loop = Mock(return_value=[None, None, None])
        task.sleep = Mock()
        worker = Mock()
        worker.produce.side_effect = lambda entry: setattr(entry, "status", ProductionStatus.BUSY)
        with patch.object(home_production_task, "ProductionBuildingTask", return_value=worker) as worker_class:
            task.run()
        worker_class.assert_called_once_with(task, COOKING_SHOP)
        self.assertEqual(worker.produce.call_args_list, [call(first), call(second)])
        task.sleep.assert_not_called()

    def test_queue_read_failure_requests_a_retry_without_remembering_the_building(self):
        task = self.building(COOKING_SHOP)
        entry = ProductionEntry(COOKING_SHOP, "warming_stew", 2)
        task._entry = entry
        task._make_room = Mock(side_effect=OrderReadError("queue not available"))
        self.assertIsNone(task.process_building())
        self.assertIs(entry.status, ProductionStatus.READ_FAILED)
        self.assertTrue(entry.needs_batch)

    def test_workbench_and_workshop_only_search_the_products_tab(self):
        initial, tab_frame = np.zeros((1080, 1920, 3), dtype=np.uint8), object()
        for building, product, tab in (
            (WORKBENCH, "soft_fleece_scarf", "merchandise"),
            (WORKBENCH, "large_seeking_totem", "adventure"),
            (WORKSHOP, ORNAMENT, "merchandise"),
            (WORKSHOP, "fengrang_compass", "adventure"),
        ):
            with self.subTest(building=building, product=product):
                task = self.building(building)
                entry = ProductionEntry(building, product, 2)
                task._entry = entry
                task._make_room = Mock(return_value=(initial, False))
                task._on_product = Mock(return_value=False)
                task._search_recipe_panel = Mock(return_value=None)
                task._next_production_frame = Mock(return_value=tab_frame)
                task.find_one = Mock(return_value=Box(898, 165, 36, 34))
                task._words = Mock(side_effect=AssertionError("Tab locations must not use OCR"))
                task.click = Mock()
                task.process_building()
                task.click.assert_called_once_with(916 / 1920, 182 / 1080, after_sleep=0.45)
                self.assertEqual(task.find_one.call_args.args, (RECIPE_TAB_FEATURES[tab],))
                task._search_recipe_panel.assert_called_once_with(tab_frame, product, tabbed=True)
                self.assertIs(entry.status, ProductionStatus.RECIPE_NOT_FOUND)
                self.assertTrue(entry.needs_batch)

                task.find_one.return_value = None
                task.click.reset_mock()
                task._search_recipe_panel.reset_mock()
                entry.status = None
                task.process_building()
                task.click.assert_not_called()
                task._search_recipe_panel.assert_not_called()
                self.assertIs(entry.status, ProductionStatus.RECIPE_NOT_FOUND)
                self.assertTrue(entry.needs_batch)

    def test_progress_counts_confirmed_quantities_and_stops_at_the_scheduled_goal(self):
        task = self.task
        self.queue_config[QUEUE_KEY] = [{"building": WORKSHOP, "product": ORNAMENT, "quantity": 2}]
        task.config[task.repeat_config_key] = True
        task.sleep = Mock()
        task.loop = Mock(return_value=[None, None, None])

        for batch_size, partial_updates in ((1, ["1 / 2 · 已排产"]), (2, [])):
            with self.subTest(batch_size=batch_size):

                def produce(entry):
                    self.assertTrue(entry.needs_batch)
                    entry.scheduled += batch_size

                self.info_updates.reset_mock()
                task.sleep.reset_mock()
                with patch.object(home_production_task, "ProductionBuildingTask", return_value=Mock(produce=produce)):
                    task.run()
                self.assertEqual(task.sleep.call_count, len(partial_updates))
                self.assertEqual(
                    [event.args[1] for event in self.info_updates.call_args_list],
                    ["0 / 2 · 待生产", *partial_updates, "2 / 2 · ✓ 已排产"],
                )

    def test_large_target_uses_a_numeric_goal_and_stops_scheduling_at_it(self):
        entry = ProductionEntry(WORKSHOP, ORNAMENT, MAX_REQUESTED_QUANTITY, scheduled=12)
        self.task._publish_progress([entry])
        self.assertEqual(self.task.production_progress[0][1:3], (f"12 / {MAX_REQUESTED_QUANTITY}", "已排产"))
        self.assertTrue(entry.needs_batch)
        entry.scheduled = MAX_REQUESTED_QUANTITY
        self.assertFalse(entry.needs_batch)

    def test_matching_open_building_can_be_reused_without_scanning(self):
        task = self.building(WORKSHOP)
        entry = ProductionEntry(WORKSHOP, ORNAMENT, 1)
        task.next_frame = Mock(return_value=object())
        task._on_building = Mock(return_value=True)
        task.process_building = Mock(side_effect=lambda: setattr(entry, "scheduled", entry.quantity))
        task._return_to_building_list = Mock()
        task._scroll_building_list = Mock()
        task.produce(entry)
        self.assertFalse(entry.needs_batch)
        task.process_building.assert_called_once_with()
        task._return_to_building_list.assert_not_called()
        task._scroll_building_list.assert_not_called()

    def test_opening_management_failure_does_not_scroll_or_click(self):
        task = self.building(WORKSHOP)
        task.next_frame = Mock(return_value=object())
        task._on_building = Mock(return_value=False)
        task._ui_page_appear_in_frame = Mock(return_value=False)
        task._production_queue_visible = Mock(return_value=False)
        task._matches_building_detail = Mock(return_value=False)
        task._scroll_building_list = Mock()
        task.click_box = Mock()
        for ui_ensure in (Mock(return_value=False), Mock(side_effect=PageNotFoundError("Unknown page"))):
            task.ui_ensure = ui_ensure
            entry = ProductionEntry(WORKSHOP, ORNAMENT, 1)
            task.produce(entry)
            self.assertIs(entry.status, ProductionStatus.READ_FAILED)
            self.assertTrue(entry.needs_batch)
        task._scroll_building_list.assert_not_called()
        task.click_box.assert_not_called()

    def test_missing_screenshot_is_a_production_read_error(self):
        task = self.worker
        task.next_frame = Mock(return_value=None)
        scroll = Mock()
        with self.assertRaisesRegex(OrderReadError, "Screenshot timed out"):
            next(task._scroll_views((0, 0, 1, 1), scroll, 1))
        scroll.assert_not_called()

    def test_max_batches_respect_the_remaining_target_and_never_open_materials(self):
        task = self.worker
        frame = object()
        for remaining, previews, expected, extra_clicks, keys in (
            (700, [(frame, 500)], 500, [], []),
            (
                3,
                [(frame, 26), (frame, 3)],
                3,
                [call(0.765, QUANTITY_ROW_Y)],
                [call("3"), call("enter", after_sleep=0.4)],
            ),
            (10, [(frame, 1)], 1, [], []),
            (3, [(frame, 0)], 0, [], []),
            (
                3,
                [(frame, 26), (frame, 0)],
                0,
                [call(0.765, QUANTITY_ROW_Y)],
                [call("3"), call("enter", after_sleep=0.4)],
            ),
        ):
            with self.subTest(remaining=remaining, previews=previews):
                task._wait_quantity_preview = Mock(side_effect=previews)
                task._detail = Mock(side_effect=AssertionError("Material details must stay closed"))
                task.next_frame = Mock(return_value=frame)
                task.click = Mock()
                task.send_key = Mock()
                before, after = Mock(), Mock()
                actual = task._enqueue_batch(
                    remaining,
                    verify=Mock(return_value=True),
                    queue_ready=Mock(return_value=True),
                    before_start=before,
                    after_start=after,
                )
                self.assertEqual(actual, expected)
                clicks = [call(0.865, QUANTITY_ROW_Y, after_sleep=0.4), *extra_clicks]
                if expected:
                    clicks.append(call(0.820, 0.839))
                    before.assert_called_once_with(expected)
                    after.assert_called_once_with(expected)
                else:
                    before.assert_not_called()
                    after.assert_not_called()
                self.assertEqual(task.click.call_args_list, clicks)
                self.assertEqual(task.send_key.call_args_list, keys)
                task._detail.assert_not_called()

    def test_batch_rechecks_transient_queue_reads_before_clicking_start(self):
        task = self.worker
        preview, retry = object(), object()
        task.loop = Mock(return_value=[retry])
        task.sleep = Mock()
        task.click = Mock()
        task._wait_quantity_preview = Mock(return_value=(preview, 3))
        task._quantity = Mock(return_value=3)
        task._has_red_ingredient_count = Mock(return_value=False)
        queue_ready = Mock(side_effect=[OrderReadError("Could not read an occupied queue slot"), True])
        before, after = Mock(), Mock()

        result = task._enqueue_batch(
            3,
            verify=lambda frame: frame is retry,
            before_start=before,
            queue_ready=queue_ready,
            after_start=after,
        )

        self.assertEqual(result, 3)
        task.loop.assert_called_once()
        self.assertEqual(queue_ready.call_args_list, [call(preview), call(retry)])
        self.assertEqual(task.click.call_args_list, [call(0.865, QUANTITY_ROW_Y, after_sleep=0.4), call(0.820, 0.839)])
        before.assert_called_once_with(3)
        after.assert_called_once_with(3)

    def test_queue_retry_cannot_start_a_batch_when_the_preview_quantity_changes(self):
        task = self.worker
        preview, retry = object(), object()
        task.loop = Mock(return_value=[retry])
        task.sleep = Mock()
        task.click = Mock()
        task._wait_quantity_preview = Mock(return_value=(preview, 3))
        task._quantity = Mock(return_value=2)
        task._has_red_ingredient_count = Mock(return_value=False)
        queue_ready = Mock(side_effect=OrderReadError("Could not read an occupied queue slot"))
        before, after = Mock(), Mock()

        with self.assertRaisesRegex(OrderReadError, "same production quantity"):
            task._enqueue_batch(
                3,
                verify=lambda _frame: True,
                before_start=before,
                queue_ready=queue_ready,
                after_start=after,
            )

        queue_ready.assert_called_once_with(preview)
        task.click.assert_called_once_with(0.865, QUANTITY_ROW_Y, after_sleep=0.4)
        before.assert_not_called()
        after.assert_not_called()

    def test_quantity_preview_waits_for_quantity_and_red_counts_to_settle(self):
        task = self.worker
        frames = [(9, False), (3, True), (3, False), (3, False)]
        task.loop = Mock(return_value=frames)
        task.sleep = Mock()
        task._quantity = lambda frame: frame[0]
        task._has_red_ingredient_count = lambda frame: frame[1]
        self.assertEqual(task._wait_quantity_preview(lambda _frame: True, limit=3), (frames[-1], 3))

    def test_red_counts_confirm_shortage_without_reading_or_changing_quantity(self):
        task = self.worker
        frame = object()
        task.loop = Mock(return_value=[frame, frame])
        task.sleep = Mock()
        task._has_red_ingredient_count = Mock(return_value=True)
        task._quantity = Mock(side_effect=AssertionError("Red counts are sufficient evidence of a shortage"))
        self.assertEqual(task._wait_quantity_preview(lambda _frame: True), (frame, 0))
        task._quantity.assert_not_called()

    def test_red_ingredient_count_is_detected_in_the_actual_cooking_panel(self):
        frame = order_fixtures.fixture_frame("ingredient_shortage.png", 1225, 335)
        for size in ((1920, 1080), (1280, 720)):
            with self.subTest(size=size):
                self.assertTrue(self.worker._has_red_ingredient_count(cv2.resize(frame, size)))
        # The tomatoes themselves are red as well. Their artwork must not trigger a shortage.
        frame[492:522, 1280:1420] = 0
        self.assertFalse(self.worker._has_red_ingredient_count(frame))

    def test_new_slot_reads_quantity_with_slash_recovery(self):
        task = self.worker
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        for reads, completed, expected in (
            (["0/28"], False, 28),
            (["019", "0/9"], False, 9),
            (["92192", "92192"], True, 92),
            (["92192", "92192"], False, None),
        ):
            with self.subTest(reads=reads, completed=completed):
                task._text = Mock(side_effect=reads)
                task.find_one = Mock(return_value=object() if completed else None)
                task.box_of_screen = Mock()
                self.assertEqual(task._new_slot_quantity(frame, 2), expected)
                self.assertEqual(task._text.call_args_list[0].args[0].shape, frame.shape)
                if len(reads) == 2:
                    self.assertNotEqual(task._text.call_args_list[-1].args[0].shape, frame.shape)


class ProductionScreenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        order_fixtures.JapaneseOrderScreenTests.setUpClass()

    def setUp(self):
        current = order_fixtures.JapaneseOrderScreenTests()
        current.setUp()
        # ty: ignore[invalid-argument-type]  ok-script 3.0.23 运行时接收拆分模板配置。
        current.task.executor.feature_set = FeatureSet(debug=False, coco_json=None, **config["template_matching"])
        self.scheduler = HomeProductionTask(current.task.executor, Mock())
        self.scheduler.lang = get_lang_accessor("zh_CN")

    def building(self, kind):
        worker = ProductionBuildingTask(self.scheduler, kind)
        worker.lang = self.scheduler.lang
        return worker

    def test_templates_find_building_cells(self):
        for kind, filename, cell in (
            (WORKSHOP, "home_buildings_idle.png", (0, 2)),
            (FURNACE, "screenshot_20261127_221128.png", (1, 1)),
            (TANNING_TABLE, "screenshot_20261213_010652.png", (0, 0)),
            (SPINNING_WHEEL, "screenshot_20261213_010652.png", (0, 3)),
        ):
            with self.subTest(kind=kind):
                task = self.building(kind)
                frame = cv2.imread(f"ok_templates/{filename}")
                task.loop = Mock(return_value=[frame])
                self.assertIn(cell, task._find_row_buildings())

    def test_free_slot_template_matches_all_four_furnace_slots(self):
        task = self.building(FURNACE)
        frame = order_fixtures.fixture_frame("ja_furnace.jpg", 60, 149)
        self.assertEqual(task._count_idle_slots(frame), task.QUEUE_CAPACITY)

    def test_returns_from_another_building_before_the_start_button_appears(self):
        task = self.building(WORKSHOP)
        frame = order_fixtures.fixture_frame("ja_furnace.jpg", 60, 149)
        # The title and icon can appear before the dark start button is drawn.
        frame[900:930, 1300:1600] = 230
        task._next_production_frame = Mock(return_value=frame)
        task.send_key = Mock()
        task.ui_ensure = Mock(return_value=True)

        self.assertTrue(self.building(FURNACE)._on_building(frame))
        self.assertFalse(task._on_building(frame))
        task._return_to_building_list()
        task.send_key.assert_called_once_with("esc", after_sleep=0.6)
        task.ui_ensure.assert_called_once_with(page_home_building)

        task._next_production_frame.return_value = cv2.imread("ok_templates/home_buildings_idle.png")
        task.send_key.reset_mock()
        task.ui_ensure.reset_mock()
        task._return_to_building_list()
        task.send_key.assert_not_called()
        task.ui_ensure.assert_not_called()

    def test_returns_from_detail_with_only_the_shared_queue_template(self):
        task = self.building(WORKSHOP)
        frame = order_fixtures.fixture_frame("ja_furnace.jpg", 60, 149)
        task._next_production_frame = Mock(return_value=frame)
        task._matches_building_detail = Mock(return_value=False)
        task.send_key = Mock()
        task.ui_ensure = Mock(return_value=True)

        self.assertTrue(task._production_queue_visible(frame))
        task._return_to_building_list()

        task.send_key.assert_called_once_with("esc", after_sleep=0.6)
        task.ui_ensure.assert_called_once_with(page_home_building)

    def test_furnace_recipes_use_the_first_card_row_without_a_tab(self):
        task = self.building(FURNACE)
        task.lang = get_lang_accessor("ja_JP")
        frame = order_fixtures.fixture_frame("ja_furnace.jpg", 60, 149)
        task.ocr = Mock(side_effect=AssertionError("Recipe verification must not use OCR"))
        task.click_box = Mock()
        task.scroll_relative = Mock()
        task._wait_view = Mock(return_value=frame)

        self.assertTrue(task._on_building(frame))
        self.assertFalse(self.building(WORKSHOP)._on_building(frame))
        self.assertTrue(task._on_product(frame, "wind_copper_ingot"))
        self.assertFalse(task._on_product(frame, "dust_stone_brick"))
        task._on_product = Mock(wraps=task._on_product)
        self.assertIs(task._open_product(frame, "charcoal"), frame)
        task._on_product.assert_called_once_with(frame, "charcoal")
        task.click_box.assert_called_once()
        card = task.click_box.call_args.args[0]
        self.assertLess(card.center()[1] / 1080, 0.242)
        task.scroll_relative.assert_not_called()
