"""Project regression checks for game input and frame polling."""

import ast
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import win32con
from ok import Box

from src.core.base_game_task import BaseGameTask
from src.interaction.game_interaction import GameInteraction
from src.interaction.key import move_keys

GAME_INPUTS = {
    "click",
    "click_box",
    "click_at",
    "click_at_box",
    "click_relative",
    "click_with_alt",
    "middle_click",
    "back",
    "send_key",
    "send_key_down",
    "press_key",
    "scroll",
    "scroll_relative",
    "swipe",
    "smooth_drag",
    "long_press_drag",
}


def _method(statement):
    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
        return getattr(statement.value.func, "attr", None)
    return None


def _screen_loop(node):
    return (
        isinstance(node, ast.For)
        and isinstance(node.iter, ast.Call)
        and getattr(node.iter.func, "attr", None) == "loop"
    )


def _single_input_exits(tree):
    """Catch the former example of breaking as soon as a click is dispatched."""
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Expr) or _method(node) not in GAME_INPUTS:
            continue
        block = parents[node]
        for field in ("body", "orelse"):
            statements = getattr(block, field, None)
            if not isinstance(statements, list) or node not in statements:
                continue
            after = statements[statements.index(node) + 1 :]
            following = next((line for line in after if _method(line) != "sleep"), None)
            if _screen_loop(following):
                yield node.lineno
            if isinstance(following, (ast.Break, ast.Return)):
                parent = block
                while parent in parents and not isinstance(parent, (ast.For, ast.While, ast.FunctionDef)):
                    parent = parents[parent]
                if _screen_loop(parent):
                    yield node.lineno


class ScreenLoopTests(unittest.TestCase):
    def test_no_legacy_game_waits_or_action_callbacks(self):
        forbidden = {
            "wait_until",
            "wait_feature",
            "wait_click",
            "wait_click_feature",
            "wait_click_ocr",
            "wait_ocr",
            "wait_button",
            "wait_ui_stable",
            "_invoke_action",
            "wait_action_result",
            "wait_expectation",
            "wait_view",
            "wait_queue",
            "wait_for_feature",
            "wait_for_ocr",
        }
        bad = []
        root = Path(__file__).resolve().parents[1]
        for path in (*root.joinpath("src").rglob("*.py"), *root.joinpath("cloud").rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for lineno in _single_input_exits(tree):
                bad.append(f"{path.relative_to(root)}:{lineno} single input before exit or polling")
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    name = node.name
                elif isinstance(node, ast.Attribute):
                    name = node.attr
                elif isinstance(node, ast.Name):
                    name = node.id
                else:
                    continue
                if name in forbidden:
                    bad.append(f"{path.relative_to(root)}:{node.lineno} {name}")
        self.assertEqual(bad, [], "Game transitions must use fresh screenshots in task.loop")

    def test_detects_blind_exits_and_separate_post_input_polls(self):
        for source in (
            "for frame in self.loop():\n if target(frame):\n  self.click(hit)\n  break",
            "self.send_key('f')\nself.sleep(1)\nfor frame in self.loop():\n pass",
        ):
            self.assertEqual(len(list(_single_input_exits(ast.parse(source)))), 1)

    def test_framework_keeps_negative_receipts_for_clicks_and_keys(self):
        task = object.__new__(BaseGameTask)
        task._executor = Mock()
        task._executor.method.width, task._executor.method.height = 1920, 1080
        task.out_of_ratio = lambda: False
        device = task._executor.interaction
        device.click.return_value = device.send_key.return_value = device.send_key_down.return_value = False
        self.assertFalse(task.send_key("f"))
        self.assertFalse(task.click())
        self.assertFalse(task.click(0.5, 0.5))
        self.assertEqual(device.click.call_args.args[:2], (960, 540))
        self.assertNotIn("keep_cursor", device.click.call_args.kwargs)
        # Only local GameInteraction receives keep_cursor=True (child/cloud no longer auto-park).
        self.assertFalse(task.click(0.5, 0.5, keep_cursor=True))
        self.assertNotIn("keep_cursor", device.click.call_args.kwargs)
        local_device = Mock(spec=GameInteraction)
        local_device.click.return_value = False
        task._executor.interaction = local_device
        self.assertFalse(task.click(0.5, 0.5, keep_cursor=True))
        self.assertEqual(local_device.click.call_args.args[:2], (960, 540))
        self.assertTrue(local_device.click.call_args.kwargs["keep_cursor"])
        task._executor.interaction = device
        self.assertFalse(task.click(Box(10, 10, 30, 30)))
        task.click_with_alt(100, 200)
        self.assertEqual(device.click.call_count, 4)
        device.send_key_up.assert_not_called()
        device.send_key.return_value = None
        self.assertTrue(task.send_key("f"))

    def test_long_press_drag_scales_and_releases_at_the_local_destination(self):
        task = object.__new__(BaseGameTask)
        device = Mock(spec=GameInteraction)
        task._executor = Mock(interaction=device)
        task._executor.method.width, task._executor.method.height = 1280, 720
        task.sleep = Mock()
        task.smooth_drag = Mock()
        start, end = (0.75, 0.5), (0.25, 0.25)
        task.long_press_drag(start, end)
        device.mouse_down.assert_called_once_with(960, 360, key="left")
        task.smooth_drag.assert_called_once_with(start, end, duration=0.25)
        device.move.assert_called_once_with(320, 180, down_btn=win32con.MK_LBUTTON)
        device.mouse_up.assert_called_once_with(key="left")

    def test_long_press_drag_stops_on_refusal_and_releases_original_device_on_cancel(self):
        task = object.__new__(BaseGameTask)
        task._executor = Mock()
        task._executor.method.width, task._executor.method.height = 1920, 1080
        task.sleep = Mock()
        task.smooth_drag = Mock()
        device = task._executor.interaction
        device.mouse_down.return_value = False
        task.long_press_drag((0.7, 0.5), (0.3, 0.4))
        task.smooth_drag.assert_not_called()
        device.mouse_up.assert_not_called()

        def cancel(_duration):
            task._executor.interaction = Mock()
            raise InterruptedError

        device.mouse_down.return_value = True
        task.sleep.side_effect = cancel
        with self.assertRaises(InterruptedError):
            task.long_press_drag((0.7, 0.5), (0.3, 0.4))
        task.smooth_drag.assert_not_called()
        device.mouse_up.assert_called_once_with(key="left")
        task._executor.interaction.mouse_up.assert_not_called()

    def test_long_press_drag_releases_even_if_move_raises(self):
        task = object.__new__(BaseGameTask)
        task._executor = Mock()
        task._executor.method.width, task._executor.method.height = 1920, 1080
        task.sleep = Mock()
        task.smooth_drag = Mock(side_effect=RuntimeError("move failed"))
        device = task._executor.interaction
        device.mouse_up.side_effect = [False, True]
        with self.assertRaisesRegex(RuntimeError, "move failed"):
            task.long_press_drag((0.7, 0.5), (0.3, 0.4))
        self.assertEqual(device.mouse_up.call_args_list, [call(key="left")] * 2)

    def test_key_release_only_retries_explicit_refusal_and_fails_closed(self):
        task = object.__new__(BaseGameTask)
        task._executor = Mock()
        device = task._executor.interaction
        device.send_key_up.side_effect = [False, True, None, False, False]
        self.assertTrue(task.send_key_up("alt"))
        self.assertTrue(task.send_key_up("w"))
        with self.assertRaises(RuntimeError):
            task.send_key_up("d")
        self.assertEqual(device.send_key_up.call_args_list, [call(k) for k in ("alt", "alt", "w", "d", "d")])

    def test_cancel_during_down_releases_the_original_device(self):
        task = object.__new__(BaseGameTask)
        task._executor = Mock()
        device = task._executor.interaction

        def cancel(timeout):
            task._executor.interaction = Mock()
            raise InterruptedError

        task.sleep = cancel
        with self.assertRaises(InterruptedError):
            task.send_key_down("w", after_sleep=0.1)
        device.send_key_up.assert_called_once_with("w")
        task._executor.interaction.send_key_up.assert_not_called()

    def test_reconnect_mid_alt_chord_releases_without_clicking_the_new_device(self):
        task = object.__new__(BaseGameTask)
        task._executor = Mock()
        original = task.executor.interaction
        task.sleep = Mock(side_effect=lambda _: setattr(task.executor, "interaction", Mock()))
        task.click_with_alt(100, 200)
        original.send_key_up.assert_called_once_with("alt")
        original.click.assert_not_called()
        task.executor.interaction.click.assert_not_called()
        task.executor.interaction.send_key_up.assert_not_called()

    def test_partial_chord_releases_only_accepted_keys_in_reverse_order(self):
        task = Mock()
        task.send_key_down.side_effect = [True, True, False]
        self.assertFalse(move_keys(task, "was", 1))
        self.assertEqual(task.send_key_up.call_args_list, [call("a"), call("w")])

    def test_interrupted_chord_releases_all_directions_even_if_one_release_fails(self):
        task = Mock()
        task.send_key_up.side_effect = [RuntimeError("release"), None]
        with (
            patch("src.interaction.key.time.sleep", side_effect=InterruptedError),
            self.assertRaisesRegex(RuntimeError, "release"),
        ):
            move_keys(task, "wd", 1)
        self.assertEqual(task.send_key_up.call_args_list, [call("d"), call("w")])
