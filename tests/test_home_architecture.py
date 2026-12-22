"""Keep the planner, inventory and game controls independent of Qt task entries."""

import ast
import unittest
from importlib.util import resolve_name
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
HOME = SRC / "home"


def imports(path):
    package = ".".join(path.parent.relative_to(SRC.parent).parts)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            yield from (f"{module}.{name.name}" for name in node.names)


class HomeDependencyTests(unittest.TestCase):
    def test_home_controls_never_depend_on_task_entries_or_calling_policies(self):
        for path in HOME.rglob("*.py"):
            forbidden = ["src.tasks", "src.gui"]
            if path.name == "scheduler.py":
                forbidden = ["src.tasks.onetime", "src.tasks.daily", "src.gui"]
            elif path.parent == HOME:
                forbidden.append("src.home.orders")
            if path.name in (
                "buildings.py",
                "building_session.py",
                "production.py",
                "inventory.py",
                "workshop.py",
                "harvest.py",
                "forge.py",
                "hatch.py",
                "incubate.py",
                "reading.py",
            ):
                forbidden.extend(("src.home.scheduler", "src.home.terminal"))
            for name in imports(path):
                with self.subTest(path=path.name, dependency=name):
                    self.assertFalse(any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden))

    def test_optimizer_and_planner_import_boundaries(self):
        import sys

        for path in [HOME / "planner.py", *(HOME / "optimization").rglob("*.py")]:
            allowed = ("src.home.optimization.",)
            if path == HOME / "planner.py":
                allowed += ("src.data.home_", "src.home.terminal.")
            for name in imports(path):
                if name.split(".")[0] not in sys.stdlib_module_names:
                    self.assertTrue(name == "src.home.optimization" or name.startswith(allowed), (path, name))

    def test_home_tabs_data_layer_stays_pure(self):
        import sys

        for name in imports(SRC / "data" / "home_tabs.py"):
            self.assertTrue(name.startswith("src.data.home_") or name.split(".")[0] in sys.stdlib_module_names, name)

    def test_terminal_ledger_never_depends_on_planner_scheduler_or_execution(self):
        forbidden = (
            "src.home",
            "src.image",
            "src.interaction",
            "src.data.page",
            "src.tasks",
            "src.gui",
        )
        for name in imports(HOME / "terminal.py"):
            with self.subTest(dependency=name):
                self.assertFalse(any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden))

    def test_screen_controls_own_recognition_and_game_input(self):
        for name in imports(HOME / "scheduler.py"):
            self.assertFalse(name.startswith(("src.image.", "src.interaction.", "src.data.page.")), name)
        for name in imports(SRC / "gui" / "home_item_grid.py"):
            self.assertFalse(name.startswith(("src.tasks.", "src.home.scheduler.")), name)

    def test_only_scheduler_commits_game_results(self):
        for root in (SRC / "home", SRC / "gui", SRC / "tasks"):
            for path in root.rglob("*.py"):
                if path == HOME / "scheduler.py":
                    continue
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        self.assertNotIn(node.func.attr, {"apply_scan", "confirm_start", "confirm_consumption"}, path)
