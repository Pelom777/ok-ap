"""从内存中的热更新表构建完整家园资产，测试不访问 CDN。"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from src.data.home_buildings import HOME_DIR
from src.data.home_recipe_ids import RECIPE_IDS
from tools.extract_home import extract_home, main
from tools.home.textures import ICON_SIZE

PRODUCT = RECIPE_IDS["charcoal"]
SHARED = "UI/Icon/Item/shared.png"
ORDER = "UI/Icon/Item/order.png"
BUILDING = "UI/Icon/HomeBuilding/workshop.png"
SHEET = "UI/Texture/FrameTexture/workshop.png"


def _resources():
    item = {"bagType": 3, "subType": 1, "itemGrade": 0, "rarity": 0}
    recipe = {"group": "7", "material": "3#2#4", "materialSelect": ""}
    tables = {
        "reward_type": [{"id": 3, "tableName": "common_item"}],
        "common_item": [
            {**item, "id": 1, "icon": SHARED},
            {**item, "id": 2, "icon": SHARED},
            {**item, "id": 3, "icon": ORDER},
            {**item, "id": 4, "subType": 33, "icon": ORDER},
        ],
        "home_building_group": [{"groupId": 1, "type": 1}],
        "home_building_type": [{"id": 1, "homeManageTab": 1}],
        "home_building": [{"id": i, "groupId": 1, "buildingPixelIcon": BUILDING, "frameTexture": 0} for i in (11, 12)],
        "frame_texture": [{"id": 1, "frameImage": SHEET, "column": 2, "row": 1, "frameNum": 2}],
        "home_building_production": [{"id": 11, "groupId": 7, "type": 1, "productListype": 1, "tab": "3"}],
        "home_building_homecollection": [{"id": 12, "planID": 1}],
        "home_building_collectionplan": [{"id": 1, "products": "11"}],
        "products_collection": [{"id": 11, "dropShow": "3#1#1"}],
        "products": [{**recipe, "id": PRODUCT, "tabId": 3, "rewardId": "3#1#1", "time": 60}],
        "accessory_product": [{**recipe, "id": 5, "difficulty": 1, "locateCost": "", "dropId": 1, "time": 1}],
        "drop": [{"dropId": 1, "type": 3, "itemId": 2, "minValue": 1, "maxValue": 1}],
        "home_exchange_order": [{"orderID": 4, "orderLevel": 2, "orderNeedMaterials": "3#3#5"}],
    }
    game = Mock(server="cn", version="42", source="fixture")
    game.archive.languages = ["chs"]
    game.archive.get_table.side_effect = lambda table: SimpleNamespace(rows=tables.get(table, []))
    game.archive.get_localized_field.return_value = "示例"
    game.assets_by_prefix.return_value = {"Assets/Arts/" + name: name for name in (SHARED, ORDER, BUILDING)}
    return game


def _texture(*_):
    image = Image.new("RGBA", (ICON_SIZE, ICON_SIZE))
    image.paste("blue", (10, 10, 200, 200))
    image.paste("red", (30, 30, 100, 100))
    return image


class HomeExtractorTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp)
        self.home = self.root / "home"
        self.csv = self.root / "recipes.csv"
        self.game = _resources()
        self.unity = self.enterContext(patch("tools.home.textures.configure_unitypy"))
        self.decode = self.enterContext(patch("tools.home.textures.decode_texture2d", side_effect=_texture))

    def _snapshot(self):
        return {file.relative_to(self.root): file.read_bytes() for file in self.root.rglob("*") if file.is_file()}

    def _previous(self):
        for path, body in {
            "recipes/recipes.json": '{"recipes":[{"icon":"old.webp"}]}',
            "buildings/buildings.json": '{"buildings":{"11":{"template":"old.bin"}}}',
            "orders/orders.json": '{"items":{"9":{"icon":"old.webp"}}}',
            "items/old.webp": "retired",
            "items/shared.webp": "old revision",
            "items/untracked.webp": "not an export",
            "buildings/templates/old.bin": "old template",
        }.items():
            dest = self.home / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(body, encoding="utf-8")
        self.csv.write_bytes(b"previous CSV")

    def test_clean_export_builds_all_catalogs_and_decodes_each_texture_once(self):
        extract_home(self.game, self.home, self.csv)
        self.unity.assert_called_once()
        self.assertCountEqual(
            [call.args[0] for call in self.game.read_bundle.call_args_list], [SHARED, BUILDING, ORDER]
        )
        recipes, buildings, orders = [
            json.loads((self.home / name / f"{name}.json").read_text(encoding="utf-8"))
            for name in ("recipes", "buildings", "orders")
        ]
        for data in (recipes, buildings, orders):
            self.assertEqual((data["server"], data["version"]), ("cn", "42"))
        self.assertEqual(recipes["recipes"][0]["icon"], "shared.webp")
        self.assertEqual(recipes["recipes"][0]["seconds"], 60)
        self.assertEqual(recipes["forging_recipes"][0]["seconds"], 60)
        self.assertEqual(buildings["buildings"]["12"]["preview_icon"], "shared.webp")
        self.assertEqual(len(list(self.home.rglob("*.bin"))), 1)
        self.assertEqual(orders["orders"], {"4": [2, [[3, 5]]]})
        self.assertNotIn("seconds", orders)
        self.assertEqual(
            [row["icon"] for row in orders["items"].values()],
            ["shared.webp", "shared.webp", "order.webp", "order.webp"],
        )
        self.assertEqual({p.name for p in self.home.rglob("*.webp")}, {"shared.webp", "order.webp"})
        self.assertIn(f"products,{PRODUCT},", self.csv.read_text(encoding="utf-8-sig"))

    def test_refresh_prunes_only_retired_references_and_skips_unchanged_files(self):
        self._previous()
        extract_home(self.game, self.home, self.csv)
        self.assertFalse((self.home / "items/old.webp").exists())
        self.assertFalse((self.home / "buildings/templates/old.bin").exists())
        self.assertEqual((self.home / "items/untracked.webp").read_bytes(), b"not an export")
        self.assertNotEqual((self.home / "items/shared.webp").read_bytes(), b"old revision")
        with patch.object(Path, "replace", side_effect=AssertionError("unexpected rewrite")):
            extract_home(self.game, self.home, self.csv)

    def test_invalid_recipe_or_order_icon_leaves_all_previous_assets_and_csv_intact(self):
        self._previous()
        before = self._snapshot()
        for invalid in (SHARED, ORDER):
            with self.subTest(icon=invalid):
                self.decode.side_effect = lambda *args: (
                    Image.new("RGBA", (5, 5), "red") if args[-1] == invalid else _texture()
                )
                with self.assertRaisesRegex(ValueError, "尺寸"):
                    extract_home(self.game, self.home, self.csv)
                self.assertEqual(self._snapshot(), before)

    def test_invalid_animation_does_not_publish_any_texture(self):
        self._previous()
        before = self._snapshot()
        self.game.archive.get_table("home_building").rows[0]["frameTexture"] = 1
        self.game.assets_by_prefix.return_value["Assets/ResourcesAssets/" + SHEET] = SHEET
        invalid = Image.new("RGBA", (224, 112))
        invalid.paste("red", (0, 0, 112, 112))
        self.decode.side_effect = lambda *args: invalid if args[-1] == SHEET else _texture()
        with self.assertRaisesRegex(ValueError, "空帧"):
            extract_home(self.game, self.home, self.csv)
        self.assertEqual(self._snapshot(), before)

    def test_csv_cannot_replace_an_asset(self):
        self._previous()
        before = self._snapshot()
        with self.assertRaisesRegex(ValueError, "CSV 路径"):
            extract_home(self.game, self.home, self.home / "orders/orders.json")
        self.assertEqual(self._snapshot(), before)

    def test_write_failure_restores_replaced_assets_and_removes_new_files(self):
        self._previous()
        before = self._snapshot()
        replace = Path.replace

        def fail_orders(source, dest):
            if dest == self.home / "orders/orders.json":
                self.assertTrue((self.home / "items/order.webp").is_file())
                raise PermissionError("index locked")
            return replace(source, dest)

        with patch.object(Path, "replace", fail_orders), self.assertRaisesRegex(PermissionError, "index locked"):
            extract_home(self.game, self.home, self.csv)
        self.assertEqual(self._snapshot(), before)

    def test_invalid_order_stops_the_whole_export_before_texture_decoding(self):
        self._previous()
        before = self._snapshot()
        self.game.archive.get_table("home_exchange_order").rows[0]["orderNeedMaterials"] = "3#3#0"
        with self.assertRaisesRegex(ValueError, "家园订单"):
            extract_home(self.game, self.home, self.csv)
        self.unity.assert_not_called()
        self.assertEqual(self._snapshot(), before)

    @patch("tools.extract_home.extract_home")
    def test_cli_defaults_and_overrides(self, run):
        main([])
        resources, output, csv = run.call_args.args
        self.assertEqual((resources.server, output, csv), ("cn", HOME_DIR, None))
        main(["--server", "jp", "--version", "123", "--cache", str(self.root)])
        resources, output, _ = run.call_args.args
        self.assertEqual((resources.server, resources.version, output), ("jp", "123", self.root / "jp/123/home"))
        main(["--server", "jp", "--output", str(self.home), "--csv", str(self.csv)])
        self.assertEqual(run.call_args.args[1:], (self.home, self.csv))
