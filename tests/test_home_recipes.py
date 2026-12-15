import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.data.home_buildings import ITEM_DIR, HomeBuilding
from src.data.home_recipes import (
    FORGING_RECIPES_BY_ID,
    HOME_RECIPES,
    RECIPES_BY_BUILDING,
    RECIPES_BY_ID,
    ForgingRecipe,
    HomeRecipe,
    Ingredient,
    Item,
    Product,
)
from src.image.home_recipes import find_recipe_cards, matches_recipe_detail
from tests.test_home_fixtures import fixture_frame

ROOT = Path(__file__).resolve().parents[1]


class RecipeModelTests(unittest.TestCase):
    def test_full_catalog_is_distinct_from_supported_queue_recipes(self):
        self.assertEqual(len(RECIPES_BY_ID), 244)
        self.assertEqual(sum(len(r.products) for r in RECIPES_BY_ID.values()), 444)
        self.assertEqual(len(FORGING_RECIPES_BY_ID), 22)
        self.assertEqual({key for choices in RECIPES_BY_BUILDING.values() for key in choices}, HOME_RECIPES.keys())
        for recipe in [*RECIPES_BY_ID.values(), *FORGING_RECIPES_BY_ID.values()]:
            self.assertIsInstance(recipe.seconds, int)
            self.assertNotIsInstance(recipe.seconds, bool)
            self.assertGreater(recipe.seconds, 0)
        for recipe in HOME_RECIPES.values():
            self.assertIs(recipe, RECIPES_BY_ID[recipe.recipe_id])
            self.assertIsInstance(recipe, HomeRecipe)
            self.assertTrue(recipe.icon)
        self.assertFalse(RECIPES_BY_ID[710028].buildings)
        self.assertIsNone(RECIPES_BY_ID[710028].icon)

    def test_one_item_can_be_produced_then_consumed_at_a_different_quantity(self):
        flour = HOME_RECIPES["wheat_flour"]
        bread = HOME_RECIPES["golden_wheat_bread"]
        self.assertEqual([output.grade for output in flour.products], [1, 2, 3, 4, 5])
        self.assertEqual(len(bread.ingredients), 1)
        self.assertTrue(bread.ingredients[0].affects_quality)
        self.assertFalse(HOME_RECIPES["poultry_wrap"].ingredients[1].affects_quality)
        for product, ingredient in zip(flour.products, bread.ingredients[0].options, strict=True):
            self.assertIsInstance(product, Product)
            self.assertIsInstance(ingredient, Ingredient)
            self.assertIs(product.item, ingredient.item)
            self.assertEqual(product.grade, ingredient.grade)
            self.assertEqual((product.count, ingredient.count), (1, 6))
        premium = flour.products[1]
        self.assertEqual((flour.recipe_id, premium.product_id, premium.item.item_id), (400101, 400102, 1400102))

    def test_material_alternatives_are_one_requirement_and_forging_cost_is_separate(self):
        (slot,) = HOME_RECIPES["charcoal"].ingredients
        self.assertEqual(HOME_RECIPES["charcoal"].seconds, 3)
        self.assertEqual([(i.item.name, i.count) for i in slot.options], [("软木", 1), ("硬木", 1)])
        self.assertEqual(slot.material_group, 18)
        self.assertIsNone(slot.affects_quality)
        self.assertIsNone(slot.icon)
        forge = FORGING_RECIPES_BY_ID[1]
        self.assertIsInstance(forge, ForgingRecipe)
        self.assertEqual(forge.buildings, (HomeBuilding.FORGE,))
        self.assertEqual(forge.seconds, 60)
        (extra,) = forge.targeting_cost
        self.assertIsInstance(extra, Ingredient)
        self.assertEqual(extra.item.name, "织造图谱")
        self.assertFalse(any(extra in slot.options for slot in forge.ingredients))
        self.assertTrue(forge.possible_products)
        for drop in forge.possible_products:
            self.assertIsInstance(drop, Product)
            self.assertIsNone(drop.product_id)
        self.assertNotIn(HomeBuilding.FORGE, RECIPES_BY_BUILDING)

    def test_recipe_and_item_identity_use_different_keys(self):
        first, second = RECIPES_BY_ID[600007], RECIPES_BY_ID[600017]
        self.assertNotEqual(first.recipe_id, second.recipe_id)
        self.assertIs(first.products[0].item, second.products[0].item)
        self.assertEqual(first.products[0].item, Item(25, 500022, "Localized name", None))
        items = {p.item for r in RECIPES_BY_ID.values() for p in r.products if p.item.item_id == 50011}
        self.assertEqual({item.item_type for item in items}, {13, 33})


class RecipeRecognitionTests(unittest.TestCase):
    def test_every_queue_recipe_in_original_game_frames(self):
        # Ground truth is a point per card. These frames never supply runtime pixels.
        cases = json.loads((ROOT / "tests/fixtures/home_recipes.json").read_text(encoding="utf-8"))
        seen = []
        for filename, points in cases.items():
            frame = cv2.imread(str(ROOT / "ok_templates" / filename))
            assert frame is not None
            building = next(name for name in RECIPES_BY_BUILDING if filename.startswith(f"home_recipes_{name}_"))
            for key, (x, y) in points.items():
                seen.append(key)
                with self.subTest(recipe=key, source=filename):
                    self.assertIn(building, HOME_RECIPES[key].buildings)
                    cards = find_recipe_cards(frame, HOME_RECIPES[key], building)
                    self.assertTrue(any(abs(c.center()[0] - x) < 12 and abs(c.center()[1] - y) < 12 for c in cards))
        self.assertCountEqual(seen, HOME_RECIPES.keys())

    def test_tab_boundary_and_resolution_change(self):
        frame = cv2.imread(str(ROOT / "ok_templates/home_recipes_resonance_default_1.png"))
        assert frame is not None
        frame = cv2.resize(frame, (2560, 1440))
        hits = find_recipe_cards(frame, HOME_RECIPES["precious_starbond_card"], HomeBuilding.RESONANCE)
        self.assertAlmostEqual(hits[0].center()[0], 1092 * 4 / 3, delta=8)
        self.assertAlmostEqual(hits[0].center()[1], 291 * 4 / 3, delta=8)

    def test_empty_background_is_not_a_card_or_detail(self):
        frame = np.full((1080, 1920, 3), 237, np.uint8)
        key = "dust_stone_brick"
        self.assertFalse(find_recipe_cards(frame, HOME_RECIPES[key], HomeBuilding.SMELTERY))
        self.assertFalse(matches_recipe_detail(frame, HOME_RECIPES[key], HomeBuilding.SMELTERY))

    def test_actual_compass_selection_reads_the_ingredients(self):
        frame = fixture_frame("compass_detail.png", 1240, 218)
        self.assertTrue(matches_recipe_detail(frame, HOME_RECIPES["enzan_compass"], HomeBuilding.WORKSHOP))
        self.assertFalse(matches_recipe_detail(frame, HOME_RECIPES["fengrang_compass"], HomeBuilding.WORKSHOP))
        frame[315:516, 1240:1400] = 0
        self.assertFalse(matches_recipe_detail(frame, HOME_RECIPES["enzan_compass"], HomeBuilding.WORKSHOP))

    @staticmethod
    def detail(key, *, ingredients=True):
        recipe = HOME_RECIPES[key]
        frame = np.full((1080, 1920, 3), 235, np.uint8)

        def draw(name, x, y, size):
            icon = cv2.imdecode(np.fromfile(ITEM_DIR / name, np.uint8), cv2.IMREAD_UNCHANGED)
            assert icon is not None
            icon = cv2.resize(icon, (size, size), interpolation=cv2.INTER_AREA)
            alpha = icon[:, :, 3:] / 255
            frame[y : y + size, x : x + size] = alpha * icon[:, :, :3] + (1 - alpha) * 235

        draw(recipe.icon, 1501, 239, 144)
        if ingredients and key.endswith("_compass"):
            draw(recipe.ingredients[0].icon, 1265, 328, 66)
            draw(recipe.ingredients[1].icon, 1316, 433, 66)
        return frame

    def test_similar_ingots_and_identical_compasses_need_unambiguous_details(self):
        for building, first, second in (
            (HomeBuilding.SMELTERY, "wind_copper_ingot", "mirror_iron_ingot"),
            (HomeBuilding.WORKSHOP, "enzan_compass", "fengrang_compass"),
            (HomeBuilding.RESONANCE, "radiant_starbond_card", "exceptional_starbond_card"),
        ):
            for key, rival in ((first, second), (second, first)):
                with self.subTest(key=key):
                    frame = self.detail(key)
                    self.assertTrue(matches_recipe_detail(frame, HOME_RECIPES[key], building))
                    self.assertFalse(matches_recipe_detail(frame, HOME_RECIPES[rival], building))
        ambiguous = self.detail("enzan_compass", ingredients=False)
        self.assertFalse(matches_recipe_detail(ambiguous, HOME_RECIPES["enzan_compass"], HomeBuilding.WORKSHOP))
        self.assertFalse(matches_recipe_detail(ambiguous, HOME_RECIPES["fengrang_compass"], HomeBuilding.WORKSHOP))
