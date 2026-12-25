"""Backpack and order IDs from the same release as the full home recipe catalog."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.data.home_buildings import HOME_DIR, ITEM_DIR, HomeBuilding
from src.data.home_recipes import RECIPES_BY_ID


@dataclass(frozen=True, slots=True)
class BackpackItem:
    name: str
    tab: int
    grade: int
    rarity: int
    icon: Path


@dataclass(frozen=True, slots=True)
class MarketEvent:
    """行商手记的一组今日标签和所有命中至少一个标签的可售物品。"""

    event_id: int
    tags: frozenset[int]
    increased: frozenset[int]


def _load():
    data = json.loads((HOME_DIR / "orders/orders.json").read_text(encoding="utf-8"))
    items = {int(key): BackpackItem(**{**row, "icon": ITEM_DIR / row["icon"]}) for key, row in data["items"].items()}
    demands = defaultdict(set)
    for tier, materials in data["orders"].values():
        # Even two-material ordinary orders are submitted by button state only.
        if tier == 1:
            continue
        ((item, count),) = materials
        demands[tier, count].add(item)
    exchange = data["exchange"]
    prices = {int(key): price for key, price in exchange["prices"].items()}
    tags = {int(key): row for key, row in exchange["tags"].items()}
    icons = {key: items[row["icon_item"]].icon for key, row in tags.items()}
    events = {
        int(key): MarketEvent(
            int(key), frozenset(group), frozenset(item for tag in group for item in tags[tag]["items"])
        )
        for key, group in exchange["events"].items()
    }
    return items, dict(demands), prices, icons, events


BACKPACK_ITEMS, ORDER_DEMANDS, SALE_PRICES, MARKET_ICONS, MARKET_EVENTS = _load()

PARTICLE_TAB = 10
PARTICLE_IDS: frozenset[int] = frozenset(k for k, v in BACKPACK_ITEMS.items() if v.tab == PARTICLE_TAB)

# Exact requests identify a real backpack stack, including its grade.
# Equipment, construction and currencies use different ID namespaces.
ITEM_RECIPES = {
    product.item.item_id: recipe
    for recipe in RECIPES_BY_ID.values()
    if recipe.buildings
    for product in recipe.products
    if product.item.item_type == 3 and product.item.item_id in BACKPACK_ITEMS
}
CRAFTS_BY_BUILDING = defaultdict(dict)
for _recipe in ITEM_RECIPES.values():
    for _building in _recipe.buildings:
        CRAFTS_BY_BUILDING[_building][_recipe.recipe_id] = _recipe

# Negative keys are requests only. Never put them in a bag scan, a board
# delivery or the recipe card index.
TERMINAL_RECIPES = ITEM_RECIPES.copy()
FOOD_PRIORITIES: dict[int, str] = {}
for _recipe in RECIPES_BY_ID.values():
    if len(_recipe.products) > 1 and all(ITEM_RECIPES.get(p.item.item_id) is _recipe for p in _recipe.products):
        for _offset, _priority in enumerate(("high", "low")):
            _key = -(2 * _recipe.recipe_id + _offset)
            FOOD_PRIORITIES[_key] = _priority
            TERMINAL_RECIPES[_key] = _recipe


ITEM_BAG_CATEGORIES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("收藏品", (31,)),
    ("养成材料", (32,)),
    ("素材", (33, PARTICLE_TAB)),
    ("药剂", (34,)),
    ("料理", (203, 204, 206)),
)

ITEM_RARITIES: dict[int, str] = {
    0: "白色",
    1: "绿色",
    2: "蓝色",
    3: "紫色",
    4: "金色",
}

TERMINAL_BUILDINGS: tuple[HomeBuilding, ...] = tuple(
    building for building in HomeBuilding if any(building in recipe.buildings for recipe in TERMINAL_RECIPES.values())
)


def output_ids(key: int) -> tuple[int, ...]:
    if key in FOOD_PRIORITIES:
        return tuple(p.item.item_id for p in TERMINAL_RECIPES[key].products)
    return (key,)


SELLABLE_RECIPES = tuple(k for k in TERMINAL_RECIPES if all(i in SALE_PRICES for i in output_ids(k)))


def item_tab(key: int) -> int:
    return BACKPACK_ITEMS[output_ids(key)[0]].tab


def item_rarity(key: int) -> int:
    return BACKPACK_ITEMS[output_ids(key)[0]].rarity
