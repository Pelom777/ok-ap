"""Backpack and order IDs from the same release as the full home recipe catalog."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.data.home_buildings import HOME_DIR, ITEM_DIR
from src.data.home_recipes import RECIPES_BY_ID, HomeRecipe


@dataclass(frozen=True, slots=True)
class BackpackItem:
    name: str
    tab: int
    grade: int
    rarity: int
    icon: Path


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
    return items, dict(demands)


BACKPACK_ITEMS, ORDER_DEMANDS = _load()


def _order_recipes() -> dict[int, HomeRecipe]:
    """Follow guaranteed common-item outputs only. Currencies aren't backpack items."""
    sources = defaultdict(list)
    for recipe in RECIPES_BY_ID.values():
        if len(recipe.products) == 1 and recipe.products[0].item.item_type == 3:
            sources[recipe.products[0].item.item_id].append(recipe)
    pending = set().union(*ORDER_DEMANDS.values())
    recipes = {}
    while pending:
        item = pending.pop()
        if item in recipes or item not in sources:
            continue
        (recipe,) = sources[item]
        recipes[item] = recipe
        for slot in recipe.ingredients:
            pending.update(opt.item.item_id for opt in slot.options if opt.item.item_type == 3)
    return recipes


ORDER_RECIPES = _order_recipes()
