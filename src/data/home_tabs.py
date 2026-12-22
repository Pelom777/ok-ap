"""Static backpack-tab mappings and shared value primitives for home crafting."""

from dataclasses import dataclass
from functools import cache
from typing import Literal

from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID
from src.data.home_orders import BACKPACK_ITEMS

TabKey = tuple[Literal["bag", "equip"], int]


@dataclass(frozen=True, slots=True)
class Order:
    item: int
    quantity: int


def normalize_bag_tab(tab: int) -> int:
    return 203 if tab in (204, 206) else tab


def item_tab_key(item_id: int) -> TabKey:
    if item_id in BACKPACK_ITEMS:
        return ("bag", normalize_bag_tab(BACKPACK_ITEMS[item_id].tab))
    return ("equip", EQUIPMENT_TARGETS_BY_ID[item_id].slot)


@cache
def bag_tab_items(tab: int) -> frozenset[int]:
    norm = normalize_bag_tab(tab)
    return frozenset(k for k, v in BACKPACK_ITEMS.items() if normalize_bag_tab(v.tab) == norm)


@cache
def equip_tab_items(slot: int) -> frozenset[int]:
    return frozenset(k for k, v in EQUIPMENT_TARGETS_BY_ID.items() if v.slot == slot)
