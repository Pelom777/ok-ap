"""耕作小屋的种子种类与实际背包物品 ID。"""

from dataclasses import dataclass
from enum import Enum, unique

from src.data.home_orders import BACKPACK_ITEMS

SLOT_COUNT = 12


@unique
class SeedKind(Enum):
    """用一种实际种子代表同图标的各星级。月麻与云棉没有星级，使用 0。"""

    WHEAT = 310001  # 金麦
    CORN = 310006  # 丰盈玉米
    CARROT = 310011  # 脆心红萝
    POTATO = 310016  # 新月薯
    PEPPER = 310021  # 狼椒
    TOMATO = 310026  # 红茄
    MELON = 310031  # 水灵瓜
    CABBAGE = 310036  # 糖心包菜
    PUMPKIN = 310046  # 金沙南瓜
    FLAX = 310901  # 月麻
    COTTON = 310902  # 云棉
    FACTOR_TREE = 310970  # 因子果树
    STAR_TREE = 310975  # 星语果树
    PIE = 311909  # 派派
    ORIGIN_TREE = 311914  # 源脉果树

    @property
    def icon(self):
        return BACKPACK_ITEMS[self.value].icon

    def at(self, grade: int) -> int:
        """指定星级对应的物品 ID。"""
        try:
            return SEED_IDS[self, grade]
        except KeyError:
            raise ValueError(f"Invalid grade {grade} for {self.name}") from None


# 小铺的顺序。月麻和云棉只有无星的一档。
SHOP_SEEDS = {
    "金麦种子": SeedKind.WHEAT,
    "新月薯种子": SeedKind.POTATO,
    "丰盈玉米种子": SeedKind.CORN,
    "脆心红萝种子": SeedKind.CARROT,
    "红茄种子": SeedKind.TOMATO,
    "糖心包菜种子": SeedKind.CABBAGE,
    "狼椒种子": SeedKind.PEPPER,
    "水灵瓜种子": SeedKind.MELON,
    "金沙南瓜种子": SeedKind.PUMPKIN,
    "派派种子": SeedKind.PIE,
    "月麻种子": SeedKind.FLAX,
    "云棉种子": SeedKind.COTTON,
}

# 每日按列表顺序打破并列，未指定比例的常规产物也显示在列表末尾。
DEFAULT_CROP_RATIOS = {
    "金麦": 9,
    "红茄": 6,
    "派派": 6,
    "新月薯": 6,
    "丰盈玉米": 3,
    "狼椒": 3,
    "糖心包菜": 1,
}
for _seed in SHOP_SEEDS:
    DEFAULT_CROP_RATIOS.setdefault(_seed.removesuffix("种子"), 0)

_BY_ICON = {kind.icon: kind for kind in SeedKind}
SEED_KINDS = {key: _BY_ICON[item.icon] for key, item in BACKPACK_ITEMS.items() if item.icon in _BY_ICON}
SEED_IDS = {(kind, BACKPACK_ITEMS[key].grade): key for key, kind in SEED_KINDS.items()}

# common_item.subId → home_seeds.homeDropId → home_drop.itemId。
# 只列耕地的常规收获物，升星和惊喜掉落不计入同星产物。果树没有单一对应的收获物。
_FIRST_PRODUCT = {
    SeedKind.WHEAT: 400101,
    SeedKind.CORN: 400301,
    SeedKind.CARROT: 400401,
    SeedKind.POTATO: 400201,
    SeedKind.PEPPER: 400701,
    SeedKind.TOMATO: 400501,
    SeedKind.MELON: 400801,
    SeedKind.CABBAGE: 400601,
    SeedKind.PUMPKIN: 400901,
    SeedKind.FLAX: 305901,
    SeedKind.COTTON: 305902,
    SeedKind.PIE: 401001,
}
SEED_PRODUCTS = {
    key: _FIRST_PRODUCT[kind] + max(0, grade - 1) for (kind, grade), key in SEED_IDS.items() if kind in _FIRST_PRODUCT
}


@dataclass(frozen=True, slots=True)
class SeedStack:
    item_id: int
    count: int

    def __post_init__(self):
        if self.item_id not in SEED_KINDS or self.count <= 0:
            raise ValueError(f"Invalid seed stack {self.item_id} × {self.count}")

    @property
    def kind(self) -> SeedKind:
        return SEED_KINDS[self.item_id]

    @property
    def grade(self) -> int:
        return BACKPACK_ITEMS[self.item_id].grade
