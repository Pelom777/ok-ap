"""种子仓库单帧识别。坐标均基于 home_items.reference_frame 的 1920 × 1080 画面。"""

from dataclasses import dataclass

import cv2
import numpy as np

from src.data.home_seeds import SEED_IDS, SeedKind
from src.image.home_items import color_error, item_template, reference_frame

SLOTS = tuple((x, y) for y in (451, 612) for x in (568, 724, 880, 1036, 1192, 1348))
CARD_Y = 953
LAST_X = 1549


def add_enabled(image) -> bool:
    button = cv2.cvtColor(image[943:991, 1671:1722], cv2.COLOR_BGR2HSV)
    return bool(np.mean(cv2.inRange(button, np.array([15, 80, 180]), np.array([35, 255, 255])) > 0) > 0.55)


def storage_state(frame) -> tuple[bool, bool, bool]:
    """一键添加是否可点、十二格是否已满、背包是否还有种子。日常无需逐格 OCR。"""
    image = reference_frame(frame)
    full = all(np.mean(image[y + 55 : y + 69, x - 24 : x + 24].max(axis=2) < 205) > 0.6 for x, y in SLOTS)
    reserve = np.mean(image[1009:1025, 310:400].max(axis=2) < 125) > 0.65
    return add_enabled(image), full, bool(reserve)


def _seed(frame, x: int, y: int, *, in_bag: bool) -> int | None:
    # 两种尺寸都缩到 24 像素，只比较纹理的不透明部分，排除圆形槽底和背包卡底色。
    radius = 52 if in_bag else 48
    cx = x if in_bag else x + 1
    icon = cv2.resize(frame[y - radius : y + radius, cx - radius : cx + radius], (24, 24), interpolation=cv2.INTER_AREA)
    errors = [(color_error(icon, *item_template(kind.icon, 24), 0, 0), kind) for kind in SeedKind]
    (best, kind), (other, _) = sorted(errors, key=lambda pair: pair[0])[:2]
    if best > 0.055 or other - best < 0.014:
        return None

    # 星标的蓝灰描边左右连续，仓库单星的右侧描边很浅，不能只数连通域。
    cy = y + (43 if in_bag else 42)
    blue, green, red = cv2.split(frame[cy - 6 : cy + 5, x - 36 : x + 36].astype(np.int16))
    stars = (blue - red > 14) & (blue > green - 3) & (red < 213)
    cols = np.flatnonzero(stars.sum(axis=0) >= 2)
    grade = 0
    if cols.size:
        width = int(cols[-1] - cols[0] + 1)
        grade = round(width / (10.8 if in_bag else 11.5))
        if grade < 1 or abs(int(cols[0] + cols[-1]) - 71) > 7 or len(cols) < 5 * grade:
            return None
    return SEED_IDS.get((kind, grade))


def empty_slot(frame, index: int) -> bool:
    """未知图标不能当作空格，必须看到浅色占位图。"""
    x, y = SLOTS[index]
    center = frame[y - 30 : y + 30, x - 34 : x + 34]
    return bool(
        frame[y - 40 : y - 37, x - 53 : x - 41, 2].mean() > 204
        and frame[y + 56 : y + 69, x - 24 : x + 24, 2].mean() > 205
        and 160 < center.mean() < 220
        and 8 < center.std() < 25
    )


def slot_seed(frame, index: int) -> int | None:
    """只核对指定格的减号、数量底色和种子图案。"""
    x, y = SLOTS[index]
    if (
        frame[y - 40 : y - 37, x - 53 : x - 41, 2].mean() > 195
        or frame[y + 56 : y + 69, x - 24 : x + 24, 2].mean() > 198
    ):
        return None
    return _seed(frame, x, y, in_bag=False)


def slot_items(frame) -> tuple[int | None, ...] | None:
    """任一格不明确或同一物品重复时整帧不可用。"""
    items = []
    for index in range(len(SLOTS)):
        if empty_slot(frame, index):
            items.append(None)
            continue
        item = slot_seed(frame, index)
        if item is None or item in items:
            return None
        items.append(item)
    return tuple(items)


def slot_number(frame, index: int):
    x, y = SLOTS[index]
    return frame[y + 53 : y + 71, x - 25 : x + 25]


@dataclass(frozen=True, slots=True)
class SeedCard:
    item_id: int
    x: int

    def matches(self, frame) -> bool:
        return _seed(frame, self.x, CARD_Y, in_bag=True) == self.item_id

    def relocate(self, frame) -> "SeedCard | None":
        """整堆取走后，后续卡通常向左移动一格。只查目标，命中即停。"""
        centers = card_centers(frame) or ()
        for x in sorted(centers, key=lambda x: abs(x - (self.x - 156))):
            candidate = SeedCard(self.item_id, x)
            if candidate.matches(frame):
                return candidate
        return None

    def selected(self, frame) -> bool:
        x = self.x
        return bool(
            frame[898:902, x - 34 : x + 34, 2].mean() > 200 and frame[1030:1034, x - 34 : x + 34, 2].mean() > 200
        )

    def deposit_panel(self, frame) -> bool:
        """只有选中卡上方同时出现数量调节和深色存入按钮才允许提交。"""
        x = self.x
        return bool(
            self.selected(frame)
            and frame[765:794, x - 60 : x + 60].mean() > 185
            and all(frame[766:792, x + dx - 11 : x + dx + 11].mean() < 160 for dx in (-150, -108, 108, 150))
            and frame[819:856, x - 105 : x + 105].mean() < 100
            and frame[865:873, x - 100 : x + 100].mean() > 205
        )

    def deposit_number(self, frame):
        return frame[765:793, self.x - 42 : self.x + 42]


def card_centers(frame) -> tuple[int, ...] | None:
    """定位浅色卡面下方的深色数量条。边缘半张卡留给相邻视口读取。"""
    band = frame[:, 270:1615, 1]
    bar = (band[1006:1029] < 110).sum(axis=0) >= 7
    face = band[904:913].mean(axis=0) > 166
    mask = cv2.morphologyEx((bar & face).astype(np.uint8)[None, :], cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
    edges = np.flatnonzero(np.diff(mask[0], prepend=0, append=0)).reshape(-1, 2)
    if not len(edges):
        # 卡片加载期间不能把亮着的一键添加误读成空背包。
        return () if 65 < frame[947:988, 1671:1722, 2].mean() < 175 else None
    centers = []
    for start, end in edges:
        if centers and abs(centers[-1] + 156 - LAST_X) <= 2 and 100 <= end - start < 108 and end > 1315:
            # 末格右侧的渐隐压窄了数量条。用前一格的间距复原中心，星标、图标仍须通过匹配。
            x = LAST_X
        elif end - start < 108 and (start < 28 or end > 1315):
            continue
        elif 108 <= end - start <= 116:
            x = round((int(start + end) - 1) / 2) + 270
        else:
            return None
        if centers and abs(x - centers[-1] - 156.5) > 3:
            return None
        centers.append(x)
    return tuple(centers) if centers else None


def bag_cards(frame) -> tuple[SeedCard, ...] | None:
    """只在新视口识别种类和星级，库存由背包提供。"""
    centers = card_centers(frame)
    if centers is None:
        return None
    cards = []
    for x in centers:
        item = _seed(frame, x, CARD_Y, in_bag=True)
        if item is None or any(c.item_id == item for c in cards):
            return None
        cards.append(SeedCard(item, x))
    return tuple(cards)


def bag_end(frame, cards: tuple[SeedCard, ...]) -> bool:
    """最后一格可能是完整种子，也可能是空卡。不能用一次滚轮后列表不动判断。"""
    if not cards or abs(cards[-1].x - LAST_X) <= 1:
        return True
    x = cards[-1].x + 156
    if x > 1553:
        return False
    face = frame[908:918, x - 40 : x + 40, 1]
    bar = frame[1006:1029, x - 40 : x + 40, 1]
    return bool(face.mean() < 180 and bar.mean() > 140)
