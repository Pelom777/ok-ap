"""货品出售单帧识别。坐标使用 home_items.reference_frame 的 1920×1080 画面。"""

from dataclasses import dataclass

import cv2
import numpy as np

from src.data.home_orders import BACKPACK_ITEMS, MARKET_EVENTS, MARKET_ICONS, SALE_PRICES, MarketEvent
from src.image.home_items import detail_area, item_score


def _green(area) -> float:
    mask = cv2.inRange(cv2.cvtColor(area, cv2.COLOR_BGR2HSV), np.array([39, 74, 90]), np.array([88, 255, 255]))
    return float(np.mean(mask > 0))


def shipping_report(image) -> bool:
    """出货结算页的涨幅、昨日收入、往日收入图例及底部居中的黄色按钮。"""
    for y, color in ((384, (79, 141, 223)), (417, (87, 200, 245)), (446, (157, 174, 181))):
        if np.max(np.abs(image[y - 5 : y + 5, 450:474].mean(axis=(0, 1)) - color)) > 30:
            return False
    for x in (832, 1084):
        b, g, r = image[870:894, x - 15 : x + 15].mean(axis=(0, 1))
        if not (r > 215 and g > 180 and r - b > 85):
            return False
    return True


def journal_event(image) -> MarketEvent | None:
    """只读今日原料栏。下方的明日预告也可能同时包含另一个事件的全部名字。"""
    if np.mean(image[370:475, 720:1130, 1] > 165) < 0.55:
        return None
    # 每个圆形标签的右上角均有绿箭头，三格必须同时匹配到表内同一组标签。
    tags = set()
    for x in (783, 921, 1058):
        if _green(image[370:409, x + 35 : x + 63]) < 0.06:
            return None
        area = detail_area(image, (x, 419, 86))
        scores = sorted(((item_score(area, path), tag) for tag, path in MARKET_ICONS.items()), reverse=True)
        (best, key), (second, _) = scores[:2]
        if best < 0.60 or best - second < 0.08:
            return None
        tags.add(key)
    return next((event for event in MARKET_EVENTS.values() if event.tags == tags), None)


def sale_mode(image) -> bool | None:
    """定量为 True，最大为 False。缺少模式勾选、背包栏或出售按钮时不操作。"""
    b, g, r = image[864:887, 1630:1760].mean(axis=(0, 1))
    if not (r > 224 and g > 180 and r - b > 92 and image[201:236, 825:1035, 1].mean() > 173):
        return None
    maximum, custom = (_green(image[207:233, x - 15 : x + 15]) > 0.08 for x in (1067, 1199))
    return custom if custom != maximum else None


def quantity_open(image) -> bool:
    return bool(
        image[709:755, 1400:1636].mean() < 99
        and image[509:620, 1350:1570].mean() > 213
        and all(image[652:676, x - 10 : x + 10].mean() < 165 for x in (1382, 1423, 1611, 1652))
    )


def quantity_selected(image) -> bool:
    blue, _, red = cv2.split(image[646:682, 1468:1565].astype(np.int16))
    return bool(((blue > 180) & (blue - red > 25)).sum() > 50)


_ICONS = frozenset(BACKPACK_ITEMS[item].icon for item in SALE_PRICES)


def _unambiguous(area, icon, score):
    # 各种金属锭外形接近。只在找到候选后做全表消歧。
    return all(item_score(area, other) < score - 0.05 for other in _ICONS if other != icon)


def _grade(strip, pitch):
    b, g, r = cv2.split(strip.astype(np.int16))
    cols = np.flatnonzero(((b - r > 22) & (b > g + 4) & (r < 215)).sum(axis=0) >= 2)
    if not cols.size or abs(int(cols[0] + cols[-1]) - strip.shape[1]) > 6:
        return None
    return round((int(cols[-1] - cols[0]) + 1) / pitch)


@dataclass(frozen=True, slots=True)
class SaleCard:
    right: int
    top: int

    def matches(self, image, item: int, *, verify=False) -> bool:
        x, y = self.right - 96, self.top
        product = BACKPACK_ITEMS[item]
        if product.grade and _grade(image[y + 87 : y + 99, x - 36 : x + 36], 12.6) != product.grade:
            return False
        area = detail_area(image, (x - 2, y + 64, 92))
        score = item_score(area, product.icon)
        if product.grade and 0.40 < score < 0.55:
            # 部分作物的星级覆盖图标底部，再用较小区域核对一次。
            smaller = detail_area(image, (x - 2, y + 64, 84))
            alternate = item_score(smaller, product.icon)
            if alternate > score:
                score, area = alternate, smaller
        if score < 0.47:
            return False
        return not verify or _unambiguous(area, product.icon, score)

    def selected(self, image) -> bool:
        # 选中卡片的金色外框跨过底部品质线。金色稀有度本身不能证明已选中。
        x, y = self.right, self.top
        border = image[y + 114 : y + 119, x - 280 : x - 44].mean(axis=1)
        return bool(((border[:, 2] > 239) & (border[:, 2] - border[:, 0] > 58)).sum() >= 2)

    def labels(self, image):
        x, y = self.right, self.top
        return (
            image[y + 11 : y + 40, x - 310 : x - 72],
            image[y - 1 : y + 23, x - 105 : x + 1],
            image[y + 77 : y + 110, x - 274 : x - 160],
        )


def sale_cards(image) -> list[SaleCard]:
    """用每列右上角数量牌定位完整行。末页夹紧后，首行和末行的位置都可能变化。"""
    cards = []
    for x in (975, 1305):
        dark = (image[255:875, x - 9 : x - 1, 1] < 155).sum(axis=1) > 2
        indices = np.flatnonzero(dark) + 255
        for run in np.split(indices, np.flatnonzero(np.diff(indices) > 2) + 1):
            if 14 <= len(run) <= 23:
                y = round((int(run[0]) + int(run[-1])) / 2) - 10
                if 261 <= y <= 748:
                    cards.append(SaleCard(x, y))
    return cards


def _slot(index):
    row, col = divmod(index, 4)
    # 纸张有轻微旋转，每列数量条比前一列低约 5 像素。
    return 1445 + 107 * col - 5 * row, 434 + round(4.7 * col) + 118 * row


def cart_icons(image, count):
    return [detail_area(image, (x + 2, y - 49, 80)) for x, y in map(_slot, range(count))]


def verify_icons(icons, items) -> bool:
    """首次提交前逐格排除相似物品，后续帧可直接核对原图标。"""
    for area, item in zip(icons, items, strict=True):
        icon = BACKPACK_ITEMS[item].icon
        if not _unambiguous(area, icon, item_score(area, icon)):
            return False
    return True


def unchanged_icons(image, original) -> bool:
    current = cart_icons(image, len(original))
    return all(cv2.absdiff(a, b).mean() < 5 for a, b in zip(current, original, strict=True))


def cart_numbers(image, items: tuple[int, ...]) -> list | None:
    """逐格核对右栏的图标、星级和数量条。未请求的格子也必须为空。"""
    numbers = []
    for index in range(16):
        x, y = _slot(index)
        bar = image[y - 7 : y + 7, x - 40 : x + 40, 1]
        if index >= len(items):
            if np.mean(bar > 163) < 0.88:
                return None
            continue
        product = BACKPACK_ITEMS[items[index]]
        if np.mean(bar < 125) < 0.50 or item_score(detail_area(image, (x + 2, y - 49, 80)), product.icon) < 0.50:
            return None
        if product.grade and _grade(image[y - 22 : y - 11, x - 32 : x + 32], 7.5) != product.grade:
            return None
        numbers.append(image[y - 10 : y + 10, x - 36 : x + 36])
    return numbers
