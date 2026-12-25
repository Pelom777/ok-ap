"""栗栗花小铺的卡片与控件。坐标以 1920×1080 的游戏客户区为基准。"""

import cv2
import numpy as np
from ok import Box

from src.image.button_detector import ButtonThresholds
from src.image.home_farm_hut import storage_state as storage_state

# 每格以图标下方的限购条中心为原点。售罄后其余卡片会向前补位。
SLOTS = tuple((x, y) for y in (409, 643, 878) for x in (179, 358, 537, 716))
BUY_BUTTON = ButtonThresholds.for_button(
    text_hsv=((0, 0, 0), (180, 255, 120)),
    backdrop_hsv=((15, 80, 190), (35, 255, 255)),
    center_x_range=(0.08, 0.92),
    min_backdrop_ratio=0.60,
)


def region(frame, left, top, right, bottom):
    h, w = frame.shape[:2]
    return Box(
        round(left * w / 1920), round(top * h / 1080), to_x=round(right * w / 1920), to_y=round(bottom * h / 1080)
    )


def _crop(frame, *coords):
    return region(frame, *coords).crop_frame(frame)[:, :, :3]


def batch_enabled(frame) -> bool | None:
    """左右两档只有选中的一档有白色底。两边都不明确时不点击。"""

    def lit(x):
        return bool(np.mean(_crop(frame, x - 30, 991, x + 30, 1012).min(axis=2) > 220) > 0.45)

    left, right = lit(666), lit(748)
    return left if left != right else None


def cards_loaded(frame) -> bool:
    # 标题、开关和空列表可先于商品出现。首格的深色价格栏在售罄后仍保留。
    above = _crop(frame, 111, 423, 137, 434).mean()
    price = _crop(frame, 111, 444, 137, 463).mean()
    return bool(price < 85 and above - price > 40)


def daily_card(frame, slot) -> bool:
    # 只认亮蓝限购条。免费金麦与付费金麦共用图标，云棉本身也几乎没有饱和度。
    x, y = slot
    hsv = cv2.cvtColor(_crop(frame, x - 52, y - 10, x + 52, y + 10), cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array([90, 100, 180]), np.array([110, 255, 255]))
    return bool(np.count_nonzero(blue) > 0.18 * blue.size)


def icon_box(frame, slot):
    x, y = slot
    return region(frame, x - 21, y - 82, x + 71, y - 6)


def selection_box(frame, slot):
    x, y = slot
    return region(frame, x - 86, y - 157, x - 39, y - 110)


def quantity_mark(frame, slot):
    """保留选中卡片右上角的白色数字，结算前检查之前设好的数量有没有变化。"""
    x, y = slot
    digits = _crop(frame, x + 33, y - 141, x + 71, y - 112).min(axis=2) > 210
    return digits if digits.mean() > 0.025 else None


def checkout_labels(frame):
    """总价和当前余额。延迟弹窗前可能已经扣款。"""
    return [_crop(frame, 1118, 988, 1200, 1026), _crop(frame, 1666, 19, 1810, 63)]


def same_quantity(frame, slot, previous) -> bool:
    current = quantity_mark(frame, slot)
    if current is None or current.shape != previous.shape:
        return False
    # 半透明底色和抗锯齿会让少量边缘像素跨过阈值。
    return bool(np.count_nonzero(current ^ previous) <= 0.08 * np.count_nonzero(previous))


def at_maximum(frame) -> bool:
    # 切换商品淡入时白色加号会连续多帧呈灰色。等同一面板的数量数字显白再判定。
    digits = _crop(frame, 1440, 899, 1538, 930).min(axis=2)
    plus = _crop(frame, 1678, 906, 1697, 925).min(axis=2)
    return bool((digits > 235).mean() > 0.004 and 130 < np.percentile(plus, 95) < 215)
