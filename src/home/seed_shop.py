"""从家园出生点前往栗栗花小铺，选齐每日限购种子后统一结算。"""

import re
from collections import Counter
from contextlib import ExitStack

from ok import TaskDisabledException, WaitFailedException

from src.core.base_game_task import BaseGameTask
from src.data.feature_list import FeatureList as F
from src.data.home_seeds import SHOP_SEEDS
from src.data.page import page_claim_popup, page_main
from src.home.farm_hut import FarmHut
from src.home.inventory import HomeInventory
from src.home.reading import recognize
from src.image import seed_shop as shop
from src.image.raid_notice import raid_notice_visible
from src.image.stability import hamming_distance, perceptual_hash
from src.interaction.key import hold_key

SEEDS = {
    "金麦种子": F.seed_shop_wheat,
    "新月薯种子": F.seed_shop_potato,
    "丰盈玉米种子": F.seed_shop_corn,
    "脆心红萝种子": F.seed_shop_carrot,
    "红茄种子": F.seed_shop_tomato,
    "糖心包菜种子": F.seed_shop_cabbage,
    "狼椒种子": F.seed_shop_pepper,
    "水灵瓜种子": F.seed_shop_melon,
    "金沙南瓜种子": F.seed_shop_pumpkin,
    "派派种子": F.seed_shop_pie,
    "月麻种子": F.seed_shop_flax,
    "云棉种子": F.seed_shop_cotton,
}


def _can_pay(price: str, balance: str) -> bool:
    if not price.isdecimal() or int(price) == 0:
        return False
    if balance.isdecimal():
        return int(price) <= int(balance)
    # 大额余额显示为 2m 等近似值。只使用保守下界，付款后不能靠它判断是否已扣款。
    millions = re.fullmatch(r"([1-9]\d*)(?:\.\d+)?[mM]", balance)
    return bool(millions and int(price) <= int(millions[1]) * 1_000_000 - 500_000)


class SeedShop:
    NOTICE_GRACE_SECONDS = 90

    def __init__(self, task: BaseGameTask):
        self.task = task

    def _stock(self, limits: dict[str, int], items: dict[str, int]) -> Counter[int]:
        hut: Counter[int] = Counter()
        for stack in FarmHut(self.task).read_slots():
            if stack is not None:
                hut[stack.item_id] += stack.count
        remaining = [key for name, key in items.items() if hut[key] < limits[name]]
        bag = HomeInventory(self.task).scan(remaining) if remaining else Counter()
        stock = hut + Counter(bag)
        self.task.logger.debug(
            "自动买种子库存统计："
            + ", ".join(
                f"{name}={stock[key]}(小屋{hut[key]}+背包{bag.get(key, 0)})/{limits[name]}"
                for name, key in items.items()
            )
        )
        return stock

    def buy(self, limits: dict[str, int]) -> None:
        # 上限只决定买不买。低于上限时买满当日余量。
        items = {name: kind.value for name, kind in SHOP_SEEDS.items() if limits.get(name, 0) > 0}
        if not items:
            return
        stock = self._stock(limits, items)
        requested = [name for name, key in items.items() if stock[key] < limits[name]]
        if requested:
            if not self.task.ui_ensure(page_main):
                raise TaskDisabledException()
            self._purchase(requested)

    def _switch_home(self, *, entering_only=False):
        """仅在主界面按 H。确认后旧 HUD 可能持续数秒，必须见到加载页才允许移动。"""
        entering = None
        retry_at = 0.0
        start = self.task.active_time()
        for frame in self.task.loop(time_out=40, raise_if_time_out=False):
            if entering is None and self.task.active_time() - start > 10:
                break
            if frame is None:
                continue
            if self.task.is_loading_screen(frame):
                if entering is not None:
                    self.task._arrival_hud()
                    return entering
                continue
            now = self.task.active_time()
            confirm = self.task.find_one(
                F.confirm_button_2, box=self.task.box_of_screen(0.565, 0.58, 0.61, 0.65), frame=frame
            )
            if confirm:
                prompt = (0.27, 0.43, 0.73, 0.56)
                direction = bool(self.task._map_text(frame, "enter_home", prompt))
                if not direction and (entering_only or not self.task._map_text(frame, "leave_home", prompt)):
                    continue
                if entering is None or (direction == entering and now >= retry_at):
                    if self.task.click(confirm) is not False:
                        entering = direction
                    retry_at = now + 1
            elif entering is None and now >= retry_at and self.task._map_hud(frame):
                self.task.send_key("h", down_time=0.09)
                retry_at = now + 1
        if entering is None:
            raise WaitFailedException(self.task.tr("无法确认进出家园的提示。"))
        raise WaitFailedException(self.task.tr("进出家园后未检测到加载画面，已停止移动。"))

    def _open_shop(self):
        for attempt in range(3):
            if attempt:
                self.task.logger.warning(f"自动买种子：未发现小铺交互，重新进入家园，第 {attempt + 1} 次前往小铺")
            if not self._switch_home():
                self._switch_home(entering_only=True)
            self._walk_to_shop()
            if self._interact():
                return
        raise WaitFailedException(self.task.tr("未找到栗栗花小铺的交互图标。"))

    def _walk_to_shop(self):
        # 限制按住方向键的时间。卡顿时先停步等交互提示，避免跑过头。
        with ExitStack() as keys:
            moving = False
            for frame in self.task.loop(time_out=1.8, raise_if_time_out=False):
                if frame is None:
                    continue
                if self.task.is_loading_screen(frame) or self.task.find_one(
                    F.seed_shop_interact, frame=frame, threshold=0.84
                ):
                    break
                if not self.task._map_hud(frame):
                    break
                if not moving:
                    for key in ("w", "d"):
                        if keys.enter_context(hold_key(self.task, key)) is None:
                            keys.close()
                            break
                    else:
                        moving = True

    def _interact(self) -> bool:
        """停稳后复查第一条交互。只有未按过 F 且仍在主界面时才允许重新寻路。"""
        self.task.sleep(0.35)
        retry_walk_at = self.task.active_time() + 3
        next_press = None
        for frame in self.task.loop(time_out=10, raise_if_time_out=False):
            if frame is None or self.task.is_loading_screen(frame):
                continue
            if self._shop_visible(frame):
                return True
            now = self.task.active_time()
            if next_press is not None and now < next_press:
                continue
            if self.task.find_one(F.seed_shop_interact, frame=frame, threshold=0.84):
                self.task.send_key("f", down_time=0.09)
                next_press = self.task.active_time() + 1.5
            elif next_press is None and now >= retry_walk_at and self.task._map_hud(frame):
                return False
        if next_press is None:
            raise WaitFailedException(self.task.tr("未找到栗栗花小铺的交互图标。"))
        raise WaitFailedException(self.task.tr("未能打开小铺或开启批量购买。"))

    def _shop_visible(self, frame):
        return bool(self.task.find_one(F.seed_shop_logo, frame=frame, threshold=0.85))

    def _buy_button(self, frame):
        # 略过圆角外透出的场景，避免深色背景被识别成按钮文字。
        return self.task.find_button(shop.region(frame, 1550, 985, 1772, 1027), frame=frame, thresholds=shop.BUY_BUTTON)

    def _quantity_control(self, frame):
        return self.task.find_one(F.seed_shop_plus, frame=frame, use_gray_scale=True, threshold=0.8)

    def _selected(self, frame):
        return {
            slot
            for slot in shop.SLOTS
            if self.task.find_one(
                F.seed_shop_selected, box=shop.selection_box(frame, slot), frame=frame, threshold=0.85
            )
        }

    def _batch_frames(self, time_out):
        """通知会遮住第二排的图标和限购条。只在小铺内为遮挡留出额外时间。"""
        deadline = self.task.active_time() + time_out
        waiting = False
        for frame in self.task.loop(time_out=time_out + self.NOTICE_GRACE_SECONDS, raise_if_time_out=False):
            now = self.task.active_time()
            if now >= deadline:
                return
            if frame is None or self.task.is_loading_screen(frame):
                yield None, now, False
                continue
            blocked = raid_notice_visible(frame) and self._shop_visible(frame)
            if blocked:
                if not waiting:
                    self.task.logger.info("自动买种子：危机讨伐通知遮住商品，等待通知消失后重新核对")
                deadline = now + time_out
            waiting = blocked
            # 保留原帧，付款后即使通知还在也要优先识别到账弹窗。
            yield frame, now, blocked
            if blocked:
                self.task.sleep(0.2)
        if waiting:
            self.task.logger.warning("自动买种子：危机讨伐通知持续遮挡商品，等待超时")

    def _prepare_batch(self):
        previous = None
        retry_at = 0.0
        for frame, now, blocked in self._batch_frames(15):
            if frame is None or blocked or not self._shop_visible(frame):
                previous = None
                continue
            enabled = shop.batch_enabled(frame)
            if enabled is None:
                previous = None
                continue
            if self._buy_button(frame) or self._quantity_control(frame) or self._selected(frame):
                raise WaitFailedException(self.task.tr("小铺已有待购买商品，请清空后重试。"))
            if not enabled:
                previous = None
                if now >= retry_at:
                    self.task.click(shop.region(frame, 634, 990, 698, 1014))
                    retry_at = self.task.active_time() + 0.8
                continue
            if not shop.cards_loaded(frame):
                previous = None
                continue
            current = perceptual_hash(shop.region(frame, 99, 257, 796, 943).crop_frame(frame))
            if (
                previous is not None
                and hamming_distance(previous, current) <= 5
                and (stock := self._read_stock(frame)) is not None
            ):
                return stock
            previous = current
            self.task.sleep(0.3)
        raise WaitFailedException(self.task.tr("未能打开小铺或开启批量购买。"))

    def _read_stock(self, frame):
        """逐格识别有每日限购条的商品。仍有未识别或重复的卡片时等待下一帧。"""
        stock = {}
        for slot in shop.SLOTS:
            if not shop.daily_card(frame, slot):
                continue
            box = shop.icon_box(frame, slot)
            names = [
                name for name, icon in SEEDS.items() if self.task.find_one(icon, box=box, frame=frame, threshold=0.85)
            ]
            if len(names) != 1 or names[0] in stock:
                return None
            stock[names[0]] = slot
        return stock

    def _matches_seed(self, frame, slot, name):
        return shop.daily_card(frame, slot) and self.task.find_one(
            SEEDS[name], box=shop.icon_box(frame, slot), frame=frame, threshold=0.85
        )

    def _cart_matches(self, frame, cart):
        return (
            self._shop_visible(frame)
            and shop.batch_enabled(frame) is True
            and self._selected(frame) == set(cart)
            and all(
                self._matches_seed(frame, slot, name) and shop.same_quantity(frame, slot, mark)
                for slot, (name, mark) in cart.items()
            )
            and bool(cart) == bool(self._quantity_control(frame))
            and bool(cart) == bool(self._buy_button(frame))
        )

    def _add_seed(self, slot, name, cart):
        retry_at = 0.0
        selected_card = False
        max_at = 0.0
        previous = None
        for frame, now, blocked in self._batch_frames(10):
            if frame is None or blocked or not self._shop_visible(frame) or shop.batch_enabled(frame) is not True:
                previous = None
                continue
            selected = self._selected(frame)
            if not (card := self._matches_seed(frame, slot, name)):
                continue
            if selected == set(cart) and not max_at:
                if now >= retry_at and self._cart_matches(frame, cart):
                    if self.task.click(card) is not False:
                        selected_card = True
                    retry_at = now + 1
                continue
            if not selected_card or selected != set(cart) | {slot} or not self._quantity_control(frame):
                continue
            if not all(shop.same_quantity(frame, k, mark) for k, (_, mark) in cart.items()):
                continue
            if not shop.at_maximum(frame):
                previous = None
                if now >= max_at:
                    self.task.click(shop.region(frame, 1713, 900, 1744, 931))
                    max_at = self.task.active_time() + 1
                continue
            if previous is not None and shop.same_quantity(frame, slot, previous):
                cart[slot] = (name, previous)
                return
            previous = shop.quantity_mark(frame, slot)
        raise WaitFailedException(self.task.tr("无法核对商品或购买数量，已停止购买。"))

    def _checkout(self, cart):
        ctx = vars(self.task).get("queue_context")
        baseline = None
        submitted = False
        receipt_only = False
        retry_at = 0.0
        for frame, now, blocked in self._batch_frames(15):
            if submitted and frame is not None and self.task._ui_page_appear_in_frame(page_claim_popup, frame):
                if ctx:
                    ctx.pending_review = ""
                self.task.info_set(
                    self.task.tr("已购买种子"), ", ".join(self.task.tr(name) for name, _ in cart.values())
                )
                return
            if receipt_only:
                continue
            if frame is None or blocked:
                # 通知可能掩盖已扣款后的商品变化。提交过就只核验到账，不再补点。
                receipt_only = submitted
                continue
            # 只购买本次勾选的每日限购商品。任一数量、选中标记、上限或按钮发生变化即停止重发。
            if not cart or not self._cart_matches(frame, cart) or not shop.at_maximum(frame):
                if not submitted:
                    break
                receipt_only = True
                continue
            price, balance = recognize(self.task, shop.checkout_labels(frame))
            if not _can_pay(price, balance):
                baseline = None
                receipt_only = submitted
                continue
            if baseline != (price, balance):
                if baseline is not None:
                    if not submitted:
                        break
                    receipt_only = True
                baseline = (price, balance)
                continue
            if now >= retry_at:
                if self.task.click(self._buy_button(frame)) is not False:
                    submitted = True
                    receipt_only = not balance.isdecimal()
                    if ctx:
                        ctx.pending_review = self.task.tr("已点击购买但未确认到账，请检查背包后再运行。")
                retry_at = self.task.active_time() + 2
        if not submitted:
            raise WaitFailedException(self.task.tr("商品、数量、总价或余额未通过核对，已取消付款。"))
        raise WaitFailedException(self.task.tr("已点击购买但未确认到账，请检查背包后再运行。"))

    def _purchase(self, requested):
        self._open_shop()
        stock = self._prepare_batch()
        cart = {}
        skipped = []
        for name in requested:
            if name not in stock:
                skipped.append(self.task.tr(name))
                continue
            self._add_seed(stock[name], name, cart)
        if skipped:
            self.task.info_set(self.task.tr("未找到可购买的种子"), ", ".join(skipped))
        if cart:
            self._checkout(cart)
        for frame in self.task.loop(time_out=10):
            if frame is None or self.task.is_loading_screen(frame):
                continue
            if cart and self.task._ui_page_appear_in_frame(page_claim_popup, frame):
                self.task.click(self.task.safe_box, after_sleep=0.35)
            elif self._shop_visible(frame):
                self.task.send_key("esc", after_sleep=0.6)
            elif self.task._map_hud(frame):
                return
