"""交易站货品出售。所有物品参数都使用背包中的实际物品 ID（含品质）。"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from src.account.store import account_key
from src.data.home_orders import BACKPACK_ITEMS, SALE_PRICES, MarketEvent
from src.data.page import page_claim_popup, page_home, page_home_order, page_main, page_menu
from src.home import market, optimization
from src.home.reading import HomeReadError, item_name, recognize
from src.image import home_sales as view
from src.image.home_items import reference_frame
from src.image.stability import RegionSettle

# 国服和日服的 HOME_EXCHANGE_SELL_LIMIT。卡片单价最多五位，末单溢出不足一件。
WEEKLY_LIMIT = 10_000_000
MAX_UNIT_PRICE = 99_999


@dataclass(frozen=True, slots=True)
class _Offer:
    item: int
    name: str
    stock: int
    unit: int


@dataclass(frozen=True, slots=True)
class _Sale:
    items: dict[int, int]
    amount: int
    weekly: tuple[int, int]
    custom: bool


def _quantities(offers: dict[int, _Offer], requested: dict[int, int] | set[int], budget: int) -> dict[int, int]:
    """优先凑齐剩余额度，不能整除时求本箱最小溢出，绝不超过指定数量。"""
    prices = [offer.unit for offer in offers.values()]
    counts = [requested[k] if isinstance(requested, dict) else offer.stock for k, offer in offers.items()]
    if sum(p * n for p, n in zip(prices, counts, strict=True)) > budget:
        counts = optimization.minimum_cover(prices, counts, budget)
    return {k: n for k, n in zip(offers, counts, strict=True) if n}


def _label(text: str) -> str:
    # 数量徽标与名字同行，OCR 有时把边缘的小点读作句号。
    return item_name(text).rstrip("。、.,")


def _offer(task, image, card, item):
    name, stock, price = recognize(task, card.labels(image))
    name = _label(name)
    count = re.search(r"(\d+)$", stock)
    if not name or not count or not price.isdecimal() or not SALE_PRICES[item] <= int(price) <= MAX_UNIT_PRICE:
        return None
    return _Offer(item, name, int(count[1]), int(price))


def _visible_offers(task, image, cards, requested, require_increase):
    """读取当前页报价，切换模式后库存和卡片位置均可能改变。"""
    result = {}
    for card in cards:
        item = next((k for k in requested if card.matches(image, k, verify=True)), None)
        if item is None:
            continue
        current = _offer(task, image, card, item)
        if current is None or item in result:
            return None
        if item in require_increase and current.unit <= SALE_PRICES[item]:
            raise HomeReadError(f"Sale price did not increase for item {item}")
        if current.stock < (requested[item] if isinstance(requested, dict) else 1):
            raise HomeReadError(f"Not enough stock for item {item}")
        result[item] = (card, current)
    return result


def _cart(task, image, items, amount) -> bool:
    numbers = view.cart_numbers(image, tuple(items))
    if numbers is None:
        return False
    # 右栏总价和逐格数量同时成立，不能仅凭“放入”按钮消失判定成功。
    total, *counts = recognize(task, [image[180:234, 1531:1782], *numbers])
    return total == str(amount) and counts == [str(n) for n in items.values()]


def _weekly(task, image):
    (text,) = recognize(task, [image[1005:1039, 1500:1843]])
    if match := re.search(r"(\d+)/(\d+)$", text):
        used, limit = map(int, match.groups())
        # 校验游戏的 HOME_EXCHANGE_SELL_LIMIT，避免漏读分母中的 0 后误记整周已满。
        # 最后一单可能显示实际出售额，也可能只显示到上限。
        if limit == WEEKLY_LIMIT and used < limit + MAX_UNIT_PRICE:
            return used, limit
    return None


def _confirmation(task, image) -> str | None:
    """仅识别出售专用的确认框，不能点击其他对话框的通用确认。"""
    if image[456:496, 540:1350].mean() < 190:
        return None
    text, button = recognize(task, [image[491:539, 525:1395], image[638:687, 1164:1346]])
    labels = task.lang.home_sales.matchers_for_all_locales
    if not any(re.fullmatch(pattern, button) for pattern in labels("confirm_button")):
        return None
    for key in ("confirm_sale", "confirm_materials"):
        if any(re.search(pattern, text) for pattern in labels(key)):
            return key
    return None


class HomeSales:
    def __init__(self, task, *, expected_day=None):
        self.task = task
        self.expected_day = expected_day
        self.opened = False
        self.last_sold: dict[int, int] = {}

    @staticmethod
    def requires_increase(policies: dict[int, str]) -> frozenset[int]:
        return frozenset(k for k, mode in policies.items() if mode == "increased" and k in market.VARIABLE_PRICES)

    def eligible(self, policies: dict[int, str], *, cached_only=False) -> list[int]:
        """本轮行情缓存命中就直接筛选。盘点前即使未命中，也不为查询行情进店。"""
        floating = self.requires_increase(policies)
        if not floating:
            return list(policies)
        event = market.cached_event(self.account()) if cached_only else self.market()
        if event is None:
            return list(policies)
        return [k for k in policies if k not in floating or k in event.increased]

    def leave(self):
        """出售页不在通用页面图中。仅在看见空箱时退出，下一帧重新核对。"""
        if not self.opened:
            return
        task = self.task
        next_input = 0.0
        for frame in task.loop(12, raise_if_time_out=HomeReadError("Could not exit sales")):
            if frame is None or task.is_loading_screen(frame):
                continue
            image = reference_frame(frame)
            if view.sale_mode(image) is None:
                if any(task._ui_page_appear_in_frame(p, frame) for p in (page_home, page_home_order, page_main)):
                    return
            elif task.active_time() >= next_input and _cart(task, image, {}, 0):
                task.send_key("esc")
                next_input = task.active_time() + 0.6

    def account(self) -> str:
        window = getattr(self.task.executor.device_manager, "hwnd_window", None)
        exe = str(getattr(window, "exe_full_path", "")).lower()
        server = "jp" if exe.endswith("azurpromiliajp.exe") else "cn"
        return f"{server}:{account_key(self.task.current_account_id)}"

    def market(self) -> MarketEvent:
        """读取当期全部涨价物品。同一账号命中当期缓存时不操作游戏。"""
        if event := market.cached_event(self.account()):
            return event
        event = self.open(need_market=True)
        if event is None:
            raise HomeReadError("No verified market event")
        return event

    def price_increases(self, items: Iterable[int]) -> dict[int, bool]:
        """按背包 ID 批量查询。读不到行情时抛出异常，避免误报未涨价。"""
        ids = tuple(items)
        if any(type(i) is not int or i not in BACKPACK_ITEMS for i in ids):
            raise ValueError("Expected backpack item IDs")
        increased = self.market().increased if ids else ()
        return {item: item in increased for item in ids}

    def is_price_increased(self, item: int) -> bool:
        return self.price_increases([item])[item]

    def sell(self, items: Mapping[int, int]) -> int:
        """按实际物品 ID 定量出售一单，返回核实到账的硬币数。"""
        requested = dict(items)
        if any(type(n) is not int or n <= 0 for n in requested.values()):
            raise ValueError("Expected positive integer quantities")
        return self._sell(requested)

    def sell_max(self, items: Iterable[int], *, require_increase: frozenset[int] = frozenset()) -> int:
        """优先整堆出售，触及周上限时按需定量。last_sold 仅包含本单确认售出的数量。"""
        return self._sell(set(items), require_increase=require_increase)

    def _sell(self, requested: dict[int, int] | set[int], *, require_increase: frozenset[int] = frozenset()) -> int:
        self.last_sold = {}
        if not requested:
            return 0
        if len(requested) > 16 or any(type(item) is not int or item not in SALE_PRICES for item in requested):
            raise ValueError("Expected up to 16 sellable item IDs")
        account, day = self.account(), market.market_day()
        if self.expected_day is not None and self.expected_day != day:
            raise HomeReadError("Market refreshed before sale")
        market.check_pending(account)
        if market.weekly_full(account):
            return 0
        self.open()
        if day != market.market_day() or account != self.account():
            raise HomeReadError("Day or account changed before sale selection")
        sale = self._prepare(requested, require_increase=require_increase)
        if sale is None:
            if self.account() != account:
                raise HomeReadError("Account changed during sale")
            market.remember_weekly_full(account, day)
            return 0
        credited = self._submit(account, day, sale)
        self.last_sold = sale.items
        return credited

    def open(self, *, need_market=False) -> MarketEvent | None:
        """处理首次进入时的昨日出货结算和手记。只在需要行情且缓存未命中时主动打开手记。"""
        task = self.task
        account = self.account()
        day = market.market_day()
        event = market.cached_event(account)
        observed = None
        settled = None
        next_input = 0.0
        entered = False
        for frame in task.loop(35, raise_if_time_out=HomeReadError("Could not verify the sales page or journal")):
            if frame is None or task.is_loading_screen(frame):
                observed = settled = None
                continue
            if day != market.market_day() or account != self.account():
                raise HomeReadError("Day or account changed while entering sales")
            image = reference_frame(frame)
            now = task.active_time()
            if view.shipping_report(image):
                observed = settled = None
                if now >= next_input:
                    (button,) = recognize(task, [image[857:907, 875:1053]])
                    labels = task.lang.home_sales.matchers_for_all_locales("confirm_button")
                    if any(re.fullmatch(pattern, button) for pattern in labels):
                        task.click(964 / 1920, 882 / 1080)
                        next_input = task.active_time() + 0.6
                continue
            if current := view.journal_event(image):
                settled = None
                if observed != current:
                    observed = current
                    continue
                if event != current:
                    market.remember_event(account, day, current)
                    event = current
                if now >= next_input:
                    task.click(1814 / 1920, 186 / 1080)
                    next_input = task.active_time() + 0.6
                continue
            observed = None
            if view.sale_mode(image) is not None:
                entered = True
                if settled is None:
                    settled = now
                elif now - settled >= 0.65:
                    if event is not None or not need_market:
                        self.opened = True
                        return event
                    if now >= next_input:
                        task.click(93 / 1920, 814 / 1080)
                        next_input = task.active_time() + 1
                continue
            settled = None
            if entered or now < next_input:
                continue
            if task._ui_page_appear_in_frame(page_home_order, frame):
                task.click(91 / 1920, 950 / 1080)
            elif task._ui_page_appear_in_frame(page_home, frame):
                titles = task.lang.home_sales.matchers_for_all_locales("title")
                buttons = task.ocr(0.12, 0.75, 0.22, 0.82, frame=frame, match=titles)
                if not buttons:
                    # 客户端语言没有可用的入口文本时，走已有的看板路由。
                    if not task.ui_ensure(page_home_order):
                        raise HomeReadError("Could not enter the order board")
                    continue
                task.click(buttons[0])
            # 背包盘点后停在菜单。路由的 parent 指针仅在 ui_goto 内有效。
            elif any(task._ui_page_appear_in_frame(page, frame) for page in (page_menu, page_main)):
                if not task.ui_ensure(page_home):
                    raise HomeReadError("Could not enter home")
                continue
            else:
                continue
            next_input = task.active_time() + 1.5
        raise HomeReadError("Sales unavailable")

    def _prepare(
        self, requested: dict[int, int] | set[int], *, require_increase: frozenset[int] = frozenset()
    ) -> _Sale | None:
        """先核对周收入和本箱报价，再按当前帧重新定位。已满时保持空箱。"""
        task = self.task
        account, day = self.account(), market.market_day()
        weekly = None
        offers: dict[int, _Offer] = {}
        quantities = {}
        custom = False
        remaining = set(requested)
        placed = {}
        amount = 0
        offer = None
        adding = False
        next_input = 0.0
        settle = None
        direction = -1
        for frame in task.loop(90 + 18 * len(requested), raise_if_time_out=False):
            if frame is None or task.is_loading_screen(frame):
                settle = None
                continue
            if day != market.market_day() or account != self.account():
                raise HomeReadError("Day or account changed during sale selection")
            image = reference_frame(frame)
            mode = view.sale_mode(image)
            if mode is None:
                settle = None
                if not placed and not offer and view.journal_event(image):
                    # 位于下层的出售页可能先于首次打开动画就绪。
                    self.open(need_market=True)
                continue
            now = task.active_time()
            if view.quantity_open(image):
                settle = None
                if not offer or not mode or not custom:
                    raise HomeReadError("Unexpected quantity panel")
                cards = [c for c in view.sale_cards(image) if c.selected(image)]
                if len(cards) != 1 or not cards[0].matches(image, offer.item):
                    continue
                if _offer(task, image, cards[0], offer.item) != offer or now < next_input:
                    continue
                name, value, income = recognize(
                    task, [image[366:404, 1354:1664], image[646:682, 1468:1565], image[447:489, 1498:1667]]
                )
                if _label(name) != offer.name or not value.isdecimal():
                    continue
                quantity = quantities[offer.item]
                if int(value) == quantity:
                    if income != str(quantity * offer.unit):
                        continue
                    task.click(1515 / 1920, 732 / 1080)
                    adding = True
                elif adding:
                    continue
                elif view.quantity_selected(image):
                    for digit in str(quantity):
                        task.send_key(digit, after_sleep=0.04)
                    task.send_key("enter")
                else:
                    task.click(1516 / 1920, 663 / 1080)
                next_input = task.active_time() + 0.45
                continue

            if offer and (adding or not custom):
                # 最大模式点击卡片就会放入整堆，必须先检查右栏，不能复用重排前的坐标。
                quantity = quantities[offer.item]
                target = {**placed, offer.item: quantity}
                updated = amount + quantity * offer.unit
                if _cart(task, image, target, updated):
                    placed, amount = target, updated
                    remaining.remove(offer.item)
                    offer = None
                    adding = False
                    settle = None
                    if not remaining:
                        # 最优组合中少卖任何一件都达不到上限。提交前再按实际装箱金额校验。
                        if weekly is None or weekly[0] + amount - min(offers[k].unit for k in placed) >= weekly[1]:
                            raise HomeReadError("Unnecessary items in the final weekly sale")
                        return _Sale(placed, amount, weekly, custom)
                    continue
                if adding:
                    continue

            # 最大模式下若点击被吞，只有原箱、原货品和原库存都未变才允许补点。
            sample = image[285:855:4, 660:1300:4]
            planning = not placed and not offer
            if settle is None:
                settle = RegionSettle(sample, now, settle_seconds=0.10, min_wait=0)
                if planning:
                    weekly = _weekly(task, image)
            if not settle.update(sample, now) or now < next_input:
                continue
            if planning and view.cart_numbers(image, ()) is None:
                raise HomeReadError("The shipping box must be empty before a sale")
            if not _cart(task, image, placed, amount):
                continue
            cards = view.sale_cards(image)
            found = None
            if planning:
                current_weekly = _weekly(task, image)
                if not current_weekly or current_weekly != weekly:
                    weekly = current_weekly
                    continue
                used, limit = current_weekly
                if used >= limit:
                    return None
                if not cards:
                    continue
                visible = _visible_offers(task, image, cards, requested, require_increase)
                if visible is None:
                    continue
                # 仅保存报价，不保存滚动前的卡片位置。首次装箱前按新帧更新计划。
                offers.update({k: value for k, (_, value) in visible.items()})
                if len(offers) == len(requested):
                    if not quantities:
                        direction = -1
                    quantities = _quantities(offers, requested, limit - used)
                    custom = isinstance(requested, dict) or any(n != offers[k].stock for k, n in quantities.items())
                    remaining = set(quantities)
                    found = next(((k, card) for k, (card, _) in visible.items() if k in remaining), None)
            elif cards:
                candidates = (offer.item,) if offer else remaining
                found = next(((k, c) for c in cards for k in candidates if c.matches(image, k, verify=True)), None)
            if quantities and mode != custom:
                task.click((1197 if custom else 1067) / 1920, 220 / 1080)
                next_input = task.active_time() + 0.5
                continue
            if not cards:
                continue
            if found:
                item, card = found
                if not planning and _offer(task, image, card, item) != offers[item]:
                    continue
                offer = offers[item]
                task.click((card.right - 120) / 1920, (card.top + 60) / 1080)
            elif offer:
                continue
            else:
                if settle.bounced(sample):
                    if direction > 0:
                        break
                    direction = 1
                task.scroll_relative(0.46, 0.56, direction * 10)
            settle = RegionSettle(sample, task.active_time(), min_wait=0.55)
            next_input = task.active_time() + 0.25
        raise HomeReadError(f"Could not verify sale selection for {remaining}")

    def _submit(self, account: str, day: str, sale: _Sale) -> int:
        """一次出售可能跳过确认框。任何结算迹象都会永久停止本单的提交输入。"""
        task = self.task
        placed, amount = sale.items, sale.amount
        used, limit = sale.weekly
        expected = used + amount
        icons = []
        submitted = False
        confirming = False
        settling = False
        credited_at = None
        credited_weekly = None
        next_input = 0.0
        for frame in task.loop(25, raise_if_time_out=False):
            if frame is None or task.is_loading_screen(frame):
                credited_at = None
                if not submitted:
                    icons = []
                continue
            if day != market.market_day() or account != self.account():
                raise HomeReadError("Day or account changed during sale")
            image = reference_frame(frame)
            now = task.active_time()
            mode = view.sale_mode(image)
            if mode is None:
                credited_at = None
                if not submitted:
                    icons = []
                    continue
                if task._ui_page_appear_in_frame(page_claim_popup, frame):
                    settling = True
                    if now >= next_input:
                        task.handle_claim_popup(frame)
                        next_input = task.active_time() + 0.6
                elif not settling and _confirmation(task, image):
                    confirming = True
                    if now >= next_input:
                        task.click(1253 / 1920, 663 / 1080)
                        next_input = task.active_time() + 1
                continue

            weekly = _weekly(task, image)
            if submitted and weekly and weekly != sale.weekly:
                # 收入和空箱可能分帧更新。出现任一结算迹象就停止提交，继续核验。
                settling = True
            if submitted and weekly in ((expected, limit), (min(expected, limit), limit)) and _cart(task, image, {}, 0):
                # 收入可能先更新，再显示「获得」。关闭后仍须重新验证空箱和同一笔周收入。
                if credited_at is None or credited_weekly != weekly:
                    credited_at = now
                    credited_weekly = weekly
                elif now - credited_at >= 1.2:
                    if weekly[0] >= limit:
                        market.remember_weekly_full(account, day)
                    market.finish_sale(account)
                    if ctx := vars(task).get("queue_context"):
                        ctx.pending_review = ""
                    return weekly[0] - used
                continue
            credited_at = None
            if settling or confirming:
                # 弹窗已退场，原来的确认框或出售按钮再出现也不能重放。
                settling = True
                continue
            if mode != sale.custom or view.quantity_open(image) or not weekly or not _cart(task, image, placed, amount):
                settling = submitted
                if not submitted:
                    icons = []
                continue
            if weekly != sale.weekly:
                raise HomeReadError("Weekly income changed during sale")
            if not icons:
                icons = view.cart_icons(image, len(placed))
                if not view.verify_icons(icons, placed):
                    raise HomeReadError("Ambiguous items in the shipping box")
                continue
            if not view.unchanged_icons(image, icons):
                raise HomeReadError("Goods changed during sale")
            if now >= next_input:
                if not submitted:
                    market.begin_sale(account, placed, amount, weekly_before=used)
                    if ctx := vars(task).get("queue_context"):
                        ctx.pending_review = task.tr("出售结果待核对")
                    submitted = True
                task.click(1582 / 1920, 875 / 1080)
                next_input = task.active_time() + 1
        raise HomeReadError(
            "Could not verify sale proceeds" if submitted else "Could not verify sale before submission"
        )
