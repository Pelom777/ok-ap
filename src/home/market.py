"""按交易站行情的刷新周期复用行商手记。未核实的出售单独保留，不能随行情过期。"""

import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

from PySide6.QtCore import QLockFile

from src.core.user_data import HOME_MARKET_FILE, HOME_SALE_PENDING_FILE
from src.data.home_orders import MARKET_EVENTS, MarketEvent
from src.home.reading import HomeReadError
from src.workshop.store import atomic_write

# 国服 00:00（UTC+8）与日服 01:00（UTC+9）同时更新行情，统一按北京时间切日。
MARKET_ZONE = timezone(timedelta(hours=8))
MINUTES_PER_DAY = 24 * 60
VARIABLE_PRICES = frozenset().union(*(event.increased for event in MARKET_EVENTS.values()))


def market_day(now: datetime | None = None) -> str:
    """行情比日常任务早四小时刷新。"""
    return (now or datetime.now(UTC)).astimezone(MARKET_ZONE).date().isoformat()


@dataclass
class SaleWindow:
    """仅在家园每日或本次队列运行期间检查，每个行情周期最多一次。"""

    account: str
    items: tuple[int, ...]
    policy: str
    minutes_before_reset: int
    attempted: str = ""

    def next_at(self, now: float) -> float:
        local = datetime.fromtimestamp(now, MARKET_ZONE)
        midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
        reset = midnight + timedelta(days=2 if self.attempted == market_day(local) else 1)
        return (reset - timedelta(minutes=self.minutes_before_reset)).timestamp()

    def claim(self, now: float) -> bool:
        if self.next_at(now) > now:
            return False
        day = market_day(datetime.fromtimestamp(now, UTC))
        with _edit(HOME_MARKET_FILE) as data:
            if day != market_day():
                return False
            _reset_day(data, day)
            accounts = data.setdefault("timed_sales", [])
            fresh = self.account not in accounts
            if fresh:
                accounts.append(self.account)
        self.attempted = day
        return fresh


def _reset_day(data, day):
    if data.get("day") != day:
        # 周出售记录跨行情日保留，定时收菜和手记仍按日刷新。
        data.update(day=day, events={}, timed_sales=[])
    if not isinstance(data.get("events"), dict):
        data["events"] = {}


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError:
        data = None
    if isinstance(data, dict):
        return data
    if path == HOME_MARKET_FILE:
        return {}
    raise HomeReadError(f"Invalid pending sale file: {path}")


@contextmanager
def _edit(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(path) + ".lock")
    if not lock.tryLock(3000):
        raise BlockingIOError(str(path))
    try:
        data = _read(path)
        yield data
        atomic_write(path, json.dumps(data, ensure_ascii=False).encode())
    finally:
        lock.unlock()


def cached_event(account: str) -> MarketEvent | None:
    data = _read(HOME_MARKET_FILE)
    events = data.get("events")
    if data.get("day") != market_day() or not isinstance(events, dict):
        return None
    key = events.get(account)
    return MARKET_EVENTS.get(key) if type(key) is int else None


def remember_event(account: str, day: str, event: MarketEvent) -> None:
    with _edit(HOME_MARKET_FILE) as data:
        if day != market_day():
            raise HomeReadError("Market refreshed while reading the journal")
        _reset_day(data, day)
        data["events"][account] = event.event_id


def _week_start(day: str) -> str:
    local = date.fromisoformat(day)
    return (local - timedelta(days=local.weekday())).isoformat()


def weekly_full(account: str) -> bool:
    """按行情时区的周一零点换周，不受跨月、跨年或每日手记刷新的影响。"""
    weeks = _read(HOME_MARKET_FILE).get("weekly_full")
    return isinstance(weeks, dict) and weeks.get(account) == _week_start(market_day())


def remember_weekly_full(account: str, day: str) -> None:
    with _edit(HOME_MARKET_FILE) as data:
        if day != market_day():
            raise HomeReadError("Market refreshed while checking weekly sales")
        if not isinstance(data.get("weekly_full"), dict):
            data["weekly_full"] = {}
        data["weekly_full"][account] = _week_start(day)


def check_pending(account: str) -> None:
    if account in _read(HOME_SALE_PENDING_FILE):
        raise HomeReadError(f"Review the previous sale in {HOME_SALE_PENDING_FILE} before selling again")


def begin_sale(account: str, items: dict[int, int], amount: int, *, weekly_before: int) -> None:
    """提交前写一次，吞输入重试复用同一笔。进程中断也不能自动重放。"""
    with _edit(HOME_SALE_PENDING_FILE) as data:
        if account in data:
            raise HomeReadError("Sale already pending")
        data[account] = {
            "time": datetime.now(UTC).isoformat(),
            "items": items,
            "amount": amount,
            "weekly_before": weekly_before,
        }


def finish_sale(account: str) -> None:
    with _edit(HOME_SALE_PENDING_FILE) as data:
        del data[account]
