"""Search and display backpack stacks, forgeable equipment, and recipe choices."""

from __future__ import annotations

import math
import threading
import unicodedata
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ok.ui.qt.kit.icons import icon as kit_icon
from ok.ui.qt.kit.inputs import ComboBox
from ok.ui.qt.kit.theme import theme
from PySide6.QtCore import (
    QAbstractListModel,
    QCoreApplication,
    QEvent,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QPoint,
    QRect,
    QRectF,
    QSignalBlocker,
    QSize,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFocusEvent,
    QFont,
    QFontMetrics,
    QIcon,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QApplication,
    QFrame,
    QLabel,
    QListView,
    QScrollBar,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionComboBox,
    QStyleOptionViewItem,
    QStylePainter,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from src.data.home_buildings import ITEM_DIR
from src.data.home_forging import EQUIPMENT_TARGETS_BY_ID, forging_recipe_label
from src.data.home_orders import (
    BACKPACK_ITEMS,
    FOOD_PRIORITIES,
    PARTICLE_IDS,
    TERMINAL_RECIPES,
    item_rarity,
    item_tab,
    output_ids,
)
from src.data.home_recipes import FORGING_RECIPES_BY_ID, RECIPES_BY_ID
from src.home.terminal import available_stock

KEY = Qt.ItemDataRole.UserRole
_CARD_ICON_LOGICAL = 54
_COMBO_ICON_LOGICAL = 20
_ICON_CACHE_LIMIT = 1024
_ELIDED_CACHE_LIMIT = 2048

_ICON_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="home-icon")
_PINYIN_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="home-pinyin")
_PINYIN_LOCK = threading.Lock()
_WARMED_CHARS: set[str] = set()
_INVALID_INDEX = QModelIndex()
type _ModelIndex = QModelIndex | QPersistentModelIndex

_STORE_APP_REF: weakref.ref[QCoreApplication] | None = None
_STORE_INSTANCE: IconStore | None = None


def _normalize(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).casefold().split()).replace("ü", "v")


def _has_ascii_letter(text: str) -> bool:
    return any("a" <= c <= "z" for c in text)


@lru_cache(maxsize=4096)
def _char_syllables(char: str) -> tuple[str, ...]:
    if char.isascii():
        return (char,)
    from pypinyin import Style, pinyin

    return tuple(dict.fromkeys((char, *pinyin(char, style=Style.NORMAL, heteronym=True, strict=False)[0])))


def _matches_normalized(norm_name: str, norm_query: str, *, use_pinyin: bool) -> bool:
    if not norm_query or norm_query in norm_name:
        return True
    if not use_pinyin:
        return False
    qlen = len(norm_query)
    positions: set[int] = set()
    for char in norm_name:
        options = _char_syllables(char)
        positions.add(0)
        next_positions: set[int] = set()
        for start in positions:
            for syllable in options:
                for end, letter in enumerate(syllable, start + 1):
                    if norm_query[end - 1] != letter:
                        break
                    if end == qlen:
                        return True
                    next_positions.add(end)
        positions = next_positions
    return False


def matches_item(name: str, query: str, *, chinese: bool) -> bool:
    """Allow any syllable prefix, including initials and literal Chinese, in one search."""
    norm_query = _normalize(query)
    if not norm_query:
        return True
    norm_name = _normalize(name)
    return _matches_normalized(norm_name, norm_query, use_pinyin=chinese and _has_ascii_letter(norm_query))


def warm_pinyin_async(names: Iterable[str]) -> None:
    """Preload pypinyin and warm character syllable entries off the UI thread."""
    chars: list[str] = []
    with _PINYIN_LOCK:
        for name in names:
            for char in _normalize(name):
                if not char.isascii() and char not in _WARMED_CHARS:
                    _WARMED_CHARS.add(char)
                    chars.append(char)
    if not chars:
        return

    def _run(batch: list[str]) -> None:
        for ch in batch:
            _char_syllables(ch)

    _PINYIN_POOL.submit(_run, chars)


_GRADE_PREFIXES = ("普通", "优质", "卓越", "完美", "臻品")


def backpack_item_name(widget, key: int) -> str:
    """Return a backpack item's pure localized name without any rendered star suffix."""
    item = BACKPACK_ITEMS[key]
    raw = item.name
    label = widget.tr(raw)
    if label == raw and item.grade and raw.startswith(_GRADE_PREFIXES):
        base = raw[2:]
        translated_base = widget.tr(base)
        if translated_base != base:
            label = translated_base
    return label


def item_grade(key: int) -> int:
    return BACKPACK_ITEMS[key].grade if key in BACKPACK_ITEMS else 0


def format_graded_name(name: str, grade: int) -> str:
    return f"{name} · {grade}★" if grade else name


def backpack_item_names(widget, keys: Iterable[int] | None = None) -> dict[int, str]:
    target_keys = BACKPACK_ITEMS if keys is None else keys
    return {key: backpack_item_name(widget, key) for key in target_keys}


def equipment_item_names(widget, keys: Iterable[int] | None = None) -> dict[int, str]:
    target_keys = EQUIPMENT_TARGETS_BY_ID if keys is None else keys
    return {key: widget.tr(EQUIPMENT_TARGETS_BY_ID[key].item.name) for key in target_keys}


def priority_names(widget) -> dict[int, str]:
    high = widget.tr("优先高品质食材")
    low = widget.tr("优先低品质食材")
    return {
        key: widget.tr(TERMINAL_RECIPES[key].name) + " · " + (high if priority == "high" else low)
        for key, priority in FOOD_PRIORITIES.items()
    }


def icon_path(key: int) -> Path:
    if key in EQUIPMENT_TARGETS_BY_ID:
        icon_name = EQUIPMENT_TARGETS_BY_ID[key].item.icon
        assert icon_name is not None
        return ITEM_DIR / icon_name
    return BACKPACK_ITEMS[output_ids(key)[0]].icon


@lru_cache(maxsize=512)
def _path_icon(path: Path) -> QIcon:
    return QIcon(str(path))


@lru_cache(maxsize=1)
def _generic_particle_icon() -> QIcon:
    image = QImage(str(BACKPACK_ITEMS[min(PARTICLE_IDS)].icon)).convertToFormat(QImage.Format.Format_ARGB32)
    if image.isNull():
        return QIcon()
    for y in range(image.height()):
        for x in range(image.width()):
            color = image.pixelColor(x, y)
            if not color.alpha():
                continue
            tone = min(255, round(max(color.red(), color.green(), color.blue()) * 0.72 + 72))
            image.setPixelColor(x, y, QColor(tone, tone, tone, color.alpha()))
    return QIcon(QPixmap.fromImage(image))


def forging_recipe_icon(icon_name: str | None) -> QIcon:
    if not icon_name:
        return QIcon()
    return _path_icon(ITEM_DIR / icon_name)


def item_icon(key: int) -> QIcon:
    if key == -1:
        return _generic_particle_icon()
    return _path_icon(icon_path(key))


def recipe_icon(key: int | str) -> QIcon:
    if isinstance(key, str):
        return QIcon()
    if forging := FORGING_RECIPES_BY_ID.get(key):
        return forging_recipe_icon(forging.icon)
    if recipe := RECIPES_BY_ID.get(key):
        if recipe.icon:
            return _path_icon(ITEM_DIR / recipe.icon)
        for product in recipe.products:
            if product.item.item_id in BACKPACK_ITEMS:
                return item_icon(product.item.item_id)
    return QIcon()


def _scaled_pixels(logical_size: int, dpr: float) -> int:
    return max(logical_size, math.ceil(logical_size * max(1.0, dpr)))


def _decode_icon_image(path: Path, pixel_size: int) -> QImage | None:
    image = QImage(str(path))
    if image.isNull():
        return None
    if image.width() != pixel_size or image.height() != pixel_size:
        image = image.scaled(
            pixel_size,
            pixel_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    return image


class IconStore(QObject):
    """Path-deduplicated, DPR-aware asynchronous QPixmap/QIcon cache with viewport-first scheduling."""

    _decoded = Signal(object, int, object)

    def __init__(self, parent: QObject | None = None, *, max_workers: int = 4) -> None:
        super().__init__(parent)
        self._max_workers = max(1, max_workers)
        self._pixmaps: OrderedDict[tuple[Path, int], QPixmap] = OrderedDict()
        self._icons: OrderedDict[tuple[Path, int], QIcon] = OrderedDict()
        self._placeholders: dict[int, QIcon] = {}
        self._failed: set[tuple[Path, int]] = set()
        self._lock = threading.Lock()
        self._pending: OrderedDict[tuple[Path, int], None] = OrderedDict()
        self._in_flight: dict[tuple[Path, int], int] = {}
        self._active_workers = 0
        self._generation = 0
        self._dirty_tokens: set[tuple[Path, int]] = set()
        self._subscribers: dict[int, tuple[weakref.ref[QObject], Callable[[frozenset[tuple[Path, int]]], None]]] = {}
        self._next_sub_id = 0
        self._notify_timer = QTimer(self)
        self._notify_timer.setSingleShot(True)
        self._notify_timer.setInterval(16)
        self._notify_timer.timeout.connect(self._flush_notifications)
        self._decoded.connect(self._on_decoded, Qt.ConnectionType.QueuedConnection)

    def subscribe(self, owner: QObject, callback: Callable[[frozenset[tuple[Path, int]]], None]) -> int:
        self._next_sub_id += 1
        sub_id = self._next_sub_id
        self._subscribers[sub_id] = (weakref.ref(owner), callback)
        owner.destroyed.connect(lambda _=None, sid=sub_id: self.unsubscribe(sid))
        return sub_id

    def unsubscribe(self, sub_id: int) -> None:
        self._subscribers.pop(sub_id, None)

    def pixmap(self, path: Path, pixel_size: int) -> QPixmap | None:
        token = (path, pixel_size)
        pm = self._pixmaps.get(token)
        if pm is not None:
            self._pixmaps.move_to_end(token)
        return pm

    def icon(self, path: Path, pixel_size: int) -> QIcon | None:
        token = (path, pixel_size)
        cached = self._icons.get(token)
        if cached is not None:
            self._icons.move_to_end(token)
            return cached
        pm = self.pixmap(path, pixel_size)
        if pm is None:
            return None
        wrapped = QIcon(pm)
        self._icons[token] = wrapped
        while len(self._icons) > _ICON_CACHE_LIMIT:
            self._icons.popitem(last=False)
        return wrapped

    def placeholder_icon(self, logical_size: int) -> QIcon:
        cached = self._placeholders.get(logical_size)
        if cached is None:
            pm = QPixmap(logical_size, logical_size)
            pm.fill(Qt.GlobalColor.transparent)
            cached = QIcon(pm)
            self._placeholders[logical_size] = cached
        return cached

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._pending or self._in_flight)

    def clear_pending(self) -> None:
        with self._lock:
            self._pending.clear()

    def clear_cache(self) -> None:
        with self._lock:
            self._generation += 1
            self._pending.clear()
            self._in_flight.clear()
        self._pixmaps.clear()
        self._icons.clear()
        self._failed.clear()
        self._dirty_tokens.clear()

    def request(self, path: Path, pixel_size: int, *, high_priority: bool = True) -> None:
        token = (path, pixel_size)
        if token in self._pixmaps or token in self._failed:
            return
        with self._lock:
            if token in self._in_flight:
                return
            if token in self._pending:
                if high_priority:
                    self._pending.move_to_end(token, last=False)
                return
            self._pending[token] = None
            if high_priority:
                self._pending.move_to_end(token, last=False)
            self._pump_locked()

    def _pump_locked(self) -> None:
        while self._active_workers < self._max_workers and self._pending:
            token, _ = self._pending.popitem(last=False)
            gen = self._generation
            self._in_flight[token] = gen
            self._active_workers += 1
            _ICON_POOL.submit(self._worker_loop, token, gen)

    def _worker_loop(self, token: tuple[Path, int], gen: int) -> None:
        current: tuple[Path, int] | None = token
        current_gen = gen
        while current is not None:
            path, pixel_size = current
            image: QImage | None = None
            try:
                image = _decode_icon_image(path, pixel_size)
            except Exception:
                image = None
            delivered = False
            if isValid(self):
                with suppress(RuntimeError):
                    self._decoded.emit(path, pixel_size, (current_gen, image))
                    delivered = True
            with self._lock:
                if (not delivered or current_gen != self._generation) and self._in_flight.get(current) == current_gen:
                    del self._in_flight[current]
                if not isValid(self) or not self._pending:
                    self._active_workers -= 1
                    return
                current, _ = self._pending.popitem(last=False)
                current_gen = self._generation
                self._in_flight[current] = current_gen

    @Slot(object, int, object)
    def _on_decoded(self, path: Path, pixel_size: int, payload: tuple[int, QImage | None]) -> None:
        gen, image = payload
        token = (path, pixel_size)
        with self._lock:
            if self._in_flight.get(token) == gen:
                del self._in_flight[token]
            if gen != self._generation:
                return
        if image is not None and not image.isNull():
            pm = QPixmap.fromImage(image)
            self._pixmaps[token] = pm
            self._pixmaps.move_to_end(token)
            while len(self._pixmaps) > _ICON_CACHE_LIMIT:
                evicted, _ = self._pixmaps.popitem(last=False)
                self._icons.pop(evicted, None)
            self._dirty_tokens.add(token)
            if not self._notify_timer.isActive():
                self._notify_timer.start()
        else:
            self._failed.add(token)

    def _flush_notifications(self) -> None:
        if not self._dirty_tokens:
            return
        batch = frozenset(self._dirty_tokens)
        self._dirty_tokens.clear()
        dead: list[int] = []
        for sub_id, (owner_ref, callback) in list(self._subscribers.items()):
            owner = owner_ref()
            if owner is None or not isValid(owner):
                dead.append(sub_id)
                continue
            callback(batch)
        for sub_id in dead:
            self._subscribers.pop(sub_id, None)


def icon_store() -> IconStore:
    global _STORE_APP_REF, _STORE_INSTANCE
    app = QCoreApplication.instance()
    if (
        _STORE_INSTANCE is not None
        and isValid(_STORE_INSTANCE)
        and ((_STORE_APP_REF is None and app is None) or (_STORE_APP_REF is not None and _STORE_APP_REF() is app))
    ):
        return _STORE_INSTANCE
    store = IconStore(app)
    if app is not None:
        app.aboutToQuit.connect(store.clear_pending)
        _STORE_APP_REF = weakref.ref(app)
    else:
        _STORE_APP_REF = None
    _STORE_INSTANCE = store
    return store


class _CardPaintCache(QObject):
    """Cache resolved theme colors, pens, brushes, card fonts, and elided labels."""

    _ROLES = ("surface", "control_hover", "accent", "border", "text", "text_secondary", "success", "warning", "danger")
    _FONT_SPECS = ((11, False), (11, True), (12, True), (13, False), (13, True), (16, True))

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._theme_valid = False
        self._font_family: str | None = None
        self.colors: dict[str, QColor] = {}
        self.surface_brush = QBrush()
        self.hover_brush = QBrush()
        self.placeholder_brush = QBrush()
        self.border_pen = QPen()
        self.hover_pen = QPen()
        self.selected_pen = QPen()
        self.fonts: dict[tuple[int, bool], QFont] = {}
        self.metrics: dict[tuple[int, bool], QFontMetrics] = {}
        self._elided: OrderedDict[tuple[str, int, bool, int], str] = OrderedDict()
        theme.changed.connect(self.invalidate_theme)

    @Slot()
    def invalidate_theme(self) -> None:
        self._theme_valid = False

    def ensure(self, base_font: QFont) -> None:
        if not self._theme_valid:
            colors = {role: theme.color(role) for role in self._ROLES}
            self.colors = colors
            self.surface_brush = QBrush(colors["surface"])
            self.hover_brush = QBrush(colors["control_hover"])
            placeholder = QColor(colors["border"])
            placeholder.setAlpha(72)
            self.placeholder_brush = QBrush(placeholder)
            self.border_pen = QPen(colors["border"], 1)
            self.hover_pen = QPen(colors["accent"], 1)
            self.selected_pen = QPen(colors["accent"], 1.5)
            self._theme_valid = True
        family = base_font.family()
        if family != self._font_family:
            self._font_family = family
            self.fonts.clear()
            self.metrics.clear()
            self._elided.clear()
            for size, bold in self._FONT_SPECS:
                font = QFont(base_font)
                font.setPixelSize(size)
                font.setBold(bold)
                self.fonts[(size, bold)] = font
                self.metrics[(size, bold)] = QFontMetrics(font)

    def elided_text(self, text: str, size: int, bold: bool, width: int) -> str:
        key = (text, size, bold, width)
        cached = self._elided.get(key)
        if cached is not None:
            return cached
        result = self.metrics[(size, bold)].elidedText(text, Qt.TextElideMode.ElideRight, width)
        self._elided[key] = result
        if len(self._elided) > _ELIDED_CACHE_LIMIT:
            self._elided.popitem(last=False)
        return result


def _paint_card_frame(
    painter: QPainter,
    option,
    path: Path,
    cache: _CardPaintCache,
    store: IconStore,
) -> tuple[QRect, int]:
    selected = bool(option.state & QStyle.StateFlag.State_Selected)
    hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
    box = option.rect.adjusted(4, 4, -4, -4)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.setBrush(cache.hover_brush if hover else cache.surface_brush)
    painter.setPen(cache.selected_pen if selected else (cache.hover_pen if hover else cache.border_pen))
    painter.drawRoundedRect(box, 10, 10)
    x, y = box.center().x(), box.y()
    device = painter.device()
    dpr = device.devicePixelRatioF() if device is not None else 1.0
    pixel_size = _scaled_pixels(_CARD_ICON_LOGICAL, dpr)
    pixmap = store.pixmap(path, pixel_size)
    icon_rect = QRect(x - 27, y + 7, _CARD_ICON_LOGICAL, _CARD_ICON_LOGICAL)
    if pixmap is not None:
        painter.drawPixmap(icon_rect, pixmap)
    else:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(cache.placeholder_brush)
        painter.drawRoundedRect(QRect(x - 21, y + 13, 42, 42), 8, 8)
        store.request(path, pixel_size, high_priority=True)
    return box, y


def _draw_card_label(
    painter: QPainter,
    cache: _CardPaintCache,
    rect: QRect,
    text: str,
    role: str,
    size: int,
    strong: bool = False,
    align: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignCenter,
) -> None:
    painter.setFont(cache.fonts[(size, strong)])
    painter.setPen(cache.colors[role])
    painter.drawText(rect, align, cache.elided_text(text, size, strong, rect.width()))


@dataclass(frozen=True, slots=True)
class _StackRow:
    key: int
    name: str
    display_name: str
    grade_text: str
    craftable: bool
    count: int | None
    bottom_text: str
    bottom_role: str
    bottom_size: int
    craft_word: str
    inventory_label: str
    icon_path: Path
    norm_name: str
    norm_raw_name: str
    is_priority: bool
    tab: int
    rarity: int
    buildings: frozenset[str]


@dataclass(frozen=True, slots=True)
class _EquipRow:
    key: int
    name: str
    slot_id: int
    rarity: int
    slot_label: str
    raw_group: str
    localized_group: str
    known: int | None
    req_qty: int | None
    req_done: int
    bottom_text: str
    bottom_role: str
    bottom_size: int
    recipe_label: str
    counted_label: str
    primary_label: str
    qty_label: str
    icon_path: Path
    norm_terms: tuple[str, ...]


class _BaseCardModel(QAbstractListModel):
    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._all_rows: list = []
        self._visible_rows: list = []
        self._key_to_row: dict[int, int] = {}
        self._data_gen = 0
        self._applied_filter_gen = -1
        self._filter_spec: tuple | None = None

    def rowCount(self, parent: _ModelIndex = _INVALID_INDEX) -> int:
        return 0 if parent.isValid() else len(self._visible_rows)

    def total_count(self) -> int:
        return len(self._all_rows)

    @property
    def visible_rows(self) -> list:
        return self._visible_rows

    def row_at(self, row: int):
        return self._visible_rows[row]

    def row_for_key(self, key: int) -> int:
        return self._key_to_row.get(key, -1)

    def _rebuild_key_index(self) -> None:
        self._key_to_row = {row.key: idx for idx, row in enumerate(self._visible_rows)}

    def _commit_visible(self, new_rows: list) -> bool:
        """Return True if model structure reset, False if updated in-place."""
        old_rows = self._visible_rows
        if len(new_rows) == len(old_rows) and all(a.key == b.key for a, b in zip(old_rows, new_rows, strict=True)):
            if new_rows != old_rows:
                self._visible_rows = new_rows
                if new_rows:
                    self.dataChanged.emit(self.index(0), self.index(len(new_rows) - 1))
            return False
        self.beginResetModel()
        self._visible_rows = new_rows
        self._rebuild_key_index()
        self.endResetModel()
        return True

    def _matches_row(self, row, filter_spec: tuple) -> bool:
        raise NotImplementedError

    def set_all_rows(self, rows: list) -> bool:
        self._all_rows = rows
        self._data_gen += 1
        if self._filter_spec is None:
            new_visible = list(rows)
        else:
            new_visible = [row for row in rows if self._matches_row(row, self._filter_spec)]
        self._applied_filter_gen = self._data_gen
        return self._commit_visible(new_visible)

    def apply_filter(self, filter_spec: tuple) -> tuple[int, bool]:
        """Return (visible_count, filter_changed)."""
        if filter_spec == self._filter_spec and self._applied_filter_gen == self._data_gen:
            return len(self._visible_rows), False
        filter_changed = filter_spec != self._filter_spec
        self._filter_spec = filter_spec
        self._applied_filter_gen = self._data_gen
        new_visible = [row for row in self._all_rows if self._matches_row(row, filter_spec)]
        self._commit_visible(new_visible)
        return len(self._visible_rows), filter_changed


class _StackModel(_BaseCardModel):
    def data(self, index: _ModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self._visible_rows)):
            return None
        row: _StackRow = self._visible_rows[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return row.name
        if role == KEY:
            return row.key
        if role == Qt.ItemDataRole.ToolTipRole:
            title = f"{row.name} · {row.grade_text}" if row.grade_text else row.name
            tip = [title]
            if not row.is_priority:
                tip.append(row.inventory_label + "  " + (str(row.count) if row.count is not None else "—"))
            if row.craftable:
                tip.append(row.craft_word)
            return "  ·  ".join(tip)
        return None

    def _matches_row(self, row: _StackRow, filter_spec: tuple) -> bool:
        norm_query, chinese, use_pinyin, mode, category_tabs, building, rarity = filter_spec
        if mode == 1 and not row.craftable:
            return False
        if mode == 2 and not row.count:
            return False
        if category_tabs and row.tab not in category_tabs:
            return False
        if building and building not in row.buildings:
            return False
        if rarity is not None and row.rarity != rarity:
            return False
        if not norm_query:
            return True
        if _matches_normalized(row.norm_name, norm_query, use_pinyin=use_pinyin):
            return True
        return bool(
            chinese and row.norm_raw_name and _matches_normalized(row.norm_raw_name, norm_query, use_pinyin=use_pinyin)
        )


class _EquipModel(_BaseCardModel):
    def data(self, index: _ModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self._visible_rows)):
            return None
        row: _EquipRow = self._visible_rows[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return row.name
        if role == KEY:
            return row.key
        if role == Qt.ItemDataRole.ToolTipRole:
            tip = [
                row.name,
                row.slot_label,
                row.localized_group,
                f"{row.counted_label}  {row.known if row.known is not None else '—'}",
                f"{row.primary_label}  {row.recipe_label}",
            ]
            if row.req_qty is not None:
                tip.append(f"{row.qty_label}  {row.req_done} / {row.req_qty}")
            return "  ·  ".join(tip)
        return None

    def _matches_row(self, row: _EquipRow, filter_spec: tuple) -> bool:
        norm_query, _chinese, use_pinyin, slot_filter, group_filter, rarity_filter = filter_spec
        if slot_filter and row.slot_id != slot_filter:
            return False
        if group_filter and row.raw_group != group_filter:
            return False
        if rarity_filter and row.rarity != rarity_filter:
            return False
        if not norm_query:
            return True
        return any(_matches_normalized(term, norm_query, use_pinyin=use_pinyin) for term in row.norm_terms)


class _StackDelegate(QStyledItemDelegate):
    def __init__(self, view: _CardGrid, cache: _CardPaintCache, store: IconStore) -> None:
        super().__init__(view)
        self._view = view
        self._cache = cache
        self._store = store

    def sizeHint(self, option, index) -> QSize:
        return self._view.gridSize()

    def paint(self, painter: QPainter, option, index: _ModelIndex) -> None:
        row: _StackRow = self._view._card_model.row_at(index.row())
        self._cache.ensure(option.font)
        painter.save()
        box, y = _paint_card_frame(painter, option, row.icon_path, self._cache, self._store)
        if row.craftable:
            _draw_card_label(painter, self._cache, QRect(box.right() - 21, y + 3, 18, 18), "+", "accent", 16, True)
        if row.grade_text:
            _draw_card_label(
                painter, self._cache, QRect(box.right() - 24, y + 25, 24, 18), row.grade_text, "warning", 11, True
            )
        _draw_card_label(painter, self._cache, box.adjusted(5, 59, -5, -27), row.display_name, "text", 13)
        _draw_card_label(
            painter,
            self._cache,
            box.adjusted(3, 80, -3, -5),
            row.bottom_text,
            row.bottom_role,
            row.bottom_size,
            True,
        )
        painter.restore()


class _EquipDelegate(QStyledItemDelegate):
    def __init__(self, view: _CardGrid, cache: _CardPaintCache, store: IconStore) -> None:
        super().__init__(view)
        self._view = view
        self._cache = cache
        self._store = store

    def sizeHint(self, option, index) -> QSize:
        return self._view.gridSize()

    def paint(self, painter: QPainter, option, index: _ModelIndex) -> None:
        row: _EquipRow = self._view._card_model.row_at(index.row())
        self._cache.ensure(option.font)
        painter.save()
        box, y = _paint_card_frame(painter, option, row.icon_path, self._cache, self._store)
        _draw_card_label(painter, self._cache, QRect(box.right() - 21, y + 3, 18, 18), "+", "accent", 16, True)
        _draw_card_label(painter, self._cache, box.adjusted(5, 59, -5, -27), row.name, "text", 13)
        _draw_card_label(
            painter,
            self._cache,
            box.adjusted(3, 80, -3, -5),
            row.bottom_text,
            row.bottom_role,
            row.bottom_size,
            True,
        )
        painter.restore()


class _CardGrid(QListView):
    item_activated = Signal(int)

    def __init__(self, card_model: _BaseCardModel) -> None:
        super().__init__()
        self._card_model = card_model
        self._store = icon_store()
        self._paint_cache = _CardPaintCache(self)
        self.setModel(card_model)
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setUniformItemSizes(True)
        self.setLayoutMode(QListView.LayoutMode.SinglePass)
        self.setMouseTracking(True)
        self.setSpacing(0)
        self.setGridSize(QSize(112, 116))
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet("QListView {background: transparent; border: none;}")
        self.setMinimumHeight(150)
        self.clicked.connect(self._emit_activated)
        self._store.subscribe(self, self._on_icons_decoded)
        self._prefetch_timer = QTimer(self)
        self._prefetch_timer.setSingleShot(True)
        self._prefetch_timer.setInterval(50)
        self._prefetch_timer.timeout.connect(self._prefetch_nearby)
        self.verticalScrollBar().valueChanged.connect(self._schedule_prefetch)
        card_model.modelReset.connect(self._sync_hover_cursor_if_hovered)

    def _update_hover_cursor(self, pos: QPoint | None = None) -> None:
        vp = self.viewport()
        if pos is None:
            if not vp.underMouse():
                vp.unsetCursor()
                return
            pos = vp.mapFromGlobal(QCursor.pos())
        if self.indexAt(pos).isValid():
            vp.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            vp.unsetCursor()

    def _sync_hover_cursor_if_hovered(self) -> None:
        if self.viewport().underMouse():
            self._update_hover_cursor()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        super().mouseMoveEvent(event)
        self._update_hover_cursor(event.position().toPoint())

    def leaveEvent(self, event: QEvent) -> None:
        self.viewport().unsetCursor()
        super().leaveEvent(event)

    def scrollContentsBy(self, dx: int, dy: int) -> None:
        super().scrollContentsBy(dx, dy)
        self._sync_hover_cursor_if_hovered()

    def count(self) -> int:
        return self._card_model.rowCount()

    def total_count(self) -> int:
        return self._card_model.total_count()

    @property
    def has_data(self) -> bool:
        return self._card_model.total_count() > 0

    def visible_keys(self) -> list[int]:
        return [row.key for row in self._card_model.visible_rows]

    def key_at(self, row: int) -> int:
        return self._card_model.row_at(row).key

    def index_for_key(self, key: int) -> QModelIndex:
        row = self._card_model.row_for_key(key)
        return self._card_model.index(row) if row >= 0 else QModelIndex()

    def _emit_activated(self, index: QModelIndex) -> None:
        if index.isValid():
            key = index.data(KEY)
            if isinstance(key, int):
                self.item_activated.emit(key)

    def _visible_row_bounds(self, pad_rows: int = 0) -> tuple[int, int]:
        total = self._card_model.rowCount()
        if total <= 0:
            return 0, -1
        grid_size = self.gridSize()
        cell_w = max(1, grid_size.width())
        cell_h = max(1, grid_size.height())
        viewport = self.viewport()
        cols = max(1, viewport.width() // cell_w)
        scroll_y = self.verticalScrollBar().value()
        first_grid_row = max(0, scroll_y // cell_h - pad_rows)
        last_grid_row = (scroll_y + max(cell_h, viewport.height())) // cell_h + pad_rows
        first_idx = min(total - 1, first_grid_row * cols)
        last_idx = min(total - 1, (last_grid_row + 1) * cols - 1)
        return first_idx, last_idx

    def _on_icons_decoded(self, tokens: frozenset[tuple[Path, int]]) -> None:
        if not self.isVisible() or not self._card_model.rowCount():
            return
        first, last = self._visible_row_bounds(pad_rows=1)
        if last < first:
            return
        token_paths = {path for path, _ in tokens}
        rows = self._card_model.visible_rows
        for idx in range(first, last + 1):
            if rows[idx].icon_path in token_paths:
                self.viewport().update()
                break

    def _schedule_prefetch(self) -> None:
        if self.isVisible() and self._card_model.rowCount():
            self._prefetch_timer.start()

    def _prefetch_nearby(self) -> None:
        if not self.isVisible() or not self._card_model.rowCount():
            return
        vis_first, vis_last = self._visible_row_bounds(pad_rows=0)
        pad_first, pad_last = self._visible_row_bounds(pad_rows=2)
        if pad_last < pad_first:
            return
        pixel_size = _scaled_pixels(_CARD_ICON_LOGICAL, self.devicePixelRatioF())
        rows = self._card_model.visible_rows
        for idx in range(pad_first, pad_last + 1):
            if vis_first <= idx <= vis_last:
                continue
            self._store.request(rows[idx].icon_path, pixel_size, high_priority=False)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._schedule_prefetch()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            current = self.currentIndex()
            if current.isValid():
                self._emit_activated(current)
                return
        super().keyPressEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        width = max(1, self.viewport().width() - 1)
        size = QSize(width // max(1, width // 112), 116)
        if self.gridSize() != size:
            self.setGridSize(size)


class ItemGrid(_CardGrid):
    def __init__(self) -> None:
        model = _StackModel()
        super().__init__(model)
        self._stack_model = model
        self.setItemDelegate(_StackDelegate(self, self._paint_cache, self._store))
        self._norm_cache: dict[tuple[int, str], tuple[str, str]] = {}

    def _normalized_pair(self, key: int, name: str) -> tuple[str, str]:
        cache_key = (key, name)
        cached = self._norm_cache.get(cache_key)
        if cached is not None:
            return cached
        norm_name = _normalize(name)
        raw_name = BACKPACK_ITEMS[key].name if key in BACKPACK_ITEMS else ""
        norm_raw = _normalize(raw_name) if raw_name else ""
        if norm_raw == norm_name:
            norm_raw = ""
        pair = (norm_name, norm_raw)
        self._norm_cache[cache_key] = pair
        return pair

    def populate(self, names: dict[int, str], state, craft: str, inventory: str) -> None:
        scroll_pos = self.verticalScrollBar().value()
        rows: list[_StackRow] = []
        stock = available_stock(state)
        for key in sorted(names, key=lambda k: (-stock[k], k not in TERMINAL_RECIPES)):
            name = names[key]
            count = stock.get(key)
            craftable = key in TERMINAL_RECIPES
            is_priority = key in FOOD_PRIORITIES
            if is_priority:
                display_name, _, craft_label = name.rpartition(" · ")
                grade_text = ""
            else:
                craft_label = craft
                display_name = name
                grade = BACKPACK_ITEMS[key].grade
                grade_text = f"{grade}★" if grade else ""
            if count or not craftable:
                bottom_text = f"{count:,}" if count is not None else "—"
                bottom_role = "text_secondary"
                bottom_size = 13
            else:
                bottom_text = craft_label
                bottom_role = "accent"
                bottom_size = 12
            norm_name, norm_raw = self._normalized_pair(key, name)
            buildings = frozenset(b.value for b in TERMINAL_RECIPES[key].buildings) if craftable else frozenset()
            rows.append(
                _StackRow(
                    key=key,
                    name=name,
                    display_name=display_name,
                    grade_text=grade_text,
                    craftable=craftable,
                    count=count,
                    bottom_text=bottom_text,
                    bottom_role=bottom_role,
                    bottom_size=bottom_size,
                    craft_word=craft,
                    inventory_label=inventory,
                    icon_path=icon_path(key),
                    norm_name=norm_name,
                    norm_raw_name=norm_raw,
                    is_priority=is_priority,
                    tab=item_tab(key),
                    rarity=item_rarity(key),
                    buildings=buildings,
                )
            )
        was_reset = self._stack_model.set_all_rows(rows)
        if was_reset and scroll_pos:
            sb = self.verticalScrollBar()
            sb.setValue(min(scroll_pos, sb.maximum()))
        self._schedule_prefetch()

    def filter_items(
        self,
        text: str,
        chinese: bool,
        mode: int = 0,
        category_tabs: tuple[int, ...] = (),
        building: str = "",
        rarity: int | None = None,
    ) -> int:
        norm_query = _normalize(text)
        use_pinyin = chinese and _has_ascii_letter(norm_query)
        count, changed = self._stack_model.apply_filter(
            (norm_query, chinese, use_pinyin, mode, tuple(category_tabs), building, rarity)
        )
        if changed:
            self.verticalScrollBar().setValue(0)
            self._schedule_prefetch()
        return count


class EquipmentGrid(_CardGrid):
    def __init__(self) -> None:
        model = _EquipModel()
        super().__init__(model)
        self._equip_model = model
        self.setItemDelegate(_EquipDelegate(self, self._paint_cache, self._store))
        self._norm_cache: dict[tuple[int, str, str], tuple[str, ...]] = {}

    def _normalized_terms(self, key: int, localized_name: str, localized_group: str) -> tuple[str, ...]:
        cache_key = (key, localized_name, localized_group)
        cached = self._norm_cache.get(cache_key)
        if cached is not None:
            return cached
        target = EQUIPMENT_TARGETS_BY_ID[key]
        terms = tuple(
            dict.fromkeys(
                t
                for t in (
                    _normalize(localized_name),
                    _normalize(target.item.name),
                    _normalize(localized_group),
                    _normalize(target.group_name),
                )
                if t
            )
        )
        self._norm_cache[cache_key] = terms
        return terms

    def populate(self, names: dict[int, str], state, tr) -> None:
        scroll_pos = self.verticalScrollBar().value()
        req_totals: dict[int, list[int]] = {}
        stock = available_stock(state)
        for req in state["requests"]:
            if req["item"] in EQUIPMENT_TARGETS_BY_ID:
                pair = req_totals.setdefault(req["item"], [0, 0])
                pair[0] += req["quantity"]
                pair[1] += req["quantity"] - req["remaining"]
        order_index = {key: idx for idx, key in enumerate(EQUIPMENT_TARGETS_BY_ID)}
        craft = tr("可制作")
        counted_label = tr("上次盘点")
        primary_label = tr("首选配方")
        qty_label = tr("制作数量")
        ordered_keys = sorted(
            EQUIPMENT_TARGETS_BY_ID,
            key=lambda k: (
                -stock.get(k, -1),
                order_index[k],
            ),
        )
        rows: list[_EquipRow] = []
        for key in ordered_keys:
            target = EQUIPMENT_TARGETS_BY_ID[key]
            pair = req_totals.get(key)
            known = stock.get(key)
            slot_label = tr(target.slot_name)
            group_label = tr(target.group_name)
            recipe_label = tr(forging_recipe_label(target.candidates[0].recipe))
            if known is not None:
                bottom_text = f"{known:,}"
                bottom_role = "text_secondary"
                bottom_size = 13
            else:
                bottom_text = craft
                bottom_role = "accent"
                bottom_size = 12
            localized_name = names[key]
            rows.append(
                _EquipRow(
                    key=key,
                    name=localized_name,
                    slot_id=target.slot,
                    rarity=target.rarity,
                    slot_label=slot_label,
                    raw_group=target.group_name,
                    localized_group=group_label,
                    known=known,
                    req_qty=pair[0] if pair is not None else None,
                    req_done=pair[1] if pair is not None else 0,
                    bottom_text=bottom_text,
                    bottom_role=bottom_role,
                    bottom_size=bottom_size,
                    recipe_label=recipe_label,
                    counted_label=counted_label,
                    primary_label=primary_label,
                    qty_label=qty_label,
                    icon_path=icon_path(key),
                    norm_terms=self._normalized_terms(key, localized_name, group_label),
                )
            )
        was_reset = self._equip_model.set_all_rows(rows)
        if was_reset and scroll_pos:
            sb = self.verticalScrollBar()
            sb.setValue(min(scroll_pos, sb.maximum()))
        self._schedule_prefetch()

    def filter_items(
        self,
        text: str,
        chinese: bool,
        slot_filter: int = 0,
        group_filter: str = "",
        rarity_filter: int = 0,
    ) -> int:
        norm_query = _normalize(text)
        use_pinyin = chinese and _has_ascii_letter(norm_query)
        count, changed = self._equip_model.apply_filter(
            (norm_query, chinese, use_pinyin, slot_filter, group_filter, rarity_filter)
        )
        if changed:
            self.verticalScrollBar().setValue(0)
            self._schedule_prefetch()
        return count


@dataclass(frozen=True, slots=True)
class ChoiceItem:
    """Lightweight pre-normalized option for virtualized long ComboBoxes."""

    key: object
    label: str
    icon_path: Path | None = None
    norm_label: str = ""
    norm_raw: str = ""
    grade: int = 0


def build_recipe_choices(
    names: dict[int, str],
    keys: Iterable[int],
    *,
    key_transform: Callable[[int], object] = lambda k: k,
    include_icons: bool = True,
) -> list[ChoiceItem]:
    items: list[ChoiceItem] = []
    for k in keys:
        label = names[k]
        norm_label = _normalize(label)
        raw = (
            BACKPACK_ITEMS[k].name
            if k in BACKPACK_ITEMS
            else (EQUIPMENT_TARGETS_BY_ID[k].item.name if k in EQUIPMENT_TARGETS_BY_ID else "")
        )
        norm_raw = _normalize(raw) if raw else ""
        if norm_raw == norm_label:
            norm_raw = ""
        items.append(
            ChoiceItem(
                key=key_transform(k),
                label=label,
                icon_path=icon_path(k) if include_icons else None,
                norm_label=norm_label,
                norm_raw=norm_raw,
                grade=BACKPACK_ITEMS[k].grade if k in BACKPACK_ITEMS else 0,
            )
        )
    return items


class ChoiceListModel(QAbstractListModel):
    """Virtualized QComboBox model with non-blocking async icon lookup and instant filtering."""

    def __init__(self, parent: QObject | None = None, *, icon_size: int = _COMBO_ICON_LOGICAL) -> None:
        super().__init__(parent)
        self._all_rows: list[ChoiceItem] = []
        self._rows: list[ChoiceItem] = []
        self._icon_size = icon_size
        self._with_icons = False
        self._suppress_decoration_signal = False
        self._dpr = 1.0
        self._store = icon_store()
        self._rows_by_path: dict[Path, list[int]] = {}
        self._store.subscribe(self, self._on_icons_decoded)

    def rowCount(self, parent: _ModelIndex = _INVALID_INDEX) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def data(self, index: _ModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self._rows)):
            return None
        item = self._rows[index.row()]
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            return format_graded_name(item.label, item.grade)
        if role == Qt.ItemDataRole.UserRole:
            return item.key
        if role == Qt.ItemDataRole.DecorationRole:
            if not self._with_icons or item.icon_path is None:
                return None
            pixel_size = _scaled_pixels(self._icon_size, self._dpr)
            return self._store.icon(item.icon_path, pixel_size) or self._store.placeholder_icon(self._icon_size)
        return None

    def set_dpr(self, dpr: float) -> None:
        self._dpr = max(1.0, dpr)

    def set_suppress_decoration_signal(self, suppress: bool) -> None:
        self._suppress_decoration_signal = suppress

    def item_at(self, row: int) -> ChoiceItem:
        return self._rows[row]

    def find_key(self, key: object) -> int:
        for idx, item in enumerate(self._rows):
            if item.key == key:
                return idx
        return -1

    def set_choices(self, rows: Sequence[ChoiceItem], *, with_icons: bool = False) -> None:
        self.beginResetModel()
        self._all_rows = list(rows)
        self._rows = list(rows)
        self._with_icons = with_icons
        self._rebuild_path_index()
        self.endResetModel()

    def filter_choices(self, query: str, *, chinese: bool) -> int:
        norm_query = _normalize(query)
        if not norm_query:
            filtered = list(self._all_rows)
        else:
            use_pinyin = chinese and _has_ascii_letter(norm_query)
            filtered = [
                item
                for item in self._all_rows
                if _matches_normalized(item.norm_label, norm_query, use_pinyin=use_pinyin)
                or (chinese and item.norm_raw and _matches_normalized(item.norm_raw, norm_query, use_pinyin=use_pinyin))
            ]
        self.beginResetModel()
        self._rows = filtered
        self._rebuild_path_index()
        self.endResetModel()
        return len(self._rows)

    def request_row_range(self, first_row: int, last_row: int) -> None:
        if not self._with_icons or not self._rows:
            return
        first = max(0, first_row)
        last = min(len(self._rows) - 1, last_row)
        pixel_size = _scaled_pixels(self._icon_size, self._dpr)
        for row in range(first, last + 1):
            path = self._rows[row].icon_path
            if path is not None:
                self._store.request(path, pixel_size, high_priority=True)

    def _rebuild_path_index(self) -> None:
        self._rows_by_path.clear()
        if not self._with_icons:
            return
        for idx, item in enumerate(self._rows):
            if item.icon_path is not None:
                self._rows_by_path.setdefault(item.icon_path, []).append(idx)

    def _on_icons_decoded(self, tokens: frozenset[tuple[Path, int]]) -> None:
        if not self._with_icons or not self._rows_by_path or self._suppress_decoration_signal:
            return
        pixel_size = _scaled_pixels(self._icon_size, self._dpr)
        hit_rows: list[int] = []
        for path, size in tokens:
            if size == pixel_size and (indices := self._rows_by_path.get(path)):
                hit_rows.extend(indices)
        if not hit_rows:
            return
        hit_rows.sort()
        self.dataChanged.emit(
            self.index(hit_rows[0]),
            self.index(hit_rows[-1]),
            [Qt.ItemDataRole.DecorationRole],
        )


class _ComboIconController(QObject):
    """Request async icons only for the ComboBox's active row and visible popup rows."""

    def __init__(self, combo, model: ChoiceListModel) -> None:
        super().__init__(combo)
        self._combo = combo
        self._model = model
        self._view = combo.view()
        self._popup = self._view.window()
        self._popup.installEventFilter(self)
        self._view.verticalScrollBar().valueChanged.connect(self._request_visible_popup)
        combo.currentIndexChanged.connect(self._request_current)
        model.modelReset.connect(self._on_model_reset)
        self._request_current(combo.currentIndex())

    def _sync_dpr(self) -> None:
        self._model.set_dpr(self._combo.devicePixelRatioF())

    def _on_model_reset(self) -> None:
        self._request_current(self._combo.currentIndex())
        if self._popup.isVisible():
            QTimer.singleShot(0, self, self._request_visible_popup)

    def _request_current(self, index: int) -> None:
        if index >= 0:
            self._sync_dpr()
            self._model.request_row_range(index, index)

    def _request_visible_popup(self) -> None:
        if not self._popup.isVisible() or not self._model.rowCount():
            return
        self._sync_dpr()
        viewport = self._view.viewport()
        top_idx = self._view.indexAt(QPoint(4, 4))
        bottom_idx = self._view.indexAt(QPoint(4, max(4, viewport.height() - 4)))
        first = top_idx.row() if top_idx.isValid() else 0
        last = bottom_idx.row() if bottom_idx.isValid() else min(self._model.rowCount() - 1, first + 20)
        self._model.request_row_range(first, last + 2)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._popup and event.type() == QEvent.Type.Show:
            QTimer.singleShot(0, self, self._request_visible_popup)
        return super().eventFilter(watched, event)


def attach_combo_icon_loader(combo, model: ChoiceListModel) -> _ComboIconController:
    """Bind a virtualized ChoiceListModel to a kit ComboBox with uniform popup sizing."""
    combo.setModel(model)
    combo.setIconSize(QSize(model._icon_size, model._icon_size))
    view = combo.view()
    if isinstance(view, QListView):
        view.setUniformItemSizes(True)
    return _ComboIconController(combo, model)


class _ChoicePopupDelegate(QStyledItemDelegate):
    """Match kit ComboBox popup row styling with a left accent marker on selection."""

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: _ModelIndex) -> None:
        opt = QStyleOptionViewItem(option)
        view = self.parent()
        if isinstance(view, QListView):
            rect = opt.rect
            viewport = view.viewport().rect()
            rect.setLeft(max(rect.left(), viewport.left()))
            rect.setRight(min(rect.right(), viewport.right()))
            opt.rect = rect
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        if selected:
            opt.palette.setColor(QPalette.ColorRole.Accent, Qt.GlobalColor.transparent)
        super().paint(painter, opt, index)
        if selected:
            rect = opt.rect
            marker = QRectF(rect.left() + 6, rect.y() + (rect.height() - 15) / 2, 3, 15)
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(theme.accent())
            painter.drawRoundedRect(marker, 1.5, 1.5)
            painter.restore()


class _ChoiceSearchPopup(QFrame):
    """Non-focus-stealing dropdown popup for SearchableChoiceBox."""

    item_chosen = Signal(int)

    def __init__(self, model: ChoiceListModel, parent: QWidget | None = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._model = model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.view = QListView(self)
        self.view.setObjectName("comboPopupList")
        self.view.setViewportMargins(0, 4, 0, 4)
        self.view.setUniformItemSizes(True)
        self.view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.view.setMouseTracking(True)
        self.view.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.view.setIconSize(QSize(model._icon_size, model._icon_size))
        self.view.setModel(model)
        theme.install(self.view)
        self.view.setItemDelegate(_ChoicePopupDelegate(self.view))
        self.view.clicked.connect(lambda idx: self.item_chosen.emit(idx.row()))
        self.view.verticalScrollBar().valueChanged.connect(self.request_visible_icons)
        layout.addWidget(self.view)

        self.empty_label = QLabel(self)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setFixedHeight(40)
        self.empty_label.hide()
        layout.addWidget(self.empty_label)
        self._apply_empty_style()
        theme.changed.connect(self._apply_empty_style)

    def _apply_empty_style(self) -> None:
        self.empty_label.setStyleSheet(
            "QLabel {"
            f" background: {theme.color('surface_alt').name()};"
            f" border: 1px solid {theme.color('border_strong').name()};"
            " border-radius: 8px;"
            f" color: {theme.color('text_secondary').name()};"
            " padding: 0 12px;"
            "}"
        )

    def set_empty_text(self, text: str) -> None:
        self.empty_label.setText(text)

    def current_row(self) -> int:
        idx = self.view.currentIndex()
        return idx.row() if idx.isValid() else -1

    def set_current_row(self, row: int) -> None:
        count = self._model.rowCount()
        if 0 <= row < count:
            idx = self._model.index(row)
            self.view.setCurrentIndex(idx)
            self.view.scrollTo(idx)
        else:
            self.view.clearSelection()
            self.view.setCurrentIndex(_INVALID_INDEX)

    def sync_content(self, anchor: QWidget) -> bool:
        count = self._model.rowCount()
        if count == 0:
            self.view.hide()
            if not self.empty_label.text():
                self.empty_label.hide()
                return False
            self.empty_label.show()
            height = self.empty_label.height()
        else:
            self.empty_label.hide()
            self.view.show()
            row_h = self.view.sizeHintForRow(0)
            if row_h <= 0:
                row_h = 33
            visible_rows = min(count, 10)
            height = visible_rows * row_h + 12

        screen = (anchor.screen() or QApplication.primaryScreen()).availableGeometry()
        width = min(max(1, screen.width() - 100), max(anchor.width(), 220))
        top_left = anchor.mapToGlobal(QPoint(0, 0))
        x = max(screen.left(), min(top_left.x(), screen.right() - width + 1))
        gap = 2
        space_below = max(0, (screen.bottom() + 1) - (top_left.y() + anchor.height() + gap))
        space_above = max(0, (top_left.y() - gap) - screen.top())
        if space_below >= height:
            y = top_left.y() + anchor.height() + gap
        elif space_above >= height:
            y = top_left.y() - height - gap
        elif space_below >= space_above:
            height = max(1, min(height, space_below))
            y = top_left.y() + anchor.height() + gap
        else:
            height = max(1, min(height, space_above))
            y = top_left.y() - height - gap
        self.setGeometry(x, y, width, height)
        return True

    def request_visible_icons(self) -> None:
        if not self.isVisible() or not self._model.rowCount():
            return
        self._model.set_dpr(self.devicePixelRatioF())
        viewport = self.view.viewport()
        top_idx = self.view.indexAt(QPoint(4, 4))
        bottom_idx = self.view.indexAt(QPoint(4, max(4, viewport.height() - 4)))
        first = top_idx.row() if top_idx.isValid() else 0
        last = bottom_idx.row() if bottom_idx.isValid() else min(self._model.rowCount() - 1, first + 12)
        self._model.request_row_range(first, last + 2)


class SearchableChoiceBox(ComboBox):
    """Single-box searchable ComboBox with virtualized async icons and pinyin filtering."""

    selection_changed = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        icon_size: int = _COMBO_ICON_LOGICAL,
        searchable: bool = True,
        chinese: bool = True,
        placeholder: str = "",
        empty_text: str = "",
    ) -> None:
        super().__init__(parent=parent)
        self._icon_size = icon_size
        self._chinese = chinese
        self._placeholder = placeholder
        self._empty_text = empty_text
        self._searchable = False
        self._with_icons = False
        self._searching = False
        self._syncing_text = False
        self._select_all_on_release = False
        self._committed_key: object = None
        self._app_filter_installed = False
        self._window_filter_target: QWidget | None = None
        self._scroll_bars: list[QScrollBar] = []

        self._choice_model = ChoiceListModel(self, icon_size=icon_size)
        self._popup_model = ChoiceListModel(self, icon_size=icon_size)
        self._icon_controller = attach_combo_icon_loader(self, self._choice_model)
        self._search_popup = _ChoiceSearchPopup(self._popup_model, self)
        self._search_popup.set_empty_text(empty_text)
        self._search_popup.item_chosen.connect(self._on_popup_item_chosen)

        self._store = icon_store()
        self._store.subscribe(self, self._on_leading_icons_decoded)
        self.currentIndexChanged.connect(self._on_combo_index_changed)
        self.setSizeAdjustPolicy(ComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.set_searchable(searchable)

    @property
    def choice_model(self) -> ChoiceListModel:
        return self._choice_model

    @property
    def is_searching(self) -> bool:
        return self._searching

    def popup_view(self) -> QListView:
        return self._search_popup.view

    def is_popup_visible(self) -> bool:
        return self._search_popup.isVisible() if self._searchable else self.view().window().isVisible()

    def set_chinese(self, chinese: bool) -> None:
        self._chinese = chinese

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        edit = self.lineEdit()
        if edit is not None:
            edit.setPlaceholderText(text)

    def set_empty_text(self, text: str) -> None:
        self._empty_text = text
        self._search_popup.set_empty_text(text)

    def set_searchable(self, enabled: bool) -> None:
        if enabled == self._searchable:
            return
        self.hidePopup()
        self._searchable = enabled
        self._searching = False
        self._choice_model.set_suppress_decoration_signal(enabled)
        if enabled:
            self.setEditable(True)
            self.setInsertPolicy(ComboBox.InsertPolicy.NoInsert)
            self.setCompleter(None)  # ty: ignore[invalid-argument-type]  # PySide6 stub omits None for disabling completer
            edit = self.lineEdit()
            assert edit is not None
            edit.setStyleSheet("QLineEdit { border: 0; background: transparent; padding: 0 4px 0 4px; min-height: 0; }")
            edit.setPlaceholderText(self._placeholder)
            edit.setClearButtonEnabled(True)
            edit.textChanged.connect(self._on_search_text_changed)
            edit.installEventFilter(self)
            self._sync_edit_from_committed()
        else:
            self.setEditable(False)

    def set_choices(self, rows: Sequence[ChoiceItem], *, with_icons: bool = False) -> None:
        self.hidePopup()
        self._with_icons = with_icons
        self._searching = False
        self._committed_key = None
        self._syncing_text = True
        try:
            with QSignalBlocker(self):
                self._choice_model.set_choices(rows, with_icons=with_icons)
                self._popup_model.set_choices(rows, with_icons=with_icons)
                super().setCurrentIndex(-1)
        finally:
            self._syncing_text = False
        if self._searchable:
            self._sync_edit_from_committed()

    def select_key(self, key: object) -> bool:
        row = self._choice_model.find_key(key) if key is not None else -1
        self.setCurrentIndex(row)
        return row >= 0

    def setCurrentIndex(self, index: int) -> None:
        self._searching = False
        if 0 <= index < self._choice_model.rowCount():
            self._committed_key = self._choice_model.item_at(index).key
        else:
            self._committed_key = None
        previous = self.currentIndex()
        self._syncing_text = True
        try:
            super().setCurrentIndex(index)
        finally:
            self._syncing_text = False
        if self._searchable:
            self._popup_model.filter_choices("", chinese=self._chinese)
            self._sync_edit_from_committed()
        if index >= 0:
            self._choice_model.set_dpr(self.devicePixelRatioF())
            self._choice_model.request_row_range(index, index)
        if index == previous:
            self.selection_changed.emit()

    def set_search_text(self, text: str) -> None:
        edit = self.lineEdit()
        if edit is not None:
            edit.setText(text)

    def currentData(self, role: int = Qt.ItemDataRole.UserRole):
        if self._searchable and self._searching:
            edit = self.lineEdit()
            if edit is None or not edit.text().strip():
                return None
            row = self._search_popup.current_row()
            if row < 0 and self._popup_model.rowCount() > 0:
                row = 0
            if 0 <= row < self._popup_model.rowCount():
                item = self._popup_model.item_at(row)
                if role == Qt.ItemDataRole.UserRole:
                    return item.key
                if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
                    return format_graded_name(item.label, item.grade)
            return None
        return super().currentData(role)

    def count(self) -> int:
        if self._searchable and self._searching:
            return self._popup_model.rowCount()
        return super().count()

    def showPopup(self) -> None:
        if not self._searchable:
            super().showPopup()
            return
        if self._search_popup.isVisible():
            self.hidePopup()
            return
        if not self._searching:
            self._popup_model.filter_choices("", chinese=self._chinese)
            row = self._popup_model.find_key(self._committed_key) if self._committed_key is not None else -1
            self._search_popup.set_current_row(row if row >= 0 else (0 if self._popup_model.rowCount() else -1))
        self._open_search_popup()
        edit = self.lineEdit()
        if edit is not None and not edit.hasFocus():
            edit.setFocus(Qt.FocusReason.PopupFocusReason)

    def hidePopup(self) -> None:
        if not self._searchable:
            super().hidePopup()
            return
        if self._search_popup.isVisible():
            self._search_popup.hide()
        self._remove_popup_filters()

    def hideEvent(self, event) -> None:
        self.hidePopup()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self.hidePopup()
        super().closeEvent(event)

    def _open_search_popup(self) -> None:
        if not self.isVisible():
            return
        if not self._search_popup.sync_content(self):
            self.hidePopup()
            return
        self._search_popup.show()
        self._search_popup.raise_()
        self._install_popup_filters()
        QTimer.singleShot(0, self._search_popup, self._search_popup.request_visible_icons)

    def _install_popup_filters(self) -> None:
        app = QApplication.instance()
        if app is not None and not self._app_filter_installed:
            app.installEventFilter(self)
            self._app_filter_installed = True
        win = self.window()
        if win is not None and self._window_filter_target is not win:
            if self._window_filter_target is not None and isValid(self._window_filter_target):
                self._window_filter_target.removeEventFilter(self)
            win.installEventFilter(self)
            self._window_filter_target = win
        if not self._scroll_bars:
            parent = self.parentWidget()
            while parent is not None:
                if isinstance(parent, QAbstractScrollArea):
                    for bar in (parent.verticalScrollBar(), parent.horizontalScrollBar()):
                        if bar is not None:
                            bar.valueChanged.connect(self.hidePopup)
                            self._scroll_bars.append(bar)
                parent = parent.parentWidget()

    def _remove_popup_filters(self) -> None:
        app = QApplication.instance()
        if app is not None and self._app_filter_installed:
            app.removeEventFilter(self)
            self._app_filter_installed = False
        if self._window_filter_target is not None:
            if isValid(self._window_filter_target):
                self._window_filter_target.removeEventFilter(self)
            self._window_filter_target = None
        for bar in self._scroll_bars:
            if isValid(bar):
                with suppress(RuntimeError, TypeError):
                    bar.valueChanged.disconnect(self.hidePopup)
        self._scroll_bars.clear()

    def _sync_edit_from_committed(self) -> None:
        edit = self.lineEdit()
        if edit is None:
            return
        self._syncing_text = True
        try:
            row = self._choice_model.find_key(self._committed_key) if self._committed_key is not None else -1
            if row >= 0:
                item = self._choice_model.item_at(row)
                edit.setText(format_graded_name(item.label, item.grade))
                edit.setCursorPosition(0)
            else:
                edit.clear()
        finally:
            self._syncing_text = False
        self._refresh_leading_icon()

    def paintEvent(self, event) -> None:
        if not self._searchable:
            super().paintEvent(event)
            return
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        option.currentText = ""
        if (self._searching or not self._with_icons or self._committed_key is None) and not option.currentIcon.isNull():
            option.currentIcon = kit_icon("search")
            option.iconSize = QSize(16, 16)
        painter = QStylePainter(self)
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, option)
        painter.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, option)

    def _refresh_leading_icon(self) -> None:
        if self._searchable:
            self.update()

    def _on_leading_icons_decoded(self, tokens: frozenset[tuple[Path, int]]) -> None:
        if not self._searchable or self._searching or not self._with_icons or self._committed_key is None:
            return
        row = self._choice_model.find_key(self._committed_key)
        if row < 0:
            return
        path = self._choice_model.item_at(row).icon_path
        if path is None:
            return
        pixel_size = _scaled_pixels(self._icon_size, self.devicePixelRatioF())
        if (path, pixel_size) in tokens:
            self.update()

    def _on_combo_index_changed(self, index: int) -> None:
        if self._searchable and self._searching:
            return
        if 0 <= index < self._choice_model.rowCount():
            self._committed_key = self._choice_model.item_at(index).key
        else:
            self._committed_key = None
        if self._searchable:
            self._sync_edit_from_committed()
        self.selection_changed.emit()

    def _on_search_text_changed(self, text: str) -> None:
        if self._syncing_text or not self._searchable:
            return
        self._searching = True
        self._refresh_leading_icon()
        count = self._popup_model.filter_choices(text, chinese=self._chinese)
        if count > 0:
            prev_row = self._popup_model.find_key(self._committed_key) if self._committed_key is not None else -1
            self._search_popup.set_current_row(prev_row if prev_row >= 0 else 0)
        else:
            self._search_popup.set_current_row(-1)
        if self.isVisible():
            self._open_search_popup()
        self.selection_changed.emit()

    def _commit_popup_row(self, popup_row: int) -> None:
        if not (0 <= popup_row < self._popup_model.rowCount()):
            self.hidePopup()
            return
        item = self._popup_model.item_at(popup_row)
        base_row = self._choice_model.find_key(item.key)
        self._searching = False
        self._committed_key = item.key
        self.hidePopup()
        self._popup_model.filter_choices("", chinese=self._chinese)
        self._syncing_text = True
        try:
            with QSignalBlocker(self):
                super().setCurrentIndex(base_row)
        finally:
            self._syncing_text = False
        self._sync_edit_from_committed()
        if base_row >= 0:
            self._choice_model.request_row_range(base_row, base_row)
        self.currentIndexChanged.emit(base_row)
        self.selection_changed.emit()

    def _on_popup_item_chosen(self, popup_row: int) -> None:
        self._commit_popup_row(popup_row)

    def _step_popup_highlight(self, delta: int) -> None:
        count = self._popup_model.rowCount()
        if count <= 0:
            return
        current = self._search_popup.current_row()
        target = (0 if delta > 0 else count - 1) if current < 0 else max(0, min(count - 1, current + delta))
        self._search_popup.set_current_row(target)
        if self._searching:
            self.selection_changed.emit()

    def _handle_search_focus_in(self, event: QFocusEvent) -> None:
        edit = self.lineEdit()
        if not self._searchable or edit is None:
            return
        if event.reason() == Qt.FocusReason.MouseFocusReason:
            self._select_all_on_release = True
        else:
            QTimer.singleShot(0, edit, edit.selectAll)

    def _handle_search_focus_out(self) -> None:
        edit = self.lineEdit()
        if not self._searchable or edit is None:
            return
        self._select_all_on_release = False
        self.hidePopup()
        if self._searching and edit.text().strip() and self._popup_model.rowCount() > 0:
            row = self._search_popup.current_row()
            self._commit_popup_row(row if row >= 0 else 0)

    def _handle_search_key(self, event: QKeyEvent) -> bool:
        if not self._searchable:
            return False
        key = event.key()
        if key == Qt.Key.Key_Down:
            if not self._search_popup.isVisible():
                self.showPopup()
            else:
                self._step_popup_highlight(1)
            return True
        if key == Qt.Key.Key_Up and self._search_popup.isVisible():
            self._step_popup_highlight(-1)
            return True
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._search_popup.isVisible():
            row = self._search_popup.current_row()
            if row < 0 and self._popup_model.rowCount() > 0:
                row = 0
            self._commit_popup_row(row)
            return True
        if key == Qt.Key.Key_Escape and self._search_popup.isVisible():
            self._searching = False
            self.hidePopup()
            self._popup_model.filter_choices("", chinese=self._chinese)
            self._sync_edit_from_committed()
            self.selection_changed.emit()
            return True
        return False

    def focusInEvent(self, event: QFocusEvent) -> None:
        super().focusInEvent(event)
        if self._searchable:
            self._handle_search_focus_in(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:
        super().focusOutEvent(event)
        if self._searchable:
            self._handle_search_focus_out()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self._searchable and self._handle_search_key(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        etype = event.type()
        edit = self.lineEdit()
        if self._searchable and obj is edit and edit is not None:
            if etype == QEvent.Type.FocusIn and isinstance(event, QFocusEvent):
                self._handle_search_focus_in(event)
            elif etype == QEvent.Type.MouseButtonRelease:
                if self._select_all_on_release:
                    self._select_all_on_release = False
                    if not edit.hasSelectedText():
                        edit.selectAll()
                if not self._search_popup.isVisible():
                    self.showPopup()
            elif etype == QEvent.Type.FocusOut:
                self._handle_search_focus_out()
            elif etype == QEvent.Type.KeyPress and isinstance(event, QKeyEvent) and self._handle_search_key(event):
                return True
        if self._search_popup.isVisible():
            if obj is self._window_filter_target and etype in (
                QEvent.Type.Move,
                QEvent.Type.Resize,
                QEvent.Type.Hide,
                QEvent.Type.WindowDeactivate,
            ):
                self.hidePopup()
            elif (
                etype == QEvent.Type.MouseButtonPress
                and obj is not self._search_popup
                and isinstance(event, QMouseEvent)
            ):
                pos = event.globalPosition().toPoint()
                in_self = self.rect().contains(self.mapFromGlobal(pos))
                in_popup = self._search_popup.rect().contains(self._search_popup.mapFromGlobal(pos))
                if not in_self and not in_popup:
                    self.hidePopup()
        return super().eventFilter(obj, event)
