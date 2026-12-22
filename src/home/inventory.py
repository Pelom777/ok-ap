"""Bulk backpack reads shared by home orders, terminal planning, and equipment counting."""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress

import cv2
from cv2.typing import MatLike

from src.data.home_orders import BACKPACK_ITEMS, PARTICLE_IDS, PARTICLE_TAB
from src.data.home_tabs import TabKey, bag_tab_items, equip_tab_items
from src.data.page import page_menu
from src.home.reading import HomeReadError, item_name, ratio, recognize
from src.image.home_inventory import (
    EQUIP_TABS,
    PARTICLE_PILL,
    TABS,
    active_equip_tab,
    active_tab,
    backpack_tab,
    backpack_visible,
    detect_overlap_rows,
    equip_rows,
    equip_scroll_ticks,
    equip_viewport_signature,
    grid,
    match_equip_slot,
    particle_pill_pos,
    particle_popup_left,
    particle_popup_visible,
    particle_slots,
)
from src.image.home_items import reference_frame
from src.image.stability import RegionSettle

COMPASS_NAMES = {1830001: "praise_compass", 1830002: "fertility_compass"}
PARTICLE_DISMISS_POS = (1912, 1072)
# Backpack grids use a virtual ScrollRect with ~1.5-2 pre-instantiated buffer rows.
# Chunking into 4-tick (~1 row) bursts spaced by 60ms lets the game spawn rows without Elastic rollback.
SCROLL_CHUNK_TICKS = 4
SCROLL_CHUNK_SLEEP = 0.06
SCROLL_BOUNCE_MIN_RATIO = 0.12
SCROLL_MIN_WAIT = 0.36


class HomeInventory:
    def __init__(self, task) -> None:
        self.task = task
        self._last_scroll_bounced = False

    def _scroll_page(self, ticks: int, *, after_sleep: float) -> None:
        self.task.scroll_relative(
            0.42,
            0.65,
            -ticks,
            after_sleep=after_sleep,
            step=SCROLL_CHUNK_TICKS,
            step_sleep=SCROLL_CHUNK_SLEEP,
        )

    def _open(self) -> int | None:
        if not self.task.ui_ensure(page_menu):
            raise HomeReadError("Game menu did not open")
        # The icon appears before the menu accepts input when leaving home.
        # Only click again if the same entry is still visible in a fresh frame.
        next_click = 0.0
        for frame in self.task.loop(5, raise_if_time_out=False):
            if frame is None:
                continue
            if self.task._ui_page_appear_in_frame(page_menu, frame):
                if self.task.active_time() >= next_click:
                    self.task.click(0.598, 0.902, after_sleep=0.25)
                    next_click = self.task.active_time() + 0.75
            else:
                ref = reference_frame(frame)
                if (tab := active_tab(ref)) is not None:
                    return tab
                if active_equip_tab(ref) is not None:
                    return None
            self.task.sleep(0.05)
        raise HomeReadError("Backpack did not open")

    def _read_tab_frame(
        self,
        *,
        target_id: int,
        tabs: Mapping[int, tuple[int, int]],
        other_tabs: Mapping[int, tuple[int, int]],
        detect_active: Callable[[MatLike], int | None],
        detect_other: Callable[[MatLike], int | None],
        sample_bottom: int,
        timeout: float,
        select: bool,
        error_label: str,
        before_sample: MatLike | None = None,
    ) -> MatLike:
        x, y = tabs[target_id]
        next_click = 0.0
        last_target: tuple[int, int] | None = None
        baseline: MatLike | None = None
        stable_since = 0.0
        self._last_scroll_bounced = False
        settle = (
            RegionSettle(
                before_sample,
                self.task.active_time(),
                settle_seconds=0.18,
                min_wait=SCROLL_MIN_WAIT,
                min_bounce_ratio=SCROLL_BOUNCE_MIN_RATIO,
                max_settle_mean=1.0,
            )
            if before_sample is not None
            else None
        )
        for frame in self.task.loop(timeout, raise_if_time_out=False):
            if frame is None:
                if settle is not None:
                    settle.reset_baseline()
                else:
                    baseline = None
                continue
            image = reference_frame(frame)
            current = detect_active(image)
            other = detect_other(image) if current is None else None
            now = self.task.active_time()
            if current != target_id:
                if settle is not None:
                    settle.reset_baseline()
                else:
                    baseline = None
                current_y: int | None = None
                if current is not None:
                    current_y = tabs[current][1]
                elif other is not None:
                    current_y = other_tabs[other][1]
                if select and current_y is not None:
                    # Only switch categories from a recognized backpack tab (including equipment tabs).
                    target = (187, y) if current_y != y else (x, 190)
                    if target != last_target or now >= next_click:
                        self.task.click(target[0] / 1920, target[1] / 1080, after_sleep=0.23)
                        last_target = target
                        next_click = now + 0.75
            else:
                # Two consecutive captures may show the same animation frame.
                # Compare against a fixed sample throughout the settling interval.
                sample = image[241:sample_bottom:8, 265:1310:8]
                if settle is not None:
                    if settle.update(sample, now):
                        self._last_scroll_bounced = settle.bounced(sample)
                        return image
                elif baseline is None or cv2.absdiff(baseline, sample).mean() >= 1.0:
                    baseline = sample.copy()
                    stable_since = now
                elif now - stable_since >= 0.18:
                    return image
            self.task.sleep(0.05)
        raise HomeReadError(error_label)

    def _tab_frame(
        self,
        tab: int,
        *,
        select: bool = False,
        before_sample: MatLike | None = None,
    ) -> MatLike:
        return self._read_tab_frame(
            target_id=tab,
            tabs=TABS,
            other_tabs=EQUIP_TABS,
            detect_active=active_tab,
            detect_other=active_equip_tab,
            sample_bottom=912,
            timeout=5 if select else 4,
            select=select,
            error_label=f"Backpack tab did not open: {tab}",
            before_sample=before_sample,
        )

    def _equipment_frame(
        self,
        slot: int,
        *,
        select: bool = False,
        before_sample: MatLike | None = None,
    ) -> MatLike:
        return self._read_tab_frame(
            target_id=slot,
            tabs=EQUIP_TABS,
            other_tabs=TABS,
            detect_active=active_equip_tab,
            detect_other=active_tab,
            sample_bottom=865,
            timeout=6 if select else 4,
            select=select,
            error_label=f"Backpack equipment tab did not open: {slot}",
            before_sample=before_sample,
        )

    def _inspect(self, cell, tab):
        for frame in self.task.loop(4, raise_if_time_out=False):
            if frame is None:
                continue
            image = reference_frame(frame)
            if active_tab(image) != tab:
                continue
            current = next(
                (c for c in grid(image, tab)[0] if c.items == cell.items and c.x == cell.x and abs(c.y - cell.y) <= 3),
                None,
            )
            if current is None:
                continue
            if not current.selected(image):
                self.task.click(current.x / 1920, (current.y + 47) / 1080, after_sleep=0.35)
                continue
            key = cell.items[0]
            if len(cell.items) > 1:
                title = item_name("".join(b.name for b in self.task.ocr(0.711, 0.317, 0.929, 0.373, frame=frame)))
                match = [
                    k
                    for k in cell.items
                    if any(
                        item_name(s) == title
                        for s in self.task.lang.home_order.matchers_for_all_locales(COMPASS_NAMES[k])
                    )
                ]
                if len(match) != 1:
                    continue
                key = match[0]
            (text,) = recognize(self.task, [reference_frame(frame)[211:244, 1367:1500]])
            if text.isdecimal() and int(text):
                return key, int(text)
        raise HomeReadError(f"Unreadable item in backpack: {cell.items}")

    def _read_tab(self, tab, image, wanted, stock):
        previous = None
        ticks = 0
        misses = 0
        self._last_scroll_bounced = False
        for page, _ in enumerate(self.task.loop(45, yield_frame=False, raise_if_time_out=False)):
            signature = cv2.resize(image[235:919, 260:1320], (144, 90), interpolation=cv2.INTER_AREA)
            if previous is not None and cv2.absdiff(previous, signature).mean() < 1.5:
                misses += 1
                if self._last_scroll_bounced:
                    return
                if misses >= 3:
                    raise HomeReadError(f"Backpack tab {tab} did not move")
                before_sample = image[241:912:8, 265:1310:8].copy()
                self._last_scroll_bounced = False
                self._scroll_page(ticks, after_sleep=0)
                image = self._tab_frame(tab, before_sample=before_sample)
                continue
            misses = 0
            previous = signature
            cells, ticks = grid(image, tab)
            pending = [c for c in cells if not wanted.isdisjoint(c.items)]
            counts = recognize(self.task, [cell.number(image) for cell in pending])
            for cell, text in zip(pending, counts, strict=True):
                if len(cell.items) == 1 and text.isdecimal() and int(text):
                    key, quantity = cell.items[0], int(text)
                else:
                    key, quantity = self._inspect(cell, tab)
                # The bottom page can overlap a previous one. Each ID has one stack.
                if key in wanted:
                    stock[key] = quantity
                    wanted.remove(key)
            self.task.log_debug(
                f"Backpack tab {tab}, page {page + 1}: {len(cells)} home items, {len(pending)} relevant"
            )
            if not ticks or not wanted:
                return
            before_sample = image[241:912:8, 265:1310:8].copy()
            self._last_scroll_bounced = False
            self._scroll_page(ticks, after_sleep=0)
            image = self._tab_frame(tab, before_sample=before_sample)
        raise HomeReadError(f"Backpack tab {tab} did not settle")

    def _read_equip_tab(self, slot: int, image: MatLike) -> dict[int, int]:
        totals = dict.fromkeys(sorted(equip_tab_items(slot)), 0)
        if not totals:
            return totals
        prev_sig: MatLike | None = None
        prev_image: MatLike | None = None
        prev_rows: list[int] = []
        ticks = 0
        misses = 0
        self._last_scroll_bounced = False
        for page, _ in enumerate(self.task.loop(60, yield_frame=False, raise_if_time_out=False)):
            sig = equip_viewport_signature(image)
            if prev_sig is not None and cv2.absdiff(prev_sig, sig).mean() < 1.5:
                misses += 1
                if self._last_scroll_bounced:
                    return totals
                if misses >= 3:
                    raise HomeReadError(f"Equipment slot {slot} did not move")
                before_sample = image[241:865:8, 265:1310:8].copy()
                self._last_scroll_bounced = False
                self._scroll_page(ticks, after_sleep=0)
                image = self._equipment_frame(slot, before_sample=before_sample)
                continue
            misses = 0
            rows = equip_rows(image)
            if not rows:
                return totals
            overlap_k = (
                detect_overlap_rows(prev_image, prev_rows, image, rows) if prev_image is not None and prev_rows else 0
            )
            new_rows = rows[overlap_k:]
            for equip_id, count in match_equip_slot(image, slot, rows=new_rows).items():
                totals[equip_id] += count
            nonzero = {k: v for k, v in totals.items() if v}
            self.task.log_debug(
                f"Backpack equip slot {slot}, page {page + 1}: {len(rows)} rows (overlap {overlap_k}), found {nonzero}"
            )
            ticks = equip_scroll_ticks(image, rows)
            if not ticks:
                return totals
            prev_sig = sig
            prev_image = image
            prev_rows = rows
            before_sample = image[241:865:8, 265:1310:8].copy()
            self._last_scroll_bounced = False
            self._scroll_page(ticks, after_sleep=0)
            image = self._equipment_frame(slot, before_sample=before_sample)
        raise HomeReadError(f"Backpack equipment tab {slot} did not settle")

    def _dismiss_particles_popup(self) -> None:
        next_move = 0.0
        for frame in self.task.loop(3, raise_if_time_out=False):
            if frame is None:
                continue
            image = reference_frame(frame)
            if not particle_popup_visible(image):
                if backpack_visible(image):
                    return
            else:
                now = self.task.active_time()
                if now >= next_move:
                    self.task.move_relative(PARTICLE_DISMISS_POS[0] / 1920, PARTICLE_DISMISS_POS[1] / 1080)
                    next_move = now + 0.4
            self.task.sleep(0.05)
        raise HomeReadError("Elemental particles popup did not close")

    def _parse_particle_counts(self, image: MatLike, slots, wanted: set[int]) -> dict[int, int] | None:
        targets = [slot for slot in slots if slot.item in wanted]
        if not targets:
            return {}
        texts = recognize(self.task, [slot.number(image) for slot in targets])
        counts: dict[int, int] = {}
        for slot, text in zip(targets, texts, strict=True):
            pair = ratio(text)
            if not pair or not pair[0].isdecimal():
                return None
            counts[slot.item] = int(pair[0])
        return counts

    def _read_particles(self, wanted: set[int], stock: Counter[int]) -> None:
        next_click = 0.0
        baseline: MatLike | None = None
        stable_since = 0.0
        dismissed = False
        last_stage = "no_frame"
        try:
            for frame in self.task.loop(6, raise_if_time_out=False):
                if frame is None:
                    baseline = None
                    continue
                image = reference_frame(frame)
                now = self.task.active_time()
                left = particle_popup_left(image)
                if left is None:
                    baseline = None
                    last_stage = "popup_not_visible"
                    if backpack_visible(image) and now >= next_click:
                        pill_x, pill_y = particle_pill_pos(image) or PARTICLE_PILL
                        self.task.click(
                            pill_x / 1920,
                            pill_y / 1080,
                            after_sleep=0.2,
                            keep_cursor=True,
                        )
                        next_click = now + 0.75
                    self.task.sleep(0.05)
                    continue
                sample = image[106:660:8, left : left + 590 : 8]
                if baseline is None or cv2.absdiff(baseline, sample).mean() >= 1.0:
                    baseline = sample.copy()
                    stable_since = now
                    last_stage = "settling"
                    self.task.sleep(0.05)
                    continue
                if now - stable_since < 0.18:
                    last_stage = "settling"
                    self.task.sleep(0.05)
                    continue
                slots = particle_slots(image)
                if not slots:
                    baseline = None
                    last_stage = "slots_unreadable"
                    self.task.sleep(0.05)
                    continue
                counts = self._parse_particle_counts(image, slots, wanted)
                if counts is None:
                    baseline = None
                    last_stage = "ocr_unreadable"
                    self.task.sleep(0.05)
                    continue
                for key, quantity in counts.items():
                    if quantity > 0:
                        stock[key] = quantity
                self.task.log_debug(f"Backpack elemental particles: {len(slots)} visible, {len(counts)} read")
                self._dismiss_particles_popup()
                dismissed = True
                return
            self.task.log_warning(f"Elemental particles popup did not become readable ({last_stage})")
            raise HomeReadError("Elemental particles popup did not become readable")
        finally:
            if not dismissed:
                with suppress(Exception):
                    self.task.move_relative(PARTICLE_DISMISS_POS[0] / 1920, PARTICLE_DISMISS_POS[1] / 1080)

    def _close_backpack(self) -> None:
        for frame in self.task.loop(5, raise_if_time_out=False):
            if frame is None:
                continue
            if self.task._ui_page_appear_in_frame(page_menu, frame):
                return
            image = reference_frame(frame)
            if active_tab(image) is not None or active_equip_tab(image) is not None:
                self.task.send_key("esc", after_sleep=0.4)
        raise HomeReadError("Could not close backpack")

    def scan(self, items=None) -> Counter[int]:
        """Read all catalogued home items by default. Never visits equipment tabs."""
        wanted = set(BACKPACK_ITEMS if items is None else items)
        tabs = {backpack_tab(i) for i in wanted} & TABS.keys()
        wanted_particles = wanted & PARTICLE_IDS
        stock: Counter[int] = Counter()
        if not tabs and not wanted_particles:
            return stock
        self._open()
        try:
            if wanted_particles:
                self._read_particles(wanted_particles, stock)
            for tab in TABS:
                if tab in tabs:
                    image = self._tab_frame(tab, select=True)
                    self._read_tab(tab, image, {i for i in wanted if backpack_tab(i) == tab}, stock)
        finally:
            self._close_backpack()
        return stock

    def scan_tabs(self, tabs: Iterable[TabKey]) -> Counter[int]:
        """Read a batch of bag tabs, particle popup, and equipment slot subtabs in a single backpack visit."""
        requested = set(tabs)
        known = {
            ("bag", PARTICLE_TAB),
            *(("bag", tab) for tab in TABS),
            *(("equip", slot) for slot in EQUIP_TABS),
        }
        if unknown := requested - known:
            raise ValueError(f"Invalid backpack tab keys: {sorted(unknown)}")
        want_particles = ("bag", PARTICLE_TAB) in requested
        bag_tabs = [tab for tab in TABS if ("bag", tab) in requested]
        equip_slots = [slot for slot in EQUIP_TABS if ("equip", slot) in requested]

        counts: Counter[int] = Counter()
        if not want_particles and not bag_tabs and not equip_slots:
            return counts

        self._open()
        try:
            if want_particles:
                self._read_particles(set(PARTICLE_IDS), counts)
                for key in PARTICLE_IDS:
                    counts.setdefault(key, 0)
            for tab in bag_tabs:
                image = self._tab_frame(tab, select=True)
                wanted = set(bag_tab_items(tab))
                self._read_tab(tab, image, wanted, counts)
                # Only a completed traversal proves that an absent stack has count zero.
                for key in wanted:
                    counts.setdefault(key, 0)
            for slot in equip_slots:
                image = self._equipment_frame(slot, select=True)
                for key, quantity in self._read_equip_tab(slot, image).items():
                    counts[key] = quantity
        finally:
            self._close_backpack()
        return counts
