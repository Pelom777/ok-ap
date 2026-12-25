import unittest
from collections import deque
from dataclasses import dataclass
from itertools import combinations, permutations
from pathlib import Path
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from src.data.feature_list import FeatureList as F
from src.data.home_orders import BACKPACK_ITEMS
from src.data.home_seeds import SEED_KINDS, SEED_PRODUCTS, SLOT_COUNT, SeedKind, SeedStack
from src.home.farm_hut import FarmHut, _read_slots
from src.home.reading import HomeReadError
from src.home.seed_plan import (
    AllGrades,
    LeastProduct,
    MostAbundant,
    SeedStock,
    before_withdrawal,
    deposit_order,
    requested_products,
)
from src.image import home_farm_hut as hut
from src.image.home_inventory import grid
from src.image.home_items import reference_frame

ROOT = Path(__file__).resolve().parents[1]
WHEAT, CORN, PIE = SeedKind.WHEAT, SeedKind.CORN, SeedKind.PIE


def slots(*items):
    return (*items, *((None,) * (SLOT_COUNT - len(items))))


class SeedSelectionTest(unittest.TestCase):
    def test_minimum_actions_against_all_small_layouts(self):
        # 反向 BFS 独立求解：任意互换、下架非目标、从同一视口整堆追加缺项。
        universe = tuple(range(1, 6))
        for size in range(1, len(universe) + 1):
            target = universe[:size]
            distance = {target: 0}
            queue = deque([target])
            while queue:
                state = queue.popleft()
                previous = []
                if state and state[-1] in target:
                    previous.append(state[:-1])
                for k in universe[size:]:
                    if k not in state:
                        previous.extend((*state[:i], k, *state[i:]) for i in range(len(state) + 1))
                for i, j in combinations(range(len(state)), 2):
                    swap = list(state)
                    swap[i], swap[j] = swap[j], swap[i]
                    previous.append(tuple(swap))
                for other in previous:
                    if other not in distance:
                        distance[other] = distance[state] + 1
                        queue.append(other)
            for length in range(len(universe) + 1):
                for state in permutations(universe, length):
                    prepared, deferred = before_withdrawal(slots(*state), slots(*target))
                    swaps = sum(a != b for a, b in zip(state, prepared[:length], strict=True)) // 2
                    kept = [k for k in prepared if k in target or k in deferred]
                    missing = [k for k in target if k not in kept]
                    actions = swaps + length - len(kept) + 2 * len(deferred) + len(missing)
                    layout = slots(*(k if k in target else None for k in kept))
                    for k in deposit_order(layout, slots(*target), missing):
                        if deferred:
                            kept[kept.index(deferred[0])] = k
                            deferred = deferred[1:]
                        else:
                            kept.append(k)
                    for i, k in enumerate(target):
                        if kept[i] != k:
                            j = kept.index(k)
                            kept[i], kept[j] = kept[j], kept[i]
                            actions += 1
                    self.assertEqual(actions, distance[state], (state, target, prepared))

    def test_daily_scans_all_product_grades_once_and_orders_one_crop_by_combined_seed_count(self):
        ratios = {WHEAT: 9, CORN: 3, PIE: 0, SeedKind.FLAX: 1}
        products = dict.fromkeys(requested_products([LeastProduct([WHEAT, CORN, SeedKind.FLAX])]), 0)
        # 80 / 9 < 30 / 3。若只比较有种子的星级，会漏掉玉米五星，误选玉米。
        products.update({SEED_PRODUCTS[WHEAT.at(1)]: 80, SEED_PRODUCTS[CORN.at(5)]: 30})
        stored = slots(SeedStack(WHEAT.at(3), 80), SeedStack(PIE.at(1), 3))
        bag = {WHEAT.at(1): 100, WHEAT.at(3): 25, WHEAT.at(5): 7, CORN.at(1): 1}
        farm = FarmHut(Mock())
        farm.read_slots = Mock(return_value=stored)
        farm.ensure = Mock()
        with patch("src.home.farm_hut.HomeInventory.scan", return_value=products | bag) as scan:
            farm.adjust_daily(ratios)
        scan.assert_called_once_with(SEED_KINDS.keys() | products.keys())
        targets = (WHEAT.at(3), WHEAT.at(1), WHEAT.at(5))
        stock = farm.ensure.call_args.kwargs["stock"]
        farm.ensure.assert_called_once_with(targets, exact=True, stock=stock)
        plan = stock.plan(targets, exact=True)
        self.assertEqual(plan.slots, slots(*targets))
        self.assertEqual(plan.withdraw, (PIE.at(1),))

    def test_daily_ties_use_list_order_and_include_ungraded_crops(self):
        flax = SeedKind.FLAX
        products = dict.fromkeys(requested_products([LeastProduct([WHEAT, flax])]), 0)
        products.update({SEED_PRODUCTS[WHEAT.at(5)]: 9, SEED_PRODUCTS[flax.value]: 1})
        stock = SeedStock(slots(SeedStack(flax.value, 6)), (SeedStack(WHEAT.at(1), 8),), products)
        self.assertEqual(stock.daily_targets({flax: 1, WHEAT: 9}), (flax.value,))
        self.assertEqual(stock.daily_targets({WHEAT: 9, flax: 1}), (WHEAT.value,))
        self.assertEqual(stock.daily_targets({WHEAT: 8, flax: 1}), (flax.value,))
        del products[SEED_PRODUCTS[WHEAT.at(5)]]
        with self.assertRaisesRegex(ValueError, "not scanned"):
            stock.daily_targets({WHEAT: 9})

    def test_daily_never_clears_storage_when_no_candidates(self):
        farm = FarmHut(Mock())
        farm.read = Mock(return_value=SeedStock(slots(SeedStack(CORN.value, 5)), ()))
        farm.ensure = Mock()
        farm.adjust_daily({CORN: 0})
        farm.read.assert_not_called()
        farm.adjust_daily({WHEAT: 9, PIE: 6})
        farm.ensure.assert_not_called()

    def test_catalog_covers_backpack_including_ungraded_seeds(self):
        self.assertEqual(set(SEED_KINDS), {i for i, item in BACKPACK_ITEMS.items() if item.name.endswith("种子")})
        for key, kind in SEED_KINDS.items():
            self.assertEqual(kind.at(BACKPACK_ITEMS[key].grade), key)
        self.assertEqual(SeedKind.FLAX.at(0), 310901)
        with self.assertRaises(ValueError):
            SeedKind.COTTON.at(1)

    def test_all_owned_grades_and_specific_id_merge_without_duplicate_slots(self):
        stock = SeedStock(
            slots(SeedStack(310005, 4), None, SeedStack(310006, 9)),
            (SeedStack(310005, 3), SeedStack(310001, 30), SeedStack(310901, 1)),
        )
        plan = stock.plan([AllGrades(WHEAT), WHEAT.at(1), AllGrades(SeedKind.FLAX)])
        self.assertEqual(stock.slot_ids, slots(310005, None, 310006))
        self.assertEqual(plan.required, (310005, 310001, 310901))
        self.assertEqual(plan.slots, slots(310005, 310001, 310901, 310006))
        self.assertFalse(plan.deposit)
        self.assertEqual(plan.refill, (310005, 310001, 310901))
        self.assertFalse(plan.withdraw)
        exact = stock.plan([310001, AllGrades(WHEAT), 310001], exact=True)
        self.assertEqual(exact.slots, slots(310001, 310005))
        self.assertEqual(exact.withdraw, (310006,))

    def test_expanded_targets_keep_first_occurrence_independent_of_stock_order(self):
        seeds = tuple(SeedStack(WHEAT.at(i), i) for i in (3, 1, 5, 4))
        targets = [WHEAT.at(3), CORN.value, AllGrades(WHEAT), MostAbundant(WHEAT)]
        expected = (WHEAT.at(3), CORN.value, WHEAT.at(5), WHEAT.at(4), WHEAT.at(1))
        for bag in (seeds, seeds[::-1]):
            stock = SeedStock(slots(SeedStack(CORN.value, 3)), bag)
            plan = stock.plan(iter(targets), exact=True)
            self.assertEqual(plan.required, expected)
            self.assertEqual(plan.slots, slots(*expected))
            self.assertFalse(plan.deposit)
            self.assertEqual(plan.refill, (WHEAT.at(3), WHEAT.at(5), WHEAT.at(4), WHEAT.at(1)))

    def test_empty_request_preserves_even_sparse_slots_and_exact_rejects_it(self):
        stock = SeedStock(slots(None, SeedStack(CORN.value, 5)), (SeedStack(WHEAT.value, 8),))
        self.assertEqual(stock.plan([]).slots, stock.slot_ids)
        self.assertIs(FarmHut(Mock()).ensure([], stock=stock), stock)
        with self.assertRaises(ValueError):
            stock.plan([], exact=True)

    def test_most_uses_totals_then_prefers_existing_and_higher_grades(self):
        stock = SeedStock(
            slots(SeedStack(310002, 7)), (SeedStack(310002, 6), SeedStack(310004, 12), SeedStack(310005, 13))
        )
        self.assertEqual(stock.plan([MostAbundant(WHEAT)]).deposit, (310002,))
        stock = SeedStock(slots(), (SeedStack(310003, 13), SeedStack(310005, 13)))
        self.assertEqual(stock.plan([MostAbundant(WHEAT)]).deposit, (310005,))

    def test_ordered_prefix_keeps_extras_in_place_relative_to_one_another(self):
        items = tuple(SeedStack(310001 + i, 1) for i in range(12))
        stock = SeedStock(items, (SeedStack(310002, 2), SeedStack(310016, 3)))
        plan = stock.plan([310016, 310012, 310002])
        self.assertEqual(plan.slots, (310016, 310012, 310002, 310001, *range(310003, 310011)))
        self.assertEqual(plan.withdraw, (310011,))
        self.assertFalse(stock.plan([310002]).withdraw)
        plan = SeedStock(items, ()).plan([s.item_id for s in reversed(items)], exact=True)
        self.assertEqual(plan.slots, stock.stored[::-1])
        self.assertEqual((plan.deposit, plan.withdraw), ((), ()))

    def test_no_edits_on_missing_or_over_capacity(self):
        stock = SeedStock(slots(), tuple(SeedStack(310001 + i, 2) for i in range(15)))
        task = Mock()
        farm = FarmHut(task)
        farm.read = Mock(return_value=stock)
        for targets in (
            [310016],
            [AllGrades(PIE)],
            [MostAbundant(PIE)],
            [AllGrades(k) for k in (WHEAT, CORN, SeedKind.CARROT)],
        ):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                farm.ensure(targets)
        task.click.assert_not_called()

    def test_crop_index_matches_same_grade_including_flax_and_cotton(self):
        self.assertEqual(len(SEED_PRODUCTS), 52)
        for seed, product in SEED_PRODUCTS.items():
            self.assertEqual(BACKPACK_ITEMS[seed].grade, BACKPACK_ITEMS[product].grade)
            self.assertEqual(BACKPACK_ITEMS[seed].name, BACKPACK_ITEMS[product].name + "种子")
            self.assertEqual(BACKPACK_ITEMS[product].tab, 33)

    def test_least_product_uses_owned_candidates_all_crop_grades_and_most_seeds(self):
        targets = [LeastProduct([PIE, WHEAT, CORN]), MostAbundant(WHEAT)]
        products = dict.fromkeys(requested_products(targets), 0)
        products.update({400101: 2, 400105: 20, 400301: 10, 400302: 6})
        stock = SeedStock(
            slots(SeedStack(CORN.at(2), 9)),
            (SeedStack(WHEAT.at(1), 20), SeedStack(CORN.at(2), 8), SeedStack(CORN.at(1), 15)),
            products,
        )
        self.assertEqual(stock.least_product([PIE, WHEAT, CORN]), CORN.at(2))
        self.assertEqual(stock.least_product([CORN.at(2), WHEAT.at(1)]), WHEAT.at(1))
        self.assertEqual(stock.plan(targets).required, (CORN.at(2), WHEAT.at(1)))
        self.assertEqual(stock.products[401001], 0)

    def test_least_product_allows_zero_stock_keeps_input_order_and_rejects_missing_data(self):
        a, b = WHEAT.at(1), CORN.at(3)
        stock = SeedStock(slots(SeedStack(a, 1)), (SeedStack(b, 1),), {400101: 0, 400303: 0})
        self.assertEqual(stock.least_product([b, a]), b)
        self.assertEqual(stock.least_product([a, b]), a)
        for choices in ([], [WHEAT], [PIE], [SeedKind.ORIGIN_TREE], [123]):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                stock.least_product(choices)

    def test_full_storage_only_places_missing_kinds_then_refills_in_one_click(self):
        full = tuple(SeedStack(310001 + i, 1) for i in range(12))
        bag = (SeedStack(310001, 6), SeedStack(310021, 2), SeedStack(310016, 5))
        plan = SeedStock(full, bag).plan([310016, 310001])
        self.assertEqual(plan.withdraw, (310012,))
        self.assertEqual(plan.deposit, (310016,))
        self.assertEqual(plan.refill, (310001,))
        self.assertEqual(plan, SeedStock(full, bag[::-1]).plan([310016, 310001]))
        # 所有余量都能安全放入时，连新种子也无需单点。
        plan = SeedStock(slots(*full[:-1]), bag[::2]).plan([310016])
        self.assertFalse(plan.deposit)
        self.assertEqual(plan.refill, (310016, 310001))


def fixture(name, x, y):
    image = np.zeros((1080, 1920, 3), np.uint8)
    area = cv2.imread(str(ROOT / "tests/fixtures/home_farm_hut" / f"{name}.webp"))
    assert area is not None
    h, w = area.shape[:2]
    image[y : y + h, x : x + w] = area
    return image


class SeedImageTest(unittest.TestCase):
    def test_bright_materials_background_does_not_hide_last_row_or_prompt_extra_wheels(self):
        image = fixture("bright_inventory_end", 245, 642)
        for size in ((1920, 1080), (1280, 720), (2560, 1440)):
            with self.subTest(size=size):
                cells, ticks = grid(reference_frame(cv2.resize(image, size)), 33)
                self.assertEqual([cell.items[0] for cell in cells[-2:]], [353006, 360005])
                self.assertEqual(ticks, 0)

    def test_entry_batches_slots_once_without_reading_bar(self):
        task = Mock()
        frame = fixture("slots", 481, 380)
        task.next_frame.return_value = frame
        task.is_loading_screen.return_value = False
        task.find_one.return_value = True
        task.loop.return_value = [None, frame, frame, frame]
        task.active_time.side_effect = [0, 0.1, 0.2]
        with (
            patch.object(hut, "bag_cards") as bar,
            patch.object(hut, "slot_items", wraps=hut.slot_items) as slots_read,
            patch("src.home.farm_hut.recognize", return_value=["1"] * 11) as ocr,
        ):
            result = FarmHut(task).read_slots()
        self.assertEqual(len(result), SLOT_COUNT)
        self.assertIsNone(result[-1])
        slots_read.assert_called_once()
        ocr.assert_called_once()
        bar.assert_not_called()

    def test_full_template_and_numeric_reads(self):
        image = cv2.imread(str(ROOT / "ok_templates/home_seed_storage.png"))
        expected = (310026, 310001, 311909, 310016, 310006, 310007, 310011, 310012, 310017, 310021, 310023, 310024)
        self.assertEqual(hut.slot_items(image), expected)
        cards = hut.bag_cards(image)
        assert cards is not None
        self.assertEqual([c.item_id for c in cards], [310031, 310032, 310036, 310037, 310038, 310039, 310046, 310047])
        self.assertEqual(hut.SeedCard(310031, cards[1].x).relocate(image), cards[0])
        self.assertFalse(hut.bag_end(image, cards))
        counts = ["130", "558", "487", "438", "450", "91", "37", "22", "7", "312", "2", "15"]
        with patch("src.home.farm_hut.recognize", return_value=counts) as ocr:
            result = _read_slots(Mock(), image)
        assert result is not None
        self.assertEqual(len(ocr.call_args.args[1]), 12)
        self.assertEqual([s.count for s in result if s], list(map(int, counts)))
        counts[6] = ""
        with patch("src.home.farm_hut.recognize", return_value=counts):
            self.assertIsNone(_read_slots(Mock(), image))

    def test_slots_empty_and_all_star_counts_at_different_resolutions(self):
        image = fixture("slots", 481, 380)
        expected = (310004, 310005, 310009, 310008, 310007, 310006, 310014, 310013, 310012, 310001, 310002, None)
        for size in ((1920, 1080), (1280, 720), (2560, 1440), (3840, 2160)):
            with self.subTest(size=size):
                self.assertEqual(hut.slot_items(reference_frame(cv2.resize(image, size))), expected)
        for region in (np.s_[480:503, 680:765], np.s_[405:480, 510:610], np.s_[550:690, 1280:1420]):
            unknown = image.copy()
            unknown[region] = 255
            self.assertIsNone(hut.slot_items(unknown))

    def test_real_last_card_and_trailing_blank(self):
        for name in ("bag_end", "bag_full_end"):
            image = fixture(name, 1160, 884)
            for size in ((1920, 1080), (1280, 720), (2560, 1440)):
                with self.subTest(name=name, size=size):
                    frame = reference_frame(cv2.resize(image, size))
                    cards = hut.bag_cards(frame)
                    assert cards is not None
                    self.assertEqual(cards[-1].item_id, 311911)
                    self.assertEqual(cards[-2].item_id, 311909)
                    self.assertTrue(hut.bag_end(frame, cards))

    def test_selected_card_requires_matching_deposit_panel(self):
        image = fixture("deposit", 151, 732)
        cards = hut.bag_cards(image)
        assert cards is not None
        card = cards[0]
        self.assertEqual(card.item_id, WHEAT.at(3))
        self.assertTrue(card.deposit_panel(image))
        image[809:874, 180:530] = 255
        self.assertFalse(card.deposit_panel(image))


@dataclass
class Screen:
    stored: tuple[SeedStack, ...] = ()
    cards: tuple[hut.SeedCard, ...] = ()
    selected: hut.SeedCard | None = None
    amount: int = 0
    end: bool = False
    enabled: bool = True

    def __getitem__(self, region):
        # 停稳检测用的缩略图只在视口变化时改变。
        return np.full((35, 64, 3), self.cards[0].item_id % 255 if self.cards else 0, np.uint8)


class FarmHutOperationTest(unittest.TestCase):
    def setUp(self):
        self.task = Mock()
        self.hut = FarmHut(self.task)
        self.wheat = SeedStack(WHEAT.at(3), 12)
        self.corn = SeedStack(CORN.at(2), 10)
        self.pie = SeedStack(PIE.at(1), 5)
        self.card = hut.SeedCard(self.wheat.item_id, 356)
        self.other = hut.SeedCard(self.corn.item_id, 512)
        self.now = 0.0
        self.task.active_time.side_effect = lambda: self.now
        self.task.is_loading_screen.side_effect = lambda f: f == "loading"
        self.task.find_one.side_effect = lambda feature, frame: (
            isinstance(frame, Screen) and feature == F.home_seed_storage
        )
        self.enterContext(patch("src.home.farm_hut.reference_frame", side_effect=lambda frame: frame))
        self.enterContext(
            patch.object(hut, "slot_seed", side_effect=lambda f, i: f.stored[i].item_id if i < len(f.stored) else None)
        )
        self.enterContext(patch.object(hut, "slot_number", side_effect=lambda f, i: str(f.stored[i].count)))
        self.enterContext(patch.object(hut, "empty_slot", side_effect=lambda f, i: i >= len(f.stored)))
        self.enterContext(patch.object(hut, "add_enabled", side_effect=lambda f: f.enabled))
        self.bar = self.enterContext(patch.object(hut, "bag_cards", side_effect=lambda f: f.cards))
        self.enterContext(patch.object(hut, "card_centers", side_effect=lambda f: tuple(c.x for c in f.cards)))
        self.enterContext(patch.object(hut, "bag_end", side_effect=lambda f, cards: f.end))
        self.enterContext(patch.object(hut.SeedCard, "matches", lambda c, f: c in f.cards))
        self.enterContext(patch.object(hut.SeedCard, "selected", lambda c, f: c == f.selected))
        self.enterContext(patch.object(hut.SeedCard, "deposit_panel", lambda c, f: c == f.selected and f.amount > 0))
        self.enterContext(patch.object(hut.SeedCard, "deposit_number", lambda c, f: str(f.amount)))
        self.ocr = self.enterContext(patch("src.home.farm_hut.recognize", side_effect=lambda task, strips: strips))
        self.inventory = self.enterContext(patch("src.home.farm_hut.HomeInventory")).return_value

    def sequence(self, *views):
        # 各个操作循环共享新帧流，超时必须报错，不能折返重扫。
        frames = iter(views)

        def loop(timeout, *, raise_if_time_out):
            for view in frames:
                self.now += 0.4
                yield view
            raise raise_if_time_out

        self.task.loop.side_effect = loop

    def test_mixed_targets_issue_one_scan_and_one_slot_read_without_touching_bar(self):
        self.inventory.scan.return_value = {400103: 2, 400302: 1}
        self.hut.read_slots = Mock(return_value=slots(self.wheat, self.corn))
        result = self.hut.ensure(iter([AllGrades(WHEAT), MostAbundant(CORN), LeastProduct([310003, 310007])]))
        self.inventory.scan.assert_called_once_with(set(SEED_KINDS) | {400103, 400302})
        self.hut.read_slots.assert_called_once_with()
        self.assertEqual(result.stored, (310003, 310007))
        self.bar.assert_not_called()
        self.task.click.assert_not_called()
        self.task.long_press_drag.assert_not_called()

    def test_read_once_records_zero_product_and_reuses_preview_for_execution(self):
        self.inventory.scan.return_value = {400103: 1, 311909: 5}
        self.hut.read_slots = Mock(return_value=slots(self.wheat))
        stock = self.hut.read()
        self.assertEqual(stock.products[401001], 0)
        self.assertEqual(stock.bag, (self.pie,))
        self.assertEqual(self.hut.ensure([MostAbundant(WHEAT)], stock=stock), stock)
        self.inventory.scan.assert_called_once()
        self.hut.read_slots.assert_called_once_with()

    def test_standalone_least_product_scans_only_requested_products_with_seeds(self):
        self.inventory.scan.return_value = {400103: 1}
        self.hut.read_slots = Mock(return_value=slots(self.wheat, self.corn))
        initial, done = Screen((self.wheat, self.corn)), Screen((self.corn, self.wheat))
        self.sequence(initial, initial, done, done)
        stock = self.hut.ensure_least_product([310003, 310007])
        self.assertEqual(stock.slots, slots(self.corn, self.wheat))
        self.assertEqual(stock.least_product([310003, 310007]), 310007)
        self.inventory.scan.assert_called_once_with(set(SEED_KINDS) | {400103, 400302})
        self.bar.assert_not_called()
        self.task.long_press_drag.assert_called_once_with((724 / 1920, 451 / 1080), (568 / 1920, 451 / 1080))

    def test_failed_scan_exits_before_entering_hut(self):
        self.inventory.scan.side_effect = HomeReadError("Backpack did not settle")
        self.hut.read_slots = Mock()
        with self.assertRaises(HomeReadError):
            self.hut.ensure_most(PIE)
        self.inventory.scan.assert_called_once()
        self.hut.read_slots.assert_not_called()
        self.task.click.assert_not_called()

    def test_quick_add_before_withdrawing_avoids_mixing_unwanted_seeds_into_bar(self):
        self.inventory.scan.return_value = {310003: 12, 310007: 10, 400103: 2, 400302: 5}
        original = (self.pie, SeedStack(310011, 3))
        self.hut.read_slots = Mock(return_value=slots(*original))
        added = Screen((*original, self.wheat, self.corn))
        one = Screen((self.pie, self.wheat, self.corn))
        done = Screen((self.wheat, self.corn))
        self.sequence(Screen(original), added, added, one, one, done, done, done)
        result = self.hut.ensure([LeastProduct([310003, 310007]), MostAbundant(CORN)], exact=True)
        self.assertEqual(result.slots, slots(self.wheat, self.corn))
        self.assertCountEqual(result.bag, original)
        self.assertEqual(
            self.task.click.call_args_list,
            [call(0.884, 0.896), call(677 / 1920, 413 / 1080), call(521 / 1920, 413 / 1080)],
        )
        self.hut.read_slots.assert_called_once()
        self.inventory.scan.assert_called_once()
        self.bar.assert_not_called()
        self.task.scroll_relative.assert_not_called()
        self.task.long_press_drag.assert_not_called()

    def test_swap_before_withdrawal_uses_compaction_to_preserve_other_positions(self):
        last = SeedStack(310011, 4)
        initial = Screen((self.pie, self.wheat, self.corn, last))
        swapped = Screen((last, self.wheat, self.corn, self.pie))
        done = Screen(swapped.stored[:-1])
        stock = SeedStock(slots(*initial.stored), ())
        self.sequence(initial, initial, swapped, swapped, swapped, done, done, done)
        result = self.hut.ensure([310011, 310003, 310007], exact=True, stock=stock)
        self.assertEqual(result.slots, slots(*done.stored))
        self.assertEqual(result.bag, (self.pie,))
        self.task.long_press_drag.assert_called_once_with((1036 / 1920, 451 / 1080), (568 / 1920, 451 / 1080))
        self.task.click.assert_called_once_with(989 / 1920, 413 / 1080)
        self.bar.assert_not_called()

    def test_replace_first_in_three_actions_by_deferring_withdrawal(self):
        last = SeedStack(310011, 3)
        initial = Screen((self.pie, self.corn, last), (self.card,))
        appended = Screen((*initial.stored, self.wheat))
        swapped = Screen((self.wheat, self.corn, last, self.pie))
        done = Screen(swapped.stored[:-1])
        self.sequence(
            initial, initial, initial, appended, appended, appended, swapped, swapped, swapped, done, done, done
        )
        other = SeedStack(310012, 2)
        stock = SeedStock(slots(*initial.stored), (self.wheat, other))
        result = self.hut.ensure([310003, 310007, 310011], exact=True, stock=stock)
        self.assertEqual(result.slots, slots(*done.stored))
        self.assertCountEqual(result.bag, (self.pie, other))
        self.assertEqual(
            self.task.long_press_drag.call_args_list,
            [
                call((356 / 1920, 953 / 1080), (1036 / 1920, 451 / 1080)),
                call((1036 / 1920, 451 / 1080), (568 / 1920, 451 / 1080)),
            ],
        )
        self.task.click.assert_called_once_with(989 / 1920, 413 / 1080)
        self.task.scroll_relative.assert_not_called()

    def test_full_replacement_removes_two_drags_two_and_swaps_once(self):
        prefix = tuple(SeedStack(k, 1) for k in range(310011, 310020))
        a, b = SeedStack(310001, 2), SeedStack(310002, 3)
        initial = Screen((*prefix, a, b, self.pie))
        stock = SeedStock(initial.stored, (self.wheat, self.corn, SeedStack(310005, 5)))
        one = Screen((*prefix, a, self.pie))
        ready = Screen((*prefix, self.pie), (self.card, self.other))
        first = Screen((*ready.stored, self.corn), (self.card,))
        both = Screen((*first.stored, self.wheat))
        done = Screen((*prefix, self.wheat, self.corn, self.pie))
        self.sequence(
            initial, one, one, ready, ready, ready, ready, first, first, first, first, both, both, both, done, done
        )
        result = self.hut.ensure([*stock.stored[:9], 310003, 310007, 311909], exact=True, stock=stock)
        self.assertEqual(result.slots, done.stored)
        self.assertCountEqual(result.bag, (a, b, stock.bag[-1]))
        self.assertEqual(self.task.click.call_count, 2)
        self.assertEqual(self.task.long_press_drag.call_count, 3)
        self.task.scroll_relative.assert_not_called()

    def test_full_replace_first_avoids_shifting_eleven_stacks(self):
        middle = tuple(SeedStack(k, 1) for k in range(310011, 310021))
        initial = Screen((self.pie, *middle, self.corn))
        prepared = Screen((self.corn, *middle, self.pie))
        ready = Screen(prepared.stored[:-1], (self.card,))
        added = Screen((*ready.stored, self.wheat))
        done = Screen((self.wheat, *middle, self.corn))
        self.sequence(
            initial, initial, prepared, prepared, prepared, ready, ready, ready, ready, added, added, added, done, done
        )
        stock = SeedStock(initial.stored, (self.wheat,))
        result = self.hut.ensure([310003, *stock.stored[1:]], exact=True, stock=stock)
        self.assertEqual(result.slots, done.stored)
        self.assertEqual(result.bag, (self.pie,))
        self.task.click.assert_called_once_with(1301 / 1920, 574 / 1080)
        self.assertEqual(self.task.long_press_drag.call_count, 3)
        self.task.scroll_relative.assert_not_called()

    def test_slide_once_retries_swallowed_wheel_no_reverse_no_ocr(self):
        left = Screen(cards=(self.card,))
        right = Screen(cards=(self.other,), end=True)
        self.sequence(left, left, left, left, None, "other", "loading", left, left, right, right)
        self.assertEqual(list(self.hut._find_cards((310007,), list(slots()), slots(310007))), [self.other])
        self.assertEqual(self.task.scroll_relative.call_count, 3)
        self.assertTrue(all(c.args[2] < 0 for c in self.task.scroll_relative.call_args_list))
        self.task.click.assert_not_called()
        self.ocr.assert_not_called()

    def test_no_rescan_or_input_on_missing_seed_at_right_boundary(self):
        end = Screen(cards=(self.other,), end=True)
        self.sequence(end, end)
        self.inventory.scan.return_value = {310003: 12, 310007: 10}
        self.hut.read_slots = Mock(return_value=slots())
        with self.assertRaises(HomeReadError):
            self.hut.ensure_all(WHEAT)
        self.inventory.scan.assert_called_once()
        self.hut.read_slots.assert_called_once()
        self.task.click.assert_not_called()
        self.task.scroll_relative.assert_not_called()

    def test_no_input_on_unknown_or_disappearing_source(self):
        self.sequence(None, "loading", "other", None)
        with self.assertRaises(HomeReadError):
            self.hut._deposit(self.card, 0, 12, 12)
        self.task.click.assert_not_called()
        self.task.scroll_relative.assert_not_called()
        self.task.click_box.assert_not_called()
        self.task.long_press_drag.assert_not_called()

    def test_withdraw_delays_and_retries_only_same_seed(self):
        initial = Screen((self.wheat, self.corn))
        self.sequence(initial, initial, "other", initial, Screen((self.pie,)), initial, Screen((self.corn,)), initial)
        self.hut._withdraw(0, 310003, 310007)
        self.assertEqual(self.task.click.call_args_list, [call(521 / 1920, 413 / 1080)] * 3)
        self.bar.assert_not_called()

    def test_deposit_rechecks_after_dropped_drags_and_closes_accidental_panel(self):
        initial = Screen(cards=(self.card,))
        panel = Screen(cards=(self.card,), selected=self.card, amount=1)
        self.sequence(initial, initial, initial, None, panel, panel, "loading", initial, initial, Screen((self.wheat,)))
        self.hut._deposit(self.card, 0, 12, 12)
        self.assertEqual(
            self.task.long_press_drag.call_args_list,
            [call((356 / 1920, 953 / 1080), (568 / 1920, 451 / 1080))] * 3,
        )
        self.task.click.assert_called_once_with(0.5, 0.32)
        self.bar.assert_not_called()

    def test_no_drag_on_wrong_card_unknown_slot_or_changed_merge_quantity(self):
        wrong = hut.SeedCard(310007, 356)
        self.sequence(Screen(cards=(wrong,)), Screen((self.pie,), (self.card,)), None, "other")
        with self.assertRaises(HomeReadError):
            self.hut._deposit(self.card, 0, 12, 12)
        self.task.long_press_drag.assert_not_called()
        initial = Screen((self.wheat,), (self.card,))
        partial = Screen((SeedStack(310003, 15),), (self.card,))
        self.sequence(initial, partial, initial, initial, Screen((SeedStack(310003, 24),)))
        self.hut._deposit(self.card, 0, 12, 24)
        self.task.long_press_drag.assert_called_once()
        self.task.click.assert_not_called()

    def test_already_done_merge_never_clicks_again(self):
        self.sequence(Screen((SeedStack(310003, 24),)))
        self.hut._deposit(self.card, 0, 12, 24)
        self.sequence(Screen((self.corn,)))
        self.hut._withdraw(0, 310003, 310007)
        self.task.click.assert_not_called()
        self.task.long_press_drag.assert_not_called()
        self.bar.assert_not_called()

    def test_merge_waits_for_readable_source_and_does_not_repeat_after_partial_result(self):
        initial = Screen((self.wheat,), (self.card,))
        self.ocr.side_effect = [[""], ["12"], ["15"], ["12"], ["24"]]
        self.sequence(initial, initial, initial, initial, Screen((SeedStack(310003, 24),)))
        self.hut._deposit(self.card, 0, 12, 24)
        self.task.long_press_drag.assert_called_once()
        self.task.click.assert_not_called()

    def test_partial_quick_add_does_not_retry_on_stale_frame_or_accept_wrong_amount(self):
        stock = SeedStock(slots(), (self.wheat, self.corn))
        partial = Screen((self.corn,))
        wrong = Screen((self.corn, SeedStack(310003, 1)))
        self.sequence(Screen(), partial, Screen(), Screen(), wrong, wrong)
        with self.assertRaises(HomeReadError):
            self.hut.ensure([310007, 310003], exact=True, stock=stock)
        self.task.click.assert_called_once_with(0.884, 0.896)
        self.task.long_press_drag.assert_not_called()
        self.bar.assert_not_called()

    def test_drag_whole_stacks_in_target_order_without_max_refill_or_sort(self):
        initial = tuple(SeedStack(i, 2) for i in range(310011, 310021))
        left = Screen(initial, (self.card, self.other))
        one = Screen((*initial, self.corn), (self.card,))
        done = Screen((*initial, self.corn, self.wheat))
        self.sequence(left, left, left, one, one, one, one, done, done, done)
        stock = SeedStock(slots(*initial), (self.wheat, self.corn, self.pie))
        result = self.hut.ensure([*stock.stored, 310007, 310003], stock=stock)
        self.assertEqual(result.slots, done.stored)
        self.assertEqual(result.bag, (self.pie,))
        self.task.click.assert_not_called()
        self.assertEqual(
            self.task.long_press_drag.call_args_list,
            [
                call((512 / 1920, 953 / 1080), (1192 / 1920, 612 / 1080)),
                call((356 / 1920, 953 / 1080), (1348 / 1920, 612 / 1080)),
            ],
        )
        self.assertEqual(self.bar.call_count, 2)
        self.inventory.scan.assert_not_called()
        self.task.scroll_relative.assert_not_called()

    def test_deposit_chain_chooses_reverse_append_to_save_a_swap_and_relocates(self):
        a, b = SeedStack(310011, 1), SeedStack(310012, 2)
        stock = SeedStock(slots(a, b), (self.wheat, self.corn, self.pie))
        # AB + XY -> YXAB. 先追加 YX 只需两个互换；追加 XY 则需要三个。
        left = Screen((a, b), (self.other, self.card))
        moved = hut.SeedCard(310003, 300)
        one = Screen((a, b, self.corn), (moved,))
        both = Screen((*one.stored, self.wheat))
        swapped = Screen((self.corn, b, a, self.wheat))
        done = Screen((self.corn, self.wheat, a, b))
        stale = Screen(one.stored, left.cards)
        self.sequence(
            left, left, left, stale, stale, stale, one, one, one, both, both, both, swapped, swapped, done, done
        )
        result = self.hut.ensure([310007, 310003], stock=stock)
        self.assertEqual(result.slots, slots(*done.stored))
        self.assertEqual(result.bag, (self.pie,))
        self.assertEqual(self.task.long_press_drag.call_count, 4)
        self.assertEqual(self.task.long_press_drag.call_args_list[1].args[0], (300 / 1920, 953 / 1080))
        self.task.click.assert_not_called()

    def test_full_quick_add_retries_only_while_no_quantity_changed(self):
        rest = tuple(SeedStack(i, 2) for i in range(310011, 310021))
        initial = (self.wheat, self.corn, *rest)
        stock = SeedStock(initial, (self.wheat, self.corn, self.pie))
        partial = (SeedStack(310003, 24), self.corn, *rest)
        done = (partial[0], SeedStack(310007, 20), *rest)
        self.sequence(
            Screen(initial, enabled=False),
            Screen(initial),
            None,
            Screen(initial),
            Screen(initial),
            Screen(initial),
            Screen(partial),
            Screen(partial),
            Screen(done),
            Screen(done),
            Screen(done),
        )
        self.assertEqual(self.hut.ensure([310003, 310007], stock=stock).slots, done)
        self.assertEqual(self.task.click.call_args_list, [call(0.884, 0.896)] * 3)
        self.bar.assert_not_called()
        self.task.scroll_relative.assert_not_called()
        self.task.long_press_drag.assert_not_called()

    def test_quick_add_verifies_and_corrects_the_games_insertion_order(self):
        rest = tuple(SeedStack(i, 1) for i in range(310011, 310021))
        stock = SeedStock(slots(*rest), (self.wheat, self.corn))
        added = Screen((*rest, self.corn, self.wheat))
        done = Screen((*rest, self.wheat, self.corn))
        self.sequence(Screen(rest), added, added, added, done, done)
        result = self.hut.ensure([*stock.stored, 310003, 310007], exact=True, stock=stock)
        self.assertEqual(result, SeedStock(done.stored, ()))
        self.task.click.assert_called_once_with(0.884, 0.896)
        self.task.long_press_drag.assert_called_once()
        self.bar.assert_not_called()
        self.task.scroll_relative.assert_not_called()

    def test_reversed_full_hut_drags_across_rows_without_moving_stacks_to_the_bag(self):
        stacks = [SeedStack(310001 + i, i + 1) for i in range(SLOT_COUNT)]
        stock = SeedStock(tuple(stacks), (self.pie,), {400101: 17})
        target = stock.stored[::-1]
        screens = [Screen(tuple(stacks))] * 2
        for i in range(SLOT_COUNT // 2):
            stacks[i], stacks[-1 - i] = stacks[-1 - i], stacks[i]
            screens.extend([Screen(tuple(stacks))] * 2)
        self.sequence(*screens)
        result = self.hut.ensure(target, exact=True, stock=stock)
        self.assertEqual(result, SeedStock(stock.slots[::-1], stock.bag, stock.products))
        self.assertEqual(self.task.long_press_drag.call_count, 6)
        self.assertEqual(
            self.task.long_press_drag.call_args_list[0], call((1348 / 1920, 612 / 1080), (568 / 1920, 451 / 1080))
        )
        self.ocr.assert_not_called()
        self.inventory.scan.assert_not_called()
        self.bar.assert_not_called()
        self.task.click.assert_not_called()
        self.assertIs(self.hut.ensure(target, exact=True, stock=result), result)
        self.task.loop.assert_called_once()

    def test_reorder_retries_swallowed_drags_and_relocates_after_insertion(self):
        initial = Screen((self.pie, self.corn, self.wheat))
        shifted = Screen((self.wheat, self.pie, self.corn))
        done = Screen((self.wheat, self.corn, self.pie))
        self.sequence(
            *([initial] * 6),
            initial,  # 拖动已发出，但画面尚未变化。
            None,
            "loading",
            "other",
            Screen((self.wheat, self.wheat, self.corn)),
            shifted,
            shifted,
            done,
            done,
        )
        stock = SeedStock(slots(*initial.stored), ())
        result = self.hut.ensure([310003, 310007, 311909], exact=True, stock=stock)
        self.assertEqual(result.slots, slots(*done.stored))
        third = (880 / 1920, 451 / 1080)
        self.assertEqual(
            self.task.long_press_drag.call_args_list,
            [call(third, (568 / 1920, 451 / 1080))] * 3 + [call(third, (724 / 1920, 451 / 1080))],
        )

    def test_reorder_requires_the_right_stacks_and_a_confirmed_result(self):
        initial = Screen((self.corn, self.wheat))
        stock = SeedStock(slots(*initial.stored), ())
        wrong = Screen((self.pie, self.wheat))
        done = Screen((self.wheat, self.corn))
        self.sequence(None, "loading", "other", wrong, wrong, initial, "other", done, done)
        self.assertEqual(self.hut.ensure([310003, 310007], stock=stock).slots, slots(*done.stored))
        self.task.long_press_drag.assert_not_called()
        self.sequence(initial, initial, None, wrong, wrong, "other", done)
        with self.assertRaises(HomeReadError):
            self.hut.ensure([310003, 310007], stock=stock)
        self.task.long_press_drag.assert_called_once()
        self.task.click.assert_not_called()
