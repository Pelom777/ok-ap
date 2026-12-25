import json
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

from src.data.home_orders import FOOD_PRIORITIES, TERMINAL_RECIPES, output_ids
from src.data.home_recipes import FORGING_RECIPES_BY_ID
from src.home.terminal import (
    CONSUMERS,
    HomeTerminal,
    RevisionChanged,
    VirtualRecipe,
    _settle,
    allocate_batches,
    available_stock,
    batch_remaining,
)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "terminal.json"
        self.enterContext(patch("src.home.terminal.HOME_TERMINAL_FILE", self.path))
        self.enterContext(patch.dict(CONSUMERS, test=lambda *args: None))
        self.t = HomeTerminal("A")

    def scan(self, counts, at=1):
        return self.t.apply_scan(self.t.read()["revision"], counts, at)

    def start(self, item, runs, cost, eta=100):
        recipe = FORGING_RECIPES_BY_ID[7] if item == 50045 else TERMINAL_RECIPES[item]
        return self.t.confirm_start(self.t.read()["revision"], item, recipe, recipe.buildings[0], runs, cost, eta)

    def test_fifo_all_six_position_streams(self):
        for events in product(range(-2, 3), repeat=6):
            requests, batches, expected = [], [], []
            units = []
            for i, n in enumerate(events, 1):
                if n > 0:
                    requests.append({"id": i, "item": 350000, "quantity": n, "remaining": n})
                    units.extend([i] * n)
                elif n < 0:
                    batches.append({"id": i, "item": 350000, "remaining": -n})
                    for _ in range(min(len(units), -n)):
                        expected.append((i, units.pop(0)))
            allocations, left = allocate_batches(requests, batches)
            self.assertEqual([(b, r) for b, r, qty in allocations for _ in range(qty)], expected)
            self.assertEqual(left, {r["id"]: units.count(r["id"]) for r in requests})

    def test_reverse_eta_and_cancel(self):
        self.scan({350000: 4, 300000: 30})
        a = self.t.add_request(350000, 4)
        b1 = self.start(350000, 3, {300000: 9}, 120)
        b = self.t.add_request(350000, 6)
        b2 = self.start(350000, 5, {300000: 15}, 60)
        state = self.t.read()
        self.assertEqual(
            allocate_batches(state["requests"], state["batches"]), ([(b1, a, 3), (b2, a, 1), (b2, b, 4)], {a: 0, b: 2})
        )
        state = self.scan({350000: 9}, 60)
        self.assertEqual([r["remaining"] for r in state["requests"]], [3, 2])
        self.t.cancel_request(a)
        state = self.scan({350000: 12}, 120)
        self.assertEqual(state["requests"][0]["remaining"], 2)
        self.assertEqual(available_stock(state)[300000], 6)
        self.assertFalse(state["batches"])

    def test_partial_gain_consumption_and_expiry(self):
        self.scan({350000: 100, 300000: 30})
        self.t.add_request(350000, 10)
        self.start(350000, 10, {300000: 30})
        self.start(1200001, 1, {350000: 5})
        for at, count, owed in [(50, 101, 4), (99, 101, 4), (100, 103, 2)]:
            state = self.scan({350000: count}, at)
            self.assertEqual(state["requests"][0]["remaining"], owed)
        self.assertEqual([b["item"] for b in state["batches"]], [1200001])
        self.assertEqual(batch_remaining(state["batches"][0]), 1)
        self.assertFalse(self.scan({1200001: 5}, 101)["batches"])

    def test_owner_restart_virtual_and_stale_writes(self):
        recipe = VirtualRecipe(((350000, 4), (350000, 4)), "test")
        self.scan({350000: 8})
        rid = self.t.add_request(recipe, 1, owner="cards")
        rev = self.t.confirm_consumption(rid, rid, {0: (350000, 4)})
        t = HomeTerminal("A")
        self.assertEqual(t.add_request(recipe, 1, owner="cards"), rid)
        self.assertEqual(t.read()["revision"], rev)
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            t.add_request(recipe, 1, owner="cards", kiln=True)
        with self.assertRaises(ValueError):
            t.confirm_consumption(rev, rid, {1: (350000, 4), 0: (350000, 4)})
        with self.assertRaises(RevisionChanged):
            t.apply_scan(rid, {350000: 8}, 10)
        self.assertEqual(before, self.path.read_bytes())
        t.confirm_consumption(rev, rid, {1: (350000, 4)})
        self.assertFalse(t.read()["requests"])
        self.assertEqual(available_stock(t.read())[350000], 0)

    def test_refresh_virtual_request_resets_lines_without_refunding_confirmed_inputs(self):
        self.scan({350000: 8})
        recipe = VirtualRecipe(((350000, 4), (350000, 4)), "test")
        rid = self.t.add_request(recipe, 1, owner="home.orders")
        rev = self.t.confirm_consumption(rid, rid, {0: (350000, 4)})
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.t.replace_virtual_request(rev, "home.orders", VirtualRecipe((), "test"))
        self.assertEqual(self.path.read_bytes(), before)
        updated = self.t.replace_virtual_request(rev, "home.orders", VirtualRecipe(((350000, 4),), "test"))
        snapshot = self.t.read()
        (row,) = snapshot["requests"]
        self.assertEqual(updated, rev + 1)
        self.assertEqual(row["id"], updated)
        self.assertNotIn("consumed_slots", row)
        self.assertEqual(available_stock(snapshot)[350000], 4)
        regular = self.t.add_request(350000, 1, owner="other")
        with self.assertRaises(ValueError):
            self.t.replace_virtual_request(regular, "other", None)
        self.assertEqual([r["id"] for r in self.t.read()["requests"]], [updated, regular])

    def test_forge_budget_split_scan_reboot_and_late_requests(self):
        self.scan({50045: 3, 50028: 1, 702: 400})
        self.t.add_request(50045, 2)
        self.t.add_request(50028, 1)
        self.start(50045, 2, {702: 400})
        self.assertEqual(batch_remaining(self.t.read()["batches"][0]), 2)
        self.t.add_request(50028, 1)
        state = self.scan({50045: 4}, 105)
        self.assertEqual(state["batches"][0]["received"], 1)
        self.assertEqual(batch_remaining(state["batches"][0]), 1)
        self.t = HomeTerminal("A")
        state = self.scan({50028: 3, 50045: 4}, 106)
        self.assertFalse(state["batches"])
        self.assertEqual([(r["item"], r["remaining"]) for r in state["requests"]], [(50045, 1), (50028, 1)])

    def test_food_specific_before_flexible(self):
        key = next(iter(FOOD_PRIORITIES))
        ids = output_ids(key)
        self.scan(dict.fromkeys(ids, 0))
        self.t.add_request(key, 2)
        self.t.add_request(ids[0], 1)
        self.start(key, 2, {}, 20)
        self.start(ids[0], 1, {}, 40)
        state = self.scan({ids[0]: 1, ids[2]: 1}, 25)
        self.assertEqual([r["remaining"] for r in state["requests"]], [1])
        self.assertEqual(state["batches"][0]["item"], key)

    def test_reject_invalid_and_discard_legacy(self):
        self.path.write_text(json.dumps({"version": 3, "requests": [{}]}))
        self.assertFalse(self.t.read()["requests"])
        for item in (
            -1,
            "virtual:fake",
            VirtualRecipe((), "test"),
            VirtualRecipe(((350000, 1),), "unknown"),
            VirtualRecipe(((-1, 1),), "test"),
        ):
            with self.assertRaises(ValueError):
                self.t.add_request(item, 1)  # ty: ignore[invalid-argument-type] - deliberate invalid ID
        self.assertEqual(self.t.add_request(350000, 1), 1)
        self.assertEqual(HomeTerminal("B").add_request(350000, 2), 1)
        self.t.read()["requests"].clear()
        self.assertEqual(self.t.read()["requests"][0]["quantity"], 1)
        with self.assertRaises(ValueError):
            self.start(350000, 0, {})
        self.assertEqual(self.t.read()["revision"], 1)

    def test_forge_every_partial_collection_and_repeated_observation(self):
        checked = 0
        # Each attempt yields either requested item or something else. Revisit at every cut.
        for attempts in range(1, 5):
            for drops in product((50045, 50028, None), repeat=attempts):
                for cut in range(attempts + 1):
                    state = {
                        "stock": {key: {"last_count": 1, "consumed": 0} for key in (50045, 50028)},
                        "requests": [
                            {"id": i, "item": key, "quantity": 4, "remaining": 4}
                            for i, key in enumerate((50045, 50028), 1)
                        ],
                        "batches": [
                            {"id": 3, "item": 50045, "recipe_id": 7, "eta_at": 100, "attempts": attempts, "received": 0}
                        ],
                    }

                    def counts(n):
                        return {key: 1 + drops[:n].count(key) for key in (50045, 50028)}

                    _settle(state, counts(cut), 50)
                    _settle(state, counts(cut), 50)
                    _settle(state, counts(attempts), 100)
                    self.assertFalse(state["batches"])
                    actual = {r["item"]: r["remaining"] for r in state["requests"]}
                    self.assertEqual(
                        [actual.get(k, 0) for k in (50045, 50028)], [4 - drops.count(k) for k in (50045, 50028)]
                    )
                    checked += 1
        self.assertEqual(checked, 546)

    def test_malformed_partial_receipts_and_invalid_revision_cannot_write(self):
        self.scan({350000: 4})
        rid = self.t.add_request(VirtualRecipe(((350000, 2), (350000, 2)), "test"), 1)
        for rev in (None, True, float(rid)):
            with self.assertRaises(RevisionChanged):
                self.t.apply_scan(rev, {350000: 0}, 1)
        data = json.loads(self.path.read_bytes())
        request = data["accounts"]["A"]["requests"][0]
        for bad in ([0, 0], [2], [-1], [True], [0, 1]):
            request["consumed_slots"] = bad
            self.path.write_text(json.dumps(data))
            before = self.path.read_bytes()
            with self.assertRaises(ValueError):
                self.t.cancel_request(rid)
            self.assertEqual(self.path.read_bytes(), before)
