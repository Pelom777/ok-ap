"""Reserve whole orders against one stock snapshot and the static recipe graph."""

from collections import Counter
from dataclasses import dataclass

from src.data.home_buildings import HomeBuilding
from src.data.home_orders import ORDER_RECIPES

# All nine elemental currencies are interchangeable in ore conversions.
PARTICLES = -1


@dataclass(frozen=True, slots=True)
class Order:
    item: int
    quantity: int


@dataclass(frozen=True, slots=True)
class Batch:
    item: int
    quantity: int
    inputs: tuple[tuple[int, int], ...]

    @property
    def recipe(self):
        return ORDER_RECIPES[self.item]

    @property
    def seconds(self):
        return self.recipe.seconds * self.quantity

    def available(self, stock):
        return min(self.quantity, *(stock.get(i, 0) // cost for i, cost in self.inputs))


def inventory_items(orders, *, kiln=False):
    pending = {order.item for order in orders}
    result = set()
    while pending:
        item = pending.pop()
        if item in result:
            continue
        result.add(item)
        recipe = ORDER_RECIPES.get(item)
        if recipe and (kiln or HomeBuilding.ELEMENTAL_KILN not in recipe.buildings):
            for slot in recipe.ingredients:
                pending.update(o.item.item_id for o in slot.options if o.item.item_type == 3)
    return result


def _reserve(item, count, stock, jobs, kiln, ancestors):
    used = min(stock[item], count)
    stock[item] -= used
    if used == count:
        return True
    recipe = ORDER_RECIPES.get(item)
    if not recipe or item in ancestors or (not kiln and HomeBuilding.ELEMENTAL_KILN in recipe.buildings):
        return False

    output = recipe.products[0].count
    batches = (count - used + output - 1) // output
    for slot in recipe.ingredients:
        first = slot.options[0]
        if first.item.item_type == 10:
            stock[PARTICLES] -= first.count * batches
            if stock[PARTICLES] < 0:
                return False
        elif len(slot.options) == 1:
            if not _reserve(first.item.item_id, first.count * batches, stock, jobs, kiln, ancestors | {item}):
                return False
        # Wood for charcoal is allocated last, after all mandatory uses of either wood.
    jobs[item] += batches
    stock[item] += output * batches - (count - used)
    return True


def _batches(jobs, remaining):
    result = []
    for item, quantity in jobs.items():
        recipe = ORDER_RECIPES[item]
        inputs = []
        for slot in recipe.ingredients:
            first = slot.options[0]
            if first.item.item_type == 10:
                inputs.append((PARTICLES, first.count))
            elif len(slot.options) == 1:
                inputs.append((first.item.item_id, first.count))
            else:
                # The catalog's only interchangeable backpack slot is charcoal's wood.
                (wood,) = recipe.ingredients
                for option in wood.options:
                    key = option.item.item_id
                    count = min(quantity, remaining[key] // option.count)
                    if count:
                        result.append(Batch(item, count, ((key, option.count),)))
                        quantity -= count
                if quantity:
                    return None
        if quantity:
            result.append(Batch(item, quantity, tuple(inputs)))
    return result


def plan_orders(orders, stock, *, kiln=False, buildings=None):
    """Maximize complete orders, retaining board order on ties. At most 15 cards."""
    best, batches = [], []

    def choose(index, remaining, jobs, accepted):
        nonlocal best, batches
        if len(accepted) + len(orders) - index <= len(best):
            return
        if index == len(orders):
            if (plan := _batches(jobs, remaining)) is not None and (
                buildings is None or all(any(b in buildings for b in job.recipe.buildings) for job in plan)
            ):
                best, batches = accepted, plan
            return
        order = orders[index]
        available, proposed = remaining.copy(), jobs.copy()
        if (
            order.quantity > 0
            and _reserve(order.item, order.quantity, available, proposed, kiln, set())
            and _batches(proposed, available) is not None
        ):
            choose(index + 1, available, proposed, [*accepted, order])
        choose(index + 1, remaining, jobs, accepted)

    choose(0, Counter(stock), Counter(), [])
    return best, batches
