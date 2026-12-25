"""根据交易表和本轮配方生成订单需求与背包物品索引。"""

from tools.home.tables import HomeTables, ids, parts


def build_exchange(tables: HomeTables, items: dict) -> dict:
    """手记使用原料图标。出售表另按每个成品、每个品质指定一个或多个涨价标签。"""
    icons = {}
    for item, row in items.items():
        icons.setdefault(row["icon"], item)
    tags: dict[int, dict] = {
        row["TagID"]: {"icon_item": icons[row["TagIcon"]], "items": []} for row in tables.rows("home_exchange_tag")
    }
    prices = {}
    for row in tables.rows("home_exchange_item"):
        item = row["itemId"]
        if row["type"] != 3 or item not in items or item in prices or row["price"] <= 0:
            raise ValueError(f"无效的出售物品 {item}")
        prices[item] = row["price"]
        for tag in ids(row["Tag"]):
            if tag != 999:  # 可出售，不参与行情
                tags[tag]["items"].append(item)
    events = {}
    for row in tables.rows("home_exchange_event"):
        event = row["EventId"]
        group = ids(row["PriceIncreaseTag"])
        if event in events or len(set(group)) != 3 or len(group) != 3 or not tags.keys() >= set(group):
            raise ValueError(f"无效的行情 {event}: {group}")
        events[event] = group
    if len({frozenset(group) for group in events.values()}) != len(events) or bool(prices) != bool(events):
        raise ValueError("出售表与行情不完整或无法区分")
    return {"events": events, "tags": tags, "prices": prices}


def build_orders(tables: HomeTables, recipes: list[dict], forging_recipes: list[dict] | tuple[dict, ...] = ()) -> dict:
    orders = {}
    common = {row["itemId"] for row in tables.rows("home_exchange_item") if row["type"] == 3}
    # Include seeds and wild ingredients even when they cannot be sold.
    # Stronger herbs also share artwork with their ordinary counterparts.
    common.update(row["id"] for row in tables.rows("common_item") if row["subType"] in (33, 203))
    for row in tables.rows("home_exchange_order"):
        needs = parts(row["orderNeedMaterials"])
        if not needs or any(t != 3 or qty <= 0 for t, _, qty in needs):
            raise ValueError(f"家园订单 {row['orderID']} 的需求无效 {needs}")
        orders[row["orderID"]] = [row["orderLevel"], [[i, n] for _, i, n in needs]]
        common.update(i for _, i, _ in needs)

    currencies = set()
    for recipe in recipes:
        common.update(product["id"] for product in recipe["outputs"] if product["type"] == 3)
        currencies.update(product["id"] for product in recipe["outputs"] if product["type"] == 10)
        for slot in recipe["ingredients"]:
            common.update(opt["id"] for opt in slot.get("options", [slot]) if opt["type"] == 3)
            currencies.update(opt["id"] for opt in slot.get("options", [slot]) if opt["type"] == 10)

    for recipe in forging_recipes:
        for slot in recipe.get("ingredients", ()):
            common.update(opt["id"] for opt in slot.get("options", (slot,)) if opt.get("type") == 3)
            currencies.update(opt["id"] for opt in slot.get("options", (slot,)) if opt.get("type") == 10)
        common.update(item["id"] for item in recipe.get("targeting_cost", ()) if item.get("type") == 3)
        common.update(product["id"] for product in recipe.get("possible_outputs", ()) if product.get("type") == 3)

    items = {}
    for ident in sorted(common):
        row = tables.row("common_item", ident)
        if not row["bagType"]:
            continue
        items[ident] = {
            "name": tables.name("common_item", ident),
            "tab": row["subType"],
            "grade": row["itemGrade"],
            "rarity": row["rarity"],
            "icon": row["icon"],
        }
    for ident in sorted(currencies):
        row = tables.row("currency", ident)
        items[ident] = {
            "name": tables.name("currency", ident),
            "tab": 10,
            "grade": 0,
            "rarity": row.get("quality", 0),
            "icon": row["icon"],
        }
    if not orders or any(i not in items for _, needs in orders.values() for i, _ in needs):
        raise ValueError("家园订单的背包物品不完整")
    return {
        "orders": orders,
        "items": items,
        "exchange": build_exchange(tables, items),
    }
