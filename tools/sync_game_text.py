"""按游戏 ID 核对国服、日服和台服解包文本。默认校验，--write 同步名称和 OCR 回归样本。"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.i18n import (
    I18N_OUT_DIR,
    I18N_SRC_DIR,
    compile_all,
    ensure_mo_compiled,
    load_catalogs,
    mo_path_for,
    read_mo,
    update_source_entries,
)
from src.data.game_map import map_catalog
from src.data.home_buildings import HomeBuilding
from src.data.home_forging import EQUIPMENT_TARGETS, FORGING_RECIPES, ROMAN_DIFFICULTY
from src.data.home_orders import BACKPACK_ITEMS, PARTICLE_TAB
from src.data.home_recipes import RECIPES_BY_ID, Item
from src.data.lang import build_matcher
from tools.game_cdn import CACHE, GameResources, package_language

ROOT = Path(__file__).resolve().parents[1]
LANG = ROOT / "assets/lang"
LOCALES = {"cn": "zh_CN", "jp": "ja_JP", "tw": "zh_TW"}


def fixture_path(server: str) -> Path:
    return ROOT / f"tests/fixtures/{server}_ocr.json"


class GameText:
    """按主表的实际文本引用读取。words 用有符号的 64 位 ID，部分表的文本列号与字段顺序不同。"""

    def __init__(self, resources: GameResources):
        self.server = resources.server
        self.version = resources.version
        self.archive = resources.archive
        self.lang = package_language(resources.server, self.archive)
        self.rows = {}
        self.values = {}

    def index(self, table):
        if table not in self.rows:
            main = self.archive.get_table(table)
            self.rows[table] = {row[main.names[0]]: row for row in main.rows}
        return self.rows[table]

    def text(self, table, key, field="name") -> str:
        try:
            ref = self.index(table)[key][field]
            if table not in self.values:
                localized = self.archive.get_table(table, self.lang)
                self.values[table] = {row["id"]: row["value"] for row in localized.rows}
            value = self.values[table][int(ref)]
            if not isinstance(value, str) or not value.strip():
                raise ValueError("空文本")
            return value
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"缺少 {self.lang} 文本 {table}[{key}].{field}") from exc

    def word(self, title):
        return self.text("words", title, "words")

    def item_reference(self, item: Item):
        table = self.index("reward_type")[item.item_type]["tableName"]
        if table == "accessory_customed":
            return "accessory", self.index(table)[item.item_id]["accessoryId"]
        return table, item.item_id


def add_name(names, source, target):
    if names.setdefault(source, target) != target:
        raise ValueError(f"同一 msgid 存在不同译名：{source} → {names[source]} / {target}")


def game_names(cn: GameText, game: GameText):
    """只选项目使用的名称字段，避免用剧情或无关按钮的同名词覆盖应用文案。"""
    names = {}

    def pair(table, key, field="name", *, expected=None):
        source = cn.text(table, key, field)
        if expected is not None and source != expected:
            raise ValueError(f"国服 {table}[{key}] 名称与项目不符：{source} / {expected}")
        target = game.text(table, key, field)
        add_name(names, source, target)
        return target

    def pair_item(item: Item):
        ref = cn.item_reference(item)
        if game.item_reference(item) != ref:
            raise ValueError(f"产物引用不一致 {item.item_type}/{item.item_id}")
        pair(*ref, expected=item.name)

    for key, item in BACKPACK_ITEMS.items():
        table = "currency" if item.tab == PARTICLE_TAB else "common_item"
        label = pair(table, key, expected=item.name)
        # 种子商店不显示品质。日文品质前缀还包含连接助词，不能按中文长度截取。
        if item.name.startswith("普通") and item.name.endswith("种子"):
            prefix = "普通の" if game.server == "jp" else "普通"
            if not label.startswith(prefix):
                raise ValueError(f"需复核种子名称 {label}")
            add_name(names, item.name.removeprefix("普通"), label.removeprefix(prefix))
    for building in HomeBuilding:
        pair("home_building", building.game_id, expected=building.display_name)
    for recipe in RECIPES_BY_ID.values():
        if recipe.quality_id is not None:
            pair("products_multi_quality", recipe.quality_id, expected=recipe.name)
        else:
            pair_item(recipe.products[0].item)
    for target in EQUIPMENT_TARGETS.values():
        pair_item(target.item)
        if target.set_id:
            pair("accessory_set", target.set_id, expected=target.set_name)
    for recipe in FORGING_RECIPES.values():
        name = pair("accessory_product", recipe.recipe_id, expected=recipe.name)
        suffix = " " + ROMAN_DIFFICULTY[recipe.difficulty]
        add_name(names, recipe.name + suffix, name + suffix)

    for table, field in (("char_data", "characterName"), ("home_seeds", "cropName")):
        for key in cn.index(table):
            pair(table, key, field)
    for key in (101, 102, 103, 104, 105, 1002, 1003):
        pair("common_tab", key)
    pair("currency", 709)
    for key in (3602, 7901, 80004):
        pair("guide_pic", key, "title")
    for key in ("ui_moduleProduct_01", "ui_moduleProduct_02", "ui_home_common_1", "puzzle_qiboconnect_name"):
        add_name(names, cn.word(key), game.word(key))

    # 简中保留项目任务名和分组格式，其他语言取游戏对应该分类的名称。
    daily = game.text("dungeon_entrust_type", 7)
    add_name(names, "委托每日", "委托每日" if game.server == "cn" else daily)
    group_prefix = {"cn": "每日委托-", "jp": f"{daily} - ", "tw": f"{daily}-"}[game.server]
    for key in (1, 2, 3):
        tag = cn.text("dungeon_material_tag", key)
        add_name(names, f"每日委托-{tag}", group_prefix + game.text("dungeon_material_tag", key))
    stages = {}
    for key in cn.index("dungeon_material"):
        source = cn.text("dungeon_material", key)
        add_name(stages, source, game.text("dungeon_material", key))
    for source, name in stages.items():
        add_name(names, source, name)
    # 台服的锁定版本尚无 game_events[10001]，三个区服均已有活动页标题。
    pair("ui_top_bar", 2, "backTxt", expected="活动")
    pair("ui_top_bar", 121, "backTxt", expected="祖灵战歌")

    maps = {}
    for area in map_catalog().values():
        maps[f"area_{area.id}"] = pair("world_area", area.id, expected=area.name)
        for point in area.waypoints:
            table = "world_borthpos" if point.category == "home_roadsign" else "world_filter_mark"
            maps[f"waypoint_{point.id}"] = pair(table, point.id, expected=point.name)
    return names, stages, maps


def ocr_examples(game: GameText, stages, maps):
    """保留屏幕可见文字，替换动态数量和道具名，去掉按键标记。"""
    word = game.word
    text = game.text
    hints = {
        i: re.sub(r"<(actionkey(?:double)?)>.*?</\1>", "", text("pc_button_hint", i, "text")).strip()
        for i in range(11, 18)
    }
    commission = json.loads((LANG / "commission.json").read_text(encoding="utf-8"))
    event = {
        "event_menu": [text("ui_top_bar", 2, "backTxt")],
        "event_view": [word("ui_gameevents_gotosee")],
        "ancestral_war_song": [text("ui_top_bar", 121, "backTxt")],
    }
    if 10001 in game.index("game_events") and text("game_events", 10001) != event["ancestral_war_song"][0]:
        raise ValueError("祖灵战歌的列表名称与活动页标题不一致")
    chiyo = game.index("game_events")[60002]
    if game.index("game_events_cul")[chiyo["systemId"]]["defaulthero"] != 104001:
        raise ValueError("活动 60002 的修行角色与源千代不符")
    title = text("game_events", 60002)
    guide = chiyo["guideTaskId"]
    prompt = word("gameevents_cul_task_unlock_tips")
    if game.server == "tw" and guide not in game.index("task"):
        # 台服旧版尚无序章任务，保留解锁提示原文，用活动标题核对「狩獵盛典」。
        opening = title
    else:
        opening = text("task", guide)
        prompt = prompt.format(title, opening)
    cards = {
        key: entry["zh_CN"]["string"]
        for key, entry in commission.items()
        if key not in event and "string" in entry["zh_CN"]
    }
    if set(cards.values()) != set(stages):
        raise ValueError(f"委托列表与解包数据不符：{set(cards.values()) ^ set(stages)}")
    signs = ("ranch", "house", "garden", "square")
    character = text("char_data", 101007, "characterName")
    hatch_prompt = word("ui_eggSelectCard_tip_text_2")
    # 对话、设施修复、挑战、商店、双人交互等可能和拾取共用按键。
    blocked = (
        1,
        2,
        16,
        21,
        49,
        50,
        51,
        52,
        68,
        113,
        122,
        136,
        1000,
        1001,
        1002,
        1003,
        1013,
        4100,
        4101,
        4109,
        4113,
        6000,
        10030,
        40000,
    )
    return {
        "chiyo": {
            "event": [title],
            "quest_prompt": [prompt],
            "opening": [opening],
            "activity_menu": [text("ui_top_bar", 2, "backTxt")],
            "skip_scene": [word("ui_plot_skip"), word("ui_repeat_skip")],
            "leave_map": [word("ui_cul_events_tips")],
            "formation_button": [word("ui_cul_starting_choose_3")],
            "shop_unavailable": [
                word("Scenario_pageScenarioShop_1001"),
                word("Cul104001_pageScenarioTravel_cul104001_1040"),
            ],
            "claim": [word("ui_cul_101010_trail_desc_22")],
            "milestone_complete": [word("Cul104001_pageScenarioTravel_cul104001_1069")],
            "claimed": [word("ui_novicetask_alreadyreceived")],
        },
        "cloud_route": {"takeoff": [hints[13]], "altitude": [hints[14], hints[15]]},
        "commission": {
            **{key: [stages[name]] for key, name in cards.items()},
            **event,
            "investigate_objective": [word("dungeon_show_110").format("", 0, 1)],
            "reward_objective": [word("dungeon_show_27")],
        },
        "example": {"confirm_button": [word("common_window_1")], "cancel_button": [word("common_window_2")]},
        "home_order": {
            "praise_compass": [text("common_item", 1830001)],
            "fertility_compass": [text("common_item", 1830002)],
        },
        "home_sales": {
            "title": [word("PageHomeCenterPet_pageHomeCenterNew_1004")],
            "confirm_sale": [word("notice_exchange_sell_immediately")],
            "confirm_materials": [word("notice_exchange_sell_base_material")],
            "confirm_button": [word("common_window_1")],
        },
        "home_production": {
            "batch_duration": [
                word("ui_timeUtil_06").format(1, 7),
                word("ui_timeUtil_07").format(16, 40),
                word("ui_timeUtil_11").format(2),
            ],
            "start_hatching": [text("home_building_group", 3023, "startButtonWord")],
            "hatch_card_prompt": [
                hatch_prompt.format("", text("common_item", key))
                for key, item in BACKPACK_ITEMS.items()
                if item.name.endswith("星结卡")
            ],
            "no_upgrade_chance": [word("ui_page_products_probability") + word("ui_page_products_probability_0")],
            "prefer_low_quality": [word("ui_moduleProduct_01")],
            "prefer_high_quality": [word("ui_moduleProduct_02")],
        },
        "kibo_pair": {
            "title": [word("puzzle_qiboconnect_name")],
            # 右下角是 UI 组合标签，配置表只有各自的词条。按实机“剩余奇波”的顺序组装样本。
            "remaining_label": [word("notice_DungeonCountDown") + word("notice_pagePet_01")],
        },
        "kibo_hut": {
            # 筛选面板按钮与状态栏：第 10/25/26/27 条分别是所有小屋、异色、星彩、闪光。
            "all_huts": [text("system_filtercontent", 10, "filterContent")],
            "hut_controls": [
                word("ui_shortcut_text_page_petbox_move_kibo"),
                word("ui_kibo_box_sort_text_01"),
                word("notice_pagePetBox_05"),
                word("notice_pagePetBox_07"),
            ],
            "filter_heading": [text("system_filtertype", i, "filterTypeName") for i in (31, 33)],
            "shiny": [text("system_filtercontent", 25, "filterContent")],
            "star_color": [text("system_filtercontent", 26, "filterContent")],
            "flash": [text("system_filtercontent", 27, "filterContent")],
            "confirm": [word("common_window_1")],
            "filtering": [word("ui_kibo_box_filter_status")],
            "evolve_title": [word("ui_kibo_evolution_title")],
            "evolve_confirm_body": [word("ui_kibo_evolution_text")],
            # 结果页的这两句是叠加提示，不在解包文本表里，按各服实机原文固定。
            "click_continue": [{"cn": "点击继续", "jp": "タップして続行", "tw": "點擊繼續"}[game.server]],
            "click_end": [{"cn": "点击结束", "jp": "タップして終了", "tw": "點擊結束"}[game.server]],
        },
        "login": {"resource_update": [word("client_not_latest"), text("errorCode", 1909)]},
        "map_names": {k: [v] for k, v in maps.items()},
        "map_ui": {
            "mount": [hints[16]],
            "flying": [hints[17], hints[14], hints[15]],
            "kibo_recall": [hints[12]],
            "kibo_summon": [hints[11]],
            "region_title": [text("ui_top_bar", 14, "backTxt")],
            "world_title": [text("ui_top_bar", 15, "backTxt")],
            "travel": [word("ui_moduleMapDungeonInfo_02")],
            "track": [word("ui_moduleMapCollectionInfo_04"), word("ui_moduleMapCollectionInfo_05")],
            "locked": [
                word(k)
                for k in (
                    "menu_common_lock",
                    "menu_common_unactivation",
                    "notice_sceneStore",
                    "notice_commonjump_lock_map",
                )
            ],
            "enter_home": [word("ui_home_common_2")],
            "leave_home": [text("main_bottom_buttons", 7, "exitText")],
            **{
                key: [word("ui_interactiveManager_07").format(maps[f"waypoint_{i}"])]
                for i, key in enumerate(signs, 70103)
            },
        },
        "navigation": {"panel_exit": [word("ui_shortcut_text_back"), word("ui_shortcut_text_close")]},
        "resource_gathering": {
            "egg_name": [text("common_tab", 1006)],
            "gather_result": [word("ui_pageReward")],
            "blocked_label": [text("world_interact", i, "desc").format(character) for i in blocked],
        },
        "skip_dialog": {"skip_story_prompt": [word("ui_plot_skip")]},
    }


def _matches(matcher, sample, module, key):
    if not isinstance(matcher, re.Pattern):
        return matcher == sample
    if module == "home_production" and key != "hatch_card_prompt":
        return matcher.fullmatch(sample) is not None
    return matcher.search(sample) is not None


def check_ocr(examples, locale, *, exclusions=None, write_maps=False):
    """逐项读取指定语言，避免语言回退或跨服匹配掩盖漏译。所有规则通过后才写地图名称。"""
    maps = None
    for module, entries in examples.items():
        labels = json.loads((LANG / f"{module}.json").read_text(encoding="utf-8"))
        if module == "map_names":
            if labels.keys() != entries.keys():
                raise ValueError(f"地图 OCR 键与地图目录不符：{labels.keys() ^ entries.keys()}")
            maps = labels
        for key, samples in entries.items():
            node = labels[key][locale]
            if not samples:
                raise ValueError(f"{locale} OCR {module}.{key} 缺少样本")
            if module == "map_names" and write_maps:
                if set(node) != {"string"}:
                    raise ValueError(f"地图名称 {key} 不是纯文本")
                (node["string"],) = samples
            matcher = build_matcher(node)
            for sample in samples:
                if not sample.strip() or not _matches(matcher, sample, module, key):
                    raise ValueError(f"OCR {module}.{key} 无法匹配 {locale} 原文 {sample!r}")
            for sample in (exclusions or {}).get(module, {}).get(key, []):
                if _matches(matcher, sample, module, key):
                    raise ValueError(f"OCR {module}.{key} 误匹配 {locale} 原文 {sample!r}")
    if write_maps and maps:
        lines = [f'    "{key}": {json.dumps(node, ensure_ascii=False)}' for key, node in maps.items()]
        (LANG / "map_names.json").write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")


def sync_text(cn: GameText, game: GameText, *, write: bool):
    locale = LOCALES[game.server]
    fixture = fixture_path(game.server)
    names, stages, maps = game_names(cn, game)
    examples = ocr_examples(game, stages, maps)
    # 放弃当前修行、更换用尽的卡片和检查资源完整性时都不能自动确认。
    exclusions = {
        "chiyo": {
            # 花会缘结之约与源千代共用活动类型和未选中图标。
            "event": [game.text("game_events", 60001)],
            "quest_prompt": [game.word("ui_cul_restart"), game.word("Cul104001_pageScenarioTravel_cul104001_1024")],
            "formation_button": [
                game.word("Cul104001_pageScenarioTravel_cul104001_1089"),
                game.word("Cul104001_pageScenarioTravel_cul104001_1090"),
            ],
            "shop_unavailable": [game.word("Cul_Scenario_pageScenarioShop_btnCost")],
            "claim": [game.word("ui_novicetask_alreadyreceived")],
        },
        "home_production": {"hatch_card_prompt": [game.word("ui_eggSelectCard_tip_text_1")]},
        "login": {"resource_update": [game.word("notice_res_check_content")]},
        "navigation": {"panel_exit": [game.word("common_window_1"), game.word("ui_challenge_retry_defeat_btn")]},
    }
    snapshot = {"cn": cn.version, game.server: game.version, "examples": examples, "exclusions": exclusions}
    check_ocr(examples, locale, exclusions=exclusions, write_maps=write)
    if write:
        counts, _ = update_source_entries(
            {source: {locale: target} for source, target in names.items()},
            src_dir=I18N_SRC_DIR,
            locales=(locale,),
        )
        print(f"  [i18n] {locale} 更新 {counts[locale]} 条译文")
        fixture.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        compile_all(I18N_SRC_DIR, I18N_OUT_DIR)
    else:
        ensure_mo_compiled(I18N_SRC_DIR, I18N_OUT_DIR)
    if json.loads(fixture.read_text(encoding="utf-8")) != snapshot:
        raise ValueError(f"{locale} OCR 样本或资源版本已变化，请检查差异并用 --write 更新")
    catalog = load_catalogs(I18N_SRC_DIR)[locale]
    mo = read_mo(mo_path_for(locale, I18N_OUT_DIR))
    for source, target in names.items():
        if catalog.get(source) != target or mo.get(source) != target:
            raise ValueError(f"{locale} i18n_src/MO 与解包数据不符：{source} → {target}")
    samples = sum(len(samples) for module in examples.values() for samples in module.values())
    print(
        f"{locale} {game.version}：{len(names)} 条 UI 名称，{sum(map(len, examples.values()))} 个 OCR 键、{samples} 条样本校验通过。"
    )


def sync_kibo_evolutions(game: GameText, *, write: bool):
    """按客户端宠物 ID 关联下一形态、名称和材料。遇到未知扣费类型时中止生成。"""
    path = ROOT / "assets" / "kibo" / f"evolutions_{game.server}.json"
    rows = {}
    for pet_id, rank in sorted(game.index("pet_rank").items()):
        target = rank["nextPetId"]
        if not target:
            continue
        item = ""
        item_id = count = 0
        if rank["rankBreakthroughCoin"]:
            raise ValueError(f"奇波 {pet_id} 需要额外货币")
        if cost := rank["rankBreakthroughItem"]:
            kind, item_id, count = map(int, cost.split("#"))
            if kind != 3 or count <= 0:
                raise ValueError(f"奇波 {pet_id} 的进化消耗需要复核")
            item = game.text("common_item", item_id)
        rows[str(pet_id)] = [game.text("pet", pet_id), target, game.text("pet", target), item_id, item, count]
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f'  "{key}": {json.dumps(row, ensure_ascii=False)}' for key, row in rows.items()]
        path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")
    if json.loads(path.read_bytes()) != rows:
        raise ValueError(f"{game.server} 奇波进化数据有变，请核对后用 --write 更新")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--server", choices=LOCALES, help="只检查指定区服，默认检查所有区服")
    parser.add_argument("--version", help="试用指定区服的配置表版本")
    parser.add_argument(
        "--write", action="store_true", help="更新 UI 翻译、地图名称和 OCR 样本并编译 ok.mo，保留手写匹配规则"
    )
    args = parser.parse_args(argv)
    if args.version and not args.server:
        parser.error("--version 需要同时指定 --server")
    cn = GameText(GameResources("cn", args.version if args.server == "cn" else None, args.cache))
    for server in [args.server] if args.server else LOCALES:
        game = cn if server == "cn" else GameText(GameResources(server, args.version, args.cache))
        sync_text(cn, game, write=args.write)
        sync_kibo_evolutions(game, write=args.write)


if __name__ == "__main__":
    main()
