"""由 tools/gen_lang_stubs.py 自动生成，请勿手改。

为 self.lang.<模块>.<key> 提供静态类型提示：
  - 自动补全：输入 self.lang.<模块>. 时列出全部 key
  - 悬浮提示：hover 显示该 key 在基准语言下的对应值

string 节点 -> str（运行时按当前 UI 语言取值，docstring 显示基准值）；
pattern 节点 -> re.Pattern[str]（docstring 显示文本）。
"""

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import LangModule as _LangModuleBase

    _LangModuleBaseT = _LangModuleBase
else:
    _LangModuleBaseT = object


class ChiyoModule(_LangModuleBaseT):
    """chiyo — OCR 语言节点（值取自 zh_CN）"""

    event: re.Pattern[str]
    """刃鸣|狩猎盛典"""

    quest_prompt: re.Pattern[str]
    """解锁活动|完成任务|立即前往"""

    opening: re.Pattern[str]
    """开幕.{0,3}狩猎|狩猎盛典"""

    activity_menu: re.Pattern[str]
    """活动"""

    skip_scene: re.Pattern[str]
    """跳过|略过"""

    leave_map: re.Pattern[str]
    """行动力|游历"""

    formation_button: re.Pattern[str]
    """^\\s*编\\s*队\\s*$"""

    shop_unavailable: re.Pattern[str]
    """售罄|已达到每日购买上限"""

    claim: re.Pattern[str]
    """^\\s*领[取収]\\s*$"""

    milestone_complete: re.Pattern[str]
    """已完成|已领取"""

    claimed: re.Pattern[str]
    """已领取"""


class CloudRouteModule(_LangModuleBaseT):
    """cloud_route — OCR 语言节点（值取自 zh_CN）"""

    takeoff: re.Pattern[str]
    """起飞"""

    altitude: re.Pattern[str]
    """提升高度|降低高度"""


class CommissionModule(_LangModuleBaseT):
    """commission — OCR 语言节点（值取自 zh_CN）"""

    investigate_objective: re.Pattern[str]
    """前往调查"""

    reward_objective: re.Pattern[str]
    """宝箱|领取任务奖励"""

    event_menu: str
    """活动"""

    event_view: str
    """前往查看"""

    ancestral_war_song: str
    """祖灵战歌"""

    silver_glimmer: str
    """银光闪闪"""

    crystal_extraction: str
    """结晶萃取"""

    hundredfold_tempering: str
    """千锤百炼"""

    fearless_anvil: str
    """无惧之战砧"""

    withering_elegy: str
    """凋零的挽歌"""

    gentle_thunder: str
    """温和的雷鸣"""

    deep_nest_nightmare: str
    """深巢梦魇"""

    forest_dream: str
    """林间幻梦"""

    devouring_abyss: str
    """吞噬之渊"""

    scorching_domain: str
    """焚灼之域"""

    azure_thunder_guard: str
    """苍雷之卫"""

    blazing_flame_guard: str
    """烈炎之佑"""

    evergreen_shelter: str
    """常青之庇"""

    torrent_guard: str
    """湍流之守"""

    hill_frontier: str
    """丘薮之陲"""

    gale_guard: str
    """长风之护"""

    stone_shield: str
    """厚岩之盾"""

    frost_barrier: str
    """严寒之屏"""

    sun_moon_guard: str
    """日月之捍"""

    searing_guard: str
    """急炽之御"""


class ExampleModule(_LangModuleBaseT):
    """example — OCR 语言节点（值取自 zh_CN）"""

    confirm_button: str
    """确认"""

    cancel_button: str
    """取消"""


class HomeOrderModule(_LangModuleBaseT):
    """home_order — OCR 语言节点（值取自 zh_CN）"""

    praise_compass: str
    """恩赞星律罗盘"""

    fertility_compass: str
    """丰壤星律罗盘"""


class HomeProductionModule(_LangModuleBaseT):
    """home_production — OCR 语言节点（值取自 zh_CN）"""

    batch_duration: re.Pattern[str]
    """(?=[0-9])(?:([0-9]+)小时)?(?:([0-9]{1,2})分钟)?(?:([0-9]{1,2})秒)?"""

    start_hatching: re.Pattern[str]
    """^开始孵化$"""

    hatch_card_prompt: re.Pattern[str]
    """^本次孵化将消耗[^*×xX0-9]+星结卡[*×xX]1[,，]?是否确认孵化[?？]?$"""

    no_upgrade_chance: re.Pattern[str]
    """升星概率[:：]?无"""

    prefer_low_quality: re.Pattern[str]
    """(?:优先低品质食材|优先低星(?:级)?食材)"""

    prefer_high_quality: re.Pattern[str]
    """(?:优先高品质食材|优先高星(?:级)?食材)"""


class HomeSalesModule(_LangModuleBaseT):
    """home_sales — OCR 语言节点（值取自 zh_CN）"""

    title: str
    """货品出售"""

    confirm_sale: re.Pattern[str]
    """^是否确认出售选中的货品[？?]?$"""

    confirm_materials: re.Pattern[str]
    """^确定售卖基础素材么"""

    confirm_button: re.Pattern[str]
    """^确[认定]$"""


class KiboHutModule(_LangModuleBaseT):
    """kibo_hut — OCR 语言节点（值取自 zh_CN）"""

    all_huts: str
    """所有小屋"""

    shiny: str
    """异色"""

    star_color: re.Pattern[str]
    """星彩|早彩"""

    flash: str
    """闪光"""

    confirm: str
    """确认"""

    filtering: re.Pattern[str]
    """奇波筛选中|筛选中"""

    evolve_title: str
    """奇波成长"""

    evolve_confirm_body: re.Pattern[str]
    """奇波成长不可逆转?[,，]?确认要继续吗[?？]?"""

    click_continue: str
    """点击继续"""

    click_end: str
    """点击结束"""

    hut_controls: re.Pattern[str]
    """移动奇波|整理小屋|放生|奇波小屋"""

    filter_heading: re.Pattern[str]
    """筛选范围|特殊奇波类型"""


class KiboPairModule(_LangModuleBaseT):
    """kibo_pair — OCR 语言节点（值取自 zh_CN）"""

    title: re.Pattern[str]
    """奇波好伙伴"""

    remaining_label: re.Pattern[str]
    """剩余.{0,4}(?:奇波|数量)"""


class LoginModule(_LangModuleBaseT):
    """login — OCR 语言节点（值取自 zh_CN）"""

    resource_update: re.Pattern[str]
    """需要更新.*游戏资源|游戏资源.*需要更新|检测到更新内容[，,]?游戏即将重启|检测到游戏更新[，,]?(?:需要|请)重启游戏完成更新"""


class MapNamesModule(_LangModuleBaseT):
    """map_names — OCR 语言节点（值取自 zh_CN）"""

    area_100000: str
    """新芽山谷"""

    waypoint_1000001: str
    """狼嚎平原·星脉节点"""

    waypoint_1000002: str
    """倚风林地·星脉节点"""

    waypoint_1000003: str
    """雾叶密林·星脉节点"""

    waypoint_1000004: str
    """缘岩山地·星脉节点"""

    waypoint_1000005: str
    """迹影崖谷·星脉节点"""

    waypoint_1000011: str
    """灰石遗迹·简易节点"""

    waypoint_1000012: str
    """残迹深涧·简易节点"""

    waypoint_1000013: str
    """沐风小径·简易节点"""

    waypoint_1000014: str
    """风障山坞·简易节点"""

    waypoint_1000015: str
    """唤雷遗迹·简易节点"""

    waypoint_1000016: str
    """帝那图姆·简易节点"""

    waypoint_1000017: str
    """幽湾白陵·简易节点"""

    waypoint_1000100: str
    """夏露露村"""

    waypoint_1000101: str
    """弗利斯城邦"""

    waypoint_100101: str
    """日渡尘影·日渡塔遗迹"""

    waypoint_1001001: str
    """巨刺凶鸟"""

    waypoint_1001002: str
    """铁鬃霸主"""

    waypoint_1001003: str
    """角斗蜥"""

    waypoint_1001004: str
    """森彩灵蝶"""

    waypoint_1001005: str
    """怯影之翼"""

    area_101000: str
    """弗利斯城邦"""

    waypoint_1010002: str
    """融冬湖·星脉节点"""

    waypoint_1010003: str
    """弗利斯城·星脉节点"""

    waypoint_1010004: str
    """迷迹森林·星脉节点"""

    waypoint_1010005: str
    """终战之痕·星脉节点"""

    waypoint_1010001: str
    """贡多洛镇·简易节点"""

    waypoint_1010006: str
    """护林员之家·简易节点"""

    waypoint_1010007: str
    """缤纷巡游团·简易节点"""

    waypoint_1010008: str
    """花林幽境·简易节点"""

    waypoint_1010009: str
    """壬阳关·简易节点"""

    waypoint_1010010: str
    """执言者祭坛·简易节点"""

    waypoint_1010011: str
    """融冬飞瀑·简易节点"""

    waypoint_1010012: str
    """瀑布湖·简易节点"""

    waypoint_1010014: str
    """丰饶谷地·简易节点"""

    waypoint_1010013: str
    """委托·弗利斯城邦"""

    waypoint_1011001: str
    """雷冠牦"""

    waypoint_1011004: str
    """炎鬃霸主"""

    waypoint_1011002: str
    """幻域兽·柯瑞夏"""

    waypoint_1011003: str
    """幻域兽·阿玛尔蒂亚"""

    area_200000: str
    """夏露露村"""

    waypoint_2000001: str
    """夏露露村·星脉节点"""

    waypoint_2005003: str
    """委托·夏露露村"""

    area_701001: str
    """家园"""

    waypoint_70103: str
    """牧场"""

    waypoint_70104: str
    """主宅"""

    waypoint_70105: str
    """景观区"""

    waypoint_70106: str
    """中央广场"""


class MapUiModule(_LangModuleBaseT):
    """map_ui — OCR 语言节点（值取自 zh_CN）"""

    mount: re.Pattern[str]
    """^骑乘$"""

    flying: re.Pattern[str]
    """退出骑乘|提升高度|降低高度"""

    kibo_recall: re.Pattern[str]
    """唤回奇波"""

    kibo_summon: re.Pattern[str]
    """召出奇波"""

    marker_distance: re.Pattern[str]
    """(?i)^\\s*[0-9]{1,4}\\s*[m米]\\s*$"""

    region_title: re.Pattern[str]
    """冒险地图"""

    world_title: re.Pattern[str]
    """世界地图"""

    travel: re.Pattern[str]
    """^(?:传送|前往传送)$"""

    track: re.Pattern[str]
    """^(?:追踪|取消追踪)$"""

    locked: re.Pattern[str]
    """未解锁|尚未开启|尚未开放|暂未开放|未激活|未开启|未开放"""

    enter_home: re.Pattern[str]
    """(?:进入|前往)家园"""

    leave_home: re.Pattern[str]
    """离开家园"""

    ranch: re.Pattern[str]
    """前往牧场"""

    house: re.Pattern[str]
    """前往主宅"""

    garden: re.Pattern[str]
    """前往景观区"""

    square: re.Pattern[str]
    """前往中央广场"""


class NavigationModule(_LangModuleBaseT):
    """navigation — OCR 语言节点（值取自 zh_CN）"""

    panel_exit: re.Pattern[str]
    """^(?:返回|关闭)$"""


class ResourceGatheringModule(_LangModuleBaseT):
    """resource_gathering — OCR 语言节点（值取自 zh_CN）"""

    egg_name: re.Pattern[str]
    """蛋|卵"""

    gather_result: re.Pattern[str]
    """(?i)^\\s*(?:GET|获得)\\s*[!！]?\\s*$"""

    blocked_label: re.Pattern[str]
    """伐木[场場]|元素祭[坛壇]|[寻尋][觅覓][潜潛][影景]|修[复復]|坐[骑騎]挑[战戰]|奇波[变變]身|建造|星[辉輝][矿礦][场場]|[采採]石[场場]|[采採]集小屋|[调調][查査]|商店|小[铺鋪舖]|[阅閱][读讀]|互[动動]|前往|(?<!千)[层層]|[触觸]摸花瓣|推[动動]|按[压壓]|[开開][启啟](?:玩法|挑[战戰]|祖[灵靈][试試][炼煉])|[进進]入[试試][炼煉]|[双雙]人交互|[采採][矿礦][场場]|[对對][话話]|投食[点點]|[开開]始|看[书書]|深藏器中[·・•‧]?[乌烏]咪|藏在[这這][里裡裏]|堆[叠疊]抱枕|[继繼][续續]前[进進]|下一[阶階]段|[结結]束教程|退出副本"""


class SkipDialogModule(_LangModuleBaseT):
    """skip_dialog — OCR 语言节点（值取自 zh_CN）"""

    skip_story_prompt: re.Pattern[str]
    """跳过.{0,6}剧情"""


class _LangAccessorTyped:
    """self.lang 的类型化声明（仅类型提示，运行时由 __getattr__ 动态加载）"""

    chiyo: ChiyoModule
    cloud_route: CloudRouteModule
    commission: CommissionModule
    example: ExampleModule
    home_order: HomeOrderModule
    home_production: HomeProductionModule
    home_sales: HomeSalesModule
    kibo_hut: KiboHutModule
    kibo_pair: KiboPairModule
    login: LoginModule
    map_names: MapNamesModule
    map_ui: MapUiModule
    navigation: NavigationModule
    resource_gathering: ResourceGatheringModule
    skip_dialog: SkipDialogModule
