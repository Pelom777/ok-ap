"""由本项目功能自行持久化的数据路径，均相对于安装目录。"""

from pathlib import Path

USER_DATA = Path("user_data")
CHAR_DIR = USER_DATA / "char"
COMBAT_DIR = USER_DATA / "combat"
ROUTE_DIR = USER_DATA / "route"
PATROL_DIR = USER_DATA / "patrol"
WORKSHOP_DIR = USER_DATA / "workshop"
ROUTE_META_NAME = "meta.py"
LEGACY_CHAR_DIR = USER_DATA / "chara"
ACCOUNT_OVERRIDES_FILE = USER_DATA / "configs" / "account_scoped_overrides.json"
KEY_MAPPING_FILE = USER_DATA / "configs" / "key_mapping.json"
ROUTE_PLANS_FILE = USER_DATA / "configs" / "route_plans.json"
PATROL_PLANS_FILE = USER_DATA / "configs" / "patrol_plans.json"
QUEUE_PLANS_FILE = USER_DATA / "configs" / "super_queue_plans.json"
SUBROUTE_SETTINGS_FILE = USER_DATA / "configs" / "subroute_settings.json"
QUEUE_TIMING_FILE = USER_DATA / "super_queue" / "timing.json"
HOME_RULES_FILE = USER_DATA / "home" / "rules.json"
HOME_TERMINAL_FILE = USER_DATA / "home" / "terminal.json"
HOME_MARKET_FILE = USER_DATA / "home" / "market.json"
HOME_SALE_PENDING_FILE = USER_DATA / "home" / "sale_pending.json"
REPORTS_DIR = USER_DATA / "reports"


def queue_selection_file(plans: Path) -> Path:
    return plans.with_suffix(".selected.json")
