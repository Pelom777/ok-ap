# 现有调用方怎么使用新家园终端

[重写方案](home_terminal_rewrite.md#3-hometerminal-的主要方法) ·
[账本算法](home_terminal_ledger_design.md) · [终端页面](#2-家园终端页面) ·
[更新背包](#3-更新背包和自动补货) ·
[手动制作](#4-手动制作怎样持续执行) ·
[家园订单](#5-家园订单怎样提交虚拟配方和提供消耗函数) ·
[超级队列](#6-超级队列的两个入口) · [日常与账号](#7-账号和日常任务) ·
[联动算例](#8-一次跨入口的调用示例)

这是重写后的调用约定。文中的源码链接指向当前要改的位置，Python 示例使用拟定的
新接口。一次下单可以跨多个任务完成，打开页面、退出任务或重启程序都不需要重新提
交请求。

**所有制作都用 `add_request(item, quantity)` 下单。普通物品和装备传整数 ID，家
园订单直接传 `VirtualRecipe`，数量为 1。只想更新库存就调用
`refresh_inventory`。需要实际制作才调用 `run_once`。** 下单的那个任务可以先结
束，后续任务用同一账号的账本继续。

| 用户操作 | 谁下单 | 谁操作游戏 | 什么时候算这次操作成功 |
|---|---|---|---|
| 在终端添加道具或装备 | `HomeTerminalTab` | 无 | 拿到请求 ID |
| 在终端点“更新背包库存” | `HomeInventoryTask` 根据规则下单 | 该任务收取、扫包 | 本次常规扫描和规则检查完成。即使有请求也不自动制作 |
| 独立运行“更新背包库存” | 同上 | 该任务按“自动开始制作”决定是否继续 | 开启自动制作时还要等制作完成，缺料则报告未完成 |
| 在终端点“制作” | 无 | `HomeProductionTask` | 全部制作完成。材料齐备时调度器也会执行配方的消耗函数 |
| 家园每日 | 看板卡片组成 `VirtualRecipe`，清单按 MAX 减预留份数下单 | 独立时统一执行，队列中交给随队制作 | 确认交付后扣料，确认完工后检查出售 |
| 超级队列的“终端下单” | `SuperQueueTask._execute()` | 无 | 请求已登记。相同成员已有请求时跳过 |
| 超级队列的“随队制作” | 无 | `SuperQueueTask._produce()` | 完成当前调度，或把回访时间交给队列。需要交付时由看板确认 |
| 一键日常 | 家园每日和库存更新共用本轮补货记录 | 单轮队列交替执行日常和到期制作 | 全部勾选项与在办制作收尾后归档本账号，外层队列启动时由外层接管制作 |

## 旧方法对应的新调用

| 旧终端调用 | 重写后 |
|---|---|
| 全局 `home_terminal`、`bind_empty()`、`rebind()` | 在任务或页面选定账号后创建 `HomeTerminal(account_key(account))` |
| `read_snapshot()`、`read()` | `snapshot = terminal.read()`，修订号取 `snapshot["revision"]` |
| `plan_execution()`、`preview()`、`max_craftable()` | `plan_crafting(snapshot)`，预览时只改变副本 |
| `add_request()`、`queue_order()` | `terminal.add_request(item, quantity)`，自动入口增加 `owner` |
| `cancel_request()`、`cancel_pending()` | 按页面确认的请求 ID 调用 `terminal.cancel_request(id)` |
| `set_rule()`、`delete_rule()` | 界面保存补货配置，库存任务读取规则并决定何时下单 |
| `refresh()`、`mark_stale()` | `refresh_inventory(task, terminal)`，任务用 `scanned` 管理本轮可复用的读数 |
| `run()`、`advance()` | 调用 `run_once(task, terminal, scanned=scanned)`，一次访问内排完所有当前可执行的制作与消耗 |
| `fulfil_orders()` | 根据当前看板构建 [`VirtualRecipe`](#5-家园订单怎样提交虚拟配方和提供消耗函数)，调用 `terminal.replace_virtual_request` 替换旧请求 |
| `edit()` | 删除外部直接写入。[8 处修改清单](#9-迁移时逐项检查)列出各自的新位置 |

## 1. 下单与重复触发

```python
from src.account.store import account_key
from src.data.home_orders import output_ids
from src.home.terminal import HomeTerminal, allocate_batches
from src.home.scheduler import plan_crafting, refresh_inventory, run_once

terminal = HomeTerminal(account_key(account))
wood_id = terminal.add_request(350000, 10)  # 新做 10 块软木板
gear_id = terminal.add_request(50045, 2)  # 新获得 2 件云霞涌
snapshot = terminal.read()
```

`account` 来自页面当前选中的账号、任务本次登录的账号或队列方案。`HomeTerminal`
只绑定这个账号，多个调用方可以各自创建实例，共用该账号已保存的数据。页面启动任
务时直接传当前实例。`read()` 返回独立副本，修改副本不会影响账本。

### 请求从哪里来

**手动下单每点一次就是一条新请求。** 自动入口可以传 `owner`。终端只比较字符串
是否相同，不解析其中的业务含义。

| 来源 | `owner` 示例 | 重复触发怎么处理 |
|---|---|---|
| 手动添加 | 省略 | 连点两次做 10 块，保留两个独立的 10 块请求 |
| 队列成员 | `queue/{plan.id}/{member.id}` | 同一方案同一成员的旧请求还在就跳过。另一成员做同一物品可以下单 |
| 补货规则 | `rule/{item}` | 每物品一条规则，同轮还受 `issued` 限制 |
| [家园订单](#5-家园订单怎样提交虚拟配方和提供消耗函数) | `home.orders` | 同一账号同时只提交一份看板需求。其他消耗函数可以有独立来源 |

- `add_request` 在同一把写锁内检查该账号未完成请求的 `owner`。相同来源、目标、
  原始数量及石炉选项都相同就返回原 ID，不增加修订号，不重置进度。已做 6 块的
  10 块请求重试后仍只欠 4 块。
- 同一来源改了目标或数量，调用方先显示原请求，等它完成或显式取消。直接提交冲突
  参数时拒绝覆盖。完成或取消后可在下一次有效触发时再次下单。定时、冷却和本轮执
  行次数仍由调用方判断。
- `kiln=True` 只授权该请求使用元素石炉转换。合并需求时保留各请求的许可范围，不
  能因为一条允许就为其他请求开启转换。装备不传此选项。
- 虚拟配方直接传 `VirtualRecipe`。目标按 `ingredients` 的原始顺序、重复行和
  `consumer` 名称比较。终端生成的虚拟物品 ID 和已确认的 `consumed_slots` 不参
  与比较。
- 游戏物品使用整数 ID。装备传目标装备 ID。道具指定星级时传背包 ID，不限星级料
  理可传
  [FOOD_PRIORITIES 中的负数请求键](../../src/data/home_orders.py#L53-L62)。扫
  描时用 [output_ids()](../../src/data/home_orders.py#L86-L101) 展开为真实物
  品。`-1` 表示微粒汇总，不能下单。
- 所有调用方共用 `read`、`add_request`、`cancel_request`。新接口不传 `kind`、
  `verify_output` 或单次调用的 `account`。游戏产物按实际入包数量结算，消耗函数
  按已经确认的实际消耗结算。

## 2. 家园终端页面

### 直接从账本读取制作计划

```python
snapshot = terminal.read()
recipe_runs, missing = plan_crafting(snapshot)
order = next(
    (r for r in snapshot["requests"] if r.get("owner") == "home.orders"),
    None,
)
```

页面按普通请求显示“家园订单 × 1”。展开后按物品合计所需数量、现有库存、已开工的
确定产量，另列尚未交付的原卡片。备齐后显示“可交付”，最后一张确认交付才移除。
`order["recipe"]["ingredients"]` 中跳过 `consumed_slots` 里的行号就能显示剩余
材料。订单本身的进度始终是 0/1 或 1/1。

补货规则的读写函数放在 `home_inventory_task.py`，供规则编辑和完整盘点共用。用
户数据路径集中在 [user_data.py](../../src/core/user_data.py#L15-L22) 定义。

### 读取和显示

[HomeTerminalTab._tick()](../../src/gui/home_terminal_tab.py#L435-L480) 和
[_apply_state()](../../src/gui/home_terminal_tab.py#L765-L807) 改为一次读取整
份快照。比较 `(账号, revision)` 决定是否更新。虚拟订单逐张交付也会更新修订号。
规则编辑由配置页面通知刷新。切换账号后关闭旧弹窗，丢弃旧预览。两本账的请求 ID
可以相同。

```python
def request_rows(snapshot):
    allocations, unassigned = allocate_batches(snapshot["requests"], snapshot["batches"])
    for request in snapshot["requests"]:
        rid = request["id"]
        if rid not in unassigned:  # 装备单独显示实际锻造次数
            continue
        remaining = request["remaining"]
        yield {
            "id": rid,
            "completed": request["quantity"] - remaining,
            "crafting": remaining - unassigned[rid],
            "to_start": unassigned[rid],
        }
```

`allocations` 是 `(批次 ID, 请求 ID, 数量)` 的列表，点开一行可以定位到批次及其
`eta_at`。`unassigned` 包含每条确定产量请求的未安排件数，包括零。虚拟物品也参
与分配，没有在制批次时显示还需执行 1 次。按
[示例账本](home_terminal_rewrite.md#2-账本结构)中 ID 2 和 4 的顺序，两行分别显
示“制作中 4，还需安排 0”和“制作中 4，还需安排 2”。

[详情页](../../src/gui/home_terminal_tab.py#L639-L705)要区分请求和配方。请求行
用上面三个数。配方行直接显示 `plan_crafting` 返回的未开工次数和基础材料缺口，
不能再扣一次制作中数量。装备行显示已获得、尚缺、相关批次实际锻造次数和最近回访
时间，锻造 2 次不能显示为已有 2 件在途装备。

### 预览、最大数量和确定下单

[道具弹窗](../../src/gui/home_terminal_tab.py#L1107-L1175)和
[装备弹窗](../../src/gui/home_terminal_tab.py#L939-L1007)共用下面的预览。已有
虚拟订单会随快照一起参与试算。预览不会创建真实请求。

```python
def preview(snapshot, item, quantity, *, kiln=False):
    extra = {
        "id": snapshot["revision"] + 1,
        "item": item,
        "quantity": quantity,
        "remaining": quantity,
        "kiln": kiln,
    }
    trial = {**snapshot, "requests": [*snapshot["requests"], extra]}
    before = plan_crafting(snapshot)
    after = plan_crafting(trial)
    return before, after
```

两次返回的都是 `(各配方次数, 各基础材料缺口)`。查看总计划用 `after`，查看本次
新增的成本比较两次结果。做两件木雕需要 10 块板，背包里已有 4 块，原计划就要新
做 6 块。此时再下单做 6 块板，新增的板材配方次数是 0。确认下单依然传 6，未来做
出的同一批板可以同时满足这两件事。

“最大”用同一份库存和全部已有请求试算，找不增加缺料且不挤占已分配材料的最大可做
数量。库存未扫全时标出缺少的读数，不把未知数量显示成零。装备只展示当前材料支持
的锻造次数，不按掉率承诺件数。按
[确定](../../src/gui/home_terminal_tab.py#L1177-L1194)时再次检查账号和预览所用
修订号，数据变化先刷新预览，最终只调用一次 `add_request`。

### 取消、刷新、制作和停止

| 当前入口 | 改写后的操作 |
|---|---|
| [_cancel_request()、_cancel()](../../src/gui/home_terminal_tab.py#L1195-L1260) | 单条传 `request_id`。全部取消时锁定当前账号和用户确认过的 ID 列表，逐个 `cancel_request(id)`。并发新加的请求不受影响。取消虚拟订单只需取消这一个 ID，余下卡片不再参与配方展开 |
| [_rule_dialog()](../../src/gui/home_terminal_tab.py#L1033-L1098) | 读写当前账号的补货规则。保存规则不立即下单，删除规则不撤回已经下的单 |
| [_launch()](../../src/gui/home_terminal_tab.py#L1310-L1343) | 保留连接、任务互斥和启动失败清理。按按钮选择 `HomeInventoryTask` 或 `HomeProductionTask`，设置 `task.requested_terminal = self.terminal`，再 `start_task(task, self)` |
| 停止 | `stop_task(task)` 只停止当前任务。页面继续显示已确认的批次、实际耗料和剩余请求。取消请求也不能撤销游戏内已开工的批次 |

Qt 线程不读游戏画面。任务在 `run()` 开头取走并清空一次性的
`requested_terminal`，启动失败或禁用也清空。保留
[启动入口检查](../../src/patches/task_login_patch.py#L131-L153)。去掉旧的开工
处理弹窗，点击“制作”直接启动任务。

## 3. 更新背包和自动补货

[HomeInventoryTask.run() 和 prepare()](../../src/tasks/onetime/home_inventory_task.py)
按下面的顺序选终端。

1. 由队列调度，包括队列里的日常子任务，使用 `ctx.host.home_terminal`。
2. 由终端页面直接启动且没有绑定其他任务的账号，取走 `requested_terminal`。已绑
   定的日常子任务不能拿走另一次页面启动的参数。
3. 独立任务或普通日常子任务根据 `account_key(task.current_account_id)` 创建终
   端。进入游戏前按[账号规则](#7-账号和日常任务)核实归属。

```python
def update_inventory(task, terminal, rules, issued, scanned):
    snapshot = refresh_inventory(task, terminal, scanned=scanned)
    busy = {row["item"] for row in snapshot["requests"] + snapshot["batches"]}
    for item, rule in rules.items():
        if not rule["enabled"] or item in issued or item in busy:
            continue
        ids = output_ids(item)
        if not scanned.issuperset(ids):
            continue
        stock = snapshot["stock"]
        available = sum(stock[k]["last_count"] - stock[k]["consumed"] for k in ids)
        if available < rule["threshold"]:
            terminal.add_request(item, rule["quantity"], owner=f"rule/{item}", kiln=rule["kiln"])
            issued.add(item)
    return terminal.read()
```

规则按[现有的严格小于条件](../../src/home/terminal.py#L1194-L1212)触发。补货规
则只检查真实物品的请求和批次。若规则另有明确的新制作需求，按普通配方合并数量。
不限星级料理按 `output_ids(item)` 展开，全部读到后汇总。规则保留在当前账号的补
货配置里，`issued` 是本轮已触发的物品集合，由调用任务创建，下一轮再清空。仅在
完整常规盘点后执行规则，局部补扫和每批到期收取不重复触发。

例如阈值 10、每次做 6 块，库存 2 块就下单做 6 块。做到 8 块时这条制作请求已经
完成。同一轮不会再补 2 块，也不会再下一条 6 块的请求。下一次独立运行库存任务时
重新判断。

| 入口 | 完成规则检查之后 |
|---|---|
| 终端页面触发 | 使用本次临时配置关闭“自动开始制作”。刷新成功就返回页面 |
| 独立运行 | 开启“自动开始制作”时复用本次 `scanned` 执行下节循环 |
| 一键日常 | 开启时提交给本账号的单轮队列。已有制作等待回访时，用本次读数提前唤醒同一个制作成员 |
| 超级队列直接调用或通过日常调用 | 临时关闭自动制作，返回队列，由 `PRODUCTION` 决定何时制作。未启用随队制作就保留请求 |

### 哪些扫描可以复用

`scanned` 是当前任务接手游戏以来仍有效的真实物品 ID 集合，初始为 `set()`。调用
方只传递和清空它。`refresh_inventory` 与 `run_once` 在成功提交扫描后把实际覆盖
的 ID 加进去，数量始终取自 `terminal.read()`。省略集合时按新接手处理。

- `refresh_inventory(task, terminal)` 主动收取并扫描常规背包和微粒。
  `items={350000, 50045}` 则只要求木板和云霞涌的实际读数。指定范围是本次要读的
  内容，不能因为集合里已有 ID 就跳过主动刷新。
- `run_once` 只补扫本次缺少的读数。例如刚扫过常规背包，首次锻造仍要补扫相应装
  备。**批次到期时强制收取并重扫相关产物**，即使它们已在 `scanned` 里。只要产
  物可能被提前收取，也要在下次使用或交付前重读。
- 其他任务接手、账号切换、交单、外部消耗或重启后丢弃失效的范围。不能判断范围就
  清空集合。保留账本内的旧数量和耗料，下一次仍需要用它们算新增产量。
- 扫描失败不能用空表代替结果。局部成功只更新可靠的 ID。完整盘点没有完成时，不
  下补货单，不增加任务的 `completed_runs`，保留暂停、停止和异常传播。

## 4. 手动制作怎样持续执行

[HomeProductionTask.run()](../../src/tasks/onetime/home_inventory_task.py)
只接受终端页面显式传来的实例，保留 `owns_game` 和与超级队列互斥的约束。手动制作、
独立的库存更新和家园每日共用 [run_production](../../src/tasks/home_production.py)。
该函数调用 `ProductionJob.advance` 推进一次制作，等待时按秒检查停止、请求撤销、批次到期和定时出售。
可以通过 `request_id` 指定只等某个请求。

[一键日常的单轮队列](super_queue.md#一键日常的单轮队列)和随队制作也调用 `advance`，
由各自的调度器处理返回的等待时间。家园每日或更新背包库存的 `prepare` 只执行一次，
回访直接复用终端，避免重复买种子、调整小屋或下单。

用户点“制作”后，任务核实账号，再调用 `run_production(self, terminal, set())`。
库存任务已做完整盘点时，把最后一个参数换成本轮的 `scanned`。单个请求示例沿用当
前页面在任务运行期间禁用取消按钮的做法。停止和撤销必须中断对应的等待，不能把用
户撤销当作完成。

`task.loop` 在这里管理整个任务的生命周期，实际收取、翻页、点击及其检查各自有总
超时。`task.sleep` 只用于已离开生产面板后的定时等待，不能用于判断开工成功。

| `run_once` 返回 | 详情和后续动作 |
|---|---|
| `("waiting", eta_at)` | 当前能开工的批次已全部排完，已退出建筑。详情是最早回访的 Unix 时间戳，单位为秒。到时调用同一个函数收取、结算并继续排产 |
| `("blocked", (reason, message))` | `reason` 是供任务判断的原因码，例如 `"materials"`。`message` 是可直接展示的本地化说明。原请求保留，手动任务报告未完成 |
| `("done", None)` | 本次范围内的制作、收取和消耗均已完成。虚拟物品需等全部材料消耗成功才算完成。`include_equipment=False` 时装备可以仍有剩余 |

**这三种返回值回答的是本轮访问结束后任务接下来做什么。一次面板开工仍只有确认成
功和未开工两种结果。** 实际次数为正数时调度器写一次账本并继续排下一批。返回 0
时不写入开工记录，立即离开建筑并返回 `blocked`。点击后超时也按 0 处理，记录运
行错误并结束这次操作，调用方不得当成缺料循环补点。取消、读屏失败、文件写入失败
沿任务异常路径退出，不能返回成功。

举例，单次调用 `run_once` 连续开工两批后，库存已不足以继续，随即退出建筑并返回
`("waiting", 1800000060)`。到点再调用一次 `run_once` 即可。它自己收取、扫包、
结算、重算并排完下一轮，调用方不用先删批次、单独扫描或再下一笔单。

## 5. 家园订单怎样提交虚拟配方和提供消耗函数

[HomeDailyTask](../../src/tasks/onetime/home_daily_task.py) 负责读卡片
和下单。[OrderBoard](../../src/home/orders/board.py#L166-L206) 负责在最终操作
时核对并提交卡片。两个步骤可以由不同任务在不同时间执行。它们只通过普通制作请求
和随请求保存的配方关联。

### 5.1 把选中的卡片组成 `VirtualRecipe` 直接下单

```python
from src.home.planner import select_orders


def request_home_orders(terminal, snapshot, cards, *, kiln=False):
    owner = "home.orders"
    other = [r for r in snapshot["requests"] if r.get("owner") != owner]
    recipe = select_orders({**snapshot, "requests": other}, cards, kiln)
    return terminal.replace_virtual_request(
        snapshot["revision"],
        owner,
        recipe,
        kiln=kiln,
    )
```

`cards` 是 [Order(item, quantity)](../../src/data/home_tabs.py#L37-L40) 的列
表。例如 `[Order(350000, 4), Order(350000, 3), Order(1200001, 1)]`。`kiln` 沿
用“使用元素石炉转换”。`replace_virtual_request` 一次保存
[配方和请求](home_terminal_rewrite.md#虚拟配方和普通配方用同一个下单接口)，返
回请求 ID。新请求的 `quantity` 和 `remaining` 都从 1 开始。

- 每次选单排除本账号的旧 `home.orders` 请求，保留其他请求和在制批次的用料与产量。
  按盘点版本核对账本后，一次撤销旧单并登记新配方。没有可接订单时只撤销旧单。
  看板识别失败、选单超时或账本版本变化时，保留原请求。
- [`OrderBoard.scan()`](../../src/home/orders/board.py) 在选单时只读中高级卡片。
  已备齐卡片也要核对图标和数量。卡片显示 `2/7` 就传
  入 7，显示 `7/7` 也传入 7。指定星级按实际背包 ID 区分。相同的卡片保留两行。
- [部分普通卡片](../../src/data/home_orders.py#L24-L35)当前只识别能否点击，可
  能含多种材料。无法完整识别时保留原有独立的“提交普通订单”操作，不能凭按钮状态
  编造配方。与本批配方分开执行，发生消耗后重新盘点。同一张卡片只走一条路径。

### 5.2 看板消耗函数

消耗函数放在 `src/home/orders/board.py`，复用
[`scan(planned=..., on_delivery=...)`](../../src/home/orders/board.py#L166-L206)
和现有的逐卡确认逻辑。它只处理这次传入的原料行。

```python
from src.data.home_tabs import Order


def consume_home_orders(task, inputs, confirm):
    cards = {slot: Order(item, count) for slot, (item, count) in inputs.items()}

    def delivered(card):
        slot = next(key for key, value in cards.items() if value == card)
        confirm([slot])
        del cards[slot]

    OrderBoard(task).scan(planned=list(cards.values()), on_delivery=delivered)
```

`inputs` 是行号到已选物品和数量的只读映射。这里使用的 `OrderBoard` 就是同一文
件已有的看板操作类。假如已交第 0 行，重启后收到
`{1: (350000, 3), 2: (1200001, 1)}`。即使两张卡的内容相同，第一次确认从本次局
部字典删除一个行号，下一次就会匹配剩下的行号。卡片可以按游戏显示顺序交付。

只有
[原卡片、数量和提交前状态一致，且看板总数恰好减少一](../../src/home/orders/board.py#L48-L121)
时才调用 `delivered`。点击不计耗料。每次 `confirm([slot])` 都同步保存这一行，
最后一行同时完成产出。函数无需拿到终端、请求 ID、库存副本或计划对象。它也不能
自行删除请求。

### 5.3 重启后按 `consumer` 找到消耗函数

在 `src/home/scheduler.py` 加载时将项目内的模块级函数登记到
[`CONSUMERS`](home_terminal_rewrite.md#最后一步的-callable-接口)。所有会下单或
执行的入口共用这次初始化，不依赖哪一个任务先运行。

```python
from src.home.terminal import CONSUMERS
from src.home.orders.board import consume_home_orders

CONSUMERS["home.submit_orders"] = consume_home_orders
```

账本在 `recipe["consumer"]` 中保存 `"home.submit_orders"`。重启后，调度器用
`CONSUMERS[recipe["consumer"]]` 取得 `consume_home_orders`。当前任务、画面坐
标、闭包和 `confirm` 都不保存。表中名称必须唯一，不允许另一函数覆盖同一个名
称。

### 5.4 谁启动执行

| 场景 | 处理 |
|---|---|
| 独立运行家园每日 | 完成四步下单后统一执行终端待办，包括看板提交与完工出售 |
| 一键日常 | 下单后立即排产，等待时做后续任务，在子任务边界回访 |
| 超级队列开启随队制作 | 家园每日下单后返回，`_produce()` 调用 `run_once` 并在到点时唤醒收菜出售 |
| 关闭随队制作 | 保留请求，等下一次制作时执行 |
| 打开页面、预览、仅刷新库存 | 从不调用 `consume`。即使已全部备齐，也要等执行任务接手 |

**“制作”会执行完整配方，包含实际交单。** 页面在确认下单和展示请求时标明将消耗
哪些物品。是否自动开始由任务配置决定。已启动的调度器无须再判断是哪一种任务创建
了请求。

### 5.5 部分交付、中断与取消

一次消耗函数调用中，确认几行就记几行。材料尚未齐全时函数不会被调用。启动以后若
只成功交了一部分，剩余行保留，停止本次执行并报告原因。下次只为剩余行备料。已确
认扣料会参与下次库存差值补偿。

若交单时输入中断，沿用
[交付操作的安全退出逻辑](../../src/home/orders/board.py)。
只要可能已经提交，就停止重发并保留已确认行。先用新画面核对实际剩余卡片，避免按
旧请求重复交付。游戏已生效但本地写入前崩溃仍存在漏记风险，单靠库存差值不能判断
是哪一张卡。已经由新库存快照覆盖的消耗不能再次登记。

放弃剩余交付直接调用 `terminal.cancel_request(request_id)`。已交的材料不退回，
已确认开工的批次和其他请求照常结算。

## 6. 超级队列的两个入口

### 6.1 选择终端与检查待办

[SuperQueueTask._load()](../../src/tasks/onetime/super_queue_task.py#L244-L274)
创建 `HomeTerminal(account_key(plan.account))`，保存为本次队列的
`self.home_terminal`。已有同名只读属性改为返回本次实例。队列结束释放引用。加载
方案不切游戏、不迁移其他账号的账本、不写入库存。

[_check_home()](../../src/tasks/onetime/super_queue_task.py#L180-L219) 只读一
次账本快照，给 [queue.select()](../../src/super_queue/scheduler.py#L100-L154)
提供两个判断。

- `production` 在启用随队制作且有请求、批次或完工出售待办时为真。
  定时出售到点也会唤醒家园，关闭随队制作时只收菜和尝试出售。备齐的虚拟物品请求仍需
  执行一次消耗函数。即使请求已取消，遗留批次仍需收取。关闭随队制作时，刷新库存
  的成员仍可结算普通批次。
- `blocked` 包含已有相同来源请求的终端下单成员，以及可能在错误账号或错误库存
  上操作的成员。让位后可以运行不干扰本次产量统计的成员。切号和可能消耗正在统计
  的同一物品时需先处理冲突。

### 6.2 “终端下单”成员

[_execute() 的 order 分支](../../src/tasks/onetime/super_queue_task.py#L382-L396)
只调用一次 `add_request`。不调用 `_prepare_member()`，不进入建筑，不等待入包。

```python
def enqueue_member(terminal, plan, member):
    owner = f"queue/{plan.id}/{member.id}"
    return terminal.add_request(
        int(member.target),
        member.options.get("quantity", 1),
        owner=owner,
        kiln=member.options.get("kiln", False),
    )
```

登记后返回 `Done()`，表示这次下单任务已经结束。请求存在期间不再触发相同成员，
下一次下单仍须符合原方案的定时或冷却。试跑沿用当前语义，关闭随队制作和定时触
发，不读写正式计时记录。实际执行非定时下单成员仍会写入制作请求。

[成员编辑器](../../src/gui/super_queue_tab.py#L320-L335)和
[方案校验](../../src/super_queue/model.py#L130-L148)同步去掉“核对产物”开关及
`verify_output` 分支。保留数量、石炉选项、装备数量上限及不限星级料理键的校验。

### 6.3 “随队制作”成员

[_produce()](../../src/tasks/onetime/super_queue_task.py) 核实账本账号后调用
`_prepare_member()` 归位，通过 `ProductionJob.advance` 处理本账号全部待办。
材料检查、调用消耗函数和确认产出均由调度器完成。

| 发生了什么 | 队列如何处理 |
|---|---|
| 请求或批次有推进 | 对比本次 `run_once()` 前后的 `requests` 与 `batches`，有变化时调用 `ctx.progress()` 一次 |
| `waiting` 且有让位中的日常或剩余时间大于 `plan.threshold` | 返回 `Defer(eta_at, {})`。队列可运行别的成员，回访时从账本重新读 |
| 其他短等待 | 用 `self.loop(..., yield_frame=False)` 分段等待，期间检查取消和跳过（跳过时短暂 `Defer`）。到点再调度 |
| `blocked` 且确实缺料 | 在队列历史里设置 `blocked_until = time.time() + 60`，返回 `Done("materials")`。下次重新查包，保留原请求 |
| 其他阻塞或异常 | 将具体原因交给成员的失败处理。定向图谱被占用时停止锻造。禁止借队列重试重放上一次开工点击 |
| `done` | 返回 `Done()`。队列无需再查卡片或执行交付 |

`reason` 应有可判断的原因码，例如 `"materials"`，显示时走任务翻译，不用本地化
文本决定是否退避。已经完成一批、实际新增产量或确认交单才报告进展，重读相同快照
不能重置无进展计时。`Defer` 和 `Done` 是
[当前队列已有的返回值](../../src/super_queue/scheduler.py#L15-L30)，检查点无需
复制账本或保存下一次点击。

默认[等待阈值为 120 秒](../../src/super_queue/model.py#L151-L163)。距离入包 18
秒时可以原地等，距离 300 秒时直接挂起到预计时间。用户中途停止后不会自动启动，
下一次显式启动重新调度。队列恢复逻辑见
[queue_recovery.py](../../src/tasks/queue_recovery.py#L53-L61)，移除读取旧开工
状态的分支，保留看板交付和输入环境的独立检查。

## 7. 账号和日常任务

| 当前代码 | 改写方式 |
|---|---|
| [account_session.py](../../src/tasks/account_session.py#L7-L31) | 用 [account_key()](../../src/account/store.py#L497-L506) 统一解析账号名和 ID。`check_terminal_account(task, terminal)` 校验任务本次账号和 `terminal.account`。删除对账本归属、旧规则表的修改 |
| [SuperQueueTab._rebind()](../../src/gui/super_queue_tab.py#L639-L670) | 改成选择方案账号。保存方案不改终端文件，也不把 A 账号的未完成请求迁到 B |
| [每日切号](../../src/tasks/daily/account_mixin.py#L90-L107) | 先结束当前页面操作，清空本次扫描范围。登录成功并进入 `use_account` 后才取对应终端。回到原账号时从原账本继续 |
| [DailyTask](../../src/tasks/onetime/daily_task.py) | 家园每日在前，更新背包库存排在最后。两个步骤在同一轮共用补货的 `issued`，由 [DailyQueue](../../src/tasks/daily/daily_queue.py) 管理回访 |
| [MemberSession.bind_task()](../../src/tasks/queue_members.py) | 外层队列启动时注入 `queue_context` 和本次配置。库存更新关闭自动制作，家园每日下单后直接交给外层队列，不写回用户默认配置 |
| [HomeDailyTask](../../src/tasks/onetime/home_daily_task.py) | 先收菜，订单和清单共用盘点结果。按清单顺序逐次核对可用材料 |

空账号键 `""` 只用于项目现有的“当前账号”模式。它不能代替任意已指定的账号。选择
方案或在页面查看账号不会自动登录游戏。已指定账号而当前会话无法确认归属时，停止
操作游戏，不能用别的账号扫描结果填账。队列方案固定在 A 账号，某个日常子任务临
时登录 B 时，不能把 B 的背包交给 A 的 `ctx.host.home_terminal`。先结束或隔离该
次操作，再按实际账号继续。

## 8. 一次跨入口的调用示例

同一账号已有 2 块软木板。用户手动下单做 3 块，看板另有两张卡要交 4 块和 3 块。
队列负责制作和交付，原料足够。为方便对照，此处只看板材，混合木雕的例子见
[多层配方展开](home_terminal_ledger_design.md#以-1-个虚拟物品为目标展开普通配方)。

| 顺序 | 调用 | 可用库存 | 账本变化 |
|---|---|---:|---|
| 1 | 页面 `add_request(350000, 3)` | 2 | 手动请求欠 3。已有的 2 块不计入新产量 |
| 2 | `replace_virtual_request(1, "home.orders", recipe)` | 2 | `VirtualRecipe` 的两行原料分别为 4 块和 3 块板。随请求保存配方，将 1 次虚拟制作纳入计划 |
| 3 | 随队制作 `run_once` | 2 | `max(0, 3, 7 − 2) = 5`。确认开工 5 块。两张卡的需求保持原样 |
| 4 | 提前收取并扫描，实得 3 块 | 5 | 手动请求已完成。在制余 2 块，`7 − 5 − 2 = 0`，暂不加做，实际库存尚不足交付 |
| 5 | 到期只再收到 1 块 | 6 | 移除到期批次。虚拟订单仍需要 7 块，`7 − 6 = 1`，调度器直接补做 1 块 |
| 6 | 最后 1 块入包 | 7 | 材料备齐，调度器选中仍需执行 1 次的配方，调用 `consume_home_orders` |
| 7 | 确认交付 4 块，`confirm([0])` | 3 | 第 0 行已消费，`last_count=7, consumed=4`。还欠 1 个虚拟物品，余下 3 块已够用 |
| 8 | 确认交付 3 块，`confirm([1])` | 0 | 确认产出 1 个虚拟物品，`remaining` 归零并移除请求。之后扫描库存为 0，木板新增产量为 0 |

第 3 步后重启，读取一个普通请求、一条虚拟订单和一个真实制作批次。第 7 步后重
启，原配方仍有两行，`consumed_slots=[0]`。只将第 1 行交给消耗函数。第 3 步若未
确认开工，普通请求仍欠 3，虚拟订单仍需 7，没有新增批次或耗料。

## 9. 迁移时逐项检查

以当前仓库的生产代码为范围，`src/home/` 外有 6 个文件直接导入旧终端，另有队列
恢复代码间接读取。下面 8 处外部 `edit()` 调用全部移走，不向新终端开放任意写入
接口。

| 当前直接修改 | 次数 | 新位置 |
|---|---:|---|
| [超级队列页面重绑](../../src/gui/super_queue_tab.py#L661-L669) | 1 | 方案选账号 |
| [家园每日更新在办订单](../../src/tasks/onetime/home_daily_task.py) | 1 | 依据当前看板替换旧请求，没有可接订单时撤销旧请求 |
| [交单前关闭重发、逐卡确认、失败恢复](../../src/home/orders/board.py) | 3 | 消耗函数按游戏结果调用 `confirm`，由调度器统一登记耗料并结清请求 |
| [队列启动时标记库存过期](../../src/tasks/onetime/super_queue_task.py#L262-L273) | 2 | 新任务从空的 `scanned` 开始 |
| [队列缺料后标记库存过期](../../src/tasks/onetime/super_queue_task.py#L435-L445) | 1 | 队列负责延后，恢复时重扫受影响物品 |

[终端页面的旧类型导入](../../src/gui/home_terminal_tab.py#L67-L81)也一起删除。
页面只用快照字典、配方数据和计算结果。数量范围校验由页面和队列编辑器共用，补货
规则按普通配置字典读写。切换时一并更新界面、任务入口、队列配置校验和测试。保留
原有任务注册、启动互斥和用户配置键。废弃旧账本，不读入旧请求、批次或规则。

以下场景可以直接作为调用方验收条件。

- 同一账号手动下两次同物品请求，取消其中一条，另一条和已开工的批次都保留。
- 同一个队列成员中断重试只产生一条请求，另一个成员或账号可独立下单。
- 从终端点刷新只扫常规背包并检查规则。再点制作时，缺少的装备基准必须在锻造前读
  到。
- 预览、下单、取消、切换方案都没有游戏输入。只有实际执行任务才触发收取、扫描、
  开工或交单。
- 连续吞输入、输入延迟、目标已达、来源消失和超时均不重复下单或记账。确认成功一
  次保存，未开工不创建批次。
- 构造 `VirtualRecipe` 和预览都不写账本。传入未注册的 `consumer` 或数量不为 1
  时拒绝下单。部分交付后用相同 `owner` 和完整原配方再次下单，返回原请求 ID，修
  订号和 `consumed_slots` 不变。
- 为不涉及看板的配方提供一个一次性消耗函数。检查原料不足时调用 0 次，原料齐全
  时调用 1 次，只确认一次产出，重启后不再执行。
- 两张同物品卡和一张木雕卡只创建一个请求。交单一张后立即重启，剩余需求、实际库
  存和下一批数量一致。取消该请求后不能再为其投料。
- 手动停止、队列让位、重新启动、跨账号登录后用实际库存继续。只收取、未扫描时不
  确认产量。交付中断也不能自动重复提交同一张卡。
