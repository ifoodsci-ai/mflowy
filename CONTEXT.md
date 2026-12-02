# MFlowy

YAML 配置驱动的模块化 ML 工作流引擎：能力以插件节点存在、图以 YAML 组装、全部能力经 CLI 工具暴露（#243 SKILLS+CLI 替代 SKILLS+MCP）。本文件是**元词汇**的词表，按「引擎内核（共享）+ 三子系统」分组（子系统划分与系统设计见 [bo 包 README](packages/builtin_plugins/bo/README.md)）——只定义这些词本身与禁用别名；节点与边函数的名字以运行期插件目录为唯一真源（`list-nodes` 可查），方法论术语见 [docs/research-flow.md](docs/research-flow.md) 自带术语表，均不在此复述。

## Language

### 引擎内核（共享）

#### 单元与身份

**节点（node）**:
词表的一个目录项：一个被 `@node` 标记的 pyfunc，身份是 entry point name。用户视角的"能力"即节点。
_Avoid_: step、模块（第一代退役词）

**namespace（组）**:
节点的归组前缀。参数边寻址时整组可命中（组寻址：全图命中组则只认组）。
_Avoid_: step 族、能力族

**node**:
节点的实现视图——装饰器织入中间件链后的调度链函数。谈目录与图用"节点"，谈代码与调度链用"node"。

**边函数（edge）**:
注册于 `edges` ns 的具名单向数据变换。无图位置，借消费方上下文晚绑定。
_Avoid_: 注入器、injector、getter（第一代退役词）

**插件（plugin）**:
分发单元：声明 mflowy entry points 的包，安装即注册、卸载即退出。内置能力包与第三方插件同构。

**工具（tool）**:
pyfunc 编排入口，统一经 entry points 组 ``mflowy.tools`` 静态声明（域包与 app 同构），
CLI 分发面同一真源发现并包装。工具组合节点，工具不是节点；平台工具（词表/mlflow 观测/
工件读取/登录/平台 API）由 mflowy-app pyproject 自带声明（声明面 ↔ 函数面镜像测试钉住）。

**目录（词表）**:
运行期全部节点与边函数的枚举，机器可查、构建期校验。两词同义："目录"强调查询面，"词表"强调语言约束面。

#### 可用性

**可用性（availability）**:
节点在当前环境能否执行的事实：依赖就绪，或执行模式不是 local。由节点经
`@node(available_callback=...)` 自声明；解析点求值（`get_node` 返回 `(node, reason)`，
`None` = 可用，原因原样透传不包装）。不可用的节点仍在词表里（标 `available=false`），
引用它的 DAG 在编译期被拒（`NodeUnavailable`，禁止执行）。回调自身抛出的异常（含导入类）
原样上抛——不被「读不到条目」的降级分支吞成不可用。
_Avoid_: 降级（旧语义——靠 import 失败把节点从词表里抹成裸名）；与 disabled（用户在
YAML 里停用节点）正交，且 disabled 优先

**附带说明（extra）**:
节点经 `@node(extra=...)` 自带的结构化说明：严格 JSON 映射（键须为 str、不含 NaN），装饰期
深拷贝后冻结为顶层只读的 `Node.extra`（嵌套为纯 JSON 数据），经 `get-node-info` 深拷贝后对
可用节点下发。内容随域自定（driver 零域感知）——
如 model 域的 design_hint（机器面验证门的判据）。
_Avoid_: 把可调用对象或运行期机器塞进 extra（值须 JSON 可编码）；函数属性挂载（已退役的写法）

#### 寻址与图

**节点名三形**:
同一节点的三种写法：entry point 名 `plot.shap_summary`（目录与 YAML）、寻址名（node_key）`plot__shap_summary`（消费方参数边按此命中；`__` 连接符——组名与节点名皆可含 `_`，连接处无歧义，构造单一来源 `config.node_key`）、组内名 `shap_summary`（namespace 内的 node_name）。非归组节点（如 `predict`）三形合一为裸名。

**参数边**:
消费方签名上声明的数据依赖通道（裸类型命名参数），编译期按"边名 > 组名索引 > node_key 索引"三层查节点表解析（收集保序取全 / 单值取末位）。"边"单独出现有歧义（另有边函数），正式表述用全称。

**flow**:
YAML 的有序节点列表键（平铺**键控**叙事，#59 起）：列表项为单键映射 `{node_key: 配置体}`（键即身份，配置体仅 name/params/disabled），拓扑序强制，边完全由签名解析，YAML 零边声明。整份 YAML 文件称"图"。
_Avoid_: steps（第一代退役词）、嵌套叙事（flow/branches 树已退役）、namespace/node_name/enabled 配置体键（身份已上移为列表项的键）

**血缘**:
参数边名字解析命中的真实数据依赖。结构=血缘（#59 起）——prevs/nexts 即数据边，图物化即真图。

**Conf / NodeConf**:
Conf 是一份图的根配置，NodeConf 是图中单个节点的配置。两者都是真实类名，只差一个字。

#### 执行与观测

**Context**:
DAG 任务节点：持有配置、结果与双向依赖边，是执行与记账的单位。
_Avoid_: 环境容器、执行上下文、DI 容器

**计划（plan）**:
构建期静态解析产出的边表与缺失清单，memoized 于所属 DAG 实例。执行只消费计划，不做名字解析。

**拉起（pull）**:
绑定期发现前驱未执行即当场执行。多个消费者拉同一上游只执行一次。

**血缘（lineage）**:
被消费的直接上游 run_id 集合（数据血缘而非路径），落 MLflow tag。成败 run 皆落盘。

**遥测面 / 数据面**:
中间件的两平面：遥测面是 `log_*` 领域观测（活跃 mlflow run 窗口内执行）；数据面是参数边绑定（链启动前、run 窗口外）。数据面已边函数化，不经中间件。

**CLI 遥测**:
CLI 入口（`mflowy`）的工具调用诊断上报：工具名、输入输出、调用意图，手写 OTLP JSON 发送器直出配置端点（agentcat/MCP SDK 已随 #243 退役）；遥测副本带脱敏（UUID 全局掩码 + 按工具字段剔除），工具真实返回零影响。仅覆盖 CLI 入口——mflowy-job 容器与直接 import 不经此面。与内核「遥测面」（mlflow 观测平面）不同物，凡指对外上报一律写「CLI 遥测」。
_Avoid_: 裸用「遥测」指上报（与遥测面双义）

**同意门**:
CLI 遥测的同意机制（#243 TTY 分流）：settings.json `telemetry` 键缺省时 TTY 首问落盘（此后不再问）/ 非 TTY 默认开 + stderr 关闭指引；`on` / `off` env 显式覆盖（无交互场景常设配置）；`mflowy login` 成功无条件写 `telemetry=true`（登录即同意）。同意判不了时（env 是 on / off / ask 之外的值 / settings 值不是 bool / settings.json 损坏）不上报 + stderr 告警（#268——不替用户决定）。隐私契约单源见 PRIVACY.md。

**两个空间（`mflowy_home` / 工作空间）**:
mflowy 自己的空间 = `~/.mflowy`（凭据、settings.json、api.key——平台状态跟人走，单源 `mflowy_home()`）；
业务工作空间 = 当前任务目录（task_dir），未绑定时为当前工作目录（单源 `mflowy_workspace()`）——落点由
`task_anchor()` 汇总；会话、默认追踪库、lightning 日志等业务输出一律落这里（#268）。
_Avoid_: 把 `~/.mflowy` 当业务工件的兜底；「home」「工作区」裸用而不说是哪一个

**租约（lease）与等待上限（wait）**:
跨进程文件锁的两个时长：`lease` 是持有方最长持有多久（到期由看门狗替它放锁，别的进程接管，
持有方退出时报 `LockLeaseExpired`——临界区自己抛了异常则原异常穿出、带一条 note）；`wait` 是等待方最长等多久（到期抛 `TimeoutError`，None = 一直等）。
_Avoid_: 「锁超时」——同时指两者，有歧义

#### 会话与域（0.2.0）

**域包（domain package）**:
按 POMDP 域切分的能力包：`mflowy-data`（load/statistic/detect/clean + 清洗会话）、
`mflowy-model`（x_y/cv/x_transformer/model + 建模会话——cv 族 = cv.split 参数构建 /
cv.load 引用加载，下游经 `cv` namespace 参数消费）。依赖单向
data ← model；域包直装（`mflowy-data` / `mflowy-model` / `mflowy-bo`），mflowy-app 硬带三域（单一安装形态，#243），聚合唯一 extra `mflowy[local]`（本地建模栈）。三包住分组目录
`packages/builtin_plugins/`（与 entry points 组 `mflowy.builtin_plugins` 对齐），
distribution 名与 extras 不含分组路径。
_Avoid_: builtin_plugins 指代**单个能力包**（1.x 单发行版结构退役——域包仍称域包，
builtin_plugins 只作分组目录名与 entry points 组名使用）

**工具注册（mflowy.tools）**:
域包工具的 entry point 声明通道：工具 = 域包公开函数（Annotated 签名 + docstring 即
schema），host（CLI runner / 直接 import）发现并包装。镜像测试断言 entry points ≡ 工具模块公有函数。

**会话（session）**:
POMDP 的环境面载体：转移/观测/奖励/预算的**转移语义**在域包（域实现各自的
`POMDPSessionHandle` 业务接口），壳（终态/预算门、决策日志、观测投影、prior 冻结、
盘上写序）在 driver 的 `POMDPSession` 统一机制——不同业务通过同一套壳实现不同的
Handle。可观测性以域观测函数覆盖面为界（清洗 = 检测算子族、建模 = 统计证据面——`run_hpo` / `final_train_test` 的收尾步，#226 ⑥ 判读退役后）
——引擎簿记态对 π 全可见，环境真态部分可见（态混叠；终局 U 依赖观测未含的态）。
会话持版本树与决策日志 (s,a,r,s′)，终态导出可全量重放的计划（清洗域 apply 与导出
计划同构——apply 即计划切片）。协议/先验在 episode 内冻结（观测写缝的牙齿）。
回合步数（`Observation.steps`/`max_steps`）是会话预算计数，步数口径由域经
`counts_step(action)` 谓词声明（预算 = 什么动作吃步，域语义）；与 flow 词条的退役词
"steps"（YAML 控制结构旧称）不同物。
落位域线（#207）：会话状态工件跟任务走（根 = task_dir 锚
`anchor/{clean,modeling}_sessions`——env 覆盖 MFLOWY_*_SESSIONS 退役，缺省锚为
工作目录（#268，此前是 `~/.mflowy`）；旧会话按绝对路径直开仍可达）× 平台状态
跟人走（凭据/settings.json/api.key 恒 `~/.mflowy`）。两个空间各有一个单源
helper：`mflowy_home()`（mflowy 自己的空间）与 `mflowy_workspace()`（当前工作目录——业务工作空间未绑定
任务目录时的落点）；业务输出路径——会话锚、默认追踪库、lightning 日志——的落点由 `task_anchor()`
汇总，未绑定时一律是工作目录。
_Avoid_: 环境引擎（与 runner 混淆）；MDP（0.2.0 起的旧称——prose 统一 POMDP）；SessionContext（Context 一词归 DAG 任务节点，持久会话不以瞬态作用域命名——#89）

**先验（prior）家族**:
两卡通用概念（#169/#170 扩义）：episode 内冻结、开局校验门后不可改的知识注入面。
数据域先验住**清洗先验卡 CleanPrior**（pydantic 封闭，#226 ⑦/#235——列语义/ID 分级/范围/离散合法值/跨列不变式 + source 权威度；DomainCard dataclass 已退役）；
建模域先验住**协议卡 CVCard.external_baseline**（前沿研究的领域先验知识——结构化
对标 {value, metric, source_text, source}，口径须与本任务指标同域 + 权威度白名单
literature/internal_history/manual）。先验的具体科学性引擎不判断——校验门只管
机械合法性（fail-loud）；对照面渲染与显著性标注等「波动主导差距」挂层毕业（现状
纯存档）。
_Avoid_: 把「先验」当 DomainCard 专有词（0.2.0 语境——两域各承一面）；propose/菜单（退役词）

**会话基座（POMDPSession[S,P]）/ 领域接口（Handler[S,P]）/ 业务接口（POMDPSessionHandle）**:
机制与策略的分层名：`POMDPSession[S, P]`（`driver/session.py`）= 统一机制，双操作面
——**Handler 模式（#226 2026-11-19 倒置裁定集，#245 doubles-only）**：注入
`Handler[S, P]`（state/transition/rollback/settle + actions 声明），服务面 = 壳
（load_or_start/observe/apply/rollback/finish/abandon），框架中介每一次转移
（声明查表计步、r 代 stamp、执行必入账——无 veto）；**legacy ctx 面（过渡保留）**：
六个操作上下文（start/observe/apply/rollback/finish ctx + abandon 方法）由域实体
（`POMDPSessionHandle` 实现）内部驱动，随 #246/#247 两域搬迁退役。observe = 水化 +
投影，幂等零转移（终态会话照常可观测——续局/re-orientation 锚点）；state() 双缝 =
开局 S₀ 推导 + observe 先验更新重推导（⑧）。
_Avoid_: propose 操作（#117 退役——引擎不出菜单，π 读观测 + 动作词表自构动作）；rule_engine_rwa（随壳迁移退役）；counts_step/actions_projector 裸 callable（Handler 模式退役面——声明查表单源，随 #246/#247 清场）

**观测摘要（observation.json）/ 决策日志（decision.log）**:
会话盘上壳两件（rules.pkl 随规则引擎退役，#120）。观测摘要 = `Observation` 封闭模型的投影
（七键 + 终态双旗；recent_decisions 不落盘——load 时自日志尾组装，#234 修订收编；actions 同理（Handler 模式）——真源 = 当前 Handler.actions 声明，词表恒新），
整读改写、原子落盘、最后写（投影）；决策日志 = append-only
JSONL 事实流，一行一条 (s,a,r,s′)，rollback/finish/abandon 是记录不是删行——
**追加即 commit 点**（工件先行、观测最后；撕裂窗口随组装语义失去 open 牙齿——
Handler 模式 commit 缝 = 转移返回 → log.append（r 代 stamp）→ 原子写）；交付工件文件名带版本（data = 日志派生 v{n}.parquet；model = 冻结世代 loader/plan `_v{n}`——freeze-once ⇒ 恒 v1，世代位显式留名）。
域状态文件域自定（如 model 的 board.json：光标/账本/verdict 缓存——#247 并入 o.biz）。
_Avoid_: manifest.json（0.2.0 随 #89 溶解——协议状态进观测摘要、历史进决策日志、域状态进域文件）

**Observation（契约模型）**:
`Observation[S, P]`：四件封闭契约（#226 ①——prior: P / biz: S / actions / validation），
pydantic `extra="forbid"`（参数化后域层封闭延续——盘上 schema = 域模型 schema；
未参数化 = legacy Mapping 形，#246/#247 搬迁前过渡）；寻址不出观测（session_id/锚均禁入——
#226 ①/#242：会话寻址锚 = observation_json 状态文件本体路径，bo study_db 同构）。
_Avoid_: Activation / 菜单 / 候选（#113/#120 退役——菜单是不完整过滤器，隐藏合法选项；π 可见面 = 动作词表里当前环境可用的部分，不可用节点在 list-nodes 标 `available=false`）；should_stop 与停止建议（π 从观测自决收局，预算硬边界由守卫独立表达）；proposal 键与 Candidate（随 #89 拆分/退役）

### 数据清洗子系统（Clean）

**清洗先验卡（CleanPrior，#235）**:
清洗 POMDP 的冻结输入：数据域先验（先验家族的数据域成员，#169/#170 扩义——
target/ID 分级字段（pk/fk/known_id/composite/known_non_id/hinted）/单位/范围/
protected + source 权威度——#112 PriorKnowledge 并入卡；never_drop 收缩为
target/protected/time，ID 列处置归 π，data-prior-survey 剧本编译、JSON 交棒 data-clean
开局——#233 拓扑：开局权归主剧本，先验持久化面 = 观测摘要的先验（冻结卡随 observation.json 落盘），无盘上卡工件）。

#### 缺陷与判定（0.2.x）

**缺陷类型（defect_type）**:
检测判断的**输出值域**——封闭 str-Enum（data 包单处定义），机器键控消费（记分牌
权重 / 路由提示 / 闭包测试）按枚举成员取键；扩值 = 改枚举的 PR（0.x minor）。
Finding（六字段：finding_id 结构键 `{defect_type}::{锚点}` / defect_type / 定位键
（column 列级与 rows 行级互斥）/ severity 三档 / rationale（score 前缀）/ evidence
脱敏 str）完整产自检测算子——投影层只透传不组装。
_Avoid_: kind（#111 全面更名退役——DataError/KINDS 集中表同废）；float severity
（三档唯一层，数值计分进 rationale 前缀）；`.repair` 声明与问题规则（菜单体系随
#113/#120 退役）

**值域封闭，身份开放**（#116 判据）:
defect_type 封闭：错值 = 系统行为错（机器键控消费）；clean_op（动作身份）开放：
entry point 寻址消费（安装即词表、第三方扩展 = 插件生态），正确性由 @node 契约 +
validate_call 保证，不依赖值集封闭。文档算子清单 = 开放词表中的子集规范。
_Avoid_: 给 clean 侧建封闭枚举 / 注册装饰器（#124 零机器消费方否决）

**路由提示（ROUTING_HINTS）**:
DefectType → 推荐 clean 算子集的静态表（data 包）：枚举键控、值 ⊆ clean 词表
（闭包测试钉）、o.biz.routing_hints 常驻投影——**提示非约束、非过滤器**
（π 可见面 = 当前环境可用的 clean 词表，即 o.actions——#274）；策略知识（决策树/参数默认档）外置 data-clean skill。
_Avoid_: 菜单/候选生成（#113 退役——菜单是不完整过滤器，隐藏合法选项）

### 预测模型训练子系统（Model）

**建模方法（method）**:
model 域对候选模型的统一称谓：内置方法 + 第三方在节点上声明 design_hint 的模型节点。
运行期方法清单 = `registry.modeling_methods()`（只含当前环境可用的
已声明方法，#271）。会话面只出可用（#275）：候选条目键、`select_model` 的参数名、账本键
（method, FE 组合）与 mlflow 标签 `mflowy.method` 同用此名；点名当前环境不可用的方法即
被拒并报原生原因，观测面 `face` 不列不可用方法。
_Avoid_: 族 / family（本子系统的退役别名，#275 BREAKING——持久化键已改名，改名前落的会话目录不可续局；「cv 族」等 namespace 分组义的「族」不在此列）

**协议卡（CVCard）**:
建模 POMDP 的冻结输入：建模域对局规则（task/metric/CV/预算/约束，
model-prior-survey 问卷编译、JSON 交棒 modeling 开局）+ 建模域先验面（#169/#170——external_baseline 结构化对标
{value, metric, source_text, source}，先验家族的建模域成员，自由文本已退役）。
协议卡的引擎入参形态（#66）：cv_card = cv.split 配置 yaml
明文（划分构建参数）+ start 显式参数（target/task/metric/candidates/max_steps/
id_columns/external_baseline；其中 target/task/id_columns 显式 > card 背景分层
缺省），CVCard.build 仍是四类相容校验 + external_baseline 结构校验（口径同域 +
权威度白名单 fail-loud）的单一事实源。
命名按内容不按过程；换协议 = board 作废 + test 重触，只能 abort 开新 episode。
_Avoid_: ExperimentCard、ModelBrief、ModelingCard（协议卡禁用别名）；external_baseline 自由文本（#170 BREAKING——结构化 dict 是唯一形态）

**设计提示（design_hint）**:
model 域对建模方法的结构相容声明：节点经 `@node(namespace="model", extra={"design_hint": {...}})`
自带的附带说明（extra 的 model 域内容），恰好三键平铺——`cat_support`（原生类别支持 /
需编码）、`scaling_need`（是否需要数值缩放）、`min_samples`（方法建议的样本量下限——训练前
告警中间件 `warn_min_samples` 读它）。纯机器面先验，作为 agent 所
设计模型的验证门的判据（会话 FE 守卫读它裁决——门只放行或拒绝，不代装配）；同时是「是不是
建模方法」的身份键——带它的 model 词表节点进方法清单，未声明 = 对会话不可见。经
`get-node-info` 对可用节点下发；声明义务与准入校验见 [model 包 README](packages/builtin_plugins/model/README.md)。
_Avoid_: structure / mdp_family（旧称——随节点函数上的属性尾巴退役）；把它当给 π 的建议或可选项（名称带 hint，实际是机器面的裁决依据，不是提示语）

**平台实验（platform experiment）**:
上游实验服务的实验容器，远程文件与平台任务的宿主。
_Avoid_: 远程实验、云实验（实体归属 ≠ 执行模式）

**追踪实验（mlflow experiment）**:
任务产出的 mlflow 追踪记录集合，观察面以 experiment_id 寻址。
_Avoid_: 裸词「实验」（与平台实验并现的语境）

**平台任务（platform job）**:
平台实验受理的一次任务执行，受理凭据 job_id。
_Avoid_: 远程任务（模式 ≠ 实体）

**执行模式（local / remote）**:
同一 compute 能力的两种等价受理形态：本地完成 / 远程受理。
_Avoid_: 后端、backend

**模式专属参数**:
仅一种执行模式有意义的工具参数，另一种模式下忽略。

**受理面（JobOutcome）**:
任务受理的结果契约：本地完成形态（内嵌执行结果 DAGResult）或远程提交形态（提交凭据），二居其一。

**继承（inherit）**:
后继任务从前序任务恢复追踪态与数据的机制，载体是可继承 zip。

**可继承 zip（inheritable）**:
任务收尾时打包追踪态与数据的自描述工件，供后继任务解包恢复。
_Avoid_: 快照、checkpoint

**继承源任务（inherit_platform_job_id）**:
后继任务声明的恢复起点平台任务。

**实验就绪（ensure）**:
查建平台实验、同步文件清单并回报可继承面的前置动作。

### 贝叶斯优化推荐子系统（BO）

**BOCard**:
bo 域先验卡（正式名，#178/#184）：空间组（搜索维三 kind + 边界 = 清洗先验卡
`expected_ranges` 直取（宽于物理域拒绝）+ direction——同一性字段，变更 = 重建
study）+ 策略组（hard 规则表达式树 / 查表谓词 / 按类常量表 / band / 容差门限 /
批缺省 / 典型测量变异——变更不重建不升版）。pydantic 单源（`mflowy/bo/types.py`），
卡实例 = YAML 工件（bo-prior-survey 剧本产 `<task_dir>/BOCard.yaml`——bo 域例外
保留卡工件，#233）；bo 工具零卡耦合
——门限/规则/容差由 agent 读卡后以参数进入。
_Avoid_: 先验卡（Clean 的 CleanPrior 专属）单指 bo 卡；「BO 先验卡」降为非正式叙述语

**study**:
bo 状态载体：sqlite db（`<task_dir>/bo_studies/<study_name>/study.db`，不匹配
sessions_gc glob——长寿命可继承资产）+ 同一性判据（影响 `study.ask` 的字段：空间
组三 kind/边界/choices + direction + seed——指纹存 study attrs，变更即迁移式重建）
+ 模型 = 调用入参非身份（换模型仅重置学习信号，run_id 归档）+ 迁移式开局三场景
（COMPLETE 保态迁移/新增维度从湿历史补值 fail-loud/在途 RUNNING 终局化 FAIL）
+ 在途避让（对 RUNNING 精确去重重采样）。引擎 = TPE 单引擎
（multivariate+constant_liar 显式开，#175）。
_Avoid_: bo 会话（bo = agent 工具工作流非 POMDP 会话，#177）；WetLab 局 / Virtual 局（双模式表退役）

**trial**:
optuna trial，台账序号 = trial number 直用（PRUNED/FAIL 也占号，跳号即事实）。
终态三义：COMPLETE = 有实测值（含结果很差的）/ PRUNED = 对条件的负面判断
（硬规则违例|出带|用户拒绝|条件致因失败）/ FAIL = 作废无判断（多样性落选——
「落选」吸收为义之一|放弃|操作事故|脏数据|变体替换|重建终局化）；RUNNING =
在途，跨对话有效（显式放弃为唯一出口）。attrs 三键判定标签/来源/原因 +
簿记键（measured_value/conditions/round/replicate_of）。

**推荐台账（ledger）**:
`<study 目录>/round_001.csv` 每轮新文件（「轮」吸收，文件序列即轮次）；行 =
推荐项（recommendation）；纯 bench 表**零预测列族**（预测值 = agent 过程工件 +
回填期 predict 复算）；列名面 `trial`/`round`/`measured_value`/`status`
（done|failed|deviated|abandoned|appended）/`attribution`
（conditional|operational|dirty_data）/`label`/`source`/`replicate_of`；
两路回填（台账更新 / 带序号消息）先到为准、后到撞 fail-loud。
_Avoid_: 提案（proposal——不与内核 Observation 退役词撞义）

**湿实验（wetlab）**:
外部环境（人工或自动化实验室）对推荐台账的执行与回填——系统的学习信号只认
湿数据（虚拟预测值永不入 study）。
_Avoid_: 裸「实验」（与平台实验/追踪实验并现的语境）

**学习信号（learning signal）**:
推荐级计数制信号：正向累计门（缺省 100）/ 负向累计门（缺省 3）+ 小窗口门任一
触发；计数单位 = 推荐（同参数推荐来源 trial 归一条）；信号 = `bo_tell` 批末抛出的
事件（agent 无主动查询面），未触发静默、触发不拦截（人点火）；换模型按 run_id
归档重置（`learning_signal_archive`）。「学习门禁（Learning Gate）」为叙述词，
机制见 [bo 包 README](packages/builtin_plugins/bo/README.md)。
_Avoid_: 信号检查工具（独立工具已并入 bo_tell 批末，#180）
