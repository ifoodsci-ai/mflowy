"""POMDP 会话契约 —— pydantic 投影类型 / Handler 领域接口（+ 过渡期 Handle 服务面）。

决策权地图：引擎=事实（合法走法/转移/守卫/预算），π=选择（选动作/回滚时机/收局
时机/弃局）。守卫拦"事实不成立"不拦"程序下一步"；结算可拒收且拒收后可续局；
持久化格式不进公共契约。契约即校验（红线 2：签名=约束=文档=校验，同一台 pydantic
机器）。选项面不设引擎侧菜单（#113/#120：规则引擎退役——菜单是不完整过滤器，隐藏
合法选项）：π 从观测 + 动作词表（o_actions 投影）自构动作；停止不设建议信号，π 从
观测自决收局，预算的硬边界由守卫独立表达。第三方域作者以本模块为"会话 SDK"契约层
实现自己的 POMDP 环境（生命周期机制住 ``session`` 模块）；活参考 = data/model
两域的会话模块。

**倒置基座（#226 2026-11-19 裁定集，#245）**：``Handler[S, P]`` 无状态领域接口 +
``POMDPSession[S, P]`` 泛型壳（``session`` 模块）——框架结构性地中介每一次转移
（守卫/记账/提交不再依赖域侧纪律），域只填转移/奖励/回滚/结算语义。

**契内 commit 缝（#260 裁定集——并行分支 biz 一致性）**：Handler 入参自裸可变 o
收窄为 ``ObservationManager`` 能力视图（read/lock 两面，``POMDPSession`` 透传
self），提交经 ``lock()`` 产出的 ``set(o′)``——单次锁获取贯穿域合并与框架记账，
「两次锁之间他分支提交」的 biz 回退窗口结构性消除；``StepResult[S]`` 退役。
``POMDPSessionHandle`` 服务面为过渡保留（生产消费方 = data/model 两域实体），随
#246/#247 两域搬迁退役。
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, model_validator

TOP_K_DECISIONS = 5
"""观测摘要携带的近期决策条数（全量历史在 decision.log；观测有界；load 时组装不落盘）。"""


class Action(BaseModel):
    """动作声明（#226 ③ 声明一体）：动作词 + 吃步标记同声明——counts_step 谓词与
    actions_projector 两个裸 callable 退役，计步 = 查表（``Handler.actions`` 单源）。"""

    model_config = ConfigDict(extra="forbid")

    name: str
    counts_step: bool = True


def _rejection_needs_reason(model: Any) -> Any:
    """域无关硬规则（共享件，Settlement/FinishVerdict 同规）：拒收必附 reason——
    π 据此续局。"""
    if not model.accepted and not model.reason:
        raise ValueError("拒收必附 reason（π 据此续局）")
    return model


class Settlement(BaseModel):
    """结算裁决（``Handler.settle`` 返回值）：域只裁事实——框架组装 FinishVerdict
    （decision_log 壳单源）。拒收必附 reason（共享硬规则 ``_rejection_needs_reason``）；
    deliverables 键=交付物名/模型名，值域开放（同 FinishVerdict）。"""

    model_config = ConfigDict(extra="forbid")

    accepted: StrictBool
    terminal_utility: Any
    deliverables: Mapping[str, Any]
    reason: str | None = None

    _rule_rejection = model_validator(mode="after")(_rejection_needs_reason)


class ObservationValidation(BaseModel):
    """``o.validation``（#226 ① 四件之 validation 组）：引擎事实一件收口。

    只收引擎事实（steps / max_steps / reward / finished / abandoned /
    recent_decisions——决策证据面），不扩 finish 前置条件预读（拒收面 =
    ``FinishVerdict.reason``）；recent_decisions 是决策日志尾部的截断投影。
    reward 是过程奖励（语义域定；仅 start 无奖励为 None）；steps/max_steps/
    reward 为 strict 数值面——bool 不冒充步数与奖励。
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    steps: StrictInt = 0
    max_steps: StrictInt
    reward: StrictFloat | StrictInt | None = None
    finished: StrictBool = False
    abandoned: StrictBool = False
    recent_decisions: list[Mapping[str, Any]] = Field(default_factory=list)


class Observation[S, P](BaseModel):
    """回合观测四件（#226 ①·BREAKING；#245 泛型化）：``o.prior / o.biz /
    o.actions / o.validation``。

    - ``prior``：先验载体 P——episode 生命周期 = load_or_start 初始化、observe 更新
      （#226 ⑧）；agent-native P（agent 按 schema 构造，机器面零构造仅 pydantic 校验）
    - ``biz``：业务状态本体 S（原 ``state_digest`` 更名，形状域定）——盘上 schema =
      域模型 schema（参数化后 extra=forbid 延续到域层）
    - ``actions``：o_actions 纯词清单投影（#226 ④）——不带吃步标记（防 π 策略性
      作弊），Handler 模式 = ``Handler.actions`` names 投影（写点刷新）
    - ``validation``：引擎事实一件收口（见 ``ObservationValidation``）

    未参数化 = legacy Mapping 形（#246/#247 两域搬迁前的过渡兼容——两域零改动）；
    typed 装载经 ``Observation[S, P]`` 参数化（``POMDPSession[S, P]`` 构造面）。
    ``session_id`` 出观测——寻址（observation_json，#242）不是观测内容（#226 ①）；
    ``cumulative_reward`` 缓收不做（#226 ⑥——补 r 机制留全量重建门）。
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    prior: P | None = None
    biz: S = Field(default_factory=dict)  # type: ignore[reportAssignmentType]  # 缺省只服务未参数化 legacy 形（S=Any）——typed 形必显式给 biz
    actions: list[str] = Field(default_factory=list)
    validation: ObservationValidation


class SetObservationCallback[S: BaseModel, P: BaseModel](Protocol):
    """``ObservationManager.lock()`` 产出的提交缝（#260 裁定集 1）：
    ``set(o′, *, reward=None, record=None)``——单一显式 commit 点，全载荷随调用给齐。

    - ``o′``：提交后的观测本体——prior/biz 取自 o′；validation 是引擎事实（自盘上
      现值出发由壳写 steps/reward、终态旗盘读——域改写不生效）
    - ``reward``：回合奖励——壳 stamp 进 ``o′.validation.reward`` 与决策日志
      ``r`` 键（域「先置 reward」纪律不复活）；None = 无奖励面
    - ``record``：决策日志记录体开放槽——归因载荷（rationale/evidence 类）经此
      携带，不增设命名 kwargs；撞框架代管键 action/params/r 即 fail-loud

    分派随操作模式：apply/rollback 恒提交（执行必入账——noop 凭 reward=0 入账）；
    observe 更新缝仅 o′ 有变才提交，且不吃 reward/record（零转移）。一次尝试至多
    一次 set 调用——首次被拒亦不重试（修正载荷后重新 apply）。
    """

    def __call__(
        self,
        o: Observation[S, P],
        /,
        *,
        reward: float | int | None = None,
        record: Mapping[str, Any] | None = None,
    ) -> None: ...


class ObservationManager[S: BaseModel, P: BaseModel](Protocol):
    """Observation 能力视图（#260 裁定集 5——Handler 入参自裸可变 o 收窄）：
    ``POMDPSession`` 透传 self 实现，域可用能力受约束为两面。

    - ``read()``：锁外快照读——慢面（本地/远程计算）的输入源；推导只吃 prior +
      不可变工件指针，不读并行可变 biz 键（他分支会推进的游标——锚旧值的推导面
      语义陈旧，域侧不变量）
    - ``lock()``：``with mgr.lock() as (o, set)``——o = 锁内盘上事实重读（盘上
      fresh 合并的基底），set = 提交缝；单次锁获取贯穿域合并与框架记账（审计 +
      steps + 原子写）——「两次锁之间他分支提交」窗口结构性消除

    能力约束 = 类型面（pyright 结构检查）+ 运行期缝位守卫：无活跃操作上下文时
    ``lock()`` fail-loud（settle 拿到能力视图也开不出提交缝——结算只读）；同一
    session 实例同一操作内嵌套二次 lock 亦 fail-loud（跨实例嵌套可用）。
    """

    def read(self) -> Observation[S, P]: ...

    def lock(self) -> AbstractContextManager[tuple[Observation[S, P], SetObservationCallback[S, P]]]: ...


class FinishVerdict(BaseModel):
    """结算裁决：引擎对 π finish 请求的响应；拒收必附 reason（拒收后可续局）。

    deliverables 键=交付物名/模型名，值域开放（容单模型与多模型两形态，指针引用
    带版本文件名——#89 M5）；terminal_utility 与 decision_log 条目的值域域定。
    """

    model_config = ConfigDict(extra="forbid")

    accepted: StrictBool
    terminal_utility: Any
    deliverables: Mapping[str, Any]
    decision_log: list[Mapping[str, Any]]
    reason: str | None = None

    _rule_rejection = model_validator(mode="after")(_rejection_needs_reason)


class Handler[S: BaseModel, P: BaseModel](Protocol):
    """POMDP 领域接口（#226 2026-11-19 倒置裁定集，#245；#260 缝收敛）：无状态、
    显式输入输出的转移语义面，入参 ``ObservationManager``（壳透传 self——能力视图
    取代裸可变 o）——框架中介每一次转移（守卫/记账/提交不依赖域侧纪律），调用方
    统一通过壳操作。

    统一「具名核心 + ``*args: Any`` 域尾巴」（同 Handle 形态）。提交单缝：
    ``transition``/``rollback`` 返回 None，状态更新经 ``mgr.lock()`` 产出的
    ``set(o′)``（``StepResult[S]`` 退役）——转移体 = read（锁外快照）→ 慢推导
    （只吃 prior + 不可变工件指针）→ lock（盘上 fresh 合并）→ set；正常返回而
    全程未 set = 「转移未提交」fail-loud（执行必入账）。``state()`` 双缝：开局
    ``state(prior)`` 推导并返回 S₀（裸 prior——新目录零并行，无能力视图）、observe
    先验更新 ``state(prior, mgr)`` 重推导经 set 写观测派生面（③ 零转移边界不破、
    ⑧ 机械落点；入参 prior 由壳 stage 进 o′，返回 None 不消费；正常返回而未 set =
    「先验更新未提交」fail-loud）。
    ``actions`` 声明即词表（计步查表与 o.actions 投影同源，撞名由壳 fail-loud）。
    ``settle`` 只读能力（无提交缝），须对已终态会话幂等可重查询（finish 只读
    重入 = 结算查询面再调——幂等重导出）。协议外方法（model 域 statistics/
    taylor_report/report_skeleton 等）留实现类非协议面。doubles 活参考 =
    ``tests/test_pomdp_handler.py`` 的 FakeHandler。
    """

    def state(self, prior: P, *args: Any, **kwargs: Any) -> S | None: ...
    def transition(
        self,
        mgr: ObservationManager[S, P],
        action: str,
        params: Mapping[str, Any] | None,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...
    def rollback(self, mgr: ObservationManager[S, P], *args: Any, **kwargs: Any) -> None: ...
    def settle(self, mgr: ObservationManager[S, P], *args: Any, **kwargs: Any) -> Settlement: ...

    @property
    def actions(self) -> list[Action]: ...


class POMDPSessionHandle(Protocol):
    """POMDP 会话服务面：第三方域作者实现一个 POMDP 环境的类型锚点（会话 SDK）。

    **过渡保留（#245）**：本协议自 #89 起即为「域实现服务面、内部驱动壳 ctx
    managers」形态——倒置后由 ``Handler[S, P]`` + ``POMDPSession[S, P]`` 泛型壳
    取代（服务面 = 壳）；生产消费方（data/model 两域实体）随 #246/#247 搬迁切换，
    届时本协议与 ``session`` 模块的 ctx 面一并退役。

    无状态 observation_json 寻址（#242 正名——状态文件本体锚，bo study_db
    同构）——每调用从盘重水化（会话比 agent 上下文与包版本长寿）。
    统一"具名核心 + ``*args: Any`` 域尾巴"：域选项（preview/min_quality/deliver_keys，
    语义域定）不进契约签名；``action`` 取自域动作词表。

    生命周期（#226 ②⑧）：

    - ``load_or_start(observation_json=None, *args) -> (observation_json, o)``：
      observation_json 给定 = 加载（= 状态文件 observation.json **绝对路径**，
      相对路径/不存在 fail-loud）；缺省 = 新建（``*args`` 初始化先验）。
      **observation_json + 域尾巴开局入参同传 = 参数来源冲突 fail-loud**——续局
      带新认知 = 以旧会话产物 data 路径 + 新 prior **开新局**（集链语义），不开
      旧局换卡
    - ``observe(observation_json, *args)``：``*args`` 更新先验（先验可读，agent
      基于已读先验上下文主动传参）；计算语义见 ``session`` 模块 observe_ctx——
      对真态只读、观测派生面写盘、零转移（无决策日志条目/不吃步），终态会话
      照常可观测（#117 取代 propose）
    - **观测/执行二分纪律**（#226 ⑧）：observe 可从内存 o 翻译内部组合函数参数；
      apply 必须由 agent 基于上下文中的 o 翻译参数，机器面不得从 o 翻译 apply
      参数——新增节点零机器面注入接线
    """

    def load_or_start(self, observation_json: str | None = None, *args: Any) -> tuple[str, Observation]: ...
    def observe(self, observation_json: str, *args: Any) -> Observation: ...
    def apply(
        self, observation_json: str, action: str, params: Mapping[str, Any] | None = None, *args: Any
    ) -> Observation: ...
    def rollback(self, observation_json: str, *args: Any) -> Observation: ...
    def finish(self, observation_json: str, *args: Any) -> FinishVerdict: ...
    def abandon(self, observation_json: str, reason: str | None = None) -> Mapping[str, Any]: ...
