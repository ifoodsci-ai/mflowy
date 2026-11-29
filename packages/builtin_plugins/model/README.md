# mflowy-model（建模域）

MFlowy 建模域包：建模训练 POMDP 的动作域——x_y / cv / x_transformer / model /
plot(model_evaluation + model_interpretability)。本地建模重栈（sklearn/lightgbm/xgboost/
catboost/shap/optuna + torch，[deep] 真合并）住 `[local]` extra（uvx 安装需
`--index https://download.pytorch.org/whl/cpu`）；瘦装（裸装聚合包，#243 单一安装形态）= 纯远程形态——
用到重栈的节点经 `available_callback` 声明可用性（#261/#270）：XGB/LGBM/CAT、MLP（torch / pytorch_lightning）、
SHAP 链的 shap.explanation / shap.load / plot.sample_waterfall（plot.shap_summary 与 plot.shap_dependence 运行期
不调 shap，不声明）。节点模块一律模块级零重栈导入（重栈只在节点体内取），瘦装下条目全部读得到：local 下
`list-nodes` 条目标 `available=false`、原因原生（如 `No module named 'xgboost'`）并附 `requires→local`，引用它们的
DAG 在编译期被拒（含会话 `run_hpo` 渲染的 plan——报 `NodeUnavailable`，同样带原生原因）；执行模式切到
remote provider 即可用。缺依赖的错误一律原生、不包装（#273）：该装哪个 extra 由词表条目的 `requires`
标注说。

## 会话 POMDP 元素表（O/S/A/P·T/R）

契约下限与校验器住 `driver/pomdp.py`（Observation / FinishVerdict）；本域语义如下（引擎 = `session.py` 的 `ModelingSession` 实体（#236），s 元组与九动作面的完整定义见
模块 docstring。转移确定性——无概率转移表；可观测性 = 统计证据覆盖面（#226 ⑥ 判读退役，#236）：board 聚合与
findings 是真态的多对一投影——同聚合不同病灶不可分；u_inner/std 是隐藏真值的带噪估计
（fold_std 观测即为此设）；report_findings（#36）= π 自带传感器的私有观测落账，补程序化观测
函数的覆盖缺口）：

| 元素          | 本域定义                                                                                   | 居所                                        |
| ------------- | ------------------------------------------------------------------------------------------ | ------------------------------------------- |
| S 状态        | 真态 = s 元组（光标 m/H/seed/F, 账本 board, oof, budget, done, history）+ 未探 combo 的真值景观（不可直读，仅经带噪 u_inner 间接观测）；真源 = 盘上 sqlite study（append-only），账本条目为派生缓存 | 模块 docstring / `_board` / `_digest`       |
| A 动作        | 九动作面（#236）：配置编辑 ×5（零步费零奖励）∪ 计算动作 ×2（吃步——失败同样吃步，#225）∪ report_findings（判读落诊，零步费）∪ done（= finish 独立入口）；词表外 fail-loud 带清单。计算动作全形态经 provider（#218 + 债清偿裁定）：一律渲染 plan → `provider.hyperparameters_search/modeling` → 消费 JobOutcome——finished（进程内 DAG：模型步 run 本地直读）/submitted（拉日志→zip 解包→查询→OOF/副产物镜像本地 run，`session_remote`）；study 采用 `add_trial` 入正典库，账本两形态同形。remote 须带 `platform_experiment_id`；稳态链两层（`inherit_platform_job_id` + `inherit_study_run_id`，`entry.chain` 恒锚 study 树主） | `ACTIONS` / `COMPUTE_ACTIONS` / `ModelingSession.apply` / `session.py::_run_hpo*` / `session_remote.py` |
| P·T 转移      | 光标编辑推快照；run_hpo 增量追加 study（目标同一性判据）；final_train_test 冻结 combo（holdout 读恰一次）；rollback 只回退光标——账本 / 预算 / 盘上 study 永不回退 | `_select_*` / `_run_hpo` / `_final_train_test` / `rollback` |
| R 奖励        | run_hpo = Δu_inner（新键 = u_inner 绝对值）；配置编辑与终训 r = 0；终局 = verdict（holdout u + rank 一致性，accepted 恒真） | `_run_hpo` / `finish_session`               |

- 动作族：`model/`（XGB/LGBM/CAT/RF/MLP/loader——全部返回 ModelLoader，组寻址契约单一）、
  `x_transformer/`（编码 ×5 + 数值变换 ×8）、`cv/`（types.py 契约叶子 + split 参数构建 + load 引用加载——契约与节点同族居住）、
  `plot/model_interpretability/shap/`（shap 族：explanation 真算留痕 + load 引用重建——构建/引用分家，
  产物 = 裸 shap.Explanation + 属性注记，消费方走 `shap` 组边；节点注解写结构契约 `ShapExplanation`——
  `contract.py` 的 `@runtime_checkable` Protocol，生产方 / 消费方 / 契约函数同一对象，整条链零 shap import，#270；
  第三方 SHAP 链节点的注解同样写该协议——仍注解 `shap.Explanation` 接内置节点会在编译期报类型不兼容，#270 BREAKING）、
  非归组 `x_y.py`（任务目标划分 + 任务类型推理）/ `model/predict.py`（model 上游边消费，零 run_id 耦合；`search_input` 已随 bo 域真迁移，#175）
- 共享件：`middlewares/`（log_cv / log_prediction / log_shap_explanation / log_task_evidence——
  副产物统一走中间件落 mlflow 工件）、`plot/`（评估/解释图，主题门面复用 `mflowy.utils.plot`）
- 类型：`model/types.py`（纯枚举面：SubTask / MetricName + MLP 超参词表 ACTIVATION / OPTIMIZER；TASKTYPE 再导出自 data；
  #270 起词表居此——`mlp` 节点模块顶层 import 它，瘦装零 torch，`_neural_network` 再导出保旧 pickle 路径）、
  产物契约 `model/artifacts.py`（ModelPipeline / ModelLoader，携 sklearn 基类）
- 标注：`extras.py`（model/cv/x_transformer/plot 四顶层目录 → `[local]`——目录全标，标注 = 节点不可用时该装的 extra，与条目的 `available`/`reason` 并列下发）；`check_model_runtime_available(*modules)` 产出节点可用性回调（可用 = 依赖就绪，或执行模式不是 local；`find_spec` 探测不加载库，原因原生）
- 判据：镜像路径有对应测试（`tests/`），`uv sync` 后 `list-nodes` 可见（新模块须重跑 `uv sync`）

## 方法节点两行为派生（#62：extract_search_spaces 空否即判据）

- 参数含搜索空间 → **hyperparameters_search 行为**：inner CV 选参（θ*/u_inner 证据），
  不终训不碰 holdout——配 `hyperparameters_search` compute 工具做候选扫描
- 全 pin（空间空）→ **training 行为**：全量拟合 + holdout 终评 + loader
  （`modeling` 工具 / plan 重放 / resume 的生产路径）
- 共享底座 = `_pipeline.hyperparameters_search` + `_pipeline.training`；estimator 机器 = 各方法
  模块的 `make_machinery` 闭包——hyper 只由 `fixed`（非签名的机器参数）与节点体显式传入的
  签名超参组成（缺省超参单一真源 = 签名；闭包不查注册表兜底，节点体漏传由契约测试静态钉住）

## 方法清单声明义务（design_hint——会话 SDK 契约面）

建模会话的方法清单 = 运行期目录的 model 词表里带 design_hint 声明的节点，逐个经
`get_node` 三步解析（#271：枚举与解析走目录唯一 adapter——「发现表键 = 注册表键」的
硬门对清单同样生效，未装饰 / 错 namespace / 别名键的声明过不了开局准入）——
**强制完整声明：未声明 = 对会话不可见**（DAG 词表不受影响）。第三方模型作者在节点的
装饰器上声明即入目录（第二种扩展形态的对偶面：加节点 vs 加整个环境）：

```python
@node(
    namespace="model",
    extra={"design_hint": {"cat_support": "encode", "scaling_need": True, "min_samples": 30}},
)
def MY_MODEL(...):
    ...
```

design_hint 是节点附带说明（`@node(extra=...)`——装饰期深拷贝后冻结为顶层只读的
`Node.extra`，嵌套为纯 JSON 数据）里 model 域自定的一项：**纯机器面先验，agent 所设计模型的验证门的判据**
——`cat_support`（原生类别支持 / 需编码）与 `scaling_need`（是否需要数值缩放）由会话
FE 守卫读（`select_FE` 的冗余拒绝、`run_hpo` 前的结构相容门），`min_samples` 为预留的
声明位；经 `get-node-info` 对可用节点下发（`extra` 键）。值须严格 JSON（键为 str、不含
NaN / Infinity）。

结构相容门只放行或拒绝（#275——自动装配退役）：需编码的方法（`cat_support=encode`）
遇类别列而光标类别槽为空时 `run_hpo` 被拒，报错带该先验与修法（先 `select_FE` 设
类别槽）；机器不改写光标——FE 配置归 agent。

签名即搜索空间的单一真源（默认 `ContinuousSpace`/`DiscreteSpace` = 动态维、常量默认 =
静态固定）——design_hint 不复制空间（防第二真源漂移）。**声明在
`registry.modeling_methods()` 聚合期过准入校验**：恰好三键——`cat_support` ∈
{`native`, `encode`}、`scaling_need`（bool）、`min_samples`（int），缺键 / 未知键 / 坏值
→ raise 并附本节指引——错误信息与文档同源；破坏性变更受 CHANGELOG 语义化版本约束。

清单**只含当前环境可用的方法**：节点经 `available_callback` 判定不可用（如瘦装 +
local 下缺重栈的 XGB/LGBM/CAT）时不进清单——开局点名即拒绝并报原生原因、缺省候选
不开放它；不可用方法的原因另出只读视图 `registry.unavailable_methods()`。会话面只出
可用（#275）：观测面 `face` 只含当前可用的候选，`select_model` 点名当前不可用的候选
即被拒并报原生原因。开局可用、会话中途才不可用的方法：已在光标上时其声明仍读得到
（FE 守卫照常裁决），`run_hpo` 渲染的 plan 在编译期被拒（`NodeUnavailable`）。

**建模方法（method）**是会话面对这些节点的统一称谓（候选条目键 / `select_model` 参数 /
账本键 / mlflow 标签 `mflowy.method` 同名）；旧称 family 已随 #275 BREAKING 退役——
改名前落的会话目录（候选 / 账本条目带 `family` 键）续局读盘即被拒，须弃置重开（不做迁移）。

## 会话观察面（#35/#64 起；机器判读已随 #226 ⑥ 退役）

- findings 单源 source=llm：π 基于 run 证据（`run_hpo`/`final_train_test` 收尾步
  统计证据 + OOF 图集）推理后经 `report_findings` 落账本，`modeling_observe`
  投影可见——引擎不产规则 findings（complexity_edge / underfit_* / overfit_*
  体征面与 θ* 曲线探针随判读退役，设计稿 2026-10-28 为历史面）
- `report.py`：OOF 图集（挂 run 下，run_id 寻址）/ 泰勒聚合（终训节点副产物
  fan-in——`taylor_byproducts` 边函数断言各模型 y_test 逐位同一）/ 报告素材
  （`modeling_report_skeleton`：表格从账本渲染 + 图片清单 + 叙事槽）；终局报告不在
  引擎——π 撰写后 `finish(pdf)` 收编进 deliverables（tmp/rename 原子落盘，不编译不验内容）
- 观测面：`modeling_observe` 幂等只读，读时投影 π 的决策面（本 combo 键 findings / 账本摘要 /
  has_cat / 候选方法超参面——只含当前环境可用的候选）——出题规则与菜单随 #120 退役，finding kind 词表单源 `taxonomy.py`

## JobProvider：compute 工具的执行委派

compute 四工具（hyperparameters_search / modeling / explanation / predict）
经 JobProvider 委派执行，受理面 = **JobOutcome**（finished 内嵌
DAGResult / submitted 提交凭据，互斥不变量构造期 fail-loud）：内置 `local`（本包直调
driver 编排，忽略模式专属参数）与 `remote`（RemoteJobProvider——`MFLOWY_JOB_PROVIDER=remote`
启用；提交面 `mflowy-job wrap`，受理即返回，`platform_experiment_id` 必填、`inherit_platform_job_id`
作跨 Job 继承）两种等价形态；`switch_job_provider` 工具切换执行模式（#243：写全局配置根
`~/.mflowy/settings.json` 的 `job_provider` 键，跨进程持久；解析序 env `MFLOWY_JOB_PROVIDER`
钉住 > settings.json > 缺省 local；settings 值须为非空字符串——`null` 等同未配置，其余报错并指出文件与键，#268）。MFlowy 不内置绑定任何远程执行平台——
实现 `JobProvider` 协议（`job_provider/protocol.py`）的 **4 个类型化方法**（与 compute 四工具同名，
每个方法带 `headers: Mapping[str, object] | None` 契约形参——#243 起 `_meta` 直传面随 MCP
通道退役，恒 None），即可把建模工具委派到任意执行环境——K8s Job、远程集群、
Serverless 均可。方法签名以 protocol.py 为准（本文不复述，防漂移）；契约行为由
`tests/test_job_provider.py` / `tests/test_tools_headers.py` 锁定。

启用方式：

```bash
PYTHONPATH=/srv/my-provider \
MFLOWY_JOB_PROVIDER=my_pkg.job_provider:MyRemoteProvider \
uvx --from "mflowy[local]" mflowy --help
```

- `MFLOWY_JOB_PROVIDER`：`local`（默认）/ `remote`（内置平台受理）/ `module:Class`（自定义）；未设时读 `~/.mflowy/settings.json` 的 `job_provider` 键。自定义模块经宿主 `sys.path` 解析，provider 以标准 Python 包交付
- 远程工具的平台身份（OAuth 登录与 Bearer 接线）见 [mflowy-app README](../../app/README.md)「平台登录」节
