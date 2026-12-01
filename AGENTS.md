# AGENTS.md

AI 编码 agent 在本仓库的唯一指引。代码是真相源——本文件只写代码里查不到的东西：约定、理由、陷阱、红线。存疑先探索再假设；动态文件树用 `tree --gitignore` 现查。

**同步规则**：本文件随行为变更同 PR 更新（工具签名、依赖方向、注册站点）。教学文档漂移 = 缺陷——用户文档可以等 release 回填，本文与 `.agents/skills/` 的漂移按 P0 处理。

## Project

MFlowy：YAML 配置驱动的模块化 ML 工作流引擎，全部能力以 **CLI tools**（pyfunc，#243 SKILLS+CLI 替代 SKILLS+MCP）暴露——CLI（旗标编译面）、mflowy-job（K8s Job 容器）、直接 import 三入口。业务系统 = PILOT 三子系统闭环（[bo 包 README](packages/builtin_plugins/bo/README.md)）：Clean / Model / BO 三域已落地。

**Language**: Python 3.12 | 代码注释与文档：中文

## 开发命令

```bash
uv sync --all-packages --all-extras --all-groups   # 首次/依赖变更后；新增插件模块/注册条目后必跑（entry points 随安装元数据生效）
make test                           # 全量测试（含 e2e_mock，不含 e2e 真跑与 e2e_remote 平台链）
make e2e                            # 发布前人肉门 = e2e-smoke（全部工具 -h/--help 直调冒烟）+ e2e-mock + e2e 真跑；不含 e2e-remote（依赖外部环境）；不进 CI
make typecheck                      # pyright basic 类型门（packages+tests；压制纪律见 #91）
make gate-thin                      # 瘦装门本地靶子 = CI thin job 同一份脚本（scripts/_thin_gate.py：导出工作树 → 裸装 → 四段）；改到 extras.py / 重栈导入 / entry point 就跑
make lint && make fmt               # ruff
uv run mflowy list-nodes            # 能力词表
uv run mflowy --help                # CLI 分组工具清单；<tool> -h 看全参与用法
```

用户态分发（PyPI/uvx/wheel/Docker）见 [README](README.md) 与 `docker/`；agent 接入 = subprocess 调 `mflowy <tool> --flags`（发现面 = `mflowy --help`）。

**uvx 陷阱**（uvx 不读 pyproject 的 `[tool.uv.sources]`）：

- torch CPU 索引（`--index https://download.pytorch.org/whl/cpu` + `unsafe-best-match`）为 [local] 必需（`mflowy[local]`——torch 随 [local] 真合并随行；裸装 `mflowy` 纯远程瘦装零 torch）——缺省时 torch 解析为 CUDA 全家桶（2–3GB）
- extras 内联进 `--from "mflowy[local]"`——uvx 的 `--extra` 需新版 uv
- 入口收敛（#243）：`mflowy`（CLI）/ `mflowy-job`（容器）两 console script；`mflowy-mcp` 已随 MCP server 退役

## DDD分层

三层与七 distribution 对位（票面投影）：**应用层**（工具面与入口）← **领域层**（业务语义）← **驱动层**（基座与基础设施）——依赖方向不变量同源（单向向上、内核零域感知，机器面 = `tests/test_workspace.py`）。设计对位：领域居中、上层组合下层、基础设施零领域感知——POMDP 倒置（#245–#247，合同 = #226 2026-11-19 裁定集）即此对齐的兑现：`Handler[S,P]` 领域接口、`POMDPSession` 应用壳。

uv workspace 七 distribution（PEP 420 namespace，版本锁步，`tests/test_workspace.py` 断言）。单一安装形态（#243）：mflowy-app 硬带三域包——装 mflowy 即全词表（CLI 即能力面）；唯一 extra `[local]`（model 包本地建模重栈，[deep] 真合并），`[mcp]` 已随 MCP server 退役删除、不设 [app] extra。

| DDD 层 | distribution | 位置 | 职责 |
| ------ | ------------ | ---- | ---- |
| 应用 | app | `packages/app/mflowy/app/` | 工具注册面、CLI（旗标编译）、JSON 分发内核（runner）、jobwrap、遥测 |
| 领域 | data | `packages/builtin_plugins/data/mflowy/data/` | 清洗 POMDP 动作域（load/statistic/detect/clean/plot + CleanPrior 先验分级 + 缺陷封闭枚举/Finding 契约 + 路由提示表） |
| 领域 | model | `packages/builtin_plugins/model/mflowy/model/` | 建模 POMDP 动作域（x_y/cv/x_transformer/model + plot——cv 族 = split 参数构建/load 引用加载；run_hpo/final_train_test 计算动作全形态经 provider（local 不直调）——submitted 机械住 `session_remote`：拉日志/zip 解包/查询/study 采用/本地镜像）+ JobProvider + diagnose/report 观察面 |
| 领域 | bo | `packages/builtin_plugins/bo/mflowy/bo/` | 贝叶斯优化推荐工作流域（**非 POMDP 会话**，#177——agent 工具工作流 + study sqlite db）：六工具 + BOCard 契约 + 学习信号 + search_input 节点（自 model 真迁移，#175） |
| 驱动 | driver | `packages/driver/mflowy/driver/` | YAML→DAG 编译调度、@node/@edge 插件 SDK、POMDP 会话基座（`pomdp` 契约——Observation[S,P] 泛型四件 o.prior/o.biz/o.actions/o.validation + `Handler[S,P]` 领域接口（#226 2026-11-19 倒置裁定集，#245 doubles-only：state/transition/rollback/settle + actions 声明，Action/StepResult[S]/Settlement 契约类型）+ Handle 六操作（过渡保留至 #246/#247 两域搬迁）；`POMDPSession[S,P]` 壳双模——Handler 模式服务面 = 壳（声明查表计步/commit 缝 = 转移返回→log.append r 代 stamp→原子写/recent_decisions·actions 均不落盘 load 组装（真源 = 日志尾/当前 Handler.actions 声明——词表恒新）/框架盘面两件+锁、零 mlflow）/legacy ctx 面经 counts_step 谓词与 actions_projector 钩子（单源计步/失败吃步（#225）/盘上 memo/补 r 机制/会话目录提交锁（并行分支键控合并，#218；OS 层委派 utils 锁层，租约 60s——持有进程卡死时由看门狗放锁、别的分支接管，`commit_lock()` yield 续期回柄，#268））） |
| 驱动 | utils | `packages/utils/mflowy/utils/` | mlflow seam、OAuth 2.1 客户端（login/token 库）、脚本安全扫描、capture/path/logging/jinja、settings.json 读写（零缓存现读、坏文件 fail-loud）、原子写引擎与跨进程文件锁（`file.py`：`write_atomic` / `lock_path` / `lock_file`——全仓唯一实现） |

依赖方向保持单向：utils ← driver ← data ← model ← bo ← app（内核零域感知、两 POMDP 域隔离、bo 工作流域居 model 之后、app 硬依赖三域包——`tests/test_workspace.py` 断言，改动 import 保持全绿）。模块内相对导入、跨模块绝对导入。

工具六组共 40 个（真源 = `mflowy --help`——它按四域分组呈现：平台 / 数据清洗域 / 建模域 / BO 推荐域；此处按功能分六组叙述）：平台 10（info 3 + mlflow 观测 2（`get_experiment`/`get_run`，可选单参 `tracking_uri` 查远程下载库）+ 会话回收 1 + 登录 1，本地；实验就绪 1 + 任务日志 1 + 产物拉取 1（`ensure_platform_experiment`/`get_platform_job_logs`/`download_platform_job_artifacts`，平台 API 面——引擎住 model 包 platform_client 懒加载，mflowy-app 硬依赖含 model））；compute 5（四件 + `switch_job_provider` 执行模式切换（写 `~/.mflowy/settings.json` 的 `job_provider` 键，解析序 env 钉住 > settings > 缺省 local，#243），受理面 = JobOutcome——`modeling_statistics` 已收拢为 run_hpo/final_train_test 收尾步（机器统计证据随动作产出，工具退役，2026-11-22 裁定）；`inverse_optimization` 已随 BO 落地退役，#179）；本地分析 5（`data_profile`/`eda`/`propose_questions`/`draw_taylor_diagram`/`modeling_report_skeleton`）；YAML 预检 1（`validate_modeling_steps`）；POMDP 会话 13（域前缀族 `<biz>_<verb>`，#248：data 域 `data_load_or_start`/`data_observe`/`data_apply`/`data_rollback`/`data_finish`/`data_abandon` + model 域 `modeling_load_or_start`/`modeling_observe`/`modeling_apply`/`modeling_rollback`/`modeling_finish`/`modeling_abandon`/`modeling_report_findings`（薄别名，#236）——引擎在两域 session 实体，动作面 = modeling 九动作面）；BO 推荐 6（`bo_load_or_start`/`bo_ask`/`bo_prune`/`bo_diversity_check`/`bo_tell`/`bo_export_dataset`——全无状态、恒本地、零模型触碰，#180/#184）。

插件身份静态声明：`@node(namespace=...)` 标记（裸命名参数=参数边，Annotated=用户可配）+ 域包 pyproject `[project.entry-points."mflowy.builtin_plugins"]` 手写条目（0.2.0 起构建期 AST 扫描钩子退役，与第三方包声明方式同构），运行期 `driver/discover.py` 按注册表（装饰器写入 `<node_key, Node>`，#126 零属性挂载）解析——发现表键 = 注册表键，声明与注册不一致（未装饰/错 namespace/别名键）加载期 fail-loud（#140 身份桥退役）；忘声明由 CR 交叉检查兜底（见「添加能力」）。

## 工程设计与执行纪律

**双读法（执行纪律）**：读图**自顶向下**（应用 → 领域 → 驱动）——理解全局票的范围与动机；排程**自底向上**（驱动基座 → 域件 → 应用面）——合入序 = 读图序之逆。

**结构纪律**（泛化，不限 nn——分层越清晰，复用与测试越简单；#237 图级裁定，#239 划界检验）：

- **单元抽取**：抽取重复且固定的结构为单元——单元的组合结构不受任何参数影响；变体 = 不同单元类，不是参数化单单元。残差/分支等新结构需求直接改 forward（按需换 nn.ModuleList/Sequential 组合），不预建参数门——留门 = 纪律本身，不预建变体机制。
- **参数面**：参数是固化结构下实际所需的数值，不含任何修改结构的参数。判据（#239 划界）：**组合结构开关**（加/删/换堆叠组件——activation/use_batch_norm 属之）不进节点/estimator 参数面，辖第三方透传镜像门；**模式所需数值**（hidden_dims/dropout 属之）与**操作语义载荷**（策略/数学值/分析对象——method/base/task 属之）照常保留。
- **UT 面**：UT 不测工程纪律——纪律走 CR 门禁；UT 只钉行为契约（禁断言参数面/结构选择本身；依赖结构事实的行为断言不算钉纪律，保留）。

## 质量红线（每个变更遵守）

1. **fail-loud**：未知键、撞名、缺依赖一律 raise 并带候选清单。凡是"静默覆盖 / 静默丢弃 / 白名单过滤后继续"的写法都是缺陷。参数来源冲突（YAML params 撞参数边名、用户 pin 撞引擎管理轴）显式报错——宁可拒绝一次合法输入，绝不静默改写语义。
2. **单源**：一个事实一处定义。签名=约束=文档=校验（同一台 pydantic 机器）；fn 反射（typing/inspect）只居 `driver/reflect.py`，装饰期冻结进 Node/Edge 契约面、消费方读冻结核（#138，工具包外存量台账由 `tests/test_reflection_core.py` 锁定）；词表=运行期目录；默认值=函数签名。第二份拷贝出现即收敛（提共享件），任其分叉即债。
3. **原子提交**：状态/版本工件落盘走 tmp+rename；保持「工件先行 → 决策日志追加（commit）→ 观测投影最后写」的提交顺序（`manifest.json` 已随 #89 溶解——只有回收工具 `sessions_gc` 的 mtime 回退锚还读它；「manifest」的活义是 data 终局 `terminal_utility.manifest`）；回滚把内存态与盘上工件一起回退——只回退一半 = 不一致交付。tmp+rename 只有 `mflowy.utils.file.write_atomic` 一个实现——要原子地整体替换一个文件就用它（字节、文本、收路径的 writer），不手写；跨进程共享文件的读-改-写只用 `mflowy.utils.file` 的 `lock_path` / `lock_file` 或建在它上面的 `mflowy.utils.wraps.filesynchronized`，不手写 flock（#268：固定 tmp 名让并发写者互相截断，线程锁挡不住 CLI 的多进程）。不走它的落盘形态 = 例外清单，单源住 `write_atomic` 的 docstring（此处不复述——两份拷贝即债）；新增直写点须能归进清单某一条，归不进就是缺陷。
4. **通道纪律**：`print`（stdout）= 业务数据，只出现在捕获窗口内（`capture_prints`——ContextVar 路由，并发分发互不串写；`redirect_stdout` 换的是进程级流，宿主并发分发时窗口交叠串写，不可用于会话/工作流执行面——CLI 查询类回显 JSON 供调用方解析，裸 print 混入即污染结构化输出）；`logger`（stderr）= 过程诊断。同一信息只走一条通道。
5. **缺依赖=词表可见+执行拒绝**：节点经 `@node(available_callback=...)` 声明当前环境可用性（可用 = 依赖就绪，或执行模式不是 local）；不可用的节点在词表如实列出、标 `available=false` 并带原生原因（不包装 ImportError），其余能力照常；引用它的 DAG 在编译期 fail-loud（`NodeUnavailable`，禁止执行——惰性直跑路径与会话预检同拒），不留执行期跳过或自动改写的降级分支。可用性回调自身抛出的异常（含导入类）原样上抛，不被「读不到条目」的降级分支吞成不可用（解析点在异常实例上打来源标记，消费方以 `raised_by_available_callback` 谓词认出它）。读不到条目的节点（import 失败）仍以降级条目列出；词表 miss 与 import 失败按类型二分（`CatalogMiss` vs 裸 `ModuleNotFoundError`）不变——内置节点已全部模块级零重栈导入（MLP 与 SHAP 链随 #270 惰性化；CI 瘦装门断言全词表无 `upstream=null`），降级条目只剩第三方插件会触达。
6. **依赖声明完整**：import 了什么就声明什么——靠传递依赖侥幸工作的 import 是缺陷（清账先例 bo #231 / model #218 收尾：sklearn/optuna 升 model 硬依赖；根 dev 组补 mlflow #292——根测试面的第三方直 import ⊆ dev 组，契约钉 `tests/test_dev_dependency_declarations.py`）。
7. **测试钉契约**：行为变更带契约测试；架构不变量（依赖方向/版本锁步/注册表镜像）住 `tests/`；测试替身只打 adapter 缝位（`_DEFAULT_CATALOG`/`Tracking` seam；model 域的执行模式与依赖探测缝位 = `set_job_provider` / `extras._find_spec`——模拟缺库不 patch stdlib 全局）；测试随包镜像 `packages/<pkg>/tests/** ↔ mflowy/<pkg>/**`，跨域接缝用例住消费侧包；接缝测试真跑产物，以 mock 为主的地方补真跑。会话级 HOME 隔离同住根 `conftest.py`（#268）：真实 `~/.mflowy` 不被任何用例触达——不必逐用例 monkeypatch HOME，定位用户态路径用 `session_home` 夹具；「缺省落 cwd」的第三方产物（CatBoost `train_dir`、mlflow 默认实验工件根）在生产侧收敛到任务锚——锚下工件目录一律经 `mflowy.utils.path.task_artifact_dir(name)` 派生（单源，静态门 `tests/test_task_artifact_single_source.py`，#294），真训用例把任务锚指到本例 tmp；绕过 `setup()` 直接用裸 fluent 的用例由根 autouse 钉 mlflow 默认实验根、不动 cwd，会话级守卫钉「测试会话不在仓库根新增任何文件」（`tests/test_repo_root_isolation.py`，#276）；要断言「没起上报线程」的用例只替换本模块的 `threading` 名字，不动全局 `threading.Thread`（会连带搞坏 `threading.Timer`）。**CLI 工具测试**（#232）的 marker 三个：`e2e_mock`（进程内 `cli.main(argv)` + mock 输入/状态/领域层接口）、`e2e`（真 `mflowy` 子进程真跑，`make e2e` 人肉门）与 `e2e_remote`（真实平台**开发环境**链，`make e2e-remote` 人肉门——不挂入 `make e2e`：依赖外部环境）——后两类缺省不选入，规则单源住 pyproject `addopts`；工具定义在哪个包，两类测试就住哪个包（`test_<pkg>_cli_e2e_mock.py` / `test_<pkg>_cli_e2e.py`——测试目录无 `__init__.py`，测试文件基名须全仓唯一）；用例名 `test_<tool>_<行为>`（归属按最长前缀识别）；**矩阵审计**住 `tests/test_cli_tool_matrix.py`——注册表里每个工具必有 `e2e_mock`（正常路径 + 关键失败路径）且住定义它的包，本地可跑工具必有 `e2e`，平台绑定工具不设 `e2e` 真跑（工具级覆盖面 = `e2e_mock` 的平台替身），新工具无用例即红；平台侧只有一条 `e2e_remote` 链，住 app 包 `test_app_cli_e2e_remote.py`（#263 裁定 2026-11-28）：先测 `login` 与 `ensure_platform_experiment` 命令，再由 `RemoteExperimentClient`（`platform_client.py`）提交「`-h/--help >> ./result.txt`」镜像冒烟任务、轮询日志、取回 outputs zip，断言全走 client 的方法面；只连开发环境不连生产（网关缺省本地 k3s = 回环地址，非回环须显式 `MFLOWY_E2E_PLATFORM_ENV=dev`），登录态由测试侧 OTP 引导写入本链自己的临时 HOME（验收测试账号）——真实 `~/.mflowy` 不被触达；任务绑定工具的测试参数与 mock 状态单源住 `examples/<task>/e2e/`（两类用例同读）；不绑定任务的工具的测试入参落包级 conftest 或用例内联，同为单源——不在 e2e_mock 与 e2e 两个测试文件里各写一遍（#263 裁定）；调用骨架与真跑台工厂单源住根 `conftest.py`——两套调用骨架都把开发机 shell 的 `MFLOWY_*` / `MLFLOW_*` 环境挡在外（测试与生产隔离：平台地址、执行模式、插件注入不进被测入口；真跑台并把执行模式钉在 local——`MFLOWY_JOB_PROVIDER=local`，compute 真跑恒本地、盘上 settings.json 翻不动，要测 settings 档的用例显式解钉）；**真跑面遥测恒 off 是规范**（#276，不只是现状）：pytest 两套调用骨架、CI（`ci.yml` workflow 级 env）、真跑脚本（自带）一律 off——测试 / 脚本 / CI 不上报、不计入设备，新增真跑入口照此；**跨域全流程链**（#264）住 bo 包 `test_bo_full_flow_e2e.py`（上游 data / modeling 工具在链里作真跑前置，断言只走观测面与工具返回），终训 run_id 一律经根 conftest 的 `final_run` 读取（#266 落地后只换这一处）；链用例不按工具前缀归属（不进矩阵审计）；质量下限随单源件冻结，越限自证经 `BENCH_FLOOR_BUMP` 把建模下限抬过标定值（选择性触发）。
8. **文档同频**：工具行为改 docstring（CLI 发现面 `mflowy <tool> -h` 编译下发即 API 文档）；本文件与 skills 随行为变更同 PR 更新（见同步规则）。
9. **mixin 组合方契约**：mixin 引用组合方才满足的属性/方法，一律直取 + 带码 ignore 注明「组合方满足——定义期不可见」（#122 裁定：是否满足取决于组合方）；TYPE_CHECKING 借基/伪继承伪造类型面即债。属性在缺是值级可选性（`getattr(..., None)` 语义，如 `evals_result_` 随 eval_set 在缺）；第三方无 py.typed 的属性发现走回退链，全缺 fail-loud。
10. **观测/执行二分纪律**（#226 ⑧，会话工具设计）：observe 可从内存 o 翻译内部组合函数参数（如检测算子从 o.prior 取先验）；apply 必须由 agent 基于上下文中的 o 翻译参数，机器面**不得从 o 翻译 apply 参数**——新增节点零机器面注入接线。先验生命周期单缝：load_or_start 的 `*args` 初始化、observe 的 `*args` 更新（动作面冻结，壳牙齿强制）；observation_json+域尾巴开局入参同传 = 参数来源冲突 fail-loud（#242：会话寻址锚 = 状态文件本体路径）（续局带新认知 = 旧产物 data 路径 + 新 prior 开新局）。


## 添加能力

**新插件节点**（三站，缺一即断）：① 按域建模块（`packages/<data|model>/mflowy/<pkg>/<能力族>/`），入口加 `@node(namespace=...)`（归组）或 `@node()`（非归组）、纯变换边加 `@edge`（edges ns）；依赖可选重栈的节点加 `available_callback`（可用性声明——`Node.available` 恒为可调用、`None`=可用；重栈导入必须保持惰性，模块级导入重栈会让回调没有机会执行，模块直接 import 失败降级；签名里的注解须装饰期可解析且不依赖重栈——反射核用 `typing.get_type_hints` 求值，`TYPE_CHECKING` + 字符串注解会 `NameError`，重栈类型以 `@runtime_checkable` Protocol 承载（先例 `shap/contract.py::ShapExplanation`，成员声明形态的陷阱见其 docstring））；需要附带结构化说明的节点加 `extra={...}`（严格 JSON 映射——键为 str、不含 NaN / Infinity，装饰期深拷贝后冻结为顶层只读的 `Node.extra`，嵌套为纯 JSON 数据，经 get-node-info 深拷贝后对可用节点下发；内容随域自定，如 model 域的 design_hint，driver 零域感知）；签名纪律：节点函数参数 **Annotated=节点自身参数**（`param_schema`——get_node_info → YAML 模板面）；**非 Annotated=参数边**（`upstreams_schema`——接线上游**节点或边**函数的输出）；**边函数参数只能指向节点**（不吃边——边链成环无从发生），无 Annotated 面。② 同 PR 在域包 pyproject `[project.entry-points."mflowy.builtin_plugins"]` 手写声明——节点 `namespace.node_name`（非归组裸名）、边 `edges.node_name`，值 `模块路径:函数名`；③ `uv sync` 后 `list-nodes` 可见。判据：镜像路径有测试 + `list-nodes` 可见。

注册漂移不设镜像测试（2026-10 决策，限 `mflowy.builtin_plugins` 节点/边声明面——`mflowy.tools` 工具面两侧均沿用镜像测试）——CR 必查三项：**新 `@node`/`@edge` 必有声明、声明必有函数、entry point 名 namespace 段与装饰器 `namespace=` 逐字一致**；机器门在加载期按键查表（#140：未装饰/错 namespace/别名键统一「声明与注册不一致」fail-loud，翻 #126「只查装饰不比名」裁定），忘声明仍是静默面（目录无名即不可达），靠 CR + `list-nodes` 交叉检查。

**新 compute 工具**（JobProvider 委派，7 站点缺一即断；原 ctx SDK 注入形参已随 #243 退役——headers 恒协议缺省 None）：

1. `packages/builtin_plugins/model/mflowy/model/job_provider/protocol.py` — 方法签名（`headers` 形参 = 契约保留面，#243 起恒 None）
2. `packages/builtin_plugins/model/mflowy/model/job_provider/local.py` — 本地编排实现
3. 远程 provider 实现（module:Class 自定义包）— build command + `_submit`（受理即返）
4. `packages/builtin_plugins/model/mflowy/model/tools.py` — 工具包装 + docstring（CLI 旗标/help 由此编译）
5. `packages/builtin_plugins/model/pyproject.toml` `[project.entry-points."mflowy.tools"]` — 静态注册条目
6. `packages/builtin_plugins/model/mflowy/model/templates.py` + `templates/*.yaml.j2` — 模板
7. `packages/builtin_plugins/model/tests/` — headers 契约 + provider 用例；工具清单从 `JobProvider` 协议自省生成（单源）

判据：`mflowy --help` 出现新工具且镜像/契约测试通过。本地分析类工具走 4/5 两站（CLI 分发面经 entry points 自动注册）。

**新平台工具**（两站，缺一即断）：① `packages/app/mflowy/app/tools.py` 公有函数（Annotated 签名 + docstring 即帮助面；非工具 helper 必须 `_` 前缀——模块公有面即函数面）；② 同 PR 在 `packages/app/pyproject.toml [project.entry-points."mflowy.tools"]` 静态声明 + `uv sync`。判据：镜像契约 `packages/app/tests/app/test_platform_tools_registry.py` 绿（声明面 ↔ 函数面双向差集）。

**第三方插件包**（活参考 = `packages/builtin_plugins/data/` + `packages/builtin_plugins/model/`）：以 mflowy 为 base 依赖，声明 `[project.entry-points."mflowy.plugins"]`（`namespace.node` / 裸 `node`），随 `uv --with` / 镜像 `MFLOWY_EXTRA_MODULES` 安装即生效。

## 文档模型

三类 markdown：根级治理文件、组件文档（`packages/<pkg>/README.md`，随包分发）、`docs/` 跨组件专题。路由（触发词打头）：

| 触发场景                   | 去处                                                                                   |
| -------------------------- | -------------------------------------------------------------------------------------- |
| 查术语 / 选词              | [CONTEXT.md](CONTEXT.md)（元词汇 + 禁用别名；按「引擎内核（共享）+ 三子系统」分组）    |
| 动 driver / YAML / 写插件  | [packages/driver/README.md](packages/driver/README.md)                                 |
| 查能力目录 / 边函数 / 遥测 | [packages/builtin_plugins/data/README.md](packages/builtin_plugins/data/README.md) + [packages/builtin_plugins/model/README.md](packages/builtin_plugins/model/README.md) |
| 写远程 provider（JobProvider 协议/自定义执行环境） | [packages/builtin_plugins/model/README.md](packages/builtin_plugins/model/README.md)（预测模型训练子系统——协议与实现住 model 域包） |
| 平台登录 / CLI / 遥测同意门 | [packages/app/README.md](packages/app/README.md)                                       |
| 用户方法论 / 案例叙事      | [docs/research-flow.md](docs/research-flow.md)（五律总纲 + 五幕叙事入口）              |
| 查数据清洗方法论（先验 / 检测算子 / 清洗算子矩阵） | [docs/method/data-cleaning.md](docs/method/data-cleaning.md)（研究领域知识，零词表绑定） |
| 查建模方法论（模型矩阵 / CV-HPO / 特征工程 / 评估） | [docs/method/model-training.md](docs/method/model-training.md)（研究领域知识，零词表绑定） |
| 查系统闭环设计（PILOT 三子系统 / 学习门禁 / 先验继承） | [bo 包 README](packages/builtin_plugins/bo/README.md)（目标态叙事 + 落位现状对照表，#184 随包分发） |
| 规划新功能 / 查路线图      | [docs/roadmap.md](docs/roadmap.md)（已实现清单以 `mflowy --help` 为真源，roadmap 只留规划） |

**防漂移**：代码已表达的只链接不复述（文件树/签名/行号锚点留给代码）；只写追加式文档（新案例 → `examples/` 快照，新版本 → `CHANGELOG.md`）；"漂移可接受"仅限用户文档，release 边界回填——本文件与 skills 除外（见同步规则）。**剧本引用面谓词**（#65 裁定）：操作 skill（`.agents/skills/*`）参考节只允许引用工具名与入仓文档——引用实现路径（含包结构迁移前的旧路径）即 P0 漂移，删除而非修正。新建文档先过漂移测试："这文件里哪句话会因下次代码 PR 失效？"有答案就不建。

## Issue Tracker（gh CLI）

repo 从 `git remote -v` 推断。issue/PR 共号段：`#42` 先 `gh pr view 42` 再 `gh issue view 42`；外部 PR 不走 triage。

**Triage 五标签**：`needs-triage` / `needs-info` / `ready-for-agent` / `ready-for-human` / `wontfix`。

**Wayfinding**（`/wayfinder` 用）：map = `wayfinder:map` label issue；child = sub-issue（降级：map body task list + `Part of #<map>`）；blocking = 原生 dependencies（降级：`Blocked by: #<n>` 行）；claim = `--add-assignee @me`；resolve = comment + close + 回写 map 的 Decisions-so-far。

## 词表

两层：**元词汇**（引擎内核共享词——节点/边/组/Context/会话——与三子系统域词的定义与禁用别名，按「引擎内核（共享）+ 三子系统」分组；新域词落所属子系统节，跨子系统共享的机制词才进内核节）见 [CONTEXT.md](CONTEXT.md)；**节点名唯一词表 = 运行期插件目录**（`driver/discover.py` 读两组 entry points；边注册于 `edges` ns 但不进 `list_nodes`）。解析三步（#137/#140）：注册表暖命中 → 目录查表 → 首载加载后按同一键查注册表（发现表键 = 注册表键，load 后 miss = 「声明与注册不一致」fail-loud）——解析面 ⊇ 词表（已导入的装饰节点可暖命中，生产不可达：一文件一节点下忘声明即无人 import）；暖驻留让渡卸载/后组覆盖的即时可见。`get_node` 返回 `(node, 可用性原因)` 二元组——解析点求值 `Node.available`，不可用节点照常解析出条目、拒绝归消费方（#261）。**编译即校验**：Builder 增量编译（平铺有序列表 + 节点表）对参数边全量 fail-loud——拓扑序/词表 miss/撞名/类型门/参数 schema 校验（#131：已知键子集对装饰期模型，与运行期 validate_call 同源、未知键放过）/不可用节点收集后一次拒绝（`disabled` 豁免）。issue 标题 / 提案 / 测试名一律用 node/namespace 术语；目录里没有的概念 = 语言超纲信号。插件 SDK = `driver/node.py`（@node 装饰器）+ `edge.py` + `builtin_middleware.py` 尾链，破坏性变更受 CHANGELOG 语义化版本约束。
