# E2E 验收 runbook——RemoteJobProvider 接入上游实验服务

> [E2E 验收 runbook 票](https://github.com/ifoodsci-ai/mflowy/issues/165) 产物（task 票，2026-11-11；随切片①实现 PR 入仓）。
> **地位**：remote 实现系列 PR 的合并门禁——每 PR 标注必过阶段（见文末汇总表），所涉阶段全绿才可合；系列收尾跑全链。决策地图 [Wayfinder: RemoteJobProvider 接入上游实验服务](https://github.com/ifoodsci-ai/mflowy/issues/153) 不出实现代码——本文是**验收判据文本**，平台侧的可执行驱动 = `make e2e-remote`，走 pytest 的 `e2e_remote` marker（系统 e2e 设计 [#232](https://github.com/ifoodsci-ai/mflowy/issues/232)，#263 裁定 2026-11-28）：`login` / `ensure_platform_experiment` 命令 + `platform_client.py` 提交镜像冒烟任务，见 S0「驱动方式」。原 curl 版 S0/S1 驱动（切片①入仓）已随之退役。
>
> **阶段徽标**（上游依赖维度；素材维度见下）：
> - 🟢 = 实现落地后即可执行，上游无阻塞
> - **上游阻塞已解除（2026-11-11）**：[mflowy-platform#46](https://github.com/lincode7/mflowy-platform/issues/46) 已完成关闭——CLI scope 表扩容（jobs 族全放行，admin 路维持 deny-by-default）+ 网关按 dev HEAD 重建重部署（镜像 `ba896b9cd942`，含 #45 regen）；线上 CLI token 实证四条契约路全过闸（部署前 403 → 部署后 200）、admin preset `workspace_size_mi` HTTP 往返 + 落库非 0。原 🔴 阶段（S3/S4/S6）全部转 🟢；上游 dev 领先 origin/dev 2 提交未推送。
>
> 素材维度：S0/S1 以基座（[镜像与 preset 端到端验证基座](https://github.com/ifoodsci-ai/mflowy/issues/161)）即可执行；S2+ 需对应实现 PR 落地。

## 契约单源

本 runbook 只断言**可观察行为**，契约细节以各决议票为准：协议与参数面（[#156](https://github.com/ifoodsci-ai/mflowy/issues/156)）、client 与错误族（[#157](https://github.com/ifoodsci-ai/mflowy/issues/157)）、包装器与 zip 往返（[#158](https://github.com/ifoodsci-ai/mflowy/issues/158)）、工具组与观察面（[#159](https://github.com/ifoodsci-ai/mflowy/issues/159)，含 [单参推导回填](https://github.com/ifoodsci-ai/mflowy/issues/159#issuecomment-6771610683)）、产物清单（[#155](https://github.com/ifoodsci-ai/mflowy/issues/155)）、词汇（[#160](https://github.com/ifoodsci-ai/mflowy/issues/160)）、基座事实（[#161](https://github.com/ifoodsci-ai/mflowy/issues/161)）、遥测适用性（[#186](https://github.com/ifoodsci-ai/mflowy/issues/186)）、镜像版本钉（[#187](https://github.com/ifoodsci-ai/mflowy/issues/187)）。
注：runbook 票题面写「本地两参查询（tracking_uri + artifact_root_local）」——已被 #160 收敛为**单参 tracking_uri 推导式**，本文按终稿执行。

## S0 前置与基座（每轮执行，🟢 现在即可跑）

**环境**：

- gateway `http://localhost:30080`（`MFLOWY_BASE_URL`，本地 NodePort）
- `MFLOWY_PLATFORM_JOB_PRESET=cpu-standard`（种子 **v2**，id `c0000004-0000-0000-0000-000000000004`：training-job:`<V>` 8c/8Gi / workspace 1024Mi / 3600s——**版本钉**，V = pyproject 版本单源：发版轮上游种子钉版（#187 统一版本钉，`latest` 退役）；种子钉落地前的过渡轮以 admin RPC 建版本钉 preset 对齐）
- CLI 凭据 `~/.mflowy/credentials.json`（`cli-acceptance@mflowy.dev`）；OTP 验收账号 `mflowy-base@mflowy.dev`
- `MFLOWY_TELEMETRY=off`（常设：无交互自动化的唯一入口，单源 = PRIVACY.md 同意模型表 on/off 行；验收流量不进产品遥测池——[遥测适用性票](https://github.com/ifoodsci-ai/mflowy/issues/186) 转正裁定）

**每轮步骤**：

1. 镜像重建：待测分支（含 `feat/remote-job-image` 的 `docker/Dockerfile`——zip/unzip + 烧 `MFLOWY_TASK_DIR=/user-data/workspace`、`MLFLOW_TRACKING_URI=sqlite:////user-data/workspace/mlflow.db`、`HOME=/tmp`）构建 `training-job:<V>`（V = pyproject 版本单源，`make build`；`latest` 退役——#187 统一版本钉）→ `docker save` → k3s containerd 导入；tar 留档 `/tmp/training-job-<V>-<git短sha>.tar`（版本钉为身份、sha 消歧周期内重建——tag 不可变仅在 registry 侧承诺，dev 同 tag 重建重导 = 测试位；**链中途禁重导**：重建仅在验收轮次间执行）。
2. 镜像内断言：四烧 ENV 回显、mflowy 版本回显（`importlib.metadata`，#161 实证形态）与 `mflowy list_nodes` 词表可用；`mflowy-job`（wrap 子命令）在 PATH——**仅切片 ④ 落地后**断言（基座镜像无此入口）。wrap 首行 stdout 回显 `mflowy <version>`（#187 可见性决议，#158 spec 增行）落地后，独立版本探针退役。
3. preset 断言（OTP web token 查 `GET /api/v1/job-presets`——该路对 web token 的可达性 #161 **未留档**，#161 驱动是以种子 id 直提 CreateJob；不通则以 S1 CreateJob 受理成功为替代证据并记录）：**hard** = cpu-standard 在列；**warn 级**（记录不阻断——种子钉版前过渡窗口）= workspace 1024Mi、image = `training-job:<V>`（版本钉，#187；种子未钉版时以 admin RPC 建版本钉 preset 对齐）。
4. OTP 登录演练：`POST /api/v1/auth/send-verification-code/login` → dev Redis（容器 `mflowy-infra-redis-1`，密码取 `mflowy-platform/.env.redis`）`vcode:login:<email>` 取码 → `POST /api/v1/auth/login`。**连续登录间隔 ≥65s**（per-IP 1/min + per-(purpose,email) 冷却，#161 踩坑两次）。

**驱动方式**：`make e2e-remote` = `pytest -m e2e_remote`（链住 app 包 `packages/app/tests/app/test_app_cli_e2e_remote.py`，模块路径见 Makefile 该目标注释）。一条链：① `login` 命令确认登录态 → ② `ensure_platform_experiment` 命令建实验、同步冒烟脚本 → ③ `RemoteExperimentClient`（`platform_client.py`）提交「`mflowy --help` + 全部工具 `-h` >> `./result.txt`」镜像冒烟任务、轮询日志、取回 outputs zip，断言全走 client 的方法面（清单与被测版本注册表逐项一致）。只连开发环境、不连生产：网关缺省本地 k3s（回环地址），指向非回环网关须显式 `MFLOWY_E2E_PLATFORM_ENV=dev`，否则拒绝（登录 / 建实验 / 提交任务都是写操作）。隔离：登录态由测试侧 OTP 引导（验收测试账号，验证码取自 redis 容器）写入本链自己的临时 HOME，真实 `~/.mflowy` 不被触达。平台绑定工具自身不设工具级 `e2e`（覆盖面 = `e2e_mock` 的平台替身）。

每 PR 常规门（不在本 runbook 范围）：`make test` / `make typecheck` / `make lint`。

## S1 平台契约回归（🟢 现在即可跑，OTP web token）

复跑 #161 基座验收（cmd=sh 直跑，不经 wrapper）——钉住**上游平台契约**，与 mflowy 实现解耦，捕获上游漂移（先例：#45 网关 regen 缺失、#46 scope 表）：

1. OTP 建实验 → presigned 上传 3 文件（task.sh / diabetes.py / payload.json，见附录）→ CreateJob（cmd=sh，cpu-standard v2）→ 轮询至终态 `succeeded`。
2. 断言：
   - ENV 契约回显：`MFLOWY_TASK_DIR` / `MLFLOW_TRACKING_URI` / `MFLOWY_JOB_ID` / `HOME=/tmp`
   - `mflowy modeling`（diabetes 最小链）rc=0
   - zip 往返：outputs 下 `{job_id}.zip` 可见可下载；含 `mlflow.db` + `.mlruns/` 树 + 最小链三工件
     （`regressor_evidence.parquet` / `split.pkl` / `python_clean_report.json`——#161 实证清单；
     最小链 model 步无工件落盘，eval 图需 test 数据边，HPO/模型本体形态 zip 契约属 S5+）
   - workspace 语义：`.scratch` 下载 404、ListFiles 无 workspace 根（emptyDir 不落 S3）
   - uploads 只读探针（写探针失败）

## S2 实验就绪：`ensure_platform_experiment`（🟢 实现后即测；upload-url 属 /experiments 下 files 面——#161 留档为「`/experiments/*` ✓」整体结论，files 子路未逐路实测，复测 403 则记上游漂移票）

**正向**：

- 不传 id、`name` 给定 → 创建；返回含 `platform_experiment_id`、`files.uploaded[]`（`{local, remote: /user-data/uploads/<basename>}` 映射）、`inheritable: []`（新实验）
- 重复调用同清单 → 全部 `skipped`（MD5↔etag 幂等）；改动一个文件内容再调 → 恰该文件 `updated`
- 传 id（刚建的）→ 查询模式返回、零副作用
- J1 产出后再调 → `inheritable` 出现该 job（newest first、带 status 不过滤）

**负向（fail-loud 家族）**：

- 传不存在的 id → 404 报错带 id（**绝不静默转创建**）
- 同传 id 与 name → 参数来源冲突拒绝
- 不传 id 也不传 name → fail-loud
- 清单含目录 / basename 以 `.` 开头（dotfile）/ 清单内撞名 → fail-loud（dotfile 拒整次同步）
- 相对路径 files 按执行 cwd 解析（#243 通道收敛——原 MCP 拒收面已随通道退役）

## S3 提交与受理（🟢 实现后即测；原 🔴 blockedBy #46 已解除——CLI scope 扩表部署实证 2026-11-11）

**正向**：

- `switch_job_provider(None)` → 返回列表含 local（active）与 remote（available，依据 `MFLOWY_BASE_URL` 已配）；`switch_job_provider("remote")` → active=remote（进程级）
- hyperparameters_search（diabetes 载荷，见附录）remote 模式：`platform_experiment_id=E`、无 inherit → **立即**返回（remote 永不阻塞等待）JobOutcome：`status=submitted` + `job_id=J1` + `platform_experiment_id=E`、`dag_result=None`
- job 面形状（web token 或 get_job）：`cmd="mflowy-job"`、`args=["wrap","--tool","hyperparameters_search","--kwargs-json",<单 argv JSON>]`（#158 提交面；`--inherit-from` 仅 inherit 非空时出现）

**负向**：

- remote 缺 `platform_experiment_id` → fail-loud 提示「先调 ensure_platform_experiment」
- `MFLOWY_PLATFORM_JOB_PRESET` 未设 / 名不命中 → fail-loud 附可用 preset 名清单
- `resume_study_from` 给定而 `inherit_platform_job_id` 缺 → 提交侧静态门 fail-loud 提示两参
- `inherit_platform_job_id` 指向不属于 E 的 job / outputs 无 `{id}.zip` → fail-loud
- `--kwargs-json` 载荷 >128KiB → provider 预检 fail-loud 提示拆分
- local 模式带 platform_experiment_id/inherit → 忽略且恒 `finished`+`dag_result`（模式专属参数原则，先例 headers）

## S4 在途观察：`get_platform_job_logs`（🟢 实现后即测；原 🔴 blockedBy #46 已解除）

- J1 轮询：返回 `{job_id, status, terminal, tail_lines, logs}`；未终态 `terminal=false` 继续；`succeeded` → `terminal=true` 停轮
- `tail_lines` 边界：0 / 负 / 10001 → 本地 fail-loud（不发出 HTTP；上游 `<=0→500` 是其容错非我方语义）

## S5 拉取与本地查询（🟢 实现后即测；download-url 属 /experiments 下 files 面——CLI scope 放行依据同 S2，未逐路实测，复测 403 则记上游漂移票）

- `download_platform_job_artifacts(job_id=J1, platform_experiment_id=E, target_dir=<已存在>)` → 解压落位 `target_dir/{J1}/`（zip 根 = workspace 根）；返回 `{job_id, platform_experiment_id, local_task_dir, file_count, mlflow_db:<path>}`；zip 本体即弃（target_dir 无 .zip 残留）
- zip 内容断言（hpo 形态）：`mlflow.db` + `.mlruns/` 树 + run 工件树内 `study.db`（#244 直驻——工件根即居所，dot-dir 活写已退役）
- 重下载 → 原子替换（内容最新、无旧文件残留、幂等）
- `get_run(tracking_uri="sqlite:///<target_dir>/{J1}/mlflow.db")` → 查到 J1 模型步 run，**取 run_id 供 S6**；返回工件路径已从 `file:///user-data/workspace/...` 改写为 `<target_dir>/{J1}/...` 本地路径（db 所在目录推导、单参式；不匹配前缀原样透传）
- `get_experiment`/`get_run` 不传 tracking_uri → 缺省追踪库（任务目录下的 `mlflow.db`，未绑定 task_dir 时为脚本 cwd 的临时目录——#268 起不再是机器级 `~/.mflowy/mlflow.db`；首次查询即建库，Default 实验在）

**负向**：target_dir 不存在 → fail-loud（相对 target_dir 按执行 cwd 解析——#243 收敛，单测锚 `test_route_anchors.py`）。

## S6 续跑链：继承 × resume × 跨 Job 寻址（🟢 实现后即测；原 🔴 blockedBy #46 已解除）

三个 job 依次落在**同一平台实验 E**（同实验宿主多 Job）：

- **J2 = hpo 续跑**：`inherit_platform_job_id=J1` + `resume_study_from=<S5 取得的 run_id>` → `succeeded`；断言：
  - J2 zip 内 study 库 trial 计数 = J1 累计 + J2 新增（本地 sqlite 读 J1 模型步 run 工件树内 `study.db`——#244 零拷贝直驻增量）
  - J2 zip 的 mlflow.db 含 J1 runs（继承解包滚雪球）
- **J3 = modeling 训练**（#161 载荷）：`inherit_platform_job_id=J2` → `succeeded`；zip 追加 `X_test/y_test/y_pred.parquet` + 评估图 + `.mlruns/models/m-<uuid>/`（logged model 本体，#155 双形态）
- **J4 = explanation**：`model=<J3 模型步 run_id>` + `inherit_platform_job_id=J3` + `platform_experiment_id=E` → `succeeded`——**跨 Job 寻址**硬前提实证（前序 run 只在该实验继承链的 mlflow.db 里可寻址）

**负向**：inherit 指向无 zip 的 job → fail-loud（S3 已覆盖）；「坏 zip fail-loud 带同实验候选 zip 清单」E2E 不可编排（outputs 由平台管理），归 jobwrap 单测覆盖。

## S7 观察面收口（🟢 实现后即测；纯本地 mlflow 面，素材依赖 S6 产物）

- download J3 → `get_experiment(tracking_uri=J3 db)` → 实验内 runs 数 = 继承链累计（J1+J2+J3）
- J4 的 explanation run 工件（run 形态）与 J3 logged model（models/ 形态）路径**双形态均改写**为本地路径
- 改写常量命中判定：不匹配 `/user-data/workspace` 前缀的 URI 原样透传（负向以 Default 实验路径探针）

## S8 横切负向（🟢 实现后即测）

- 平台不可达：`MFLOWY_BASE_URL` 指向死端口 → `PlatformApiError`，message 含 base_url 与 NodePort 可达性提示
- 遥测门（被动断言）：`MFLOWY_TELEMETRY=off` 常设、驱动 stdout 零遥测噪声（elicitation 同意门机制已随 MCP SDK 退役 #243；off 纪律由遥测单测族钉）
- 401 强刷单次重放 / 坏 zip 候选清单 / 128KiB 上限边界：单测覆盖项，E2E 不重复编排

## 汇总：PR 切片 → 必过阶段（建议，实际切片由实现侧定）

| 实现切片 | 必过 | 上游 |
| --- | --- | --- |
| ① 镜像与依赖基座（Dockerfile 合入 + Makefile 镜像 tag 版本钉（`training-job:$(WHL_VERSION)`）+ httpx2/pydantic 进 model 默认依赖） | S0 S1 | 无 |
| ② platform_client + 错误族（单测为主） | S0 S1 S8 | 无 |
| ③ ensure_platform_experiment（app 两站注册，#243 mcp→app） | S2 | 无（复测 upload-url scope） |
| ④ RemoteJobProvider + `mflowy-job wrap` + JobOutcome 协议/compute 参数面 | S3 S4 S5 | 无（#46 已解除） |
| ⑤ download 工具 + 观察面单参改造 | S5 S7 | 无 |
| ⑥ resume_study_from 机制 + 系列收尾 | 全链 S1–S8 | 无（#46 已解除） |

**已知陷阱（切片④实测追加）**：geesefs 外部 PUT 后挂载视图目录列示有可见性竞态——ensure 上传后**立即**提交的 Job 可能读到 `FileNotExisted`（对象在 S3 在场、同实验绑定无误）。驱动面 15s 沉淀 + FileNotExisted 单次重提；上游若可修（挂载列示失效面）另记漂移票。

**通过判据**：所涉阶段断言全绿。每轮留档（附 PR 描述）：分支 sha、镜像 tar 路径、experiment id、全部 job id、每 job 日志尾、zip 清单（`unzip -l`）、驱动脚本输出。

## 附录：#161 基座载荷（已实证）

- 基座载荷（`payload.json` / `task.sh`，#161 留档形态）已随 curl 版驱动退役；现行镜像冒烟载荷是 `e2e_remote` 链内的 `image_smoke.sh`（全部工具 `-h` >> `./result.txt`，末尾把工作区打包到 outputs），单源住该测试模块。
- hyperparameters_search / explanation 载荷按各工具 schema 构造（`mflowy <tool> -h` 即文档），对应实现切片（④+）落地后回填此处（链接其仓内资产，不内嵌第二份）。
