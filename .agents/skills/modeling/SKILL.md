---
name: modeling
description: 建模训练 POMDP 回合操作主剧本(mflowy)。用户要求"建模/训练模型"（清洗已 finish），或建模会话进行中(收到 observation_json)时使用。配合 mflowy CLI 工具 modeling_load_or_start / modeling_observe / modeling_apply(action) / modeling_rollback / modeling_report_findings / modeling_finish / modeling_abandon 驱动回合循环——动作空间 = 九动作面（配置编辑 + 计算动作 + 判读落诊），环境面在引擎，π(策略)是你。开局权在本剧本（owns modeling_load_or_start 调用面，#233）。判读归你：统计证据随 run_hpo/final_train_test 收尾步产出（响应与 observe 的 statistics 面；#226 ⑥ 规则判读退役），经 report_findings 落账。会话恒单目标任务——多目标在会话外三层循环（多目标→多模型→单目标任务会话，每目标各开一会话）。前置:model-prior-survey 剧本已产出开局入参 JSON（cv_card = cv.split 配置 yaml 明文 + 显式协议参数，含 model-research-review 结构化候选）。
disable-model-invocation: true
---

# Modeling Skill：建模 POMDP 回合循环（search-only 回路 + 先搜后店）

三段式研究流第三段主剧本。你的职责是**策略（π）**：读账本 board（u_inner 分数面 +
findings 诊断面）、决定光标指向哪个候选、怎么参数化、何时搜索/终训/收局；开局权在
你手里。环境面（增量 study/预算/no-peeking 守卫/决策日志）在会话引擎。
**holdout 全程只在 final_train_test 被读（每 combo 恰一次，读完即冻结）**——回路内
你看到的永远只是 inner/OOF 证据。

## 开局

```
modeling_load_or_start(observation_json=None, file_path, cv_card=<cv.split 配置 yaml 明文>,
                        target=, task=, metric=, candidates=, max_steps=, id_columns=)   # 唯一主通道（#233 开局权归本剧本）：显式参数 > card 背景；返回 {observation_json, observation} 二联信封
```

- 协议 = **model-prior-survey 剧本**（含 model-research-review 结构化候选）交棒的
  开局入参 JSON——**无 JSON 在手 = 开局幕先代调 model-prior-survey 子剧本**跑问卷
  产 JSON 再回来开局（bo-suggest 同构，#233）；candidates 字段面一跳发现自
  `mflowy modeling_load_or_start -h` 的 `--candidates`（baseline 由你自定——透传标记，
  机器不指派不校验；hints 是缺省
  pins/narrowing，你回合内可覆盖——卡是先验不是边界）；start 即 D 物化冻结 + 单一
  预算起算（协议持久化面 = 会话 manifest，无盘上卡工件）；换协议 =
  新 episode（弃局重开）。

## 回合：九动作面（`modeling_apply(observation_json, action, params)`）

配置编辑（零步费零奖励，只改光标，生效于下一次 run_hpo；**单表 H**：同一参数
唯一槽位——pin 覆盖空间或反向都是显式 last-write-wins，决策日志记前后值）：
`select_model{method}` 定候选（注入该候选 hints/seed 缺省）→
`set_hp{param: 值}` pin 常量 / `set_hp_space{param: [lo,hi]|[v1,v2,…]}` 收窄动态维 /
`set_seed{seed}`（换 seed = 换目标 = study 重开）→ `select_FE{node}` 换 FE 档
（对当前候选结构非冗余的槽才合法）。

计算动作（吃步；**失败同样吃步**——#225 起失败尝试占预算，拿不准先读观测）；
预算 = 实验数。计算动作委派 JobProvider（#218，受理随 `switch_job_provider`）：
remote 模式须带 `platform_experiment_id`（先 `ensure_platform_experiment` 同步源
数据文件拿到 id）；remote 分支阻塞至终态（提交→拉日志→拉产物→收账一体），
账本与 local 同形：
1. `run_hpo{n_trials, platform_experiment_id?}`——**search-only**：sqlite study 增量续跑（空间收窄/pin/加深
   继续，seed/scoring 变重开）；需编码的候选（design_hint `cat_support=encode`，见 `get_node_info`
   的 extra）遇类别列须先 `select_FE` 设类别槽——类别槽为空即被拒并报该先验与修法，机器不代装配；
   每 trial inner CV → u_inner/std；结束在 θ* 上出 OOF
   预测工件（带 indices 列 + 源数据指纹）；响应 `validation.reward` = **Δu_inner**
   （相对该键上次最优；#226 ① 四件观测）+ **机器统计收尾步**：证据摘要随响应
   biz.statistics 浮出、图集落 oof run 工件树（判读素材免二次调用）。链外历史 fail-loud：provider 化之前
   的存量会话不可续跑（换 FE/seed 出新键，或弃局重开）；全 pin 退化形全域可用
   （引擎以单点空间渲染保持 search 行为，不碰 holdout）。
2. `final_train_test{platform_experiment_id?}`——**先搜后店**：终训走 modeling 工具（JobProvider DAG）——
   交付的恒是**搜索时刻证据配置**（快照 ∪ θ*，搜后改 pin 不生效）→ 终训/终评/
   X_test·y_test·y_pred 副产物/plan 一体（交付的 plan_yaml 就是那次终训本身）→ holdout
   终评恰一次 → **combo 冻结**（同键不可再搜索）；reward = 0（终局效用 u 只进 verdict 面）。

**读观测，自构动作**——引擎不出菜单：`modeling_observe(observation_json)` 回决策面——`findings`
（**只投影本 combo 键**，你落诊的判读——单源，机器规则判读已退役）、`combo_key`、
`models` 账本摘要（θ*/u_inner/冻结旗）、`has_cat`、`face`（各候选方法超参面——只含当前
环境可用的候选：不可用的方法不进观测面，`select_model` 点名它即被拒并报原生原因）。

**判读回路**（#226 ⑥——统计证据 → 你的推理 → 落账 → 决策）：

```
run_hpo 收账（board/observe——纯查询）
  → 统计证据已在手（run_hpo/final_train_test 响应 biz.statistics；续局重读走 observe 的 statistics 面）
  → 你推理（读证据表/图，判 overfit/underfit/fold-std/误差集中/切片塌陷…）
  → modeling_report_findings(observation_json, key, findings)：结构化落账（o_biz，observe 可见）
  → 据此决策下一步动作
```

决策指南（起点不是边界）：
- **推进序**：参照候选先跑（定参照系——baseline 是你在 candidates 里自标的透传标记，
  机器不指派不校验：标了就先跑它，没标就自选一个最稳的候选当参照）→ 未跑候选
  `select_model` + `run_hpo`
  首搜（n_trials=10）→ 已搜 combo `final_train_test` 交付（holdout 恰一次）；
- **证据 → 动作**（你的判读，机器只出证据）：折间不稳（fold_std 证据大）→
  `run_hpo` 加深（n_trials ≈ max(8, 3×上次)）；train/val gap 大（过拟合证据）→
  正则参数 `set_hp_space` 收窄上半区；两者同低（欠拟合）→ `select_FE` 换档加信号 +
  正则放宽；误差集中/切片塌陷（证据表分组读数）→ 换编码/缩放重跑或提少数类权重；
- **收局**：预算将尽 / board 平台期 / 交付面已足 → 走收局剧本（停止没有引擎提示）。

**预算即决策**：只有计算动作吃步——配置编辑自由试错；好钢（run_hpo 深度）用在 board
最有希望的方向。**自由参数化**：词表内动作与参数自由组合（词表外动作/未知参数会被拒）。

## 控制面

- `modeling_rollback(observation_json)`：回退**光标**到上一快照（预算不回补；账本与盘上 study
  永不回退——append-only 审计面）；
- `modeling_report_findings(observation_json, key, findings)`：你的判读落账（九动作面词表内——
  `modeling_apply(observation_json, "report_findings", …)` 的薄别名；kind ⊆ 词表、severity ∈
  [0,1]、evidence 为键值对象（字符串即拒）；决策日志审计）——**单源**：机器只出统计证据
  （动作收尾步），判断归你（#226 ⑥）；
- **收局剧本固定序**（素材两工具 → 撰写 → 收编 → 交付）：
  1. `draw_taylor_diagram(observation_json, run_ids)`：多终训 run 副产物画泰勒图（误差结构
     对比——终局排名的证据面；各模型 y_test 不一致会拒绝出图）；
  2. `modeling_report_skeleton(observation_json)`：报告素材样板——表格数字从账本渲染
     （u_inner/θ*/u/rank 抄文件非默写）+ 图片清单（OOF 图集/终训副产物/泰勒图路径）
     + 叙事槽（「为什么是这个模型」）——宿主多模态读图后撰写终局报告；
  3. `modeling_finish(observation_json, pdf=...)`：**单动作收局**——引擎收编你的报告文件进
     deliverables（原子落盘；不编译不验内容——数字权威面是 verdict/board，报告是给
     人看的）+ verdict（u/findings/rank_consistency）；**pdf 必须在报告就绪后
     调用**（文件缺失 fail-loud）；重入 = 幂等重导出（交付报告不可变更——重写须弃局
     重开）；
  4. **交付幕**（收编后、对话内完成——消费方 = 对话内的你与人；交付地址是当次裁量，
     不是引擎事实）：
     - **问址**：问用户交付地址（目录或路径，每人每局不同；用户不需要交付即止步）；
     - **整理交付物**：把报告 pdf（modeling_finish 收编进 deliverables 的产物）与
       泰勒图（taylor_diagram.png）等会话工件复制/整理到该地址——路径以
       modeling_finish / draw_taylor_diagram 响应与 deliverables 清单为准；交付物
       已逃逸会话目录，会话本体仍是可按龄清理的工作态（sessions_gc 语义不动）；
     - **现写交付清单**：在该地址落一页清单（交付物逐件绝对路径 + verdict 摘要：
       终训 run_id / findings / rank / 各模型 u）——素材 = modeling_finish 响应里的
       verdict，**现写**而非依赖额外落盘机制；下游（含 #78 回流交棒）按清单顺藤
       摸瓜寻址。
- `modeling_abandon(observation_json, reason=...)`：用户中止/改协议重开前显式终局（不留僵尸）。

## 纪律

- **no-peeking**：回路内不碰 holdout；board 只存 u_inner；不以"想象中的 test 分数"
  做任何决策；final_train_test 读完即冻结——不可用 test 反复挑参；
- findings 是回流的载体：误差集中列 → 建议用户回清洗域修列（建议式，不自动改）；
- rank_consistency 是 SH 的诚信账——每次结算看一眼，inner 序不可信时调策略；
- 应用（predict/explanation——见 model-predict / model-explain 技能）不在本
  POMDP——loader 引用（绝对路径直传）是 finish 交付物，下游工具按它寻址。

## 参考

- 工具发现：记不清工具名或参数面时，先 `mflowy --help` 看分组清单、`mflowy <tool> --help` 看全参与用法（--cv-card/--candidates 嵌套字段面同此揭示）；
- 设计依据：Jamieson & Talwalkar 2016（SH）——Δu_inner 奖励即 diminishing-return 信号
- 快照（取代前的回路设计）：docs/research/2026-10-09-modeling-mdp-design.md
