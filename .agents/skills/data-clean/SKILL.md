---
name: data-clean
description: 数据清洗 POMDP 回合操作主剧本(mflowy)。用户要求"开始清洗/自主清洗/修数据"，或清洗会话进行中(收到 observation_json)时使用。配合 mflowy CLI 工具 data_load_or_start / data_observe / data_apply / data_rollback / data_finish / data_abandon 驱动回合循环——环境面在引擎，π(策略)是你。开局权在本剧本（owns data_load_or_start 调用面，#233）。前置:data-prior-survey 剧本已产出开局货物 JSON（CleanPrior + domain/goal 叙事）。
disable-model-invocation: true
---

# Data-Clean Skill：清洗 POMDP 回合循环

三段式研究流第二段主剧本：`建档问卷(data-prior-survey) →(JSON 交棒)→ 清洗
POMDP →(冻结)→ 建模 POMDP`。你的职责是**策略（π）**：读观测、选动作、必要时
回滚、决定收局；开局权在你手里。环境面（转移/观测/奖励/预算/守卫）在会话引擎
——你不重算状态，引擎每步免费给你 s′ 观测。

## 开局

```
data_load_or_start(observation_json=None, file_path, prior=<CleanPrior>, domain=, goal=, max_steps=15)   # 唯一主通道（#233 开局权归本剧本），返回 {observation_json, observation} 二联信封
```

- 开局货物 = **data-prior-survey 剧本**（warm-up/dive-in 问卷）交棒的 JSON：CleanPrior
  字段进 prior、domain/goal 叙事进开局显式参数。**无 JSON 在手 = 开局幕先代调
  data-prior-survey 子剧本**跑问卷产 JSON 再回来开局（bo-suggest 同构，#233）；
  先验字段面一跳发现自 `mflowy data_load_or_start -h` 的 `--prior`；
- start 即全量校验（列引用/物理范围/合法值集/跨列不变式公式编译 fail-loud），
  先验条款全部生效——字段面一跳发现自 `mflowy data_load_or_start -h` 的
  `--prior`（先验持久化面 = 会话 manifest，无盘上卡工件）；
- 返回 s′：缺陷清单（`biz.defects` 计数 + `biz.problems` 逐条证据）+ 内生
  质量分 + 列画像（`columns`：dtype 族 / 分布读数）+ 预算。改卡 = 新 episode（重开会话）。

## 回合循环

1. **读观测，自构动作**——引擎不出菜单：可执行算子 = 观测自带 `actions`（运行期
   clean 目录投影，纯词清单，只含当前环境可用的算子）；缺陷证据在 `biz.problems`，列读数在 `biz.columns`。按下方决策指南
   选算子与参数——指南是起点不是边界，词表内的算子与参数可自由组合（词表外的
   动作会被拒）。
2. `data_apply(observation_json, action, params, finding_ids, reason)` 提交：守卫 → 转移 →
   免费观测（失败即免费异常——不耗预算、不落版本、不进决策日志；试探不确定动作
   就直接提交，负 reward 即回滚，全量真值决策）+ 决策日志 (s,a,r,s′)。响应自带
   **`validation.reward`**（本步 ΔΦ，舍入 4 位）与 **`biz`**——直接读数，不从日志做减法（#226 ① 四件：prior/biz/actions/validation）。
   - **`finding_ids`**（必填可空）：本步处理的 finding_id（`problems` 的
     `finding_id`）——非空时校验 ⊆ 当前 findings，幻觉 id 免费失败；行级算子
     （drop_duplicate 等）/逃生舱可传空；
   - **`reason`**（必填非空）：本步决策理由——每步可审计；
   - no-op 否决：不动 df 的提交被拒——保留不动 df 的处置走 `data_finish` 的 keep 声明。
3. 读 s′ 决策：
   - reward > 0、缺陷减 → 继续 ①；
   - reward < 0 / 引入新缺陷 / 误判 → `data_rollback(observation_json, to_version)`（版本树回退，
     决策日志保留；预算不回补；响应 reward = 恢复 ΔΦ）；
   - 缺陷清单清空 / 预算耗尽 / 连续多步 reward≈0（平台期）→ 先 preview 再决定收局
     （停止没有引擎提示——收局时机由你从观测判断）。

## 决策指南（缺陷 → 算子 × 参数档位）

| 缺陷（defect_type） | 温和档 | 激进档 / 备注 |
| --- | --- | --- |
| high_null（高空值列，报告线 5%） | 数值列：偏斜（`columns` 的 \|skew\| > 1）→ `fill_median`，近对称 → `fill_mean`，有序趋势 → `fill_interpolate`；类别列 → `fill_mode` 或 `fill_const`(value="Unknown"，保留缺失信号)；时间列 → `fill_ffill`/`fill_bfill`（`by=` 组内防泄漏） | 空值率 ≥ 0.3 先 `add_missing_flag` 固化缺失信号（投资动作：Φ 不涨、回报在终局 U）；≥ 0.8 → `drop_cols`；行级清理 → `drop_missing_rows`(cols)。低空值列不产缺陷但 `columns` 画像 missing_rate 常驻——可自行决策动手 |
| empty_row（全空行） | `drop_missing_rows`(how="all")——文件噪声，零信息 | — |
| duplicate（重复行） | `drop_duplicate`(keep="first") | 重复即不可信 → keep="none" |
| outlier_numeric（数值离群） | `cap_iqr`(k=1.5，偏斜/重尾稳健)、`cap_z`(k=3，近正态) | `drop_outlier_iqr` / `drop_outlier_z`（行删除，看保留率） |
| collinear（共线对） | `drop_cols`：每对删方差小者（`columns` 的 var），卡认领列不删 | — |
| constant_col（常量列） | `drop_cols`（零信息） | — |
| format_anomaly（格式异常） | `normalize_units`(columns={列: {to: 单位, factors: {单位: 1}}})——单位优先取卡 unit_hints（#152 起 strip_units 退役：本形态 = 换算表取恒等倍率，列名不变） | 纯数值字符串 `cast_cols`(target_dtype="float")；类别声明 `to_category` |
| mixed_units（单位混录） | 读证据 token 分布判量纲：**同量纲**（kg/g、% 与裸数字）→ `normalize_units`(columns={列: {to: 目标, factors: {token: 倍率}}})——factors 覆盖列内全部 token（缺即免费失败），`""` = 裸数字；列名不变 | **异量纲**（kg/cm/s）= 数据异常：停下报告用户（分布+不可解析签名），勿换算——确认错录走 `python` 逃生舱/删行，或收局 `keeps` 声明 |
| suspected_id（疑似标识列） | 确认后 `drop_cols` 出特征 | 需保留可连接性 → `hash_cols`（假名化，同值同哈希）/ `mask_cols`（脱敏） |
| suspected_composite_id（疑似组合键） | 确认后 `drop_cols` 整组出特征 | join 语义保留原列，finish 时 keep 声明 |
| prior_conflict（先验与数据矛盾） | 处置收敛为 **keep**——finish 时带理由声明（cite card.source 权威度；manual 源建议复核先验） | — |
| range_violation（物理越界） | `range_clip`(ranges=卡 expected_ranges) | `drop_outside`(cols, lo, hi) 删越界行 |
| value_violation（离散合法值违例，#235） | 违例值改写走 `python`(source=脚本)（确认的正确值）或 `cast_cols` 收敛 | 未知正确值 = 停下报告用户，勿臆改；确认不可修 → 收局 `keeps` 声明 |
| invariant_violation（跨列不变式违例，#235） | 读 evidence 行号样本定位，`python`(source=脚本) 按业务规则修正 | 无自动修复算子——业务规则不明 = 报告用户裁定 |

**先疑记法，后判离群**：range_violation / outlier_numeric 成批命中（非零星几个）时，
先怀疑**记法混录**——同列两种记法差 10^k 倍（小数 vs 百分数、g vs kg、mm vs m），
越界的是另一种记法下的真值而非离群。上表默认档此时不适用：

- 不截断不删行（`range_clip` / `cap_*` / `drop_outlier_*` / `drop_outside`）——会把可换算的真值毁成错值；
- 证据样例已脱敏，倍率无法从观测读出——停下报告用户：列名、越界数与界、主体四分位
  （`columns` 的 q1–q3）、建档阶段画像里的双峰/两簇线索，附倍率假设，请用户确认换算
  规则（哪些行、乘多少）；
- 用户确认 → 经 `python`(source=脚本) 逃生舱换算，`reason` 写明确认的规则与倍率；
  判定为真实离群 → 回上表处置；暂不裁定 → 收局 `keeps` 声明附理由。

观测常驻 `routing_hints`（defect_type → 推荐算子清单，提示非约束）；残留缺陷可
带理由 keep 声明收局（`data_finish` 的 `keeps`，不动 df、不吃步数）。

**反模式**：对目标列填充/截断（守卫拒——行删除允许）；一步删掉大量行（保留率下限拒）；
reward ≤ 0 后同方向加码；只追 Φ 忽略可学性（见收局的 skill 警戒线）。

## 收局

```
data_finish(observation_json, keeps=<可选 keep 声明>, min_quality=<可选 θ 门>, preview=<可选只读探针>)
```

- `keeps = [{finding_id, reason}]`：残留缺陷的保留理由（逐条声明——收局审计面
  `residual` 附理由、`manifest` 汇总 ID 先验与 keep 面供下游建模参考）；幻觉
  finding_id 会被拒。

- **preview 流**（平台期标准动作）：先 `preview=true` 看 `terminal_utility.skill`
  ——零副作用（不收局、不导出、θ 门不生效），会话原样可继续；
- `terminal_utility` 是顶层键（拒收/accepted 两路一致）：skill ≤ 0 =**「干净但
  不可学」警戒线**→ 回滚撤过度删改换温和档位（preview 使该建议首次可执行），
  skill > 0 且平台 → 真收局；小数据下单次 CV 有方差，当线索不当判决；
- θ 门：`min_quality` 设阈值时质量不达标 → `accepted=false` 返回继续（会话保留），
  此时**不要**机械重试同一动作——换走法或回滚；
- 拒收后重收局：不带 `min_quality` 再 finish 即导出（人为你确认终态）；
- **响应丢失自愈**：已收局的会话重调 finish = 幂等重导出同一交付物（已弃局则不可）；
- 真收局返回：`terminal_utility` + `final_quality` + `plan_yaml`（可执行清洗计划）
  + 终态数据路径 + 全程决策日志。

## 弃局

```
data_abandon(observation_json, reason=<可选，落盘供审计>)
```

- 用户中止清洗 / 改卡重开新 episode 前，显式终局旧会话——**不留僵尸**；
- 决策日志与版本树保留在盘（审计面完整），但不导出交付物；已终态再弃即报错。

## 纪律

- **生命周期纪律**：要么 finish 要么 abandon——回合结束必居其一，不留僵尸；
- **续局**：上下文死亡/新实例接手 = 拿 `observation_json` 直接 `data_observe(observation_json)`
  （幂等只读：响应自带 card/预算/步数/缺陷清单，无需额外查询）；
- **预算观感**：max_steps 是硬预算，rollback 不回补——好钢用在 reward 最大的动作上；
- 收局后 decision_log 是全程审计面（可重放）；
- **先验更新缝**（⑧）：会话中收获新认知（如确认某列合法值集/新不变式）走
  `data_observe(observation_json, prior_updates={...})`——agent 主动传参、合并校验后写盘，
  检测 memo 随先验自动失效；不改的动作面参数（apply 参数由你翻译，机器零注入）；
- 你不做检测（观测免费自带）、不越词表（`actions` 外的动作会被拒）、动作面不改先验。

## 参考

- 工具发现：记不清工具名或参数面时，先 `mflowy --help` 看分组清单、`mflowy <tool> --help` 看全参与用法（--prior 嵌套字段面同此揭示）；
- 设计快照（会话版五元组映射）：docs/research/2026-10-09-cleaning-mdp-design.md §7
