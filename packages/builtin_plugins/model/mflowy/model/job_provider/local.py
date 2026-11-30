"""LocalJobProvider — 完全体直调（[local] extra 本地建模栈环境）。

编排逻辑原 lib/cmd/args/*.py 全部迁入此处（lib/cmd/ 已消除）。
模板随建模域包居住（mflowy/model/templates/）。每个方法对应 Protocol 中的一个 compute 工具。

入参纪律（#66 收口）：``modeling_steps`` = yaml **明文文本**（工具入参边界不假设共享
文件系统——remote 提交尤然）；task_dir 锚定（M10）从 load 步的数据文件目录解析（yaml 文件锚定的
语义后继）；血缘指纹哈希文本内容（``sha256_text``）。
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from mflowy.driver.builder import Builder
from mflowy.driver.config import in_namespace
from mflowy.driver.serializer import flow_to_yaml
from mflowy.model.model.step_options import prune_model_step, prune_x_transformer_step
from mflowy.utils.file import fingerprint_tags, sha256_text
from mflowy.utils.path import anchor_of_source, resolve_data_ref, set_task_dir, task_dir_pinned

from ..templates import (
    EXPLANATION_TEMPLATE,
    HYPERPARAMETERS_SEARCH_TEMPLATE,
    MODELING_TEMPLATE,
    PREDICT_TEMPLATE,
    parse_steps_fragment,
)
from .protocol import Headers, JobOutcome


def _validate_model_arg(v: str) -> str:
    """``model`` 参数校验：必须是裸 ``run_id``（旧 ``flavor=run_id`` 格式已随 flavor 全栈退役废弃）。"""
    if "=" in v:
        raise ValueError(f"必须是裸 run_id（flavor 前缀已废弃），got: {v!r}")
    if not v.strip():
        raise ValueError(f"run_id 不可为空，got: {v!r}")
    return v


def _steps_fingerprint_tags(steps_text: str) -> dict[str, str]:
    """yaml 明文的血缘指纹（内容哈希——无文件路径可哈希）。"""
    return {"mflowy.modeling_yaml_sha256": sha256_text(steps_text)}


def _anchor_task_dir(steps_text: str) -> None:
    """M10 工件锚定：明文 steps 无自身文件路径——锚到 load 步数据文件的目录。

    #95 裁定 B 降级：仅未钉住时推导（CLI env 钉住后即冗余）；非钉住的既有绑定
    仍可被更精确的 YAML 锚覆写。认 load 族两个正名参数：``file_path``
    （load__file）与 ``source``（csv/excel/parquet/python——B3 前只认 file_path，
    python 加载器结构性无锚）。无 load 步/不可锚时不锚（相对路径数据引用会在
    解析处报「请使用绝对路径」——诚实失败优于猜测锚点）。
    """
    import yaml as _yaml

    try:
        parsed = _yaml.safe_load(steps_text)
    except _yaml.YAMLError:
        return
    if not isinstance(parsed, list):
        return
    for step in parsed:
        if isinstance(step, dict) and step:
            key = next(iter(step))
            if str(key).startswith("load"):
                params = (step[key] or {}).get("params") or {}
                fp = params.get("file_path") or params.get("source")
                if isinstance(fp, str) and (anchor := anchor_of_source(fp)) and not task_dir_pinned():
                    set_task_dir(anchor)
                    return


def _require_steps(steps_text: str) -> str:
    """片段门透传（谓词单源住 templates.parse_steps_fragment，#83）——提交侧 raise fail-loud。"""
    parse_steps_fragment(steps_text)
    return steps_text


def _gate_resume_face(steps_text: str, resume_study_from: str) -> None:
    """``resume_study_from`` 提交侧门（#244，fail-loud 红线 1）：job 级单 study 通道
    ——多 model 步 DAG 用节点参数 ``inherit_study_run_id`` 各自寻址；两通道同传 =
    参数来源冲突（节点锚静默遮蔽 job 锚 = 静默丢弃，拒绝）。"""
    import yaml as _yaml

    parsed = _yaml.safe_load(steps_text)
    model_steps = [
        ((step or {}).get(next(iter(step))) or {}).get("params") or {}
        for step in parsed or []
        if isinstance(step, dict) and in_namespace(str(next(iter(step))), "model")
    ]
    if len(model_steps) > 1:
        raise ValueError(
            "resume_study_from = 单 study 续跑通道（job 级）——多 model 步 DAG "
            "用节点参数 inherit_study_run_id 各自寻址（互不污染，#244）"
        )
    if any(p.get("inherit_study_run_id") is not None for p in model_steps):
        raise ValueError(
            f"参数来源冲突：resume_study_from={resume_study_from!r}（job 级锚）与节点参数 "
            "inherit_study_run_id（模型步锚）不可同传——节点级寻址请只用节点参数"
        )


def _source_face_of_steps(steps_text: str) -> tuple[str, dict]:
    """modeling_steps → (load 源文件路径, x_y 参数面)：回源重构的寻址输入
    （对齐裁定二轮）。load 步取 ``file_path``/``source``；x_y 步取 target/
    id_columns——缺任一 fail-loud（重构面不可猜）。"""
    import yaml as _yaml

    parsed = _yaml.safe_load(steps_text)
    if not isinstance(parsed, list):
        raise ValueError("modeling_steps 须为顶层步骤列表——回源重构面不可解析")
    load_path = None
    xy_params: dict = {}
    for step in parsed:
        if not isinstance(step, dict) or not step:
            continue
        key = next(iter(step))
        params = (step[key] or {}).get("params") or {}
        if str(key).startswith("load") and load_path is None:
            fp = params.get("file_path") or params.get("source")
            if isinstance(fp, str):
                load_path = fp
        if str(key) == "x_y":
            xy_params = {k: v for k, v in params.items() if k in ("target", "id_columns")}
    if not load_path:
        raise ValueError("modeling_steps 无 load 步 file_path——holdout 行面回源重构不可寻址")
    if "target" not in xy_params:
        raise ValueError("modeling_steps 的 x_y 步缺 target——holdout 行面回源重构不可寻址")
    return load_path, xy_params


def _build_modeling_steps(
    modeling_steps: str,
    model: str,
) -> str:
    """复用 modeling 的 modeling_steps，剪枝后序列化为 shap 的 modeling_steps。

    Args:
        modeling_steps: 局部 steps 列表 YAML 明文（与 modeling 工具同一份）
        model: 单一 model 的裸 run_id（flavor/module= 前缀已废弃）；
            prune 工厂经 get_run 解析 module 后走 {module: run_id} 早返回，不查实验 run 列表
    """
    builder = Builder(
        MODELING_TEMPLATE,
        prune_model_step(model=model),  # model = 裸 run_id，工厂期 get_run 一次解析 module
        env={
            "modeling_steps": modeling_steps,
            "multi_model": False,
        },  # shap 复用不追加对比图；模板变量须显式给（StrictUndefined）
        structural_rules=(prune_x_transformer_step,),
    )
    return flow_to_yaml(builder.config.flow)


class LocalJobProvider:
    """完全体直调：编排逻辑 + compute 全部原地执行（[local] extra 本地建模栈环境）。

    remote_transport = False  # 声明面（#218 会话 plan 渲染：本径寻址 + cv.load 引用）

    headers / platform_experiment_id / inherit_platform_job_id 形参满足 Protocol
    契约但本地模式不消费（模式专属参数原则，#156——先例 headers）；结果恒
    ``JobOutcome.finished``（内嵌完整 DAGResult）。
    """

    # ── hyperparameters_search（#62 应用层拆分：search-only 工作负载） ──────

    async def hyperparameters_search(
        self,
        *,
        modeling_steps: str,
        name: str,
        desc: str,
        resume_study_from: str | None = None,
        platform_experiment_id: str | None = None,
        inherit_platform_job_id: str | None = None,
        headers: Headers = None,
    ) -> JobOutcome:
        """搜索-only DAG：model 步带搜索空间 → search 行为（inner CV 选参，不终训不碰 holdout）。

        study 落库（#244 零拷贝单源化，``study_storage_path``/dot-dir 活写退役）：
        缺省 = 直驻该模型步 run 工件根 ``{artifact_root}/study.db``（搜索终 tag
        ``mflowy.study_db`` 记相对路径留痕——工件树即正典居所，零拷贝；失败 run 也有
        活文件兜底）；``resume_study_from=<run_id>`` = 续跑（**单 study 通道**：零拷贝
        优先——前史 run 工件树内直驻增量；恢复树缺件回退 download 落家本 run）。多
        model 步 DAG 续跑走节点参数 ``inherit_study_run_id`` 各自寻址。remote 蕴含
        inherit（前史 run 只在继承链 mlflow.db 里可寻址）。
        """

        def _run():
            from mflowy.model.model.study import (
                locate_study,
                reset_study_live,
                reset_study_seed,
                reset_study_storage,
                set_study_live,
                set_study_seed,
                set_study_storage,
            )

            steps_text = _require_steps(modeling_steps)
            _anchor_task_dir(steps_text)
            if resume_study_from:
                _gate_resume_face(steps_text, resume_study_from)
            token_storage = token_seed = token_live = None
            seed_path: str | None = None
            try:
                if resume_study_from:
                    from mflowy.utils.mlflow import download_run_artifact

                    local, rel = locate_study(resume_study_from)  # 无 study 工件 fail-loud 附清单
                    if local is not None:
                        token_storage = set_study_storage(local)  # 零拷贝：前史 run 工件树内直驻增量
                    else:
                        # 缺件/非本地根回退：下载暂存种子——置位 live（search() 落家本 run
                        # 工件根时搬入，一次搬运即正典居所）
                        seed_path = download_run_artifact(resume_study_from, rel)
                        token_seed = set_study_seed(seed_path)
                        token_live = set_study_live(True)
                else:
                    token_live = set_study_live(True)  # run 作用域直驻（无前史 = 新 study）
                builder = Builder(
                    HYPERPARAMETERS_SEARCH_TEMPLATE,
                    env={"name": name, "description": desc, "modeling_steps": steps_text},
                    structural_rules=(prune_x_transformer_step,),
                )
                return builder.build().run(tags=_steps_fingerprint_tags(steps_text))
            finally:
                if token_storage is not None:
                    reset_study_storage(token_storage)
                if token_seed is not None:
                    if seed_path is not None and Path(seed_path).is_file():
                        raise ValueError(  # 种子未被搬入（consumption = move）——静默丢弃即缺陷
                            "resume_study_from 的下载种子未被消费（无 search 行为 model 步）——"
                            "续跑通道要求 model 步带搜索空间"
                        )
                    reset_study_seed(token_seed)
                if token_live is not None:
                    reset_study_live(token_live)

        return JobOutcome.finished(dag_result=await asyncio.to_thread(_run))

    # ── modeling ─────────────────────────────────────────────────────────

    async def modeling(
        self,
        *,
        modeling_steps: str,
        name: str,
        desc: str,
        experiment_id: str | None = None,
        prune_missing: bool = False,
        multi_model: bool = False,
        platform_experiment_id: str | None = None,
        inherit_platform_job_id: str | None = None,
        headers: Headers = None,
    ) -> JobOutcome:
        def _run():
            from mflowy.model.model.step_options import resume_model_step

            if prune_missing and not experiment_id:
                raise ValueError("prune_missing 必须配合 experiment_id 使用")
            steps_text = _require_steps(modeling_steps)
            _anchor_task_dir(steps_text)

            options: tuple = ()
            if experiment_id:
                option_factory = prune_model_step if prune_missing else resume_model_step
                options = (option_factory(experiment_id),)

            builder = Builder(
                MODELING_TEMPLATE,
                *options,
                env={
                    "name": name,
                    "description": desc,
                    "modeling_steps": steps_text,
                    "multi_model": multi_model,  # 调用方显式开（#289 裁定：机器面不数步数）
                },
                structural_rules=(prune_x_transformer_step,),
            )
            return builder.build().run(tags=_steps_fingerprint_tags(steps_text))

        return JobOutcome.finished(dag_result=await asyncio.to_thread(_run))

    # ── explanation ─────────────────────────────────────────────────

    async def explanation(
        self,
        *,
        modeling_steps: str,
        model: str,
        name: str,
        desc: str,
        lowess_frac: float = 0.3,
        platform_experiment_id: str | None = None,
        inherit_platform_job_id: str | None = None,
        headers: Headers = None,
    ) -> JobOutcome:
        def _run():
            _validate_model_arg(model)
            steps_text = _require_steps(modeling_steps)
            _anchor_task_dir(steps_text)

            modeling_steps_text = _build_modeling_steps(steps_text, model=model)
            # 测试集面回源重构（对齐裁定二轮：X_test 副产物退役）——y_pred 的 indices
            # + modeling_steps 的 load 源/x_y 参数（target/id_columns），经 x_y 单源
            # 重构列面；缺 y_pred 工件 fail-loud 带该 run 工件清单
            import pandas as pd
            from mflowy.model.model._pipeline import holdout_rows_from_source
            from mflowy.utils.mlflow import download_run_artifact, run_artifacts

            arts = run_artifacts(model)
            if "y_pred.parquet" not in arts:
                raise ValueError(
                    f"run {model} 没有 y_pred.parquet 副产物（training 行为的 holdout 留痕），"
                    f"现有工件: {arts or '无'}——SHAP 解释面 = 终评测试集，无法替代"
                )
            y_pred_ev = pd.read_parquet(download_run_artifact(model, "y_pred.parquet"))
            load_path, xy_params = _source_face_of_steps(steps_text)
            x_test, _y = holdout_rows_from_source(
                load_path, y_pred_ev["indices"], target=xy_params["target"], id_columns=xy_params.get("id_columns")
            )
            import tempfile
            from pathlib import Path as _Path

            x_test_path = _Path(tempfile.mkdtemp(prefix="mflowy_x_test_")) / "X_test.parquet"
            x_test.to_parquet(x_test_path, index=False)
            builder = Builder(
                dag_yaml=EXPLANATION_TEMPLATE,
                env={
                    "name": name,
                    "description": desc,
                    "modeling_steps": modeling_steps_text,
                    "x_test_path": x_test_path,
                    "lowess_frac": lowess_frac,
                },
            )
            return builder.build().run(tags=_steps_fingerprint_tags(steps_text))

        return JobOutcome.finished(dag_result=await asyncio.to_thread(_run))

    # ── predict ──────────────────────────────────────────────────────────

    async def predict(
        self,
        *,
        data: str,
        model: str,
        platform_experiment_id: str | None = None,
        inherit_platform_job_id: str | None = None,
        headers: Headers = None,
    ) -> JobOutcome:
        def _run():
            _validate_model_arg(model)
            _, data_path = resolve_data_ref(data)

            run_id = model.strip()
            builder = Builder(
                dag_yaml=PREDICT_TEMPLATE,
                env={
                    "data_path": data_path,
                    "run_id": run_id,
                },
            )
            return builder.build().run(tags=fingerprint_tags("data", data))

        return JobOutcome.finished(dag_result=await asyncio.to_thread(_run))
