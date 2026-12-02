"""清洗会话版本工件写入契约（#277）。

- 版本号在会话提交锁内、自盘上决策日志分配：并行分支各分各的 n，工件不互相覆盖（此前在 apply_ctx body 里
  锁外分配——两个分支同时 apply 分到同一个 n，后写者覆盖先写者的工件而各自的日志都记 v{n}）
- 版本工件（含开局 v0）走 ``write_atomic``——红线 3：要原子地整体替换一个文件就用它
- 保留率门先于落盘：门拒时盘上不留日志里没有的版本工件
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mflowy.data import session as cs
from mflowy.data.session import CleaningSession
from mflowy.utils.file import sha256_of

CARD = {"target": "target", "id_columns": ["sid"], "unit_hints": {"pct": "%"}}


@pytest.fixture
def sessions_root(tmp_path, monkeypatch):
    from mflowy.utils.path import pin_task_dir, reset_task_dir

    token = pin_task_dir(str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/tracking.db")
    yield tmp_path / "clean_sessions"
    reset_task_dir(token)


@pytest.fixture
def dirty_csv(tmp_path) -> str:
    n = 80
    rng = np.random.default_rng(5)
    pct = rng.uniform(0, 100, n)
    df = pd.DataFrame(
        {
            "sid": [f"s{i:03d}" for i in range(n)],
            "x1": rng.normal(size=n),
            "hole": np.where(rng.random(n) < 0.3, np.nan, rng.normal(size=n)),
            "pct": [f"{v:.1f}%" for v in pct],
            "target": 0.05 * pct + rng.normal(scale=0.1, size=n),
        }
    )
    path = tmp_path / "dirty.csv"
    pd.concat([df, df.head(6)]).to_csv(path, index=False)
    return str(path)


def _session_dir(observation_json) -> Path:
    return Path(observation_json).parent


def _log(observation_json) -> list[dict]:
    lines = (_session_dir(observation_json) / "decision.log").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_parallel_branches_never_share_a_version_number(sessions_root, dirty_csv, monkeypatch):
    """分支 A 的 apply body 跑到一半时分支 B 完整提交了 v1：A 随后须分到 v2——两个工件并存、
    各自日志记录的 sha 与盘上文件相符（撞号时后写者覆盖先写者，B 的 sha 就对不上了）。"""
    observation_json, _ = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    original_guard = cs._guard
    fired: list[int] = []

    def interleaved(df, out, card):
        if not fired:  # 只在 A 的首次经过时插入 B（B 自己的 apply 也经本守卫——一次性闸）
            fired.append(1)
            # A 的 body 已跑完转移、尚未分配版本号——此刻 B 整段提交（真实 apply，提交锁内 commit v1）
            CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="分支 B 先提交")
        return original_guard(df, out, card)

    monkeypatch.setattr(cs, "_guard", interleaved)
    r = CleaningSession().apply(observation_json, "fill_median", {"cols": ["hole"]}, reason="分支 A 后提交")

    records = [rec for rec in _log(observation_json) if "v" in rec]
    assert [rec["v"] for rec in records] == [1, 2], "并行分支分到了同一个版本号（撞号）"
    assert r.biz["v"] == 2
    for rec in records:
        artifact = _session_dir(observation_json) / rec["file"]
        assert artifact.is_file() and sha256_of(artifact) == rec["artifact_sha256"], (
            f"v{rec['v']} 工件与日志脱节（被覆盖）"
        )
    # 两个工件内容确不相同（B = 去重后的原值；A = 中位数填充）
    v1, v2 = (pd.read_parquet(_session_dir(observation_json) / f"v{i}.parquet") for i in (1, 2))
    assert bool(v1["hole"].isna().any()) and not bool(v2["hole"].isna().any())


def test_retention_gate_rejection_leaves_no_artifact(sessions_root, dirty_csv):
    """行保留率下限拒绝的动作：盘上不留版本工件（此前先写盘后过门——留下日志里没有的 v{n}.parquet）。"""
    card = {**CARD, "min_row_retention": 0.9}
    observation_json, _ = CleaningSession().load_or_start(file_path=dirty_csv, prior=card)

    with pytest.raises(ValueError, match="行保留率"):
        CleaningSession().apply(observation_json, "drop_missing_rows", {}, reason="过激动作")

    versions_on_disk = sorted(p.name for p in _session_dir(observation_json).glob("v*.parquet"))
    assert versions_on_disk == ["v0.parquet"], f"门拒后留下了孤儿版本工件：{versions_on_disk}"
    assert [rec.get("v") for rec in _log(observation_json)] == [None]  # 只有失败条目（吃步），无版本记录


def test_version_artifacts_go_through_the_atomic_write_engine(sessions_root, dirty_csv, monkeypatch):
    """v0 与 v{n}.parquet 都经原子写引擎（红线 3）——spy 记两个入口的调用路径；盘上无 tmp 残片。"""
    written: list[Path] = []
    real_atomic, real_bytes = cs.write_atomic, cs.write_bytes_atomic

    def spy_atomic(path, write, **kw):
        written.append(Path(path))
        return real_atomic(path, write, **kw)

    def spy_bytes(path, data, **kw):
        written.append(Path(path))
        return real_bytes(path, data, **kw)

    monkeypatch.setattr(cs, "write_atomic", spy_atomic)
    monkeypatch.setattr(cs, "write_bytes_atomic", spy_bytes)
    observation_json, _ = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")

    session_dir = _session_dir(observation_json)
    assert written == [session_dir / "v0.parquet", session_dir / "v1.parquet"]
    assert (session_dir / "v1.parquet").is_file()
    assert not [p for p in session_dir.iterdir() if p.suffix == ".tmp"], "tmp 残片"


def test_frame_serialization_stays_outside_the_commit_lock(sessions_root, dirty_csv, monkeypatch):
    """锁内只有毫秒级本地 I/O（提交锁契约：慢面在锁外）——整帧 to_parquet 不得发生在持有会话提交锁期间，
    否则大帧会撞 60s 租约、看门狗放锁后并行分支又分到同一个 n（CR #294）。"""
    from contextlib import contextmanager

    from mflowy.driver.session import POMDPSession

    holding: list[int] = []
    real_lock = POMDPSession.commit_lock

    @contextmanager
    def spy_lock(self):
        holding.append(1)
        try:
            with real_lock(self) as renewal:
                yield renewal
        finally:
            holding.pop()

    real_to_parquet = pd.DataFrame.to_parquet

    def spy_to_parquet(self, *args, **kw):
        assert not holding, "整帧序列化发生在提交锁内"
        return real_to_parquet(self, *args, **kw)

    monkeypatch.setattr(POMDPSession, "commit_lock", spy_lock)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", spy_to_parquet)
    observation_json, _ = CleaningSession().load_or_start(file_path=dirty_csv, prior=CARD)
    CleaningSession().apply(observation_json, "drop_duplicate", {}, reason="测试决策")
    assert (_session_dir(observation_json) / "v1.parquet").is_file()
