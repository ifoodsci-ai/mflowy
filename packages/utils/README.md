# mflowy-utils — 共享工具层

MFlowy 全家共享的底层工具，无业务语义：

| 职责 | 模块 | 说明 |
|------|------|------|
| 实验追踪封装 | `mlflow.py` | tracking URI / experiment 显式传递（隔离 mlflow 进程级全局）、tag 与 figure/table 落盘 helper；默认追踪库是任务目录（未绑定时为工作目录）下的 `mlflow.db` |
| 模板 | `jinja.py` | 沙箱化 Jinja2 环境（SandboxedEnvironment + StrictUndefined），YAML 模板渲染 |
| 观测基础设施 | `logging.py` `capture.py` | stderr 日志分级、stdout 按任务捕获（通道边界的实现侧） |
| 脚本安全 | `python_script_security_scan.py` | `load.python` / `clean.python` 的 AST 安全门（禁 os/sys/subprocess 等危险调用） |
| 原子写与跨进程文件锁 | `file.py` | `write_atomic` 引擎（唯一 tmp 名 + rename、失败清理、`mode` 权限）及其字节 / 文本门面——tmp+rename 的唯一实现，要原子地整体替换一个文件就用它（追加写、mlflow 工件树直写、流式下载、zip 打包、sqlite 重建、目录换位这类分段落盘不在此列）；`lock_path`（锁文件路径显式给定：等待上限 `wait`、租约 `lease`、续期回柄）与建在它上面的 `lock_file`（锁文件 `<目标>.lock`）——凭据锁、会话提交锁共用；`sha256_of` / `fingerprint_tags` |
| 任务目录与两个空间 | `path.py` | task_dir 的 ContextVar 锚定（每请求 / 每 asyncio task 隔离）与路由；`mflowy_home()`（mflowy 自己的空间 `~/.mflowy`）与 `mflowy_workspace()`（当前工作目录，业务工作空间未绑定任务目录时的落点）两个单源——业务输出路径的落点由 `task_anchor()` 汇总，未绑定时是工作目录；锚下工件目录（会话根 / `mlflow.db` / `.mlruns` / `catboost_info` / `lightning_logs`）一律经 `task_artifact_dir(name)` 派生——缺省落 cwd 的第三方产物也收编到任务锚（#294） |
| 用户设置 | `settings.py` | `~/.mflowy/settings.json` 键值读写：零缓存现读；文件缺失 = 未配置，在盘但不可用抛 `CorruptSettingsError`；写入在跨进程文件锁内，落盘 0600 |
| 平台登录 | `auth.py` | OAuth 2.1 PKCE 客户端与 token 库（`~/.mflowy/credentials.json`，0600），刷新 / 落盘持文件锁 |
| 绘图 | `plot.py` | matplotlib 主题与字体组全局设置（`apply_font_group`）、`save_figure`（属 `[plot]` extra） |
| 通用 | `wraps.py` | `synchronized` / `synchronized_once` 线程锁装饰器；`filesynchronized` 跨进程文件锁装饰器 |
| 常量 | `constants.py` | `RANDOM_STATE`、`REMOTE_TASK_DIR`、`REMOTE_UPLOADS_DIR` |

主文档与导航见[仓库根 README](../../README.md)。
