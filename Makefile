.PHONY: install build build-whl test test-cov typecheck lint fmt precommit clean help e2e e2e-smoke e2e-mock bo-bench e2e-remote e2e-remote-tools ui

# 默认目标
help:
	@echo "MFlowy Makefile"
	@echo ""
	@echo "镜像: $(IMAGE)"
	@echo ""
	@echo "可用命令:"
	@echo "  make install          安装全部依赖"
	@echo "  make build            构建 Docker 镜像（全部依赖，自动先建 wheel）"
	@echo "  make build-whl        构建 wheel 至 dist/（uvx 分发与镜像构建产物）"
	@echo "  make test             运行测试（含 e2e_mock，不含 e2e 真跑）"
	@echo "  make test-cov         运行测试并产出覆盖率（term 日志 + coverage.xml，CI 消费）"
	@echo "  make typecheck        运行 pyright 类型检查（basic 档，门范围 packages+tests）"
	@echo "  make lint             运行 ruff 检查"
	@echo "  make fmt              运行 ruff 格式化"
	@echo "  make precommit        安装 pre-commit 钩子（commit 时自动 lint + UT）"
	@echo "  make clean            清理临时文件"
	@echo "  make e2e              发布前人肉门 = e2e-smoke + e2e-mock + e2e 真跑（真 mflowy 子进程；不进 CI）"
	@echo "  make e2e-smoke        纯 CLI 冒烟：对全部工具直调 -h/--help，只看退出码"
	@echo "  make e2e-mock         pytest -m e2e_mock（进程内 CLI 工具 mock 验证；make test 已含）"
	@echo "  make bo-bench         BO 推荐质量合成基准门（6 族×场景×臂×25 种子，G1–G5——#193/#231，人肉门）"
	@echo "  make e2e-remote       S0/S1 平台契约回归（remote 系列 PR 门禁，需本地 k3s dev 集群）"
	@echo "  make e2e-remote-tools  平台绑定 4 工具的 e2e 真跑（app 包 remote 模块；需已登录 + k3s 集群 + MFLOWY_PLATFORM_JOB_PRESET）"
	@echo "  make ui [P=]          启动 MLflow UI 查看实验记录"
	@echo ""
	@echo "镜像覆盖（可选，tag 缺省 = 版本钉 training-job:\$$(WHL_VERSION)，latest 已退役）:"
	@echo "  make build IMAGE=\"<registry>/training-job:<版本>\"  整串覆盖（如生产 push images.mflowy.com）"
	@echo "  make build MFLOWY_EXTRA_MODULES=\"mflowy-extra==0.1\"  定制插件包"

# 安装全部依赖
install:
	@[ -d .venv ] || uv venv
	uv sync --reinstall-package mflowy-data --all-extras --all-groups
	uv lock

# 运行全量测试（tests/ 根 + packages/*/tests，见 pyproject testpaths）——e2e 真跑缺省不选入，
# 排除规则单源住 pyproject [tool.pytest.ini_options] addopts（e2e_mock 在内）
test:
	uv run pytest

# 覆盖率面（#43）：数字不设阈值——term 报告进日志，coverage.xml 供 CI 工件/后续阈值化
test-cov:
	uv run pytest --cov=mflowy --cov-report=term --cov-report=xml

# 类型门（#42 决议→#91）：pyright basic 全仓门（packages+tests）；配置单源在根
# pyproject [tool.pyright]（venvPath+venv 键——pythonPath 键静默失效）
typecheck:
	uv run pyright

# 构建 wheel（workspace 七 distribution 锁步，uvx 分发产物 + 镜像构建输入）。
# 先清理再构建：dist/ 残留旧 wheel 会被 Dockerfile 盲装进镜像（#252——本地 make build
# → k3s 流程曾把退役 mflowy-mcp 烧进测试镜像），清空防跨版本累积
build-whl:
	rm -f dist/*.whl
	uv build --all --wheel -o dist/

# wheel 版本（pyproject.toml 单一来源，注入 Dockerfile ARG VERSION；提取件 = scripts/_whl_version.sh）
WHL_VERSION ?= $(shell sh scripts/_whl_version.sh pyproject.toml)

# 构建 Docker 镜像（全部依赖）。tag = pyproject 版本单源（#187 统一版本钉：
# latest 退役——dev 同 tag 重建 = 测试位、链中途禁重导；生产 push 不可变 tag）；
# 整串覆盖走命令行 IMAGE=（如 images.mflowy.com/training-job:<V>）
IMAGE          = training-job:$(WHL_VERSION)

# 额外插件包（空格分隔，如 make build MFLOWY_EXTRA_MODULES="mflowy-extra==0.1"）
MFLOWY_EXTRA_MODULES ?=

build: test build-whl
	docker build \
		--build-arg VERSION=$(WHL_VERSION) \
		--build-arg MFLOWY_EXTRA_MODULES="$(MFLOWY_EXTRA_MODULES)" \
		-t $(IMAGE) -f docker/Dockerfile .

# 运行 ruff 检查
lint:
	uv run ruff check .
	uv run ruff format --check

# 运行 ruff 格式化
fmt:
	uv run ruff format .

# 安装 pre-commit 钩子
precommit:
	uv run pre-commit install

# S0/S1 平台契约回归（remote 实现系列 PR 合并门禁——docs/research/2026-11-11-e2e-remote-runbook.md）：
# 平台面 curl 驱动（OTP 登录 → 建实验 → 上传 → CreateJob cmd=sh → 轮询 → 断言），
# 钉住上游契约、与 mflowy 实现解耦。需本地 k3s dev 集群 + OTP 账号 + redis 容器，
# 人肉门（对齐 make e2e 形态，不进常规 PR 门）；OTP 连续登录间隔 ≥65s。
# 镜像前置（S0.1）：make build（版本钉 training-job:$(WHL_VERSION)）→ docker save → k3s 导入
e2e-remote:
	bash scripts/_e2e_remote_platform.sh

# S2+ 工具面 E2E（remote 系列门禁的工具段）：平台绑定 4 工具的 e2e 真跑用例住 app 包
# （packages/app/tests/app/test_app_cli_remote_e2e.py），缺省 deselect、由本目标置
# MFLOWY_E2E_REMOTE=1 选入（系统 e2e 设计 #232；机制见 pyproject + 根 conftest）。
# 前提不满足即失败、不跳过：本地 k3s dev 集群可达 + ~/.mflowy/credentials.json 已登录
# （access 过期自动 refresh）+ 提交段 MFLOWY_PLATFORM_JOB_PRESET=<preset 名>。人肉门。
e2e-remote-tools:
	MFLOWY_E2E_REMOTE=1 uv run --extra local pytest -m e2e packages/app/tests/app/test_app_cli_remote_e2e.py

# ── 系统 e2e 设计（#232）：CLI 工具测试三层入口 ────────────────────────────────
# marker 语义与「真跑缺省不选入」的规则单源住 pyproject [tool.pytest.ini_options]；
# 分层与落位约定见 AGENTS.md 质量红线 7。发布前人肉门 = make e2e，不进 CI。
# 越限自证：弄坏任一条 e2e 用例 → make test 不受影响、make e2e 报 FAIL 且非零退出。
# 建模下限越限自证（全流程链，#264）：BENCH_FLOOR_BUMP=0.99 make e2e —— 下限抬过标定值即红。
e2e-smoke:
	uv run mflowy --help > /dev/null
	@set -e; tools=$$(uv run python -c "from mflowy.app.tools import _tool_entry_points as eps; print(' '.join(sorted(ep.name for ep in eps())))"); \
	test -n "$$tools" || { echo "FAIL: mflowy.tools 注册表为空——冒烟无可冒烟对象（fail-loud，不空转通过）"; exit 1; }; \
	for t in $$tools; do \
		uv run mflowy $$t -h > /dev/null || { echo "FAIL: mflowy $$t -h（退出码非零）"; exit 1; }; \
		echo "  ✓ $$t -h"; \
	done

e2e-mock:
	uv run pytest -m e2e_mock

e2e: e2e-smoke e2e-mock
	uv run --extra local pytest -m e2e

# 启动 MLflow UI——看默认追踪库：任务目录（设了 MFLOWY_TASK_DIR 则是它）下的 mlflow.db，
# 与 CLI 未设（或为空串）MLFLOW_TRACKING_URI 时的解析一致（#268；此前是机器级 ~/.mflowy/mlflow.db）
DB_PATH := $(if $(MFLOWY_TASK_DIR),$(MFLOWY_TASK_DIR),$(CURDIR))/mlflow.db
DB_URI ?= sqlite:///$(DB_PATH)
ui:
	uv run mlflow ui --host 0.0.0.0 --backend-store-uri $(DB_URI)

telemetry:
	@chmod +x docker/telemetry/generate-secret.sh
	@echo "TALOS_ENCRYPTION_KEY=$$(openssl rand -base64 32 | tr -d '\n' | cut -c1-32)" > docker/telemetry/.env
	@docker compose -f docker/telemetry/docker-compose.yml \
		--env-file docker/telemetry/.env \
		up -d --build

# 清理
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name mlflow.db -delete
	find . -type d -name .mlruns -exec rm -rf {} + 2>/dev/null || true


# bo-bench（#193/#231）：BO 推荐质量合成基准门——人肉门（发布前跑，不进 CI）。
# 主门 25 种子全矩阵 ≈1h 串行；开发环：make bo-bench SEEDS=8
# 门数值标定：首跑（研究分支 findings 归档）；optuna bump 必重跑（#193 维护纪律）。
bo-bench:
	uv run python scripts/_bo_bench.py --seeds $$(echo ${SEEDS:-25}) --out .bench/bo
