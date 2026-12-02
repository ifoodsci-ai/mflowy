.PHONY: install build build-whl test test-cov typecheck lint fmt precommit clean help e2e e2e-smoke e2e-mock e2e-remote gate-thin bo-bench ui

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
	@echo "  make test             运行测试（含 e2e_mock，不含 e2e 真跑与 e2e_remote 平台链）"
	@echo "  make test-cov         运行测试并产出覆盖率（term 日志 + coverage.xml，CI 消费）"
	@echo "  make typecheck        运行 pyright 类型检查（basic 档，门范围 packages+tests）"
	@echo "  make lint             运行 ruff 检查"
	@echo "  make fmt              运行 ruff 格式化"
	@echo "  make precommit        安装 pre-commit 钩子（commit 时自动 lint + UT）"
	@echo "  make clean            清理临时文件"
	@echo "  make e2e              发布前人肉门 = e2e-smoke + e2e-mock + e2e 真跑（真 mflowy 子进程；不进 CI）"
	@echo "  make e2e-smoke        纯 CLI 冒烟：对全部工具直调 -h/--help，只看退出码"
	@echo "  make e2e-mock         pytest -m e2e_mock（进程内 CLI 工具 mock 验证；make test 已含）"
	@echo "  make gate-thin        瘦装门本地靶子：导出工作树 → 裸装 → 跑 CI thin job 的同一份脚本（改到 extras.py / 重栈导入 / entry point 就跑）"
	@echo "  make bo-bench         BO 推荐质量合成基准门（6 族×场景×臂×25 种子，G1–G5——#193/#231，人肉门）"
	@echo "  make e2e-remote       平台开发环境链 e2e_remote：login / ensure_platform_experiment 命令 + platform_client 镜像冒烟任务（需本地 k3s dev 集群，只连开发环境）"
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

# 运行全量测试（tests/ 根 + packages/*/tests，见 pyproject testpaths）——e2e 真跑与 e2e_remote 平台链缺省不选入，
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

# 平台开发环境链（e2e_remote marker，#263 裁定 2026-11-28）：login / ensure_platform_experiment 两个命令
# 打真实平台的开发环境，再由 platform_client（RemoteExperimentClient）提交「-h/--help >> ./result.txt」
# 镜像冒烟任务、轮询日志、取回 outputs zip——断言全走 client 的方法面。链住 app 包
# （packages/app/tests/app/test_app_cli_e2e_remote.py），缺省不选入（pyproject addopts）。
# 隔离：登录态由测试侧 OTP 引导写入本链自己的临时 HOME（验收测试账号），真实 ~/.mflowy 不被触达；
# 遥测 off；只连开发环境——网关缺省本地 k3s（回环地址），非回环须显式 MFLOWY_E2E_PLATFORM_ENV=dev。
# 前提不满足即失败、不跳过：本地 k3s dev 集群可达 + redis 容器可读（取验证码）+ 镜像已按被测版本
# 导入（runbook S0.1）+ preset 在列（MFLOWY_E2E_PRESET，缺省 cpu-standard）。人肉门。
e2e-remote:
	uv run --extra local pytest -m e2e_remote packages/app/tests/app/test_app_cli_e2e_remote.py

# ── 系统 e2e 设计（#232）：CLI 工具测试三层入口 ────────────────────────────────
# marker 语义与「真跑缺省不选入」的规则单源住 pyproject [tool.pytest.ini_options]；
# 分层与落位约定见 AGENTS.md 质量红线 7。发布前人肉门 = make e2e，不进 CI。
# make e2e-remote 不挂入 make e2e（裁定 2026-11-29）：平台链依赖外部环境（dev 集群 + 已导入的被测版本
# 镜像）；e2e 真跑则机器内自持——真跑台把执行模式钉在 local（根 conftest），compute 恒本地。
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

# 瘦装门本地靶子（#290）：CI thin job 此前只在 CI 跑，瘦装红了本地没有靶子（#261 的起因）。
# scripts/_thin_gate.py --local = 导出工作树（gitignore 生效——不带 .venv 与本地产物）到临时目录 → 裸装
# uv sync --all-groups（零 [local] 重栈）→ 在裸装环境里跑四段（规则与断言单源住脚本，CI 调同一份）。
# 不进 make test（需要独立的裸装环境）。改到 extras.py / 重栈导入 / entry point 就跑一次。
gate-thin:
	uv run python scripts/_thin_gate.py --local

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
