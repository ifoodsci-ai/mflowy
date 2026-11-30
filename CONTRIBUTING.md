# Contributing to MFlowy

Thanks for your interest! MFlowy is an MIT-licensed, CLI-native ML workflow
engine. Contributions of all kinds are welcome — features, bug fixes,
documentation, examples, and issue triage.

## Code of Conduct

All contributors must follow our [Code of Conduct](CODE_OF_CONDUCT.md).
Please also read [PRIVACY.md](PRIVACY.md) — the telemetry privacy contract —
before touching anything telemetry-related. Report suspected vulnerabilities
privately via the channels in [SECURITY.md](SECURITY.md).

## Getting Started

Requirements: Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ifoodsci-ai/mflowy.git
cd mflowy
uv sync --all-extras --all-groups   # all deps (local + dev)
make test                           # full test suite (includes e2e_mock, excludes e2e and e2e_remote)
make e2e                            # release gate: CLI smoke + e2e_mock + real-run e2e tests
make lint                           # ruff check
make fmt                            # ruff format
```

## Finding Work

- Open issues in the [issue tracker](https://github.com/ifoodsci-ai/mflowy/issues)
  use canonical labels: `needs-triage`, `needs-info`, `ready-for-agent`,
  `ready-for-human`, `wontfix` (see [AGENTS.md](AGENTS.md) — Issue Tracker 的 Triage 五标签).
- Look for issues tagged `ready-for-agent` or `good first issue`.
- To avoid duplicate work, comment on the issue before starting.

## Development Workflow

1. **Branch** — `git checkout -b feat/my-change`.
2. **Code** — follow the project's coding principles
   ([AGENTS.md](AGENTS.md) — 分层与词表):
   - Python 3.12, line length 120, ruff lint (`E4/E7/E9/F/I/UP035/UP037/B/RUF` — the exact set lives in
     `pyproject.toml` `[tool.ruff.lint] select`).
   - User-facing configurable params are annotated `Annotated[T, "描述"]`.
   - New compute entities register via the `@node` decorator — no manual wiring.
   - Keep new dependencies out of `base` unless truly needed; data-stack
     stacks go into the owning domain package (data/model) or its extras (e.g. model's
     `[local]`); the aggregate package has a single extra (`[local]`) — CLI ships the full
     vocabulary by default (single install form, #243).
3. **Test** — add tests mirroring the code path (`tests/` mirrors `mflowy/`).
   CLI tool tests carry one of three markers — `e2e_mock` (in-process
   `cli.main(argv)` with mocked domain interfaces), `e2e` (real `mflowy`
   subprocess; deselected by default, run via `make e2e`) or `e2e_remote`
   (real platform **dev** environment: the `login` / `ensure_platform_experiment`
   commands plus a help-smoke job submitted and asserted through
   `platform_client.py`; deselected by default, run via `make e2e-remote`, dev
   gateway only — not part of `make e2e`, whose real-run stage pins the job
   provider to `local`) — and live in the package that defines the tool. Name them `test_<tool>_<behavior>`: the
   matrix audit (`tests/test_cli_tool_matrix.py`) attributes cases by that
   prefix and fails while a registered tool lacks coverage. The cross-domain
   full-flow chain (`test_bo_full_flow_e2e.py`) is not attributed by tool
   prefix and stays outside the audit. Run `make test` before pushing.
4. **Lint** — `make lint && make fmt`.
5. **Docs** — tool behavior changes update the **docstring** (it compiles into
   the CLI help users actually see; see [AGENTS.md](AGENTS.md) —
   Documentation Model).
6. **Commit** — Conventional Commits style with a Chinese description:

   ```
   feat(app): 新增 xxx 工具
   fix(driver): 修复 xxx 解析问题
   docs(examples): 补充 xxx 案例
   ```

7. **PR** — open against `main`, reference the issue if applicable.
   CI (ruff + pytest) must pass.

## Project Navigation

- [README.md](README.md) — overview, quick start, architecture
- [AGENTS.md](AGENTS.md) — architecture, commands, layer model, docs model, agent conventions
- [docs/research-flow.md](docs/research-flow.md) — methodology guide for users
- [docs/roadmap.md](docs/roadmap.md) — feature roadmap
- [packages/driver/README.md](packages/driver/README.md) — DAG kernel: design philosophy & architecture
- [packages/builtin_plugins/model/README.md](packages/builtin_plugins/model/README.md) — modeling domain catalog & remote execution (JobProvider)
- [packages/app/README.md](packages/app/README.md) — CLI, tools, platform login & telemetry

## Telemetry

CLI tool-call telemetry is **consent-based** (TTY first-ask / non-TTY default-on
with a stderr opt-out line; see [PRIVACY.md](PRIVACY.md)). Instrumentation lives
at the dispatch layer — the CLI observes every call via
`packages/app/mflowy/app/telemetry.py:report_call` — so **do not** add per-tool
wrappers or emit telemetry from `packages/app/mflowy/app/tools.py`. Any change to
what is collected, where it goes, or how consent works must update
[PRIVACY.md](PRIVACY.md) in
the same PR.

**Tests, scripts and CI never report.** "Non-TTY default-on" is for real users, not
for our own runs — every real-run entry point pins telemetry off: the pytest call
skeletons, the CI workflow (`MFLOWY_TELEMETRY: off` at workflow level in `ci.yml`)
and any script that runs the `mflowy` CLI for real (it sets `off` itself). A new
real-run entry point follows the same rule; never rely on the caller remembering
the env var. The same isolation covers machine state: HOME is isolated per session,
cwd-relative third-party defaults (the MLflow default-experiment artifact root,
CatBoost `train_dir`) are pinned to per-test tmp, and a session guard fails the run
if anything new lands in the repo root (`tests/test_repo_root_isolation.py`).
