# AGENTS.md

`reflection-agent` is a terminal-first technical writing agent built with
LangGraph. It searches a small library of local Markdown notes, drafts a short
post, checks its length and citations in code, has a reviewer model judge each
claim, and revises within a fixed budget. It returns the post with sources
listed separately, or says what the library couldn't substantiate.

**Status:** scaffolded, not yet built. The package, test harness, and CI
exist, but `src/reflection_agent/` still holds the original reflection loop
(`cli.py`, `graph.py`, `models.py`). The full spec is
[ARCHITECTURE.md](ARCHITECTURE.md). Build it in the milestone order in §10.

## Commands

```powershell
uv sync --locked
```

```powershell
uv run python -m pytest
```

```powershell
uv run ruff check; uv run ruff format --check
```

Run pytest as a module. On this Windows machine, Application Control blocks
the generated `pytest.exe` launcher, so `uv run pytest` fails here.

```powershell
uv run reflection-agent
```

This runs the current app. It calls OpenAI with the key in `.env`, so don't
run it in tests or CI. Subcommands (`write`, `index`, ...) arrive in M1.

## Ground rules

- **Secrets.** Never open, print, copy, or commit `.env`. Never log API keys,
  environment variables, or HTTP headers.
- **Dependencies.** Change packages only with `uv add` / `uv remove`, so
  `uv.lock` stays authoritative. Don't hand-edit the lockfile.
- **CI runs without credentials.** Tests use the scripted fakes from §8.1.
  Live evals are marked `live` and stay out of CI.
- **Models produce data; code routes.** No prompt asks a model to choose the
  next node. Routing lives in the pure `decide_*` functions (§3.5).
- **Fail closed.** Never return an over-length, uncited, or unsupported post
  with status `completed`.
- **CLI output.** The result goes to stdout. Progress, drafts, and verdicts
  go to stderr.
- **Graph state is JSON-only.** Parse into Pydantic at node boundaries; never
  store model objects in state (§3.3).
- **Code lives in `src/reflection_agent/`.** `tests/`, `evals/`, and
  `library/` hold tests and data only.
- **Library notes are self-written.** Don't paste documentation text into
  `library/`.
- **History.** The original scripts were moved with `git mv`. Keep doing
  that when you rename or split files, so history follows them (§9).
- **Spec changes.** If code and spec disagree, stop and flag it. When you
  change a contract, limit, or routing rule, update ARCHITECTURE.md in the
  same change.

## Read before you touch

| Area | Section of ARCHITECTURE.md |
|---|---|
| Graph state, nodes, routing, stopping | §3.3–§3.6 |
| Indexing, search tool, evidence | §4 |
| Contracts, length counting, citations | §5.1–§5.3 |
| CLI, API, human review, provider errors | §6 |
| Limits, trust boundaries, logging | §7.1–§7.3 |
| Tests / evals / tracing | §8.2 / §8.3 / §8.4 |
| Packaging and repo layout | §9 |

## Check these assumptions first

None of these has been run yet. Check each one at the start of its milestone,
and update the spec if it fails.

| Milestone | Assumption |
|---|---|
| M1 | `langchain-openai` accepts `WriterOutput` and `ReviewVerdict` through `with_structured_output(..., method="json_schema")` in strict mode. |
| M2 | One `MIN_RELEVANCE` value separates covered requests from uncovered ones. If it doesn't, use the fallback in §4.4. |
| M3 | A run paused at `interrupt()` resumes from `SqliteSaver` in a new process. |
