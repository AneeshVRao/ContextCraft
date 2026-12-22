# ContextCraft: notes for coding agents

[README.md](README.md) covers what the project does, setup and the main settings.
[docs/design/](docs/design/) holds the roadmap: milestones, decisions already made and their
reasons. Read the milestone's section before you start on it.

## Off limits

- Never print or commit the contents of `.env` or any API key.
- Never merge a pull request. The owner does that.
- Never push a `v*` tag or publish to PyPI. Pushing the tag is what starts a release.
- Never spend Gemini or Cohere quota unless the owner asks for it in the current session. That
  covers `contextcraft index`, `contextcraft ask`, the benchmark scripts in `eval/`, and anything
  else that embeds, reranks or answers. The free quota is small and planned for benchmark runs.
- No `Co-Authored-By` lines or other attribution to Claude or any AI tool in commits.

## Checks

Run these inside `.venv`, with Postgres up:

```bash
docker compose -f docker/docker-compose.yml up -d postgres
ruff format --check src/ tests/
ruff check src/ tests/
mypy src/contextcraft/ --ignore-missing-imports
pytest -q -rs
```

- Expect no skips. Database tests skip when Postgres is down, so a green run with skips means they
  never ran.
- CI doesn't check `web/`. After a change there, run `npm run lint` and `npx tsc --noEmit` in
  `web/`, and read [web/AGENTS.md](web/AGENTS.md) first.
- The package is installed in editable mode from one checkout. In a git worktree or a second clone
  that shares the venv, `pytest` tests the other checkout's code unless you set `PYTHONPATH=src`.

## Branches and pull requests

- Start from `next`: `git fetch origin`, then
  `git switch -c m3/mcp-server --no-track origin/next`. Name milestone branches
  `<milestone>/<topic>`, others `fix/<topic>` or `docs/<topic>`.
- Open pull requests with `gh pr create --base next`. GitHub's default branch is `main`, so without
  `--base` the request targets the wrong one. `main` only receives releases.
- Don't branch from another open pull request. `next` needs linear history, so requests are squashed
  or rebased, and a branch stacked on one then conflicts.
- Add user-facing changes to `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md). Release notes are cut
  from it.

## Tests

- Tests run on their own database, `contextcraft_test`, which `tests/conftest.py` creates and selects.
  A test that uses Postgres must request the `database` fixture, which skips it when Postgres is
  down, or fails it on CI.
- The main database, `contextcraft`, holds embeddings that can take days of quota to rebuild. Never
  point tests at it, and never reset it or its Docker volume.
- `Settings()` reads the developer's `.env`. To test a default, use `_bare_settings` from
  `tests/test_config.py` and add your variable to the names it clears, or the result depends on the
  machine.
- Write fixture files with `newline="\n"`, or Windows line endings break content checks.
- Pass CLI output through `click.unstyle` before comparing it. Typer forces color on GitHub Actions,
  so a plain comparison passes locally and fails in CI.

## Changing the code

- **Settings** go in `src/contextcraft/config.py`, `.env.example` and the README table. A list
  setting also needs `Annotated[list[str], NoDecode]` and an entry in the `mode="before"` validator;
  otherwise a comma-separated value crashes at startup.
- **Model IDs** may be newer than your training data. Check the provider's current docs before you
  "correct" one.
- **Provider selection and the system prompt** exist twice, in `cli/main.py` and `api/main.py`, and
  the prompts differ slightly. Change both.
- **Embeddings**: use `embed_query()` for questions and `embed()` for code, because Gemini gets a
  different prefix for each. Changing the model or the text sent re-embeds every repository, so ask
  first. Vectors must have 1536 dimensions to fit the database column.
- **Migrations** live in `src/contextcraft/db/migrations/`. Nothing records which have run: all of
  them run every time, so each must be safe to repeat. The root `migrations/` folder is unused.

## Deliberate, or already planned

- Ask before fixing a weakness you notice in search. Known ones are scheduled for after the baseline
  benchmark run, because an earlier change would spoil the comparison.
- Never tune code to the benchmark questions. Quote results only from [BENCHMARK.md](BENCHMARK.md).
- `max_chunk_tokens` has no effect yet; a planned milestone adds it.
