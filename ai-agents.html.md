# For AI agents

`equate` ships artifacts for coding agents alongside its code. This page lists
them, says where each lives in the repository, and points at the
machine-readable copies of this documentation.

## Skills

Skills are folders holding a `SKILL.md` (the [Agent Skills](https://agentskills.io) format): a description that tells an agent when to use it and a body with the procedure. Install one into your agent with `gh skill` (any host: `--agent claude-code`, `copilot`, `cursor`, `codex`, `gemini`), or use the copy bundled in the wheel.

### `equate-dev-add-strategy`

How to add a new strategy to equate — a featurizer, comparator, blocker, matcher, or clusterer — the equate way. Covers picking the stage/subpackage, satisfying the callable protocol + declaring strategy metadata, registering it in the name-keyed registry with a LAZY factory, wiring an optional heavy dependency as a pip extra with a check_requirements-style error (never a raw ImportError), and adding deterministic tests that skip when the optional dep is absent. Triggers when adding, registering, or wrapping a matching strategy or a third-party library behind an equate extra.

```bash
gh skill install thorwhalen/equate equate-dev-add-strategy --agent claude-code
```

Source: [`skills/equate-dev-add-strategy`](https://github.com/thorwhalen/equate/tree/HEAD/skills/equate-dev-add-strategy).

### `equate-dev-architecture`

Read before designing, reviewing, or modifying equate’s core matching architecture. Covers the featurize→compare→match/resolve pipeline, the module layout, the stage protocols, the resolved score-sense / ScoreMatrix / structured-return contracts, and the “own the orchestration, wrap the libraries” rule. Triggers when working on equate’s public API, adding or adjusting a pipeline stage, choosing where a concern lives, or making any design decision about the matching core. The module map describes the shipped code; open issues hold what is still to build.

```bash
gh skill install thorwhalen/equate equate-dev-architecture --agent claude-code
```

Source: [`skills/equate-dev-architecture`](https://github.com/thorwhalen/equate/tree/HEAD/skills/equate-dev-architecture).

## Instruction files

Files agents read before working in this repository.

- [`.claude/CLAUDE.md`](https://github.com/thorwhalen/equate/tree/HEAD/.claude/CLAUDE.md): read by Claude Code

## Machine-readable documentation

This site publishes the same documentation in forms that fit an agent’s context window:

- [`llms.txt`](https://thorwhalen.github.io/equate/llms.txt): an index of every page with a one-line description ([llms.txt](https://llmstxt.org) format)
- [`equate.md`](https://thorwhalen.github.io/equate/equate.md): the whole documentation as one Markdown file
- `<page>.html.md`: a rendered Markdown twin of every page, advertised from each page’s `<head>` with `<link rel="alternate" type="text/markdown">`
- [`objects.inv`](https://thorwhalen.github.io/equate/objects.inv): the Sphinx inventory: a symbol-to-URL index (`sphobjinv convert plain objects.inv -`)
