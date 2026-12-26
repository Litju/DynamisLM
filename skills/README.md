# DynamisLM project skills

This directory is the only source of the project's agent skills. Edit a skill here and nowhere else.

## Which skill to use

| When you are about to | Use |
| --- | --- |
| Change scope, population or what the model may compute | `dynamislm-scientific-constitution` |
| Add or change a measurement, identity or result type | `dynamislm-measurement-model` |
| Let a model touch a number, formula or tool | `dynamislm-authority-boundary` |
| Acquire, extract, split or reprocess data | `dynamislm-provenance` |
| Compare, pool or convert measurements | `dynamislm-comparability` |
| State a claim or refuse one | `dynamislm-refusal-claims` |
| Settle a missing scientific definition | `dynamislm-evidence-decision` |
| Plan an experiment | `dynamislm-research-design` |
| Build or admit training rows | `dynamislm-supervision` |
| Write, run or resume training | `dynamislm-model-training` |
| Dispatch, recover or tear down a run | `dynamislm-experiment-execution` |
| Score replies or calibrate a judge | `dynamislm-eval` |
| Check someone else's result | `dynamislm-research-audit` |
| Finish, publish or hand off work | `dynamislm-seal` |

A study usually passes through research design, supervision, model training, experiment execution, evaluation and research audit, in that order. A skill is guidance. It never grants compute, training data, protected access or a merge.

## How each client finds them

| Client | How | Checked with |
| --- | --- | --- |
| Carbon (Antigravity `agy`) | Reads the tracked `.agents/skills.json`, which points here | 1.6.4: documented in its bundled guide. Not confirmed in a live session. |
| Claude Code | Local links in `.claude/skills`, made by the command below | 2.1.358: listed linked skills at start-up |
| Codex | Local links in `.codex/skills`, made by the command below | 0.180.0: listed linked skills in `codex debug prompt-input` |
| Gemini CLI | Not installed here. Use `show`, or link after checking its version | Not checked |

```bash
uv run python scripts/skills.py install   # once per worktree, for Claude Code and Codex
uv run python scripts/skills.py doctor    # read-only: missing, stale, broken or foreign copies
uv run python scripts/skills.py show dynamislm-eval
```

The links are ignored by Git and point into their own worktree, so each branch uses its own skills and a link cannot go stale. Where links are not possible, `install --copy` writes copies with a digest, and `doctor` reports a copy that has fallen behind. `install` leaves anything it did not create alone, and neither command writes outside the repository.

## Changing a skill

Keep the frontmatter `name` equal to the directory, and say in `description` when to use the skill. Then run `uv run python scripts/skills.py check`. It fails on a dead link, a command or test that does not exist, and wording from retired phases. A new skill also needs a row in the table above and a line in `.repo-policy/noncode-inventory.tsv`.
