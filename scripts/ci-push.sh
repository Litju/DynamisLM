#!/usr/bin/env bash
# Pre-push feedback: every static check, plus the tests related to this branch. Hosted ci runs
# the complete suite and is the merge gate. ./scripts/ci.sh remains the complete local QA.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

uv sync --frozen
./scripts/qa-fast.sh
uv run mypy .
uv run python scripts/repository_policy.py
uv run python scripts/test_shards.py --check
related="$(uv run python -m scripts.related_tests)"
mapfile -t related_modules <<<"$related"
uv run --group tokenizer-check pytest -q --durations=5 "${related_modules[@]}"

# A separate assignment, so a failing git command stops the script.
tracked="$(git status --porcelain --untracked-files=no)"
[[ -z "$tracked" ]] || {
    printf 'QA_TRACKED_MUTATION=DETECTED\n' >&2
    exit 1
}
printf '%s\n' "QA_PUSH=PASS related_modules=${#related_modules[@]}" 'FULL_SUITE=HOSTED_CI'
