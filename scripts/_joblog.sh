#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
gh api "repos/Litju/DynamisLM/actions/jobs/${1:?job id}/logs" --allow-escape-sequences 2>&1 |
    perl -pe 's/\e\[[0-9;]*[A-Za-z]//g' > /tmp/job.log
grep -nE 'FAILED|^E  |error:|assert |short test summary' /tmp/job.log | head -40
