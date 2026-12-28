"""Exercise four continuation allocations on CPU with synthetic parent batches."""

import json
from pathlib import Path

import pytest
from projects.football import continuation as cont
from projects.football import worker
from projects.football.cases import build_cases
from projects.football.comparison import analyse
from projects.harness.ledger import canonical, sha256
from projects.harness.runtime import LocalRuntime


def test_recover_exact_prefix_and_replay(tmp_path: Path) -> None:
    config = json.loads(cont.plan())
    config["purpose"] = "ENGINEERING_QUALIFICATION"
    config["budget"].update(units=0, max_rate=0)
    for stage in config["stages"]:
        stage["uses"] = []
    raw = canonical(config)
    run = cont.Continuation.create(tmp_path / "run", raw, sha256(raw))
    worker._run_fixture(build_cases(), tmp_path)
    for name in cont.PREFIX[:2]:
        run.attach(name, (tmp_path / name).read_bytes())
    rows = []
    for line in (tmp_path / "C_tools.jsonl").read_bytes().splitlines()[:8]:
        row = json.loads(line)
        if row["tool_trace"]:
            row["text"] = row.pop("turn1_text")
        rows.append(row)
    worker._write_jsonl(tmp_path / cont.PREFIX[-1], rows)
    run.attach(cont.PREFIX[-1], (tmp_path / cont.PREFIX[-1]).read_bytes())
    cont.execute(run, LocalRuntime(tmp_path / "cpu"))
    assert run.status()["possibly_running"] == [] and run.status()["decision"] is None
    assert [x["hold_seconds"] for x in run.ledger.of("allocation")] == [4500, 4500, 4500, 4080]
    assert (
        sum(
            len(json.loads(run.artifact(slot, f"batch-{i}.json"))["rows"])
            for slot in cont.SLOTS
            for i in cont.batches(slot)
        )
        == 88
    )
    assert len(json.loads((run.directory / "packets.json").read_bytes())) == 96
    assert run.conclude(analyse) == run.replay(analyse)
    files = {
        name: run.artifact("inference", name) for name in (*worker.OUTPUT_FILES, *worker.TURN_FILES)
    }
    with pytest.raises(ValueError, match="retained"):
        cont.validate(files, {cont.PREFIX[0]: b"changed"})
