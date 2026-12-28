"""RES-1086. One unpacked row per microbatch, arbitrary assistant spans."""

import io
import json
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

from projects.harness.ledger import canonical, sha256
from projects.harness.runner import write_receipt
from projects.science import b3_worker
from projects.science import student_worker as sw

MODULE = "projects.football.integrated_worker"


def collate(rows: list[sw.Example], device: Any) -> dict[str, Any]:
    torch = import_module("torch")
    width = max(len(r.tokens) for r in rows)
    batch: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for row in rows:
        n = len(row.tokens)
        if (
            n < 2
            or row.labels[0] != sw.IGNORE
            or row.labels[-1] != sw.STOP_IDS[0]
            or any(
                y not in (sw.IGNORE, x) or x == sw.STOP_IDS[1]
                for x, y in zip(row.tokens, row.labels, strict=True)
            )
        ):
            raise ValueError("invalid labels or embedded padding")
        batch["input_ids"].append(list(row.tokens) + [sw.STOP_IDS[1]] * (width - n))
        batch["attention_mask"].append([1] * n + [0] * (width - n))
        batch["labels"].append(list(row.labels) + [sw.IGNORE] * (width - n))
    return {k: torch.tensor(v, device=device) for k, v in batch.items()}


class IntegratedEngine(sw.TorchEngine):
    def backward(self, example: sw.Example, denominator: int, scale: float) -> float:
        batch = collate([example], self.trainable[0][1].device)
        labels = batch.pop("labels")[0, 1:]
        # Each retained logit predicts the next token, including intermediate call EOS.
        positions = self.torch.where(labels != sw.IGNORE)[0]
        logits = self.model(**batch, use_cache=False, logits_to_keep=positions).logits[0]
        loss = self.torch.nn.functional.cross_entropy(
            logits.float(), labels[positions], reduction="sum"
        )
        (loss * (scale / denominator)).backward()
        return float(loss.detach())


def train(directory: Path, request: dict[str, Any], model: Any) -> list[str]:
    output = directory / "output"
    recipe = sw.Recipe(**request["recipe"])
    fixture = request["backend"] == "fixture"
    if fixture:
        from projects.science.b3_fixture import ToyEngine

        engine: Any = ToyEngine(recipe)
        examples = [sw.Example(str(i), (1, 2, 3), (-100, 2, 3)) for i in range(16)]
    else:
        raw = (directory / "train.parquet").read_bytes()
        if sha256(raw) != request["train_digest"]:
            raise ValueError("changed training bytes")
        rows = import_module("pyarrow.parquet").read_table(io.BytesIO(raw)).to_pylist()
        examples = [
            sw.Example(str(i), tuple(r["input_ids"]), tuple(r["labels"]))
            for i, r in enumerate(rows)
        ]
        if any(
            len(e.tokens) > recipe.max_tokens or r["attention_mask"] != [1] * len(e.tokens)
            for r, e in zip(rows, examples, strict=True)
        ):
            raise ValueError("invalid attention or context")
        prepared = import_module("peft").prepare_model_for_kbit_training(model)
        engine = IntegratedEngine(b3_worker.add_adapter(prepared, recipe), recipe)
    receipts: list[dict[str, Any]] = []
    frozen = engine.frozen_digest()
    if request["stage"] == "finish":
        receipts = json.loads((directory / "receipts.json").read_bytes())
        if frozen != request["frozen"]:
            raise ValueError("foundation drift")
        if fixture:
            engine.weights = json.loads((directory / "checkpoint").read_bytes())
        else:
            engine.restore(directory / "checkpoint")

    class MidpointError(Exception):
        pass

    def applied(receipt: dict[str, Any]) -> None:
        receipts.append(receipt)
        print("Applied", len(receipts), flush=True)
        if (
            request["stage"] == "half"
            and len(receipts) == len(sw.schedule(len(examples), recipe)) // 2
        ):
            raise MidpointError

    try:
        metrics = sw.fit(engine, examples, recipe, receipts=receipts, on_update=applied)
        adapter = canonical(engine.weights) if fixture else engine.adapter_bytes()
    except MidpointError:
        if engine.frozen_digest() != frozen:
            raise ValueError("changed foundation") from None
        metrics = dict(applied_updates=len(receipts))
        if fixture:
            adapter = canonical(engine.weights)
        else:
            engine.save(directory / "half.pt")
            adapter = (directory / "half.pt").read_bytes()
    metrics["frozen"] = frozen
    (output / "training.json").write_bytes(canonical(metrics))
    (output / "receipts.json").write_bytes(canonical(receipts))
    return ["training.json", "receipts.json", *sw.write_parts(output, adapter)]


def evaluate(directory: Path, request: dict[str, Any], tok: Any, model: Any) -> None:
    from projects.football.integrated_eval import RETENTION, decision_trial, development, dispatch

    stage = request["stage"]
    fixture = request["backend"] == "fixture"
    if not fixture and stage != "base":
        adapter = (directory / "checkpoint").read_bytes()
        if stage == "mid":
            torch = import_module("torch")
            state = torch.load(io.BytesIO(adapter), map_location="cpu", weights_only=True)
            buf = io.BytesIO()
            torch.save(state["adapter"], buf)
            adapter = buf.getvalue()
        model = b3_worker.adapted_for_generation(model, sw.Recipe(**request["recipe"]), adapter)
    result: dict[str, Any] = dict(retention=[], science=[], decisions=[], calls=[])

    def reply(chat: list[dict[str, Any]], limit: int, tools: list[Any] | None = None) -> str:
        if fixture:
            return '{"action":"defer"}'
        ids = tok.apply_chat_template(
            chat, tools=tools, add_generation_prompt=True, return_tensors="pt"
        )
        ids = ids.to(model.device)
        if ids.shape[1] + limit > 4096:
            raise ValueError("prompt overflow")
        torch = import_module("torch")
        with torch.inference_mode():
            tokens = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=limit,
                eos_token_id=list(sw.STOP_IDS),
                pad_token_id=sw.STOP_IDS[1],
            )
        generated, stop = sw.finish(tokens[0, ids.shape[1] :].tolist(), limit)
        result["calls"].append(
            dict(prompt=sha256(canonical(ids[0].tolist())), tokens=generated, stop=stop)
        )
        return str(tok.decode(generated, clean_up_tokenization_spaces=False))

    for q, a in RETENTION:
        result["retention"].append(
            a
            if fixture
            else reply([dict(role="user", content=q + " Reply with only the answer.")], 32)
        )
    if stage != "mid":
        for item in request["panel"]:
            text = canonical(item["request"]).decode()
            direct = reply([dict(role="user", content=text)], 256)
            chat = [
                dict(
                    role="user",
                    content="Submit one tool call or explicit no-action.\n"
                    + text
                    + "\nEvidence:\n"
                    + "\n".join(item["evidence"]),
                )
            ]
            raw = reply(chat, 192, item["tools"])
            receipt = dispatch(item, raw)
            chat.extend(
                [
                    dict(role="assistant", content=raw),
                    dict(role="tool", content=canonical(receipt).decode()),
                ]
            )
            final = reply(chat, 256, item["tools"])
            result["science"].append(
                dict(id=item["id"], native=direct, action=raw, receipt=receipt, combined=final)
            )
        for spec in development():
            for i in range(len(spec["joint"])):
                result["decisions"].append(decision_trial(spec, i, lambda chat: reply(chat, 48)))
    (directory / "output" / "replies.json").write_bytes(canonical(result))


def run(directory: Path) -> None:
    (directory / "output").mkdir(exist_ok=True)
    request = json.loads((directory / "dispatch.json").read_bytes())
    tok = model = None
    files = []
    if request["backend"] == "native":
        import_module("projects.reason.conversation.recovery_remote")._verify_runtime(
            directory / "output"
        )
        files.append("runtime.json")
        tok, model = b3_worker._load(b3_worker._foundation(request))
        if sha256(tok.chat_template.encode()) != request["template"]:
            raise ValueError("template drift")
    elif request["backend"] != "fixture":
        raise ValueError("unknown backend")
    if request["stage"] in ("half", "finish"):
        files.extend(train(directory, request, model))
    else:
        evaluate(directory, request, tok, model)
        files.append("replies.json")
    write_receipt(directory, files)


def start(directory: Path) -> int:
    remote = import_module("projects.reason.conversation.recovery_remote")
    record = directory / "pid.json"
    if not record.is_file():
        process = subprocess.Popen(
            [sys.executable, "-m", MODULE, "launch", str(directory)],
            cwd=directory,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        remote._write(record, json.dumps({"pid": process.pid}).encode())
    return int(json.loads(record.read_bytes())["pid"])


if __name__ == "__main__":
    location = Path(sys.argv[2])
    if sys.argv[1] == "launch":
        remote = import_module("projects.reason.conversation.recovery_remote")
        code = 1
        with (location / "worker.log").open("a") as log:
            try:
                code = subprocess.run(
                    [remote._environment(location, log), "-m", MODULE, "run", str(location)],
                    cwd=location,
                    env=remote._clean(),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode
            finally:
                remote._write(location / "exit.json", json.dumps({"returncode": code}).encode())
        sys.exit(code)
    if sys.argv[1] != "run":
        raise ValueError("unknown command")
    run(location)
