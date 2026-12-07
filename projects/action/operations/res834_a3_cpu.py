"""Qualify A3's actual token boundaries and historical fit engine with a tiny CPU model."""

from __future__ import annotations

import argparse
from copy import deepcopy
from functools import partial
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from projects.action.contracts import a02_v3_contract as v3
from projects.action.inference.a03_model_core import EOS
from projects.action.inference.a03_token_decoder import TokenMask, Vocabulary
from projects.action.operations import res834_a3_data as data
from projects.action.operations import res834_a3_plan as plan
from projects.action.operations.a02_v3_preflight import load_pinned_tokenizer
from projects.action.operations.res834_a3_calibrate import _same_state
from projects.action.training import a02_v3_training as training


def qualify(root: Path, work: Path) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]
    from transformers import SmolLM3Config, SmolLM3ForCausalLM  # type: ignore[import-not-found]

    runtime = {name: version(name) for name in ("torch", "transformers", "peft", "tokenizers")}
    if runtime != {**plan.specification()["training_runtime"], "torch": "2.14.1+cpu"} or (
        torch.version.cuda is not None
    ):
        raise ValueError("CPU qualification requires the pinned CPU-only runtime")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    tokenizer = load_pinned_tokenizer()
    mask = TokenMask(Vocabulary.from_tokenizer(tokenizer))
    work.mkdir()
    report = {}
    torch.manual_seed(834)
    base = SmolLM3ForCausalLM(
        SmolLM3Config(
            vocab_size=len(tokenizer),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            eos_token_id=EOS,
        )
    ).float()
    for schema in data.SCHEMAS:
        root_schema = work / schema
        root_schema.mkdir()
        rows, facts = data.examples(root, tokenizer, schema, take=3)
        for example, row in zip(rows, facts, strict=True):
            callback = data.constrained_callback(
                mask,
                schema,
                len(row["request"]["observations"]),
                example.ids[: example.start],
            )
            for i in range(example.start, len(example.ids)):
                if example.ids[i] not in callback(
                    0, SimpleNamespace(tolist=partial(list, example.ids[:i]))
                ):
                    raise ValueError(f"real target token path is not admitted: {example.id}")
        spec = plan.fit_spec(schema, 100, calibration=True)
        spec["adaptation"]["optimizer"].update(epochs=1, batch_tokens=2000)
        identity = {"fixture": "tiny CPU SmolLM3 using verified TRAIN token IDs", "schema": schema}

        def fit(
            name: str,
            *,
            stop_at: int | None = None,
            resume: Path | None = None,
            root_schema: Path = root_schema,
            rows: list[training.TokenExample] = rows,
            spec: dict[str, Any] = spec,
            identity: dict[str, str] = identity,
        ) -> dict[str, Any]:
            path = root_schema / name
            path.mkdir()
            torch.manual_seed(541)
            model = training.attach(deepcopy(base), spec, resume)
            return training.fit(
                model,
                rows,
                spec,
                path,
                identity,
                deadline=float("inf"),
                emit=lambda _: None,
                resumed=resume,
                stop_at=stop_at,
            )

        before = training.attach(deepcopy(base), spec).eval()
        sample = rows[0]
        with torch.no_grad(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            loss = training.target_loss(before, sample)
            lm = before.get_base_model()
            hidden = lm.model(torch.tensor([sample.ids[:-1]]), use_cache=False).last_hidden_state
            logits = lm.lm_head(hidden[:, sample.start - 1 :, :])
            targets = torch.tensor(sample.ids[sample.start :])
            expected = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets, reduction="sum"
            )
        if not torch.allclose(loss, expected, rtol=0, atol=1e-5):
            raise ValueError("target-only causal loss differs from the explicit shifted reference")
        uninterrupted = fit("uninterrupted")
        paused = fit("partial", stop_at=1)
        training.unpack(root_schema / "partial/checkpoint.tar", root_schema / "loaded")
        restored = fit("restored", resume=root_schema / "loaded")
        if (
            paused["next_step"] != 1
            or paused["completed"]
            or restored["next_step"] != 3
            or uninterrupted["next_step"] != 3
            or not uninterrupted["completed"]
            or not restored["completed"]
            or restored["steps_this_session"] != 2
        ):
            raise ValueError("optimizer cursor parity failed")
        for key in ("adapter_fingerprint", "loss_sum", "target_tokens", "data_order_sha256"):
            if restored[key] != uninterrupted[key]:
                raise ValueError(f"CPU resume drift: {key}")
        for label in ("uninterrupted", "restored"):
            training.unpack(root_schema / label / "checkpoint.tar", root_schema / f"{label}-state")
        states = [
            torch.load(root_schema / f"{label}-state/optimizer.pt", weights_only=True)
            for label in ("uninterrupted", "restored")
        ]
        if not _same_state(states[0], states[1], torch):
            raise ValueError("CPU optimizer or RNG state differs after resume")
        report[schema] = {
            "frozen_ids": [row.id for row in rows],
            "causal_token_mask_path": "PASS",
            "target_only_loss_reference": "PASS",
            "uninterrupted_updates": uninterrupted["next_step"],
            "restored_updates": restored["steps_this_session"],
            "restored_from": paused["next_step"],
            "target_tokens_including_eos": restored["target_tokens"],
            "loss_sum": restored["loss_sum"],
            "output_adapter_sha256": restored["adapter_fingerprint"],
            "optimizer_scheduler_scaler_rng": "TENSOR_EXACT",
        }
    return {"runtime": runtime, "status": "PASS", "scope": "tiny random CPU model", "arms": report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    print(v3.canonical(qualify(args.dataset, args.scratch)))


if __name__ == "__main__":
    main()
