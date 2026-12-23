"""Explicit local CPU acceptance only. Writes counters and statuses, never decoded responses."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import transformers
from ais_bench.benchmark.datasets.gpqa import GPQAEvaluator
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
POLICY = {"n": 2, "selector_version": "transformers-4.57.6-beam-search-lp1"}
QUESTIONS = [
    ("What is 2 + 3? Reply with the number only.", "5", 128),
    ("What is 19 times 23? Reply with the number only.", "437", 12),
]


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf8")


def split(ids, tokenizer, thinking, finished):
    """Use the actual output IDs, including EOS. No detokenize/re-encode estimate."""
    left, right = tokenizer.convert_tokens_to_ids(["<think>", "</think>"])
    start = 0
    reasoning = 0
    if thinking:
        if ids.count(left) != 1 or ids.count(right) != 1 or ids[0] != left:
            return {}, ""
        start = ids.index(right) + 1
        reasoning = start - 2
    elif left in ids or right in ids:
        return {}, ""
    body = ids[start : len(ids) - int(finished)]
    answer = tokenizer.decode(body, skip_special_tokens=True).strip()
    counts = {
        "reasoning_tokens": reasoning,
        "content_tokens": len(body),
        "other_tokens": len(ids) - reasoning - len(body),
    }
    return counts, answer


def run(model_dir, output):
    if transformers.__version__ != "4.57.6":
        raise ValueError("Use the frozen selector version")
    for name, expected in {
        "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
        "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    }.items():
        with (model_dir / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected asset: {name}")
    torch.set_num_threads(6)
    torch.manual_seed(14)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True, dtype=torch.float32
        )
        .cpu()
        .eval()
    )
    evaluator = GPQAEvaluator()
    output.mkdir(exist_ok=False)
    dump(
        output / "plan.json",
        {
            "model": MODEL,
            "revision": REVISION,
            "best_of_n": POLICY,
            "samples": ["0", "1"],
            "tool_rounds": 2,
            "max_sequences": 6,
            "max_new_tokens": 128,
        },
    )
    reserved = 0

    def generate(messages, n, limit, thinking):
        nonlocal reserved
        if reserved + n > 6 or not 1 <= limit <= 128:
            raise ValueError("Local inference budget exceeded")
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        reserved += n
        dump(output / "budget.json", {"reserved": reserved})
        started = time.perf_counter()
        with torch.inference_mode():
            response = model.generate(
                inputs,
                attention_mask=torch.ones_like(inputs),
                num_beams=n,
                num_return_sequences=n,
                do_sample=False,
                length_penalty=1.0,
                max_new_tokens=limit,
                return_dict_in_generate=True,
                output_scores=True,
            )
        elapsed = time.perf_counter() - started
        # Beam search returns the selected beam first, before we see any grade.
        scores = response.sequences_scores.tolist() if n > 1 else []
        if scores and (len(scores) != n or scores[0] != max(scores)):
            raise ValueError("Unverified beam ranking")
        counts, answers, events = [], [], []
        for index, sequence in enumerate(response.sequences):
            ids = sequence[inputs.size(1) :].tolist()
            end = next((i for i, token in enumerate(ids) if token in (151645, 151643)), None)
            if end is not None:
                ids = ids[: end + 1]
            elif len(ids) != limit:
                raise ValueError("No terminal token or known length boundary")
            part, answer = split(ids, tokenizer, thinking, end is not None)
            counts.append(part)
            answers.append(answer)
            events.append(
                {
                    "id": str(index),
                    "finish_reason": "stop" if end is not None else "length",
                    "output_tokens": len(ids),
                }
            )
        usage = {
            "input_tokens": inputs.size(1),
            "output_tokens": sum(e["output_tokens"] for e in events),
            "inference_seconds": elapsed,
            "generations": events,
            "generations_complete": True,
        }
        if all(counts):
            for key in counts[0]:
                usage[key] = sum(c[key] for c in counts)
            usage.update(
                reasoning_is_thinking=True,
                rule_version="qwen3-token-ids-v1",
                tokenizer_version=REVISION,
            )
        return usage, answers, scores

    def trace(label, keys):
        snapshots = []
        stages = {
            name: {"status": "waiting", "planned_ids": keys, "events": []}
            for name in ("inference", "judging")
        }

        def emit(name, status, sample=None):
            phase = stages[name]
            phase["status"] = status
            if sample is not None:
                phase["events"].append({"sample_id": sample, "status": "succeeded"})
            snapshots.append(json.loads(json.dumps(stages)))
            dump(output / (label + "-stages.json"), snapshots)

        emit("inference", "waiting")
        return emit

    emit = trace("llm", ["0", "1"])
    candidates = []
    for index, (question, reference, limit) in enumerate(QUESTIONS):
        emit("inference", "running")
        row, answers, scores = generate([{"role": "user", "content": question}], 2, limit, True)
        row.update(id=str(index), success=True, data_abbr="arithmetic", uuid=f"local-{index}")
        candidates.append((row, answers, scores, reference))
        emit("inference", "succeeded" if index == 1 else "running", str(index))
    details, selections = {}, {}
    for row, answers, scores, reference in candidates:
        key = row["id"]
        emit("judging", "running")
        started = time.perf_counter()
        result = evaluator.score(answers, [reference] * 2)
        duration = time.perf_counter() - started
        grades = {str(i): d["correct"] for i, d in enumerate(result["details"])}
        details[key] = {"correct": grades["0"], "judging_seconds": duration}
        selections[key] = {"candidates": grades, "selected": "0", "sequence_scores": scores}
        emit("judging", "succeeded" if key == "1" else "running", key)
    dump(
        output / "results/local/arithmetic.json",
        {
            "details": details,
            "best_of_n": {**POLICY, "samples": selections},
        },
    )
    predictions = output / "predictions/local/arithmetic.jsonl"
    predictions.parent.mkdir(parents=True)
    predictions.write_text("".join(json.dumps(c[0]) + "\n" for c in candidates), encoding="utf8")

    # The read-only tool has no arguments. No generated string is ever executed.
    emit = trace("agent", ["read"])
    emit("inference", "running")
    card = output / "card.txt"
    card.write_text("27", encoding="ascii")
    messages = [{"role": "user", "content": "Request the numeric value of the card. Reply READ."}]
    first, request, _ = generate(messages, 1, 20, False)
    value = card.read_text(encoding="ascii")
    messages.extend(
        [
            {"role": "assistant", "content": request[0]},
            {"role": "user", "content": f"The card reads {value}. Repeat only the number."},
        ]
    )
    second, answer, _ = generate(messages, 1, 128, True)
    emit("inference", "succeeded", "read")
    emit("judging", "running")
    started = time.perf_counter()
    correct = evaluator.score(answer, [value])["details"][0]["correct"]
    elapsed = time.perf_counter() - started
    emit("judging", "succeeded", "read")
    rows = [first, second]
    total = {
        key: sum(row[key] for row in rows)
        for key in rows[0]
        if key.endswith("_tokens") and all(key in row for row in rows)
    }
    case = {
        "task_name": "read",
        "trial_name": "trial_read",
        "iterations_complete": True,
        "iterations": [{**row, "id": i} for i, row in enumerate(rows)],
        "agent_result": {
            "n_input_tokens": total["input_tokens"],
            "n_output_tokens": total["output_tokens"],
        },
        "generations": [{**row["generations"][0], "id": i} for i, row in enumerate(rows)],
        "generations_complete": True,
        "inference_seconds": sum(r["inference_seconds"] for r in rows),
        "judging_seconds": elapsed,
        "verifier_result": {"rewards": {"reward": int(correct)}},
        "reasoning_is_thinking": True,
        **total,
    }
    dump(output / "results/local/readonly/details/trial_read/result.json", case)
    print("Local CPU acceptance completed, output sequences:", reserved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.model, args.output)
