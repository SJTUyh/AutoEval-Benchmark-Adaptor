"""Count-only process evidence. Never serialize model text or token IDs."""

import hashlib
import math
from pathlib import Path
import os
from functools import lru_cache
import re
from datetime import datetime

TAG = re.compile(r"<(/?)(think|thinking)>", re.I)


def split_usage(text, offsets):
    """Offsets are from one full-response encoding without added special tokens."""
    if not text or not offsets:
        return None
    spans = []
    opened = None
    last = 0
    for tag in TAG.finditer(text):
        if tag[1]:
            if opened != tag[2].lower():
                return None
            spans.append((last, tag.start(), "think"))
            opened = None
        else:
            if opened:
                return None
            spans.append((last, tag.start(), "content"))
            opened = tag[2].lower()
        spans.append((tag.start(), tag.end(), "other"))
        last = tag.end()
    if opened or not spans:
        return None
    spans.append((last, len(text), "content"))
    counts = {"think_tokens": 0, "content_tokens": 0, "other_tokens": 0}
    pos = index = 0
    for pair in offsets:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return None
        start, end = pair
        if (
            type(start) != int
            or type(end) != int
            or start != pos
            or end <= start
            or end > len(text)
        ):
            return None
        while spans[index][1] <= start:
            index += 1
        if end > spans[index][1]:
            return None
        counts[spans[index][2] + "_tokens"] += 1
        pos = end
    return counts if pos == len(text) else None


def count(value):
    return value if type(value) is int and 0 <= value < 2**63 else None


def seconds(record, stage):
    value = record.get(stage + "_seconds")
    if type(value) in (int, float) and 0 <= value < 1e12 and math.isfinite(value):
        return value
    timing = record.get(stage)
    if isinstance(timing, dict):
        try:
            start, end = (
                datetime.fromisoformat(timing[k].replace("Z", "+00:00"))
                for k in ("started_at", "finished_at")
            )
            if start.tzinfo and end >= start:
                return (end - start).total_seconds()
        except (KeyError, ValueError, TypeError, AttributeError):
            pass
    return None


def iteration(step):
    metrics = step.get("metrics")
    metrics = metrics if isinstance(metrics, dict) else step
    extra = metrics.get("extra")
    extra = extra if isinstance(extra, dict) else {}
    details = extra.get("completion_tokens_details")
    details = details if isinstance(details, dict) else {}
    return {
        "id": step.get("step_id", step.get("id")),
        "input_tokens": count(metrics.get("prompt_tokens", metrics.get("input_tokens"))),
        "output_tokens": count(metrics.get("completion_tokens", metrics.get("output_tokens"))),
        "reasoning_tokens": count(metrics.get("reasoning_tokens", extra.get("reasoning_tokens", details.get("reasoning_tokens")))),
        "content_tokens": count(metrics.get("content_tokens")),
    }


@lru_cache(maxsize=1)
def local_tokenizer(path, version):
    """Only operator-configured local assets are eligible. Never load model code."""
    from tokenizers import Tokenizer

    raw = Path(path).read_bytes()
    if version.startswith("sha256-") and version != "sha256-" + hashlib.sha256(raw).hexdigest():
        raise ValueError("Unverified tokenizer")
    tokenizer = Tokenizer.from_str(raw.decode("utf8"))
    if tokenizer.padding or tokenizer.truncation:
        raise ValueError("Full unpadded encoding required")
    return tokenizer


def configured_binding():
    path = os.getenv("AE_PROCESS_TOKENIZER_JSON")
    version = os.getenv("AE_PROCESS_TOKENIZER_VERSION","")
    model = os.getenv("AE_PROCESS_TOKENIZER_MODEL")
    if model and path and version.startswith("sha256-"):
        try:
            return model,version,local_tokenizer(path,version)
        except Exception:
            return None
    return None


def configured_offsets(text, version):
    path = os.getenv("AE_PROCESS_TOKENIZER_JSON")
    if not path or not version or version != os.getenv("AE_PROCESS_TOKENIZER_VERSION"):
        return None
    try:
        return local_tokenizer(path, version).encode(text, add_special_tokens=False).offsets
    except Exception:
        # Optional diagnostics must not prevent the adapter from publishing a score.
        return None


def process_fields(record, trajectory=None, tokenizer=None):
    result = {}
    for key in (
        "total_tokens",
        "reasoning_tokens",
        "think_tokens",
        "content_tokens",
        "other_tokens",
    ):
        value = count(record.get(key))
        if value is not None:
            result[key] = value
    if record.get("reasoning_is_thinking") is True:
        result["reasoning_is_thinking"] = True
    if record.get("rule_version") == "qwen3-token-ids-v1" and all(
        key in result for key in ("reasoning_tokens", "content_tokens", "other_tokens")
    ):
        version = record.get("tokenizer_version")
        if isinstance(version, str) and re.fullmatch("[a-f0-9]{40}", version):
            result.update(rule_version=record["rule_version"], tokenizer_version=version)
    for stage in ("judging", "inference"):
        value = seconds(record, stage)
        if stage == "judging" and value is None:
            value = seconds(record, "verifier")
        if value is not None:
            result[stage + "_seconds"] = value
    if type(record.get("timeout")) is bool:
        result["timeout"] = record["timeout"]
    if record.get("timeout_stage") in ("inference", "judging"):
        result.update(timeout=True, timeout_stage=record["timeout_stage"])
    trajectory = trajectory or {}
    steps = trajectory.get("steps", record.get("iterations"))
    if isinstance(steps, list):
        agents = [
            step
            for step in steps
            if isinstance(step, dict) and step.get("source", "agent") == "agent"
        ]
        rounds = [iteration(step) for step in agents]
        if rounds and all(type(r["id"]) in (str, int) for r in rounds):
            complete = trajectory.get("complete", record.get("iterations_complete")) is True
            final = trajectory.get("final_metrics")
            if isinstance(final, dict):
                total = count(final.get("total_steps", trajectory.get("number_of_steps")))
                if total is not None:
                    complete = (
                        trajectory.get("complete") is not False
                        and total == len(steps)
                        and all(isinstance(s, dict) for s in steps)
                    )
            if len({str(r["id"]) for r in rounds}) != len(rounds):
                complete = False
            result.update(iterations=rounds, iterations_complete=complete)
    data = record.get("generations")
    if data is None and isinstance(steps, list) and agents:
        if any(s.get("finish_reason") or s.get("answer_fragments") for s in agents):
            data = [
                {
                    "id": s.get("generation_id", s.get("step_id")),
                    "finish_reason": s.get("finish_reason"),
                    "iteration_id": s.get("step_id", s.get("id")),
                    "template": s.get("template"),
                    "answer_fragments": s.get("answer_fragments"),
                    "token_offsets": s.get("token_offsets"),
                    "non_answer_tokens": s.get("non_answer_tokens", 0),
                }
                for s in agents
            ]
    if not data and record.get("finish_reason") and record.get("generation_id") is not None:
        data = [{**record, "id": record["generation_id"]}]
    if isinstance(data, list) and data:
        events = {}
        parts = []
        by_round = {}
        for event in data:
            if not isinstance(event, dict) or type(event.get("id")) not in (str, int):
                continue
            identifier = str(event["id"])
            if identifier in events:
                # Repeated event IDs cannot establish complete coverage.
                if event.get("finish_reason") in ("length", "max_tokens", "max_output_tokens"):
                    events[identifier]["finish_reason"] = "length"
                continue
            reason = event.get("finish_reason")
            events[identifier] = {
                "id": len(events),
                "finish_reason": reason
                if reason
                in (
                    "length",
                    "max_tokens",
                    "max_output_tokens",
                    "stop",
                    "tool_calls",
                    "end_turn",
                    "eos",
                    "function_call",
                )
                else None,
            }
            # Only accept the model template's explicit answer region.
            chunks = event.get("answer_fragments")
            if (
                isinstance(chunks, list)
                and all(isinstance(x, str) for x in chunks)
                and event.get("template") == "think-v1"
                and isinstance(record.get("tokenizer_version"), str)
                and re.fullmatch(r"[a-zA-Z0-9._-]{1,100}", record["tokenizer_version"])
            ):
                text = "".join(chunks)
                offsets = event.get("token_offsets")
                if tokenizer is not None:
                    offsets = tokenizer(
                        text, add_special_tokens=False, return_offsets_mapping=True
                    )["offset_mapping"]
                elif offsets is None:
                    offsets = configured_offsets(text, record["tokenizer_version"])
                if isinstance(offsets, list):
                    part = split_usage(text, offsets)
                    if part:
                        # Extra units must come from a disjoint, explicitly counted region.
                        other = count(event.get("non_answer_tokens", 0))
                        if other is None:
                            continue
                        part["other_tokens"] += other
                        parts.append(part)
                        round_id = event.get("iteration_id")
                        if type(round_id) in (str, int):
                            counts = by_round.setdefault(str(round_id), {key: 0 for key in part})
                            for key, value in part.items():
                                counts[key] += value
        complete = record.get(
            "generations_complete",
            record.get("generations") is None
            and (not isinstance(steps, list) or result.get("iterations_complete") is True),
        ) is True and len(events) == len(data)
        result.update(generations=list(events.values()), generations_complete=complete)
        if (
            complete
            and parts
            and len(parts) == len(events)
            and not any(
                k in result
                for k in ("reasoning_tokens", "think_tokens", "content_tokens", "other_tokens")
            )
        ):
            counts = {k: sum(part[k] for part in parts) for k in parts[0]}
            if sum(counts.values()) == record.get("output_tokens"):
                for item in result.get("iterations", []):
                    part = by_round.get(str(item["id"]))
                    if (
                        part
                        and sum(part.values()) == item["output_tokens"]
                        and item["content_tokens"] is None
                    ):
                        item["content_tokens"] = part["content_tokens"]
                        item["content_source"] = "estimated"
                result.update(
                    counts,
                    source="estimated",
                    rule_version="think-v1",
                    tokenizer_version=str(record["tokenizer_version"])[:100],
                )
    return {"process": result} if result else {}


def selection(record):
    best = record.get("best_of_n")
    if (
        not isinstance(best, dict)
        or not count(best.get("n"))
        or not isinstance(best.get("samples"), dict)
    ):
        return {}
    version = best.get("selector_version")
    if not isinstance(version, str) or not version:
        return {}
    samples = {}
    for key, answer in best["samples"].items():
        if not isinstance(answer, dict) or not isinstance(answer.get("candidates"), dict):
            continue
        candidates = answer["candidates"]
        if len(candidates) != best["n"] or not all(type(v) is bool for v in candidates.values()):
            continue
        selected = answer.get("selected")
        if isinstance(selected, str) and selected in candidates:
            sample = {"candidates": candidates, "selected": selected}
            if version == "transformers-4.57.6-beam-search-lp1":
                scores = answer.get("sequence_scores")
                if (
                    not isinstance(scores, list)
                    or len(scores) != len(candidates)
                    or any(type(x) not in (int, float) or not -1e12 < x < 1e12 for x in scores)
                    or set(candidates) != {str(i) for i in range(len(scores))}
                    or selected != "0"
                    or scores[0] != max(scores)
                ):
                    continue
                sample["sequence_scores"] = scores
            samples[str(key)] = sample
    return {"best_of_n": {"n": best["n"], "selector_version": version, "samples": samples}}
