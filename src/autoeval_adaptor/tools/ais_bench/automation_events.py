"""Count-only observations from an AutomationBench official, frozen event log."""

import hashlib
import json
import math
import os

from .process import count, local_tokenizer


def _channel_counts(message, model, reasoning, output):
    """The provider has already separated the two channels from tool arguments."""
    path = os.getenv("AE_PROCESS_TOKENIZER_JSON")
    version = os.getenv("AE_PROCESS_TOKENIZER_VERSION")
    if (
        not path
        or not version
        or not version.startswith("sha256-")
        or model != os.getenv("AE_PROCESS_TOKENIZER_MODEL")
    ):
        return None
    thinking = message.get("reasoning_content")
    body = message.get("content")
    if body is None and message.get("tool_calls") and "content" in message:
        body = ""
    if not isinstance(body, str) or not isinstance(thinking, str):
        return None
    if "[REDACTED]" in thinking or "[REDACTED]" in body:
        return None
    try:
        tokenizer = local_tokenizer(path, version)
        encoded = tokenizer.encode(thinking, add_special_tokens=False)
        if len(encoded.ids) != reasoning or encoded.overflowing:
            return None
        content = tokenizer.encode(body, add_special_tokens=False)
        if content.overflowing or output is None or len(content.ids) + reasoning > output:
            return None
        return len(content.ids)
    except Exception:
        # No fallback to character counts or subtracting reasoning from output.
        return None


def _seconds(request, response):
    duration = response.get("duration_ms")
    if duration is not None:
        if type(duration) in (int, float) and 0 <= duration < 1e12:
            return duration / 1000
        return None
    start, end = request.get("time"), response.get("time")
    if all(type(x) in (int, float) and 0 <= x < 1e12 for x in (start, end)) and end >= start:
        return end - start
    return None


def _bounded_read(path, root, limit):
    if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError("Invalid trial evidence")
    with path.open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("Oversized trial evidence")
    return payload


def _parse(trial_dir, result, directory):
    root = trial_dir.resolve()
    completion = json.loads(_bounded_read(directory / "completion.json", root, 65536))
    trial_id = result.get("id")
    if (
        not isinstance(trial_id, str)
        or not trial_id
        or completion["trial_id"] != trial_id
        or completion["termination"] != "completed"
        or completion["schema_version"] != "1.0"
    ):
        return None
    model = completion["model"]
    if not isinstance(model, str) or not model:
        return None
    raw = _bounded_read(directory / "events.jsonl", root, 64 * 1024 * 1024)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != completion["files"]["events.jsonl"]:
        return None
    request = None
    seen = set()
    durations = []
    rounds = []
    generations = []
    estimates = []
    sequence = 0
    kind = None
    for line in raw.split(b"\n"):
        if not line.strip():
            continue
        event = json.loads(line)
        sequence += 1
        if (
            count(event["sequence"]) != sequence
            or event["trial_id"] != trial_id
            or kind == "frozen"
        ):
            return None
        kind = event["kind"]
        if kind == "model_request":
            if request is not None or event.get("model", model) != model:
                return None
            request = event
        elif kind == "model_response":
            if request is None or b"[REDACTED]" in line:
                return None
            durations.append(_seconds(request, event))
            request = None
            response = event["response"]
            identifier = response["id"]
            if not isinstance(identifier, str) or not identifier or identifier in seen:
                return None
            seen.add(identifier)
            message = response["message"]
            if message["role"] != "assistant" or response.get("model") != model:
                return None
            usage = response.get("usage") or {}
            prompt = count(usage.get("prompt_tokens"))
            output = count(usage.get("completion_tokens"))
            reasoning = count(usage.get("reasoning_tokens"))
            if reasoning is not None and output is not None and reasoning > output:
                return None
            if prompt is not None and output is not None and usage.get("total_tokens") is not None:
                if count(usage["total_tokens"]) != prompt + output:
                    return None
            # The sequence is unique within the authenticated trial. Do not export
            # arbitrary provider identifiers or any generated message fields.
            step = {
                "step_id": sequence,
                "input_tokens": prompt,
                "output_tokens": output,
                "reasoning_tokens": reasoning,
            }
            estimate = _channel_counts(message, model, reasoning, output)
            estimates.append(estimate)
            rounds.append(step)
            reason = message.get("finish_reason")
            truncated = message.get("is_truncated")
            if truncated is not None and truncated is not (
                reason in ("length", "max_tokens", "max_output_tokens")
            ):
                reason = None
            generations.append({"id": sequence, "finish_reason": reason})
        elif request is not None:
            # Interleaved tools or concurrent requests cannot establish pure call time.
            return None
    if (
        request is not None
        or kind != "frozen"
        or not rounds
        or count(completion["last_event_sequence"]) != sequence
    ):
        return None
    agent = result.get("agent_result") or {}
    if result.get("step_results"):
        return None
    for name in ("input_tokens", "output_tokens", "reasoning_tokens"):
        expected = count(agent.get("n_" + name))
        totals = [r[name] for r in rounds]
        if expected is not None and None not in totals and sum(totals) != expected:
            return None
    record = {
        "iterations": rounds,
        "iterations_complete": True,
        "generations": generations,
        "generations_complete": True,
    }
    if None not in durations:
        record["inference_seconds"] = math.fsum(durations)
    evidence = {"events_sha256": digest, "rule_version": "automationbench-events-v1"}
    if any(value is not None for value in estimates):
        evidence.update(
            tokenizer_version=os.environ["AE_PROCESS_TOKENIZER_VERSION"][:100],
            rule_version="automationbench-channels-v1",
            estimated_fields=["content", "other"],
        )
        if None not in estimates:
            evidence["reasoning_is_thinking"] = True
            evidence["content_tokens"] = sum(estimates)
            evidence["other_tokens"] = sum(
                r["output_tokens"] - r["reasoning_tokens"] for r in rounds
            ) - sum(estimates)
    return record, evidence, estimates, durations


def automation_process(trial_dir, result):
    """Fail closed on partial, conflicting or unrelated optional evidence."""
    from .process import process_fields

    try:
        if (
            trial_dir.is_symlink()
            or result.get("trial_name", trial_dir.name) != trial_dir.name
            or (result.get("agent_info") or {}).get("name", "automationbench-official")
            != "automationbench-official"
        ):
            return None
        candidates = [
            directory
            for directory in (trial_dir / "agent", trial_dir)
            if (directory / "completion.json").is_file()
        ]
        if len(candidates) != 1:
            return None
        parsed = _parse(trial_dir, result, candidates[0])
        if not parsed:
            return None
        record, evidence, estimates, durations = parsed
        fields = process_fields({**result, **record})
        process = fields["process"]
        for step, value, event, duration in zip(process["iterations"], estimates,process["generations"],durations):
            step["finish_reason"]=event["finish_reason"]
            if duration is not None:
                step["inference_seconds"]=duration
            if value is not None:
                step.update(content_tokens=value, content_source="estimated",think_verified=step["reasoning_tokens"],other_estimated=step["output_tokens"]-step["reasoning_tokens"]-value)
        # Preserve independent dimensions. Never sum a partial set of observations.
        for key in ("input_tokens", "output_tokens", "reasoning_tokens"):
            values = [step[key] for step in record["iterations"]]
            if None not in values and count(sum(values)) is not None:
                target = process if key == "reasoning_tokens" else fields
                target[key] = sum(values)
        process.update(evidence)
        return fields
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        OSError,
        RecursionError,
        OverflowError,
    ):
        return None
