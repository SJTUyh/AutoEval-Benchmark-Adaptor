import hashlib
import json

import pytest

from autoeval_adaptor.tools.ais_bench.automation_events import automation_process
from autoeval_adaptor.tools.ais_bench.process import selection


def frozen(root, mutation=None):
    folder = root / "agent"
    folder.mkdir()
    events = []
    for index in range(2):
        events.append(dict(kind="model_request", time=index * 5))
        events.append(
            dict(
                kind="model_response",
                time=index * 5 + 1,
                response=dict(
                    id=f"private{index}",
                    model="sim",
                    message=dict(
                        role="assistant",
                        reasoning_content="private",
                        content="a",
                        finish_reason="stop" if index else "length",
                    ),
                    usage=dict(prompt_tokens=10, completion_tokens=4, reasoning_tokens=1),
                ),
            )
        )
    events[3]["duration_ms"] = 250
    events.append(dict(kind="frozen"))
    for i, event in enumerate(events, 1):
        event.update(sequence=i, trial_id="trial")
    if mutation:
        mutation(events)
    data = b"".join(json.dumps(e).encode() + b"\n" for e in events)
    (folder / "events.jsonl").write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    (folder / "completion.json").write_text(
        json.dumps(
            dict(
                schema_version="1.0",
                trial_id="trial",
                termination="completed",
                files={"events.jsonl": digest},
                model="sim",
                last_event_sequence=len(events),
            )
        )
    )
    return digest


def test_verified_channel_counts(tmp_path, monkeypatch):
    tok = pytest.importorskip("tokenizers")
    raw = tok.Tokenizer(tok.models.WordLevel({"a": 0, "private": 1})).to_str().encode()
    asset = tmp_path / "tok.json"
    asset.write_bytes(raw)
    monkeypatch.setenv("AE_PROCESS_TOKENIZER_MODEL", "sim")
    monkeypatch.setenv("AE_PROCESS_TOKENIZER_JSON", str(asset))
    monkeypatch.setenv("AE_PROCESS_TOKENIZER_VERSION", "sha256-" + hashlib.sha256(raw).hexdigest())
    digest = frozen(tmp_path)
    result = {"id": "trial"}
    record = automation_process(tmp_path, result)["process"]
    assert record["inference_seconds"] == 1.25
    assert record["events_sha256"] == digest
    assert record["content_tokens"] == 2 and record["other_tokens"] == 4
    assert record["reasoning_is_thinking"] and record["estimated_fields"] == ["content", "other"]
    assert all(r["content_source"] == "estimated" for r in record["iterations"])
    assert "private" not in json.dumps(record)
    assert [e["finish_reason"] for e in record["generations"]] == ["length", "stop"]
    monkeypatch.setenv("AE_PROCESS_TOKENIZER_VERSION", "sha256-invalid")
    assert "content_tokens" not in automation_process(tmp_path, result)["process"]
    assert (
        automation_process(tmp_path, {"id": "trial", "agent_result": {"n_output_tokens": 5}})
        is None
    )
    assert automation_process(tmp_path, {"id": "wrong"}) is None
    (tmp_path / "agent/events.jsonl").write_bytes(b"")
    assert automation_process(tmp_path, result) is None


@pytest.mark.parametrize(
    "change",
    [
        lambda e: e[0].update(trial_id="wrong"),
        lambda e: e[1].update(sequence=4),
        lambda e: e[3]["response"].update(id="private0"),
        lambda e: e[1].update(kind="tool"),
        lambda e: e.pop(),
    ],
)
def test_bad_events(tmp_path, change):
    frozen(tmp_path, change)
    assert automation_process(tmp_path, {"id": "trial"}) is None


def test_missing_timer_is_not_zero(tmp_path):
    frozen(tmp_path, lambda e: e[1].update(time=-1))
    record = automation_process(tmp_path, {"id": "trial"})["process"]
    assert "inference_seconds" not in record and len(record["iterations"]) == 2


def test_native_beam_evidence():
    sample = dict(selected="0", candidates={"0": False, "1": True}, sequence_scores=[-0.25, -0.5])
    policy = {
        "n": 2,
        "selector_version": "transformers-4.57.6-beam-search-lp1",
        "samples": {"case": sample},
    }
    assert selection({"best_of_n": policy})["best_of_n"] == policy
    for invalid in ([0, 1], [], [1, float("nan")], [False, 0]):
        sample.update(sequence_scores=invalid)
        assert selection({"best_of_n": policy})["best_of_n"]["samples"] == {}
