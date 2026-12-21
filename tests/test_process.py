import pytest
from autoeval_adaptor.tools.ais_bench.harbor_results import _token_sum
from autoeval_adaptor.tools.ais_bench.process import process_fields, selection, split_usage


def offsets(text):
    return [(i, i + 1) for i in range(len(text))]


def test_missing_usage():
    assert _token_sum([], "x") is None
    assert _token_sum([{}, {"x": 2}], "x") is None
    assert _token_sum([{"x": 0}], "x") == 0
    assert _token_sum([{"x": False}], "x") is None


@pytest.mark.parametrize(
    "text",
    ["test", "<think>x", "</think>", "<think>x</thinking>", "<think><think>x</think></think>"],
)
def test_invalid_tags(text):
    assert split_usage(text, offsets(text)) is None


def test_split_fragmented_and_origin():
    chunks = ["<Th", "inking>a\nb</THINKING>", "ok<think></think>"]
    text = "".join(chunks)
    calls = []

    def tokenizer(value, **kwargs):
        calls.append((value, kwargs))
        return {"offset_mapping": offsets(value)}

    record = {
        "tokenizer_version": "fixture-v1",
        "output_tokens": len(text),
        "generations_complete": True,
        "generations": [
            {"id": "g", "finish_reason": "stop", "template": "think-v1", "answer_fragments": chunks}
        ],
    }
    result = process_fields(record, tokenizer=tokenizer)["process"]
    assert calls == [(text, {"add_special_tokens": False, "return_offsets_mapping": True})]
    assert result["think_tokens"] == 3 and result["content_tokens"] == 2
    assert result["other_tokens"] == len(text) - 5
    assert result["source"] == "estimated" and "answer_fragments" not in result
    assert (
        "think_tokens"
        not in process_fields({**record, "reasoning_tokens": 3}, tokenizer=tokenizer)["process"]
    )
    empty = "<think></think>"
    assert split_usage(empty, offsets(empty))["think_tokens"] == 0


def test_trajectory_and_timing():
    trajectory = {
        "complete": True,
        "steps": [
            {"source": "user", "step_id": 1},
            {
                "source": "agent",
                "step_id": 2,
                "metrics": {"completion_tokens": 10, "reasoning_tokens": 7, "prompt_tokens": 25},
            },
        ],
    }
    result = process_fields(
        {"verifier": {"started_at": "2026-01-01T00:00:00Z", "finished_at": "2026-01-01T00:00:03Z"}},
        trajectory,
    )["process"]
    assert result["judging_seconds"] == 3
    assert result["iterations_complete"] and len(result["iterations"]) == 1
    assert result["iterations"][0]["input_tokens"] == 25
    assert result["iterations"][0]["reasoning_tokens"] == 7


def test_selection():
    best = {
        "n": 2,
        "selector_version": "judge-v1",
        "samples": {"a": {"candidates": {"1": True, "2": False}, "selected": "2"}},
    }
    assert selection({"best_of_n": best})["best_of_n"] == best
    assert not selection({"best_of_n": {**best, "selector_version": None}})


def test_atif_v18_counts_only():
    import json
    from pathlib import Path

    trajectory = json.loads((Path(__file__).parent / "fixtures" / "atif_usage.json").read_bytes())
    record = {
        "verifier": {
            "started_at": "2026-10-20T12:45:11.056470Z",
            "finished_at": "2026-10-20T12:46:00.297712Z",
        }
    }
    process = process_fields(record, trajectory)["process"]
    assert process["iterations_complete"]
    rounds = process["iterations"]
    assert len(rounds) == 47
    assert rounds[0]["input_tokens"] == 3922
    assert sum(item["output_tokens"] for item in rounds) == 70905
    assert sum(item["reasoning_tokens"] for item in rounds) == 58185
    assert process["judging_seconds"] == pytest.approx(49.241242)
    trajectory["steps"].pop()
    assert not process_fields(record, trajectory)["process"]["iterations_complete"]


def test_estimated_agent_content_and_tool_units():
    text = "<think>x</think>yes"
    event = {
        "id": "g",
        "iteration_id": 1,
        "template": "think-v1",
        "finish_reason": "stop",
        "answer_fragments": [text],
        "token_offsets": offsets(text),
        "non_answer_tokens": 2,
    }
    record = {
        "generations": [event],
        "generations_complete": True,
        "tokenizer_version": "v1",
        "output_tokens": len(text) + 2,
        "iterations_complete": True,
        "iterations": [{"id": 1, "output_tokens": len(text) + 2}],
    }
    p = process_fields(record)["process"]
    assert p["iterations"][0]["content_tokens"] == 3
    assert p["iterations"][0]["content_source"] == "estimated"
    assert p["other_tokens"] == len(text) - 4 + 2
    assert "answer_fragments" not in str(p)


def test_distinct_timing_sources():
    from autoeval_adaptor.tools.ais_bench.llm_results import _case_from_pair

    case = _case_from_pair(
        "GPQA", "1", {"judging_seconds": 0.4}, {"id": "1", "inference_seconds": 2.1}, {}
    )
    assert case["process"] == {"judging_seconds": 0.4, "inference_seconds": 2.1}


def test_native_prediction_timing_is_scoped_to_llm_generate():
    from autoeval_adaptor.tools.ais_bench.llm_results import _case_from_prediction

    prediction = {
        "data_abbr": "GPQA_diamond", "uuid": "request-1", "id": 0,
        "success": True, "prediction": "", "duration_sec": 99,
        "start_time": "2026-12-15T08:25:27.973+00:00",
        "end_time": "2026-12-15T08:25:37.947+00:00",
    }

    def observed(**changes):
        case = _case_from_prediction("GPQA", {**prediction, **changes}, {})
        return case.get("process", {}).get("inference_seconds")

    assert observed() == pytest.approx(9.974)
    assert observed(success=False) == pytest.approx(9.974)
    assert observed(inference_seconds=0) == 0
    assert observed(uuid=None) is None
    assert observed(end_time=None) is None
    assert observed(end_time="2026-12-15T08:25:26+00:00") is None
    assert observed(start_time="2026-12-15T08:25:27") is None
    assert observed(inference_seconds=-1) is None
    assert "inference_seconds" not in process_fields(prediction).get("process", {})


def test_reasoning_from_native_response_usage():
    from autoeval_adaptor.tools.ais_bench.llm_results import _prediction_process

    usage = {"completion_tokens_details": {"reasoning_tokens": 0}}
    assert _prediction_process({"usage": usage})["process"]["reasoning_tokens"] == 0
    usage["output_tokens_details"] = {"reasoning_tokens": 11}
    assert not _prediction_process({"usage": usage})
    record = {"reasoning_tokens": 4, "usage": usage}
    assert _prediction_process(record)["process"]["reasoning_tokens"] == 4
    assert not _prediction_process({"usage": {"completion_tokens": 11}})


def test_local_tokenizer_version_and_boundaries(tmp_path, monkeypatch):
    tokenizers = pytest.importorskip("tokenizers")
    if not hasattr(tokenizers.Tokenizer, "encode"):
        pytest.skip("Install the process extra for offset-aware encoding")
    instance = tokenizers.Tokenizer(tokenizers.models.BPE({"想": 0, "答": 1}, []))
    instance.add_special_tokens(["<think>", "</think>"])
    path = tmp_path / "tokenizer.json"
    instance.save(str(path))
    monkeypatch.setenv("AE_PROCESS_TOKENIZER_JSON", str(path))
    monkeypatch.setenv("AE_PROCESS_TOKENIZER_VERSION", "fixture-v1")
    record = {
        "tokenizer_version": "fixture-v1",
        "output_tokens": 80,
        "generations_complete": True,
        "generations": [{
            "id": "a", "finish_reason": "stop", "template": "think-v1",
            "answer_fragments": ["<thi", "nk>" + "想" * 50, "</think>" + "答" * 28],
        }],
    }
    counts = process_fields(record)["process"]
    assert (counts["think_tokens"], counts["content_tokens"], counts["other_tokens"]) == (50, 28, 2)
    assert counts["tokenizer_version"] == "fixture-v1"
    assert "想" not in str(counts)
    for change in ({"tokenizer_version": "v2"}, {"output_tokens": 81}):
        assert "think_tokens" not in process_fields({**record, **change})["process"]
