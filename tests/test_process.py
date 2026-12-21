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
