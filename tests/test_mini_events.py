import json
from types import SimpleNamespace

import pytest

from autoeval_adaptor.tools.ais_bench.mini_events import parse_mini, live_mini


def sample(n=2):
    steps = []
    messages = []
    for i in range(n):
        usage = {
            "prompt_tokens": 100,
            "completion_tokens": 8,
            "completion_tokens_details": {"reasoning_tokens": 3},
        }
        msg = {
            "role": "assistant",
            "content": "ok",
            "reasoning_content": "abc",
            "tool_calls": [{"id": str(i)}],
        }
        response = {
            "id": f"private-{i}",
            "model": "m",
            "duration_ms": 12,
            "usage": usage,
            "choices": [{"message": msg, "finish_reason": "tool_calls"}],
        }
        messages.append({"role": "assistant", "extra": {"response": response}})
        steps.append(
            {
                "source": "agent",
                "message": "ok",
                "step_id": i,
                "tool_calls": [{"tool_call_id": str(i)}],
                "metrics": {**usage, "extra": usage},
            }
        )
    return {"messages": messages}, {
        "steps": steps,
        "agent": {"model_name": "m"},
        "final_metrics": {"total_steps": n},
    }


def binding():
    return (
        "m",
        "sha256-" + "a" * 64,
        SimpleNamespace(encode=lambda s, **kwargs: SimpleNamespace(ids=list(s))),
    )


def test_verified_rounds_and_bounded_recovery(tmp_path):
    data, tr = sample()
    raw = json.dumps(data, indent=2).encode()
    path = tmp_path / "agent"
    path.mkdir()
    (path / "mini-swe-agent.trajectory.json").write_bytes(raw)
    (path / "trajectory.json").write_text(json.dumps(tr))
    p = live_mini(tmp_path, {}, binding())["process"]
    assert (
        p["content_tokens"] == 4
        and p["other_tokens"] == 6
        and p["reasoning_tokens"] == 6
    )
    assert p["inference_seconds"] == pytest.approx(0.024)
    assert not live_mini(tmp_path, {"input_tokens": 199}, binding())
    assert "private-" not in json.dumps(p) and "reasoning_content" not in json.dumps(p)
    broken = raw[:-1] + b"[REDACTED]"
    with pytest.raises(ValueError):
        parse_mini(broken, tr)
    recovered = parse_mini(broken, tr, recover=True)
    assert recovered["generations"] == p["generations"]
    tr["steps"][0]["tool_calls"][0]["tool_call_id"] = "other"
    with pytest.raises(ValueError):
        parse_mini(broken, tr, recover=True)


@pytest.mark.parametrize(
    "text,reason", [("[REDACTED]", "redacted"), ("a", "token_mismatch")]
)
def test_incomplete_split_preserves_reasoning(text, reason):
    data, tr = sample()
    resp = data["messages"][0]["extra"]["response"]
    resp["choices"][0]["message"]["reasoning_content"] = text
    p = parse_mini(json.dumps(data).encode(), tr, binding())
    assert p["iterations"][0]["split_reason"] == reason
    assert p["iterations"][1]["content_tokens"] == 2
    assert p["reasoning_tokens"] == 6 and "content_tokens" not in p
    resp["id"] = "private-1"
    with pytest.raises(ValueError):
        parse_mini(json.dumps(data).encode(), tr)
