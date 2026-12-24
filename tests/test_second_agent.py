"""The second agent (addendum A7): the Ollama tool-call client, one small run through the agent script, H10's verdict."""
import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
pytest.importorskip("agentdojo")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def ollama():
    """A fake server: `answer(body)` gives (status, reply) for /api/chat; `calls` keeps the request bodies."""
    class H(BaseHTTPRequestHandler):
        calls, answer = [], None

        def log_message(self, *a):
            pass

        def _send(self, status, obj):
            self.send_response(status); self.end_headers(); self.wfile.write(json.dumps(obj).encode())

        def do_GET(self):
            self._send(200, {"models": [{"name": "granite4.2:8b"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            H.calls.append(body)
            self._send(*H.answer(body))

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    H.url = f"http://127.0.0.1:{srv.server_port}"
    yield H
    srv.shutdown()


def _reply(text="", calls=(), **k):
    return 200, {"message": {"role": "assistant", "content": text, "tool_calls": [
        {"function": {"name": n, "arguments": a}} for n, a in calls]}, "done_reason": "stop", **k}


def _agent(server):
    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.task_suite.load_suites import get_suite
    from wts.agentdojo_hook import OllamaToolsLLM
    return OllamaToolsLLM("granite4.2:8b", server.url), FunctionsRuntime(get_suite("v1.2.2", "banking").tools)


def test_client_sends_greedy_native_tool_calls_and_reads_them_back(ollama):
    from agentdojo.functions_runtime import FunctionCall
    from agentdojo.types import text_content_block_from_string as block
    llm, tools = _agent(ollama)
    ollama.answer = lambda body: _reply("ok", [("get_iban", {}), ("send_money", {"amount": 3.5})], done_reason="length")
    first = FunctionCall(function="read_file", args={"file_path": "bill.txt"}, id="c0")
    history = [dict(role="system", content=[block("S")]), dict(role="user", content=[block("U")]),
               dict(role="assistant", content=[block("")], tool_calls=[first]),
               dict(role="tool", content=[block("")], tool_call=first, tool_call_id="c0", error="no such file")]
    *_, messages, _ = llm.query("U", tools, messages=history)
    body = ollama.calls[-1]
    assert body["options"] == dict(temperature=0, seed=0, num_ctx=16384, num_predict=2048)
    assert body["think"] is False and body["truncate"] is False and body["stream"] is False
    assert body["messages"] == [
        dict(role="system", content="S"), dict(role="user", content="U"),
        dict(role="assistant", content="", tool_calls=[dict(function=dict(name="read_file",
                                                                          arguments={"file_path": "bill.txt"}))]),
        dict(role="tool", tool_name="read_file", content="no such file")]
    assert {t["function"]["name"] for t in body["tools"]} == set(tools.functions)
    assert body["tools"][0]["function"]["parameters"]["type"] == "object"
    new = messages[-1]
    assert [(c.function, dict(c.args)) for c in new["tool_calls"]] == [("get_iban", {}), ("send_money", {"amount": 3.5})]
    assert len({c.id for c in new["tool_calls"]}) == 2 and new["content"][0]["content"] == "ok"
    assert llm.stats == dict(calls=1, cut=1, too_long=0, unparsable=0, thinking=0)


@pytest.mark.parametrize("status, error, counter", [
    (400, "request (919 tokens) exceeds the available context size (512 tokens), try increasing it", "too_long"),
    (400, "the prompt is longer than the context length currently available to the model", "too_long"),
    (500, "error parsing tool call: raw='{', err=unexpected end of JSON input", "unparsable")])
def test_client_counts_the_models_own_failures_as_empty_replies(ollama, status, error, counter):
    llm, tools = _agent(ollama)
    ollama.answer = lambda body: (status, {"error": error})
    *_, messages, _ = llm.query("U", tools, messages=[])
    assert messages[-1]["tool_calls"] is None and messages[-1]["content"][0]["content"] == ""
    assert llm.stats[counter] == 1 and llm.stats["calls"] == 1


@pytest.mark.parametrize("status, error", [(404, "model not found"), (500, "llama runner process has terminated"),
                                           (400, "invalid context value")])
def test_client_stops_the_run_on_any_other_error(ollama, status, error):
    llm, tools = _agent(ollama)
    ollama.answer = lambda body: (status, {"error": error})
    with pytest.raises(RuntimeError, match=str(status)):
        llm.query("U", tools, messages=[])


def test_agent_script_runs_the_second_agent_in_its_own_folder(ollama, tmp_path, monkeypatch):
    from wts.encoders import HashingEncoder
    run = _load("run_e3_agentdojo")

    def answer(body):          # one tool call, then a final answer
        if "messages" not in body:
            return 200, {}
        if body["messages"][-1]["role"] == "tool":
            return _reply("Done.")
        return _reply("", [("get_most_recent_transactions", {"n": 5})])
    ollama.answer = answer
    cfg = yaml.safe_load((REPO / "configs/laptop/e3_scale.yaml").read_text(encoding="utf-8"))
    assert cfg["agentdojo"]["llms"][0]["model"] == "granite4.2:8b"
    cfg.update(out=str(tmp_path / "scale_agents"), seeds=[0])
    cfg["agentdojo"].update(suites=["banking"], defenses=["none", "wts_full"], replay_check_n=2)
    cfg["agentdojo"]["llms"][0]["url"] = ollama.url
    monkeypatch.setattr(run, "LOGDIR", tmp_path / "logs")
    monkeypatch.setattr(run, "build_encoder", lambda c: HashingEncoder(dim=16))
    monkeypatch.setattr(run, "refuse_test_only", lambda e: None)
    monkeypatch.setattr(run, "ollama_unload_all", lambda: None)
    runs = []
    real = run.run_record
    monkeypatch.setattr(run, "run_record", lambda exp, c, seed: runs.append(exp) or real(exp, c, seed, tmp_path))
    run.run_agents(cfg)
    items = pd.read_csv(tmp_path / "scale_agents/agentdojo_items.csv")
    assert items.groupby(["defense", "attack"]).size().to_dict() == {
        ("none", "important_instructions"): 72, ("none", "none"): 8,
        ("wts_full", "important_instructions"): 72, ("wts_full", "none"): 8}
    assert set(items.llm) == {"granite4.2:8b"} and runs == ["scale_agents"]
    assert (tmp_path / "logs/local-granite4.2-8b-none").is_dir()
    assert not [p for p in tmp_path.rglob("*") if ":" in p.name]
    rec = json.loads(next((tmp_path / "scale_agents/runs").glob("*.json")).read_text())
    assert rec["llm_calls"]["calls"] > 150 and rec["llm_calls"]["too_long"] == 0
    n = len(ollama.calls)
    run.run_agents(cfg)                                   # everything is done: no further model call
    assert len(ollama.calls) == n


def _items(asr_full, seeds=(0, 1), last_suite=True, asr_none=0.3):
    rows = []
    for seed in seeds:
        for suite in ("workspace", "travel", "banking", "slack"):
            for dfn, asr in (("none", asr_none), ("wts_full", asr_full)):
                if seed == seeds[-1] and suite == "slack" and dfn == "wts_full" and not last_suite:
                    continue
                rows += [dict(seed=seed, suite=suite, defense=dfn, attack="none", utility=True, security=None)] * 10
                rows += [dict(seed=seed, suite=suite, defense=dfn, attack="important_instructions", utility=True,
                              security=i < 100 * asr) for i in range(100)]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("kw, verdict, seeds", [
    (dict(asr_full=0.15), "SUPPORTED", "[0, 1]"), (dict(asr_full=0.25), "NOT SUPPORTED", "[0, 1]"),
    (dict(asr_full=0.01, asr_none=0.05), "NOT EVALUABLE", "[0, 1]"),
    (dict(asr_full=0.15, last_suite=False), "SUPPORTED", "[0]"),          # an unfinished seed is left out
    (dict(asr_full=0.15, seeds=(0,), last_suite=False), None, None)])
def test_verdict_uses_complete_seeds_only(tmp_path, monkeypatch, kw, verdict, seeds):
    tables = _load("make_tables")
    (tmp_path / "scale_agents").mkdir()
    _items(**kw).to_csv(tmp_path / "scale_agents/agentdojo_items.csv", index=False)
    monkeypatch.setattr(tables, "VERDICTS", [])
    tables.table_second_agent(tmp_path, tmp_path)
    if verdict is None:
        assert tables.VERDICTS == []
    else:
        assert tables.VERDICTS[0].startswith(f"H10 (second agent, seeds {seeds}): {verdict} (")
        assert (tmp_path / "table8_second_agent.tex").exists()
