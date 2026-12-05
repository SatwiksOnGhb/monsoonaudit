import json
import os
from pathlib import Path

import pytest

os.environ["AGENT_TOOLS"] = "mock"

from src.agents import adapters, prompts  # noqa: E402
from src.agents.run import ResumeMismatch, finished, main, run_versions, write_jsonl_atomic  # noqa: E402

CLAIMS_FILE = str(Path(__file__).parent / "claims_mock.jsonl")


def run(tmp, *extra):
    return main(["--stage", "mock", "--districts", "9001", "--claims-file", CLAIMS_FILE,
                 "--fake-llm", "--out", str(tmp), *extra])


def verdicts(tmp, system="agents"):
    p = tmp / "mock/9001" / f"verdicts_{system}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()]


def test_success_exit_code_and_versions_stamped(tmp_path):
    assert run(tmp_path) == 0
    vs = verdicts(tmp_path)
    assert all(v["prompt_versions"]["rules"] for v in vs)
    res = json.loads((tmp_path / "mock/district_results.jsonl").read_text().splitlines()[0])
    assert res["prompt_versions"] == vs[0]["prompt_versions"]


def test_failed_district_gives_exit_code_1(tmp_path):
    code = main(["--stage", "mock", "--districts", "4242", "--fake-llm", "--out", str(tmp_path)])
    assert code == 1
    assert "4242" in (tmp_path / "mock/failures.csv").read_text()


def test_resume_refuses_changed_prompts(tmp_path, monkeypatch):
    run(tmp_path, "--max-claims", "3")
    monkeypatch.setitem(prompts.VERSIONS, "judge", "v9")
    assert run(tmp_path, "--resume") == 1  # district fails loudly instead of mixing versions
    assert "re-run this system without --resume" in (tmp_path / "mock/failures.csv").read_text()
    assert run(tmp_path) == 0  # a fresh run is fine
    assert all(v["prompt_versions"]["judge"] == "judge_v9" for v in verdicts(tmp_path))


def test_resume_refuses_changed_rules(tmp_path):
    run(tmp_path, "--max-claims", "3")
    rules = tmp_path / "rules.md"
    rules.write_text("different rules")
    assert run(tmp_path, "--resume", "--rules-file", str(rules)) == 1


def test_finished_raises_on_mismatch(tmp_path):
    p = tmp_path / "v.jsonl"
    write_jsonl_atomic(p, [{"claim_id": "a", "verifier": "passed", "prompt_versions": {"x": 1}}])
    with pytest.raises(ResumeMismatch):
        finished(p, {"x": 2})
    assert list(finished(p, {"x": 1})) == ["a"]


def test_atomic_write_leaves_no_temp_file(tmp_path):
    p = tmp_path / "out.jsonl"
    write_jsonl_atomic(p, [{"a": 1}, {"b": 2}])
    assert p.read_text().count("\n") == 2 and not (tmp_path / "out.jsonl.tmp").exists()


def test_real_run_needs_rules_file(tmp_path, monkeypatch):
    monkeypatch.setitem(adapters.PATHS, "rules", str(tmp_path / "missing.md"))
    with pytest.raises(SystemExit) as e:
        main(["--stage", "mock", "--districts", "9001", "--claims-file", CLAIMS_FILE, "--out", str(tmp_path)])
    assert "--print-rules" in str(e.value)


def test_print_rules(capsys):
    assert main(["--print-rules"]) == 0
    assert "rainfall_normal" in capsys.readouterr().out


def test_rules_file_used_and_stamped(tmp_path):
    rules = tmp_path / "rules.md"
    rules.write_text("team rules v1")
    run(tmp_path, "--rules-file", str(rules))
    assert verdicts(tmp_path)[0]["prompt_versions"] == run_versions("team rules v1\n")


def test_claim_error_does_not_stop_district(tmp_path, monkeypatch):
    import src.agents.run as R
    real = R.check_claim

    def flaky(c, *a, **k):
        if c["claim_id"] == "9001-002":
            raise RuntimeError("rate limit")
        return real(c, *a, **k)
    monkeypatch.setattr(R, "check_claim", flaky)
    assert run(tmp_path) == 0
    vs = {v["claim_id"]: v for v in verdicts(tmp_path)}
    assert len(vs) == 10 and vs["9001-002"]["verifier"] == "error"
    monkeypatch.setattr(R, "check_claim", real)
    run(tmp_path, "--resume")  # resume retries only the errored claim
    assert verdicts(tmp_path)[1]["verifier"] == "passed"


def test_rules_file_from_windows_powershell(tmp_path):
    from src.agents.run import resolve_rules
    from src.agents.contracts import DEFAULT_RULES
    a, b = tmp_path / "utf16.md", tmp_path / "utf8.md"
    a.write_bytes(b"\xff\xfe" + DEFAULT_RULES.replace("\n", "\r\n").encode("utf-16-le"))
    b.write_text(DEFAULT_RULES, encoding="utf-8")
    ra, rb = resolve_rules(str(a), False)[0], resolve_rules(str(b), False)[0]
    assert ra == rb and "rainfall_normal" in ra
    assert run_versions(ra) == run_versions(rb)  # same rules -> same stamp, whatever the encoding



def test_eval_labels_one_per_eval_id(tmp_path):
    from src.agents.run import write_eval_labels
    vs = [{"eval_id": "E1", "claim_id": "a~Ragi", "label": "supported"},
          {"eval_id": "E1", "claim_id": "a~Moth", "label": "contradicted", "reason": "recent_data"},
          {"eval_id": "E2", "claim_id": "b", "label": "supported"},
          {"eval_id": "E3", "claim_id": "c~x", "label": "supported"},
          {"eval_id": "E3", "claim_id": "c~y", "label": "not_enough_evidence"}]
    p = tmp_path / "labels.csv"
    write_eval_labels(p, vs)
    rows = {r.split(",")[0]: r.split(",")[1:3] for r in p.read_text().splitlines()[1:]}
    assert rows == {"E1": ["contradicted", "recent_data"], "E2": ["supported", ""], "E3": ["not_enough_evidence", ""]}
