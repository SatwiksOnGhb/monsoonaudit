"""Runner.

python -m src.agents.run --stage pilot [--resume] [--no-verifier] [--planted]
                         [--districts 577 569] [--rules-file F] [--claims-file F]
                         [--fake-llm] [--max-claims N] [--no-rule-check]
python -m src.agents.run --print-rules > contracts/decision_rules.md   # save built-in copy for team review

Exit code is 1 if any district failed, so scripts and CI notice.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

from . import adapters, prompts
from .contracts import DEFAULT_RULES, check_key
from .llm_client import LLMLogger, load_llm
from .pipeline import check_claim, error_verdict
from .rule_check import RULE_CHECK_VERSION
from .synthesizer import synthesize


class ResumeMismatch(RuntimeError):
    """Old verdicts were made with different prompts or rules; mixing them would spoil results."""


def system_name(no_verifier: bool, planted: bool, no_rule_check: bool = False) -> str:
    return ("agents" + ("_noverifier" if no_verifier else "")
            + ("_norulecheck" if no_rule_check and not no_verifier else "") + ("_planted" if planted else ""))


# ---------------- files ----------------
def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    rows = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Broken line {n} in {p}: {e}") from e
    return rows


def write_jsonl_atomic(p: Path, rows: list[dict]):
    """Write to a temp file, then swap it in, so a crash never leaves a half-written file."""
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def load_claims(code: int, planted: bool, claims_file: str | None) -> list[dict]:
    if claims_file:  # mock testing: one file re-keyed to this district
        rows = adapters.convert_claims(read_jsonl(Path(claims_file)))
        for i, r in enumerate(rows, 1):
            r["census_code_2011"] = code
            r["claim_id"] = f"{code}-{i:03d}"
        return rows
    d = Path(adapters.PATHS["claims_planted" if planted else "claims"])
    rows = adapters.convert_claims(read_jsonl(d / f"{code}.jsonl"))  # Person 3 format -> contract
    ids = [r.get("claim_id") for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate claim_id in {d / f'{code}.jsonl'}")
    for r in rows:
        missing = {"claim_id", "claim_type", "text", "params"} - set(r)
        if missing:
            raise ValueError(f"claim {r.get('claim_id')} is missing {sorted(missing)}")
        r.setdefault("census_code_2011", code)
    return rows


def write_district_result(path: Path, res: dict):
    rows = [r for r in read_jsonl(path)
            if not (r["census_code_2011"] == res["census_code_2011"] and r.get("system") == res["system"])]
    write_jsonl_atomic(path, rows + [res])


def log_failure(path: Path, code, system, err: str):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "census_code_2011", "system", "error"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), code, system, err[:2000]])


# ---------------- rules and versions ----------------
def read_text_any(p: Path) -> str:
    """UTF-8, or UTF-16 (what Windows PowerShell 5 writes with `>`). Line endings normalised."""
    b = p.read_bytes()
    if b[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = b.decode("utf-16")
    else:
        text = b.decode("utf-8-sig")
    return text.replace("\r\n", "\n").strip() + "\n"


def resolve_rules(rules_file: str | None, fake_llm: bool) -> tuple[str, str]:
    """Returns (rules_text, where_from). Real runs must use a team-approved rules file."""
    if rules_file:
        return read_text_any(Path(rules_file)), rules_file
    team = Path(adapters.PATHS["rules"])
    if team.exists():
        return read_text_any(team), str(team)
    if fake_llm:
        return DEFAULT_RULES, "built-in copy (dry run only)"
    raise SystemExit(
        f"No decision rules found at {team}. Real runs need the team-approved rules.\n"
        f"Save the built-in copy for the team to check:  python -m src.agents.run --print-rules > {team}\n"
        "or pass --rules-file PATH.")


def run_versions(rules: str, rule_check: bool = True) -> dict:
    """Stamped on every verdict; --resume refuses to mix verdicts with different stamps."""
    v = {a: prompts.version(a) for a in prompts.VERSIONS}
    v["rules"] = hashlib.sha256(rules.encode("utf-8")).hexdigest()[:12]
    v["rule_check"] = RULE_CHECK_VERSION if rule_check else "off"
    return v


# ---------------- districts ----------------
def current_claims(code: int, args) -> list[dict]:
    claims = load_claims(code, args.planted, args.claims_file)
    return claims[: args.max_claims] if args.max_claims else claims


def load_prior(code: int, args, versions: dict) -> dict:
    """--reuse-from: verdicts of an earlier run (normal run) that the planted run may copy.
    Only claims that are unchanged in the planted file (same claim_id, same type, same params) are
    offered, and only if the earlier verdict was made with the same prompts and rules.
    Planted-modified claims are never reused: they always get a fresh check."""
    root = getattr(args, "reuse_from", None)
    if not root:
        return {}
    old = [v for v in read_jsonl(Path(root) / str(code) / "verdicts_agents.jsonl")
           if v.get("verifier") != "error" and v.get("prompt_versions") == versions]
    old_by_id = {v["claim_id"]: v for v in old}
    plain = {c["claim_id"]: c for c in load_claims(code, False, None)}
    planted = {c["claim_id"]: c for c in current_claims(code, args)}
    prior = {}
    for cid, c in plain.items():
        v, p = old_by_id.get(cid), planted.get(cid)
        if v and p and p.get("claim_type") == c.get("claim_type") and p.get("params") == c.get("params"):
            prior[cid] = v
    return prior


def finished(vpath: Path, versions: dict) -> dict[str, dict]:
    """Finished verdicts that are safe to keep for --resume."""
    old = [v for v in read_jsonl(vpath) if v.get("verifier") != "error"]
    for v in old:
        if v.get("prompt_versions") != versions:
            raise ResumeMismatch(
                "Prompts or rules changed: re-run this system without --resume (old file is overwritten). "
                f"{vpath.name} was made with {v.get('prompt_versions')}, now {versions}.")
    return {v["claim_id"]: v for v in old}


def district_complete(code: int, args, out_root: Path, system: str, versions: dict) -> bool:
    claims = current_claims(code, args)
    done = finished(out_root / str(code) / f"verdicts_{system}.jsonl", versions)
    return bool(claims) and all(c["claim_id"] in done for c in claims)


def run_district(code: int, args, llm, rules: str, versions: dict, out_root: Path, system: str) -> dict:
    claims = current_claims(code, args)
    if not claims:
        raise RuntimeError("no claims file for district")
    vpath = out_root / str(code) / f"verdicts_{system}.jsonl"
    done = finished(vpath, versions) if args.resume else {}
    wanted = [c["claim_id"] for c in claims]
    kept = {cid: v for cid, v in done.items() if cid in wanted}
    write_jsonl_atomic(vpath, [kept[c] for c in wanted if c in kept])

    by_id = {c["claim_id"]: c for c in claims}
    first = {}  # check key -> claim_id whose finished verdict answers it
    for cid, v in kept.items():
        if v.get("verifier") != "error" and not v.get("reused_from"):
            first.setdefault(check_key(by_id[cid]), cid)

    prior = load_prior(code, args, versions) if not args.no_reuse else {}
    for c in claims:
        if c["claim_id"] in kept:
            continue
        k = check_key(c)
        if c["claim_id"] in prior:  # unchanged by the plant: same claim, same evidence, same rules
            src = prior[c["claim_id"]]
            kept[c["claim_id"]] = {**src, "system": system, "reused_from": "normal:" + src["claim_id"],
                                   "seconds": 0.0}
            write_jsonl_atomic(vpath, [kept[cid] for cid in wanted if cid in kept])
            print(f"  {c['claim_id']:>10}  {src['label']:<20} reused from normal run")
            continue
        if not args.no_reuse and k in first:  # same evidence question already answered in this district
            src = kept[first[k]]
            kept[c["claim_id"]] = {**src, "claim_id": c["claim_id"], "reused_from": first[k], "seconds": 0.0}
            write_jsonl_atomic(vpath, [kept[cid] for cid in wanted if cid in kept])
            print(f"  {c['claim_id']:>10}  {src['label']:<20} reused from {first[k]}")
            continue
        try:
            v = check_claim(c, llm, rules, system, use_verifier=not args.no_verifier,
                            use_rule_check=not args.no_rule_check)
        except Exception as e:  # one bad claim never stops the district
            v = error_verdict(c, system, e)
            if args.verbose:
                traceback.print_exc()
        v.prompt_versions = versions
        kept[c["claim_id"]] = v.model_dump()
        if v.verifier != "error":
            first.setdefault(k, c["claim_id"])
        # Saved after every claim, so --resume loses at most one claim's work.
        write_jsonl_atomic(vpath, [kept[cid] for cid in wanted if cid in kept])
        print(f"  {v.claim_id:>10}  {v.label:<20} verifier={v.verifier:<8} rounds={v.rounds}")

    verdicts = [kept[cid] for cid in wanted]
    res = synthesize({c["claim_id"]: c for c in claims}, verdicts, llm, args.stage, system, code)
    res["claim_errors"] = sum(v.get("verifier") == "error" for v in verdicts)
    res["checks_run"] = sum(not v.get("reused_from") for v in verdicts)
    res["prompt_versions"] = versions
    return res


def run_eval(args, llm, rules: str, versions: dict, out_root: Path, system: str) -> int:
    """Run every claim in the shared evaluation file (all districts) into one verdicts file.
    No district drafts. --resume skips eval claims already done."""
    rows = read_jsonl(Path(args.eval))
    claims = adapters.convert_claims(rows)
    missing = [r.get("eval_id") for r in rows if r.get("rule_type") and r.get("check_status") != "not_checkable"
               and not any(c.get("eval_id") == r.get("eval_id") for c in claims)]
    if missing:
        print(f"warning: {len(missing)} eval rows produced no claim: {missing[:5]}")
    vpath = out_root / f"verdicts_{system}.jsonl"
    done = finished(vpath, versions) if args.resume else {}
    order = [c["claim_id"] for c in claims]
    kept = {cid: v for cid, v in done.items() if cid in set(order)}
    first = {}
    by_id = {c["claim_id"]: c for c in claims}
    for cid, v in kept.items():
        if not v.get("reused_from"):
            first.setdefault((by_id[cid]["census_code_2011"], check_key(by_id[cid])), cid)
    t0 = time.time()
    for i, c in enumerate(claims, 1):
        if c["claim_id"] in kept:
            continue
        k = (c["census_code_2011"], check_key(c))
        if not args.no_reuse and k in first:
            src = kept[first[k]]
            kept[c["claim_id"]] = {**src, "claim_id": c["claim_id"], "eval_id": c.get("eval_id"),
                                   "reused_from": first[k], "seconds": 0.0}
        else:
            try:
                v = check_claim(c, llm, rules, system, use_verifier=not args.no_verifier,
                                use_rule_check=not args.no_rule_check)
            except Exception as e:
                v = error_verdict(c, system, e)
                v.eval_id = c.get("eval_id")
            v.prompt_versions = versions
            kept[c["claim_id"]] = v.model_dump()
            if v.verifier != "error":
                first.setdefault(k, c["claim_id"])
        write_jsonl_atomic(vpath, [kept[x] for x in order if x in kept])
        v = kept[c["claim_id"]]
        print(f"  [{i}/{len(claims)}] {v.get('eval_id')} {c['claim_id'][:45]:<45} {v['label']:<20} "
              f"{v.get('verifier')} {round(time.time() - t0)}s")
    errors = sum(kept[x].get("verifier") == "error" for x in order if x in kept)
    write_eval_labels(out_root / f"eval_labels_{system}.csv", [kept[x] for x in order if x in kept])
    print(f"done. {len(kept)}/{len(claims)} eval checks, {errors} errors -> {vpath}")
    return 1 if errors else 0


def write_eval_labels(path: Path, verdicts: list[dict]):
    """One label per eval_id (a delay-advice claim naming several crops is checked once per crop):
    contradicted if any crop is, supported if all are, else not_enough_evidence."""
    groups: dict = {}
    for v in verdicts:
        groups.setdefault(v.get("eval_id"), []).append(v)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["eval_id", "label", "reason", "n_checks", "claim_ids"])
        for eid, vs in groups.items():
            c = [v for v in vs if v["label"] == "contradicted"]
            if c:
                lab, reason = "contradicted", c[0].get("reason") or ""
            elif all(v["label"] == "supported" for v in vs):
                lab, reason = "supported", ""
            else:
                lab, reason = "not_enough_evidence", ""
            w.writerow([eid, lab, reason, len(vs), ";".join(v["claim_id"] for v in vs)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Agent system runner (Person 4)")
    ap.add_argument("--stage", help="pilot, core, extended, or mock")
    ap.add_argument("--resume", action="store_true", help="skip claims already done")
    ap.add_argument("--no-verifier", action="store_true", help="ablation system: Judge output is final")
    ap.add_argument("--no-rule-check", action="store_true",
                    help="ablation: Verifier uses only the LLM for rule logic (no code rule check)")
    ap.add_argument("--planted", action="store_true", help="use planted claims")
    ap.add_argument("--districts", nargs="*", type=int, help="override the stage's district list")
    ap.add_argument("--rules-file", help="team-approved decision rules (default contracts/decision_rules.md)")
    ap.add_argument("--claims-file", help="use one claims file for every district (mock testing)")
    ap.add_argument("--eval", help="run the shared evaluation claims file (all districts) into <out>/eval/")
    ap.add_argument("--reuse-from", help="earlier run folder (<out>/<stage>) whose verdicts unchanged claims may copy (planted run)")
    ap.add_argument("--no-reuse", action="store_true", help="check every claim even if an identical check was done")
    ap.add_argument("--max-claims", type=int, help="only the first N claims per district")
    ap.add_argument("--fake-llm", action="store_true", help="scripted LLM: dry run with no API key")
    ap.add_argument("--out", default=None, help="outputs root (default from adapters.PATHS)")
    ap.add_argument("--print-rules", action="store_true", help="print the built-in rules copy and exit")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    if args.print_rules:
        print(DEFAULT_RULES)
        return 0
    if args.eval:
        args.stage = args.stage or "eval"
        if adapters.tools_backend() == "p2":
            os.environ.setdefault("AGENT_P2_DATA", "data/p2_eval")
    if not args.stage:
        ap.error("--stage is required")

    rules, rules_from = resolve_rules(args.rules_file, args.fake_llm)
    versions = run_versions(rules, rule_check=not (args.no_rule_check or args.no_verifier))
    system = system_name(args.no_verifier, args.planted, args.no_rule_check)
    out_root = Path(args.out or adapters.PATHS["outputs"]) / args.stage
    out_root.mkdir(parents=True, exist_ok=True)
    if args.fake_llm:
        from .fake_llm import make_fake_llm
        llm = make_fake_llm()
    else:
        llm = load_llm()
    llm.logger = LLMLogger(out_root / "llm_log.csv", stage=args.stage, system=system)
    if args.eval:
        print(f"system={system} eval={args.eval} tools={adapters.tools_backend()} "
              f"data={os.environ.get('AGENT_P2_DATA')} versions={versions}")
        rc = run_eval(args, llm, rules, versions, out_root, system)
        from .cost import summary
        summary(out_root / "llm_log.csv", system=system)
        return rc
    codes = args.districts or adapters.list_districts(args.stage)
    results_path = out_root / "district_results.jsonl"
    done_districts = {(r["census_code_2011"], r.get("system")) for r in read_jsonl(results_path)}

    print(f"system={system} stage={args.stage} tools={adapters.tools_backend()} districts={len(codes)} "
          f"rules={rules_from} versions={versions}")
    failed = 0
    for code in codes:
        try:
            if args.resume and (code, system) in done_districts and \
                    district_complete(code, args, out_root, system, versions):
                print(f"[{code}] already done, skipping")
                continue
            print(f"[{code}]")
            t0 = time.time()
            res = run_district(code, args, llm, rules, versions, out_root, system)
            res["seconds"] = round(time.time() - t0, 1)
            write_district_result(results_path, res)
            print(f"[{code}] freshness={res['freshness_score']} confidence={res['confidence']} "
                  f"S/C/N={res['supported']}/{res['contradicted']}/{res['not_enough_evidence']} "
                  f"errors={res['claim_errors']} {res['seconds']}s")
        except Exception as e:
            failed += 1
            log_failure(out_root / "failures.csv", code, system, f"{type(e).__name__}: {e}")
            print(f"[{code}] FAILED: {e}")
    share = failed / len(codes) if codes else 0
    print(f"done. failed districts: {failed}/{len(codes)} ({share:.0%})"
          + ("  <-- above the 5% limit" if share > 0.05 else ""))
    from .cost import summary
    summary(out_root / "llm_log.csv", system=system)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
