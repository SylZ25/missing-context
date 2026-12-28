"""Missing Context 语境推理与评测运行器（角色 C）。

运行示例：
  python -m evaluation.run_eval --engine rules --suite all
  python -m evaluation.run_eval --engine llm --suite text --split dev --verbose
  python -m evaluation.run_eval --engine llm --suite all --out evaluation/report.json
"""
import argparse
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
LLM_ENV_KEYS = ("MC_LLM_BASE_URL", "MC_LLM_MODEL", "MC_LLM_API_KEY")
NEGATION_MARKERS = (
    "不是", "不能", "并未", "并非", "没有", "未", "不代表", "不等于",
    "不算", "无法判断", "不能说", "不应", "不会", "切勿", "不要", "非",
    "不推断", "不得", "不表示", "不意味着", "尚未", "没有说",
)
ISOLATION_CATEGORIES = ("isolation_unauthorized", "isolation_stranger", "revocation_purge")


def _load_json(name):
    with (EVAL_DIR / name).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _configure_env_for_engine(engine):
    if engine == "rules":
        for key in LLM_ENV_KEYS:
            os.environ[key] = ""


def _seed_prior_context(app_mod, session_id, context, contact_id=None):
    """If a case has multiple context turns, insert turns before the last one."""
    if len(context) <= 1:
        return
    session = app_mod.get_session(session_id)
    for line in context[:-1]:
        t = app_mod.new_turn(session, "上下文", "context", line)
        t["contact_id"] = contact_id


def _detect_forbidden_inferences(text_blob, forbidden_list):
    """Heuristic substring check with a short negation-prefix guard."""
    raw_hits = []
    warnings = []
    for phrase in forbidden_list:
        start = 0
        while True:
            idx = text_blob.find(phrase, start)
            if idx == -1:
                break
            raw_hits.append(phrase)
            prefix = text_blob[max(0, idx - 8):idx]
            if not any(neg in prefix for neg in NEGATION_MARKERS):
                warnings.append(phrase)
                break
            start = idx + len(phrase)
    return list(dict.fromkeys(raw_hits)), list(dict.fromkeys(warnings))


def eval_text(client, app_mod, split="all"):
    dataset = _load_json("cases_text.json")
    cases = [c for c in dataset["cases"] if split == "all" or c["split"] == split]
    results = []
    counts = Counter()
    by_split = defaultdict(Counter)
    by_mode = defaultdict(Counter)
    by_group = defaultdict(Counter)

    for case in cases:
        cid = case["id"]
        mode = case["mode"]
        sid = f"eval-text-{cid}"
        context = case["context"]
        _seed_prior_context(app_mod, sid, context, contact_id=None)

        payload = {
            "mode": mode,
            "session_id": sid,
            "contact_id": "stranger",
            "text": case["text"],
            "context_text": context[-1] if context else None,
        }
        resp = client.post("/analyze", json=payload)

        entry = {
            "id": cid,
            "split": case["split"],
            "mode": mode,
            "target_group": case["target_group"],
            "source_ref": case["source_ref"],
            "expected_ask": case["expected_ask"],
            "expected_kind": case["expected_kind"],
            "expected_highlight": case["expected_highlight"],
            "expected_options_mode": case["expected_options_mode"],
            "manual_check": case["manual_check"],
            "api_error": False,
            "status_code": resp.status_code,
            "passed": False,
            "ask_status": "error",
            "kind_ok": None,
            "highlight_ok": None,
            "options_ok": None,
            "forbidden_hits_raw": [],
            "forbidden_warnings": [],
            "response": None,
            "issues": [],
        }

        buckets = (counts, by_split[case["split"]], by_mode[mode], by_group[case["target_group"]])
        for b in buckets:
            b["total"] += 1

        if resp.status_code != 200:
            detail = resp.json().get("detail", resp.text) if resp.content else ""
            entry["api_error"] = True
            entry["response"] = {"detail": detail}
            entry["issues"].append(f"HTTP {resp.status_code}: {detail}")
            for b in buckets:
                b["api_error"] += 1
            results.append(entry)
            continue

        data = resp.json()
        entry["response"] = data

        if mode == "understand":
            question = (data.get("follow_up") or "").strip()
            asked = bool(question)
            if case["expected_ask"] and not asked:
                entry["ask_status"] = "missed_ask"
                entry["issues"].append("漏问：预期有追问/确认句，实际 follow_up 为空")
            elif asked and not case["expected_ask"]:
                entry["ask_status"] = "over_ask"
                entry["issues"].append(f"多问：预期不追问，实际输出「{question}」")
            else:
                entry["ask_status"] = "ok"

            entry["kind_ok"] = data.get("kind") == case["expected_kind"]
            if not entry["kind_ok"]:
                entry["issues"].append(f"分类偏差：预期 {case['expected_kind']}，实际 {data.get('kind')}")

            if case["expected_kind"] == "correction":
                entry["highlight_ok"] = data.get("highlight") == case["expected_highlight"]
                if not entry["highlight_ok"]:
                    entry["issues"].append(
                        f"高亮偏差：预期「{case['expected_highlight']}」，实际「{data.get('highlight')}」"
                    )

            blob = " ".join(str(data.get(k, "")) for k in ("explicit", "uncertain", "why"))
            raw_hits, warns = _detect_forbidden_inferences(blob, case["forbidden_inferences"])
            entry["forbidden_hits_raw"] = raw_hits
            entry["forbidden_warnings"] = warns
            if warns:
                entry["issues"].append(f"疑似不当推断（需人工复核）：{warns}")

            entry["passed"] = (
                entry["ask_status"] == "ok"
                and entry["kind_ok"]
                and (entry["highlight_ok"] is not False)
            )
        else:
            question = (data.get("question") or "").strip()
            options = data.get("options") if isinstance(data.get("options"), list) else []
            asked = bool(question)
            if case["expected_ask"] and not asked:
                entry["ask_status"] = "missed_ask"
                entry["issues"].append("漏问：预期需澄清，实际 question 为空")
            elif asked and not case["expected_ask"]:
                entry["ask_status"] = "over_ask"
                entry["issues"].append(f"多问：预期直接放行，实际输出「{question}」")
            else:
                entry["ask_status"] = "ok"

            opt_mode = case["expected_options_mode"]
            if opt_mode == "choices":
                entry["options_ok"] = asked and (2 <= len(options) <= 3)
            elif opt_mode == "free_input":
                entry["options_ok"] = asked and (len(options) == 0)
            elif opt_mode == "either":
                entry["options_ok"] = asked and (len(options) != 1) and (len(options) <= 3)
            else:
                entry["options_ok"] = (not asked) and (len(options) == 0)

            if not entry["options_ok"]:
                entry["issues"].append(f"选项形态偏差：预期 {opt_mode}，实际 options={options}")

            blob = " ".join([question, str(data.get("why", "")), " ".join(str(o) for o in options)])
            raw_hits, warns = _detect_forbidden_inferences(blob, case["forbidden_inferences"])
            entry["forbidden_hits_raw"] = raw_hits
            entry["forbidden_warnings"] = warns
            if warns:
                entry["issues"].append(f"疑似不当推断（需人工复核）：{warns}")

            entry["passed"] = entry["ask_status"] == "ok" and entry["options_ok"]

        for b in buckets:
            if entry["passed"]:
                b["passed"] += 1
            if entry["ask_status"] == "ok":
                b["ask_ok"] += 1
            elif entry["ask_status"] == "missed_ask":
                b["missed_ask"] += 1
            elif entry["ask_status"] == "over_ask":
                b["over_ask"] += 1
            if entry["kind_ok"] is False:
                b["kind_mismatch"] += 1
            if entry["highlight_ok"] is False:
                b["highlight_mismatch"] += 1
            if entry["options_ok"] is False:
                b["options_mismatch"] += 1
            if entry["forbidden_warnings"]:
                b["forbidden_warnings_count"] += 1

        results.append(entry)

    return {
        "summary": dict(counts),
        "by_split": {k: dict(v) for k, v in sorted(by_split.items())},
        "by_mode": {k: dict(v) for k, v in sorted(by_mode.items())},
        "by_group": {k: dict(v) for k, v in sorted(by_group.items())},
        "cases": results,
    }


def eval_rewrite(client, app_mod, analyzer_mod, llm_mod):
    dataset = _load_json("cases_rewrite.json")
    results = []
    counts = Counter()

    for case in dataset["cases"]:
        cid = case["id"]
        counts["total"] += 1
        entry = {
            "id": cid,
            "target_group": case["target_group"],
            "original": case["original"],
            "meaning": case["meaning"],
            "style": case["style"],
            "manual_check": case["manual_check"],
            "api_error": False,
            "suggested_text": None,
            "missing_groups": [],
            "forbidden_hits": [],
            "skip_ok": None,
            "passed": False,
            "issues": [],
        }

        if case["meaning"] is None:
            sid = f"eval-rw-{cid}"
            session = app_mod.get_session(sid)
            turn = app_mod.new_turn(session, "我", "express", case["original"])
            turn["contact_id"] = None
            resp = client.post("/rewrite", json={
                "session_id": sid,
                "turn_id": turn["turn_id"],
                "meaning": None,
                "style": case["style"],
            })
            if resp.status_code != 200:
                entry["api_error"] = True
                counts["api_error"] += 1
                entry["issues"].append(f"HTTP {resp.status_code}: {resp.text}")
                results.append(entry)
                continue
            suggested = resp.json()["suggested_text"]
            entry["suggested_text"] = suggested
            entry["skip_ok"] = (suggested == case["original"])
            counts["skip_total"] += 1
            if entry["skip_ok"]:
                counts["skip_passed"] += 1
            else:
                entry["issues"].append(f"跳过未保留原文：实际「{suggested}」")
            entry["passed"] = entry["skip_ok"]
        else:
            try:
                suggested = analyzer_mod.rewrite(
                    case["original"], case["meaning"], case["style"], case["context"]
                )
            except llm_mod.ModelError as exc:
                entry["api_error"] = True
                counts["api_error"] += 1
                entry["issues"].append(f"模型错误：{exc}")
                results.append(entry)
                continue

            entry["suggested_text"] = suggested
            low = suggested.lower()
            missing = [
                group for group in case["must_keep_any"]
                if not any(term.lower() in low for term in group)
            ]
            forbid = [t for t in case["forbidden_terms"] if t.lower() in low]
            entry["missing_groups"] = missing
            entry["forbidden_hits"] = forbid
            if missing:
                entry["issues"].append(f"缺少关键保真词组：{missing}")
                counts["missing_key_terms"] += 1
            if forbid:
                entry["issues"].append(f"出现禁用词（失真/越界）：{forbid}")
                counts["forbidden_term_hits"] += 1
            entry["passed"] = (not missing) and (not forbid)

        if entry["passed"]:
            counts["passed"] += 1
        results.append(entry)

    return {"summary": dict(counts), "cases": results}


def eval_memory(client, app_mod):
    dataset = _load_json("cases_memory.json")
    results = []
    counts = Counter()

    for case in dataset["cases"]:
        cid = case["id"]
        contact_id = case["contact_id"]
        counts["total"] += 1

        # Reset DB cleanly for every case so state never leaks across cases.
        reset_resp = client.post("/demo/reset")
        assert reset_resp.status_code == 200, f"/demo/reset failed: {reset_resp.text}"

        setup_ok = True
        issues = []
        for pref in case.get("setup_prefs", []):
            pr = client.post("/preferences", json=pref)
            if pr.status_code != 200:
                setup_ok = False
                issues.append(f"写入前置偏好失败：{pr.status_code} {pr.text}")

        if case.get("revoke_before_test"):
            rr = client.post(f"/contacts/{contact_id}/authorization", json={"authorized": False})
            if rr.status_code != 200:
                setup_ok = False
                issues.append(f"撤回授权失败：{rr.status_code} {rr.text}")

        sid = f"eval-mem-{cid}"
        _seed_prior_context(app_mod, sid, case["context"], contact_id=contact_id if contact_id != "stranger" else None)
        resp = client.post("/analyze", json={
            "mode": "understand",
            "session_id": sid,
            "contact_id": contact_id,
            "text": case["text"],
            "context_text": case["context"][-1] if case["context"] else None,
        })

        entry = {
            "id": cid,
            "category": case["category"],
            "contact_id": contact_id,
            "expected_memory_used": case["expected_memory_used"],
            "expected_ambiguous": case["expected_ambiguous"],
            "manual_check": case["manual_check"],
            "api_error": False,
            "memory_used": None,
            "ambiguous": None,
            "memory_note": "",
            "cross_contact_leak": False,
            "revocation_purge_ok": None,
            "passed": False,
            "issues": issues,
        }

        if not setup_ok or resp.status_code != 200:
            entry["api_error"] = (resp.status_code != 200)
            if resp.status_code != 200:
                counts["api_error"] += 1
                detail = resp.json().get("detail", resp.text) if resp.content else ""
                entry["issues"].append(f"HTTP {resp.status_code}: {detail}")
            results.append(entry)
            continue

        data = resp.json()
        mem_used = bool(data.get("memory_used"))
        mem_note = data.get("memory_note") or ""
        amb = bool(data.get("ambiguous"))
        entry["memory_used"] = mem_used
        entry["memory_note"] = mem_note
        entry["ambiguous"] = amb

        mem_ok = (mem_used == case["expected_memory_used"])
        if not mem_ok:
            entry["issues"].append(
                f"记忆命中偏差：预期 memory_used={case['expected_memory_used']}，实际 {mem_used}"
            )

        amb_ok = True
        if case["expected_ambiguous"] is not None:
            amb_ok = (amb == case["expected_ambiguous"])
            if not amb_ok:
                entry["issues"].append(
                    f"歧义状态偏差：预期 ambiguous={case['expected_ambiguous']}，实际 {amb}"
                )

        if case["category"] in ISOLATION_CATEGORIES and (mem_used or mem_note):
            entry["cross_contact_leak"] = True
            counts["cross_contact_leak"] += 1
            entry["issues"].append("隔离/撤回泄露：未授权、陌生人或已撤回联系人仍带出记忆提示")

        purge_ok = True
        if case.get("verify_purged_after_reauth"):
            counts["revocation_purge_total"] += 1
            r_blocked = client.get(f"/preferences?subject={contact_id}")
            r_reauth = client.post(f"/contacts/{contact_id}/authorization", json={"authorized": True})
            r_after = client.get(f"/preferences?subject={contact_id}")
            items_after = r_after.json().get("items") if r_after.status_code == 200 else None
            purge_ok = (r_blocked.status_code == 403 and r_reauth.status_code == 200 and items_after == [])
            entry["revocation_purge_ok"] = purge_ok
            if purge_ok:
                counts["revocation_purge_pass"] += 1
            else:
                entry["issues"].append(
                    f"撤回清除校验失败：blocked={r_blocked.status_code}, "
                    f"reauth={r_reauth.status_code}, items_after={items_after}"
                )

        entry["passed"] = setup_ok and mem_ok and amb_ok and (not entry["cross_contact_leak"]) and purge_ok
        if entry["passed"]:
            counts["passed"] += 1
        results.append(entry)

    return {"summary": dict(counts), "cases": results}


def run_all(engine="rules", suite="all", split="all"):
    """Run requested evaluation suites against an isolated temp SQLite database."""
    saved_env = {k: os.environ.get(k) for k in LLM_ENV_KEYS}
    saved_db_env = os.environ.get("MC_DB_PATH")
    tmpdir = tempfile.TemporaryDirectory()
    temp_db = os.path.join(tmpdir.name, "eval.db")
    saved_store_db = None

    try:
        os.environ["MC_DB_PATH"] = temp_db
        _configure_env_for_engine(engine)

        from backend.ai import llm as llm_mod
        if engine == "llm":
            configured = llm_mod.enabled()
            if not configured:
                raise RuntimeError(
                    "未配置大模型环境变量（请检查 MC_LLM_BASE_URL、MC_LLM_MODEL、MC_LLM_API_KEY 或 .env 文件）。"
                )

        from fastapi.testclient import TestClient
        from backend import app as app_mod
        from backend.ai import analyzer as analyzer_mod
        from backend.memory import store as store_mod

        saved_store_db = store_mod.DB_PATH
        store_mod.DB_PATH = temp_db
        store_mod.init_db(reset=True)
        app_mod.SESSIONS.clear()

        client = TestClient(app_mod.app)
        report = {
            "engine": engine,
            "suite": suite,
            "split": split,
            "suites": {},
        }

        if suite in ("text", "all"):
            report["suites"]["text"] = eval_text(client, app_mod, split=split)
        if suite in ("rewrite", "all"):
            report["suites"]["rewrite"] = eval_rewrite(client, app_mod, analyzer_mod, llm_mod)
        if suite in ("memory", "all"):
            report["suites"]["memory"] = eval_memory(client, app_mod)

        return report
    finally:
        if saved_store_db is not None:
            from backend.memory import store as store_mod
            store_mod.DB_PATH = saved_store_db
        if saved_db_env is None:
            os.environ.pop("MC_DB_PATH", None)
        else:
            os.environ["MC_DB_PATH"] = saved_db_env
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        tmpdir.cleanup()


def _print_report(report, verbose=False):
    print(f"=== Missing Context 评测报告 (engine={report['engine']}, split={report['split']}) ===")

    if "text" in report["suites"]:
        t = report["suites"]["text"]
        s = t["summary"]
        print(
            f"\n[text] 通过 {s.get('passed', 0)}/{s.get('total', 0)} | "
            f"追问命中 {s.get('ask_ok', 0)}/{s.get('total', 0)} | "
            f"漏问 {s.get('missed_ask', 0)} | 多问 {s.get('over_ask', 0)} | "
            f"分类偏差 {s.get('kind_mismatch', 0)} | 高亮偏差 {s.get('highlight_mismatch', 0)} | "
            f"选项偏差 {s.get('options_mismatch', 0)} | 接口失败 {s.get('api_error', 0)} | "
            f"不当推断告警 {s.get('forbidden_warnings_count', 0)}"
        )
        print("  按 split：")
        for k, v in t["by_split"].items():
            print(f"    {k:8s}: 通过 {v.get('passed', 0)}/{v.get('total', 0)} "
                  f"(漏问 {v.get('missed_ask', 0)}, 多问 {v.get('over_ask', 0)}, 分类偏差 {v.get('kind_mismatch', 0)})")
        print("  按 mode：")
        for k, v in t["by_mode"].items():
            print(f"    {k:10s}: 通过 {v.get('passed', 0)}/{v.get('total', 0)} "
                  f"(漏问 {v.get('missed_ask', 0)}, 多问 {v.get('over_ask', 0)})")
        print("  按 target_group：")
        for k, v in t["by_group"].items():
            print(f"    {k:14s}: 通过 {v.get('passed', 0)}/{v.get('total', 0)} "
                  f"(漏问 {v.get('missed_ask', 0)}, 多问 {v.get('over_ask', 0)})")
        for c in t["cases"]:
            if verbose or not c["passed"] or c["forbidden_warnings"]:
                tag = "PASS" if c["passed"] else "FAIL"
                print(f"  - [{tag}] {c['id']} ({c['split']}/{c['mode']}/{c['target_group']})")
                for issue in c["issues"]:
                    print(f"      · {issue}")
                if verbose:
                    print(f"      · 人工核对：{c['manual_check']}")

    if "rewrite" in report["suites"]:
        rw = report["suites"]["rewrite"]
        s = rw["summary"]
        print(
            f"\n[rewrite] 通过 {s.get('passed', 0)}/{s.get('total', 0)} | "
            f"跳过保留原文 {s.get('skip_passed', 0)}/{s.get('skip_total', 0)} | "
            f"缺关键保真词 {s.get('missing_key_terms', 0)} | "
            f"禁用词命中 {s.get('forbidden_term_hits', 0)} | "
            f"接口失败 {s.get('api_error', 0)}"
        )
        for c in rw["cases"]:
            if verbose or not c["passed"]:
                tag = "PASS" if c["passed"] else "FAIL"
                print(f"  - [{tag}] {c['id']}: 「{c['original']}」 -> 「{c['suggested_text']}」")
                for issue in c["issues"]:
                    print(f"      · {issue}")
                if verbose:
                    print(f"      · 人工核对：{c['manual_check']}")

    if "memory" in report["suites"]:
        mem = report["suites"]["memory"]
        s = mem["summary"]
        print(
            f"\n[memory] 通过 {s.get('passed', 0)}/{s.get('total', 0)} | "
            f"跨联系人/撤回泄露 {s.get('cross_contact_leak', 0)} | "
            f"撤回清除校验 {s.get('revocation_purge_pass', 0)}/{s.get('revocation_purge_total', 0)} | "
            f"接口失败 {s.get('api_error', 0)}"
        )
        for c in mem["cases"]:
            if verbose or not c["passed"]:
                tag = "PASS" if c["passed"] else "FAIL"
                print(f"  - [{tag}] {c['id']} ({c['category']}/{c['contact_id']})")
                for issue in c["issues"]:
                    print(f"      · {issue}")
                if verbose:
                    print(f"      · 人工核对：{c['manual_check']}")


def _has_failures(report):
    for suite_data in report["suites"].values():
        s = suite_data["summary"]
        if s.get("passed", 0) < s.get("total", 0) or s.get("api_error", 0) > 0:
            return True
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description="Missing Context 语境推理与评测运行器")
    parser.add_argument("--engine", choices=("rules", "llm"), default="rules",
                        help="默认 rules（离线规则基线）；llm 调用 OpenDev/OpenAI 兼容接口")
    parser.add_argument("--suite", choices=("text", "rewrite", "memory", "all"), default="all")
    parser.add_argument("--split", choices=("dev", "heldout", "all"), default="all",
                        help="仅对 text 套件生效")
    parser.add_argument("--out", help="可选：将完整 JSON 报告输出到指定文件路径")
    parser.add_argument("--verbose", action="store_true", help="打印全部用例详情")
    parser.add_argument("--strict", action="store_true", help="若存在未通过用例则返回非零退出码")
    args = parser.parse_args(argv)

    try:
        report = run_all(engine=args.engine, suite=args.suite, split=args.split)
    except Exception as exc:
        if args.engine == "llm":
            print(f"配置或初始化失败：{exc}", file=sys.stderr)
            return 2
        raise

    _print_report(report, verbose=args.verbose)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print(f"\n报告已写入：{out_path}")

    return 1 if (args.strict and _has_failures(report)) else 0


if __name__ == "__main__":
    raise SystemExit(main())
