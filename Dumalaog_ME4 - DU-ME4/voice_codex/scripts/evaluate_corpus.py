"""Run a reproducible 50-query ME4 corpus and web-search evaluation.

This is an evidence-oriented smoke/evaluation harness, not a claim of human
judged answer quality. Local cases require nonzero retrieved evidence and a
small expected-term check; web cases require returned source links. The full
responses and task snapshots are retained for manual review.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


@dataclass(frozen=True, slots=True)
class EvalCase:
    case_id: int
    kind: str
    prompt: str
    expected: tuple[str, ...] = ()
    any_groups: tuple[tuple[str, ...], ...] = ()
    route: str = "chat"


def _local(case_id: int, prompt: str, *expected: str, any_groups: tuple[tuple[str, ...], ...] = ()) -> EvalCase:
    return EvalCase(case_id, "local", prompt, expected, any_groups)


def _web(case_id: int, prompt: str, route: str = "chat") -> EvalCase:
    return EvalCase(case_id, "web", prompt, route=route)


CASES: tuple[EvalCase, ...] = (
    _local(1, "Which institution owns the hypothetical organizational chart?", "University of Applied Intelligence"),
    _local(2, "What effective academic year is stated on the organizational chart?", "2027–2028", any_groups=(("2027-2028", "2027–2028"),)),
    _local(3, "Who is the Chancellor in the organizational chart?", "Amara V. Reyes"),
    _local(4, "Who is the Vice Chancellor for Research and Innovation?", "Kenji T. Alvarez"),
    _local(5, "Who is the Dean of the School of Computing and AI?", "Lorraine P. Bautista"),
    _local(6, "Who chairs the NLP and Speech department?", "Wafa H. Delgado"),
    _local(7, "How many total units does the BS Applied Intelligence curriculum contain?", "152 units"),
    _local(8, "How many total courses are listed in the BS Applied Intelligence curriculum?", "51 courses"),
    _local(9, "What is the normal duration of the BS Applied Intelligence program?", "four (4) years", "eight (8) semesters"),
    _local(10, "Which two courses make up the capstone sequence?", "CAP 301", "CAP 401"),
    _local(11, "How many supervised industry hours are required for AI 405?", "240", "AI 405"),
    _local(12, "What semester GWA is required for retention in major courses?", "2.25"),
    _local(13, "What is the prerequisite for AI 305?", "AI 301"),
    _local(14, "What is the prerequisite for AI 402?", "AI 306"),
    _local(15, "What is the prerequisite for AI 407?", "GE 108"),
    _local(16, "How many branches are in the fictional 7-Eleven branch directory?", "88 branches"),
    _local(17, "How many branches and 24/7 stores are listed for Luzon?", "48", "35"),
    _local(18, "How many branches and 24/7 stores are listed for Visayas?", "26", "16"),
    _local(19, "How many branches and 24/7 stores are listed for Mindanao?", "14", "13"),
    _local(20, "What is the total number of 24/7 stores in the branch directory?", "64"),
    _local(21, "What are the store code and manager for San Juan Corner?", "PHB-5524", "Glenn Borja"),
    _local(22, "What are the store code and manager for Lapu-Lapu Square?", "PHM-2640", "Armand Quintos"),
    _local(23, "What are the store code and manager for Ozamiz Square?", "PHV-4315", "Trisha Pascual"),
    _local(24, "What are the store code and manager for Cagayan de Oro Hub?", "PHS-2664", "Dennis Torres"),
    _local(25, "What are the store code and manager for Mandaue Junction?", "PHC-3538", "Glenn Rivera"),
    _local(26, "What store code is stated for the 7-Eleven inventory workbook?", "SE7-STORE-001"),
    _local(27, "What address is stated for the 7-Eleven San Juan Corner inventory store?", "70 Aguinaldo Hwy"),
    _local(28, "What are the SKU and unit price for Coca-Cola Can 330ml in the 7-Eleven inventory?", "SE7-BESO-0001", "45.43"),
    _local(29, "What are the SKU and unit price for Pepsi Bottle 1.5L in the 7-Eleven inventory?", "SE7-BESO-0002", "37.82"),
    _local(30, "Which supplier ID is assigned to Coca-Cola Can 330ml in the 7-Eleven inventory?", "SUP-005"),
    _local(31, "What store code is stated for Mighty Mart?", "MM-STORE-001"),
    _local(32, "What address is stated for Mighty Mart?", "456 Katipunan Ave"),
    _local(33, "What catalog size is stated for Mighty Mart?", "1395"),
    _local(34, "How many Mighty Mart products are shared with 7-Eleven?", "1116"),
    _local(35, "How many Mighty Mart products are exclusives?", "279"),
    _local(36, "What overlap share is stated for Mighty Mart?", "80%"),
    _local(37, "Compare the store codes stated by the 7-Eleven and Mighty Mart workbooks.", "SE7-STORE-001", "MM-STORE-001"),
    _local(38, "Which rival store is named in the Mighty Mart workbook?", "7-Eleven", "SE7-STORE-001"),
    _local(39, "Which supplied source explicitly says its names, contacts, addresses, and codes are fictional?", "fictional"),
    _local(40, "Compare the operating hours stated for the 7-Eleven store and Mighty Mart.", "24/7", "6:00 AM"),
    _web(41, "Search the web for the official PyMuPDF documentation."),
    _web(42, "Search the web for the official Python zipfile documentation."),
    _web(43, "Search the web for official Raspberry Pi documentation."),
    _web(44, "Search the web for official Tailscale Funnel documentation."),
    _web(45, "Search the web for current research on retrieval augmented generation benchmarks."),
    _web(46, "Search the web for the official OpenAI Responses API documentation."),
    _web(47, "Search the web for current Qwen3 documentation or model information."),
    _web(48, "Search the web for the current weather in Manila."),
    _web(49, "Search the web for official Office Open XML documentation."),
    _web(50, "Search the web for current Philippine Stock Exchange market data.", route="search"),
)


def _json_request(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if body is not None else {}
    request = Request(url, data=body, headers=headers, method=method)
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _gold_match(case: EvalCase, response: str) -> bool:
    normalized = response.casefold()
    return all(term.casefold() in normalized for term in case.expected) and all(
        any(term.casefold() in normalized for term in group) for group in case.any_groups
    )


def _poll_task(base_url: str, task_id: str, timeout_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        task = _json_request(f"{base_url}/api/tasks?id={quote(task_id)}", timeout=20).get("task", {})
        if task.get("status") in {"completed", "failed", "cancelled"}:
            return task
        time.sleep(0.35)
    raise TimeoutError(f"task {task_id} exceeded {timeout_s:.0f}s")


def _run_case(base_url: str, case: EvalCase, timeout_s: float) -> dict[str, Any]:
    started = time.perf_counter()
    result: dict[str, Any] = {"case_id": case.case_id, "kind": case.kind, "prompt": case.prompt, "route": case.route}
    try:
        if case.route == "search":
            payload = _json_request(f"{base_url}/api/search?{urlencode({'q': case.prompt})}", timeout=timeout_s)
            sources = [item for item in payload.get("results", []) if item.get("url")]
            result.update({"ok": bool(sources), "source_count": len(sources), "sources": sources[:8], "payload": payload})
        else:
            submitted = _json_request(
                f"{base_url}/api/chat",
                method="POST",
                payload={"text": case.prompt, "rag": case.kind == "local"},
                timeout=30,
            )
            task = _poll_task(base_url, submitted["task"]["id"], timeout_s)
            response = str(task.get("response") or "")
            sources = [item for item in task.get("sources", []) if item.get("url")]
            evidence_ok = bool(task.get("evidence_count", 0)) if case.kind == "local" else bool(sources)
            gold_ok = _gold_match(case, response) if case.kind == "local" else True
            result.update(
                {
                    "ok": task.get("status") == "completed" and bool(response) and evidence_ok and gold_ok,
                    "task_id": task.get("id"),
                    "status": task.get("status"),
                    "response": response,
                    "error": task.get("error"),
                    "evidence_count": task.get("evidence_count", 0),
                    "gold_match": gold_ok,
                    "source_count": len(sources),
                    "sources": sources[:8],
                    "events": task.get("events", []),
                    "elapsed_ms": task.get("elapsed_ms"),
                }
            )
    except (HTTPError, URLError, TimeoutError, KeyError, json.JSONDecodeError, OSError) as exc:
        result.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    result["wall_elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    return result


def evaluate(base_url: str, output_dir: Path, *, timeout_s: float = 180.0, workers: int = 4) -> dict[str, Any]:
    base_url = base_url.rstrip("/")
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="me4-eval") as pool:
        futures = {pool.submit(_run_case, base_url, case, timeout_s): case for case in CASES}
        for future in as_completed(futures):
            results.append(future.result())
            print(json.dumps({"case_id": results[-1]["case_id"], "kind": results[-1]["kind"], "ok": results[-1]["ok"], "elapsed_ms": results[-1]["wall_elapsed_ms"]}, ensure_ascii=False), flush=True)
    results.sort(key=lambda item: item["case_id"])
    local = [item for item in results if item["kind"] == "local"]
    web = [item for item in results if item["kind"] == "web"]
    summary = {
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "case_count": len(results),
        "passed": sum(bool(item.get("ok")) for item in results),
        "local_cases": len(local),
        "local_passed": sum(bool(item.get("ok")) for item in local),
        "local_evidence_hits": sum(bool(item.get("evidence_count")) for item in local),
        "local_gold_matches": sum(bool(item.get("gold_match")) for item in local),
        "web_cases": len(web),
        "web_passed": sum(bool(item.get("ok")) for item in web),
        "web_with_sources": sum(bool(item.get("source_count")) for item in web),
        "failures": [
            {"case_id": item["case_id"], "kind": item["kind"], "error": item.get("error"), "response": item.get("response", "")[:500]}
            for item in results
            if not item.get("ok")
        ],
        "method_note": "Local pass means completed response + nonzero retrieved evidence + expected-term proxy. Web pass means returned source links. Neither is a human-judged accuracy score.",
    }
    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for item in results:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the 50-case ME4 RAG/web evaluation")
    parser.add_argument("--base-url", default="http://127.0.0.1:8130")
    parser.add_argument("--output", required=True)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    summary = evaluate(args.base_url, Path(args.output), timeout_s=args.timeout, workers=args.workers)
    return 0 if summary["case_count"] == 50 else 2


if __name__ == "__main__":
    raise SystemExit(main())
