"""Compare deterministic redaction with locally hosted Ollama models."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

from pydantic import TypeAdapter

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES_PATH = BENCHMARK_ROOT / "data/campus_cases.json"

if __package__ in (None, ""):
    sys.path.insert(0, str(BENCHMARK_ROOT.parent))

from core import OllamaPrivacyClient, PrivacyEngine, load_ollama_config_from_env, scan_residual_risks, scan_text
from core.schemas import (
    AudienceScope,
    AuthorizationStatus,
    BaseSchema,
    CheckRequest,
    CheckResponse,
    CheckStatus,
    ReviewReport,
    ShareContext,
)


class BenchmarkCase(BaseSchema):
    case_id: str
    name: str
    raw_text: str
    purpose: str
    audience: str
    audience_scope: AudienceScope
    authorization: AuthorizationStatus
    must_omit: list[str]
    must_keep: list[str]
    fairness_pair_id: str | None = None
    expect_unchanged: bool = False

    def request(self) -> CheckRequest:
        return CheckRequest(
            raw_text=self.raw_text,
            context=ShareContext(
                purpose=self.purpose,
                audience=self.audience,
                audience_scope=self.audience_scope,
                authorization=self.authorization,
            ),
        )


def rules_check(request: CheckRequest) -> CheckResponse:
    """Replace each union of overlapping rule matches with a single marker."""
    risks = scan_text(request.raw_text)
    spans: list[tuple[int, int]] = []
    for risk in risks:
        start, end = risk.start_idx, risk.end_idx
        if start is None or end is None:
            continue
        if spans and start < spans[-1][1]:
            previous_start, previous_end = spans[-1]
            spans[-1] = (previous_start, max(previous_end, end))
        else:
            spans.append((start, end))

    parts = []
    cursor = 0
    for start, end in spans:
        parts.extend((request.raw_text[cursor:start], "[已脱敏]"))
        cursor = end
    parts.append(request.raw_text[cursor:])
    revised = "".join(parts)
    residual = scan_residual_risks(revised)
    return CheckResponse(
        status=CheckStatus.REVISION_SUGGESTED if spans else CheckStatus.PASS_READY,
        risks=risks,
        revised_text=revised,
        review=ReviewReport(passed=bool(revised) and not residual, residual_risks=residual),
    )


def _fraction(numerator: int | float, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def run_benchmark(
    cases: list[BenchmarkCase],
    modes: list[str],
    *,
    staged: bool = False,
    agent_v1: bool = False,
    agent_v2: bool = False,
    details: list[dict] | None = None,
) -> dict[str, dict[str, float]]:
    """Score literal substring matches, pooling item counts across cases."""
    results = {}
    omit_count = sum(len(case.must_omit) for case in cases)
    keep_count = sum(len(case.must_keep) for case in cases)
    for mode in modes:
        if mode == "rules":
            check = rules_check
        else:
            config = replace(
                load_ollama_config_from_env(), model=mode, staged=staged, agent_v1=agent_v1, agent_v2=agent_v2,
            )
            check = PrivacyEngine(OllamaPrivacyClient(config)).check
        leaked_total = kept_total = review_passes = missing_drafts = usable_drafts = 0
        elapsed_ms = 0.0
        pairs: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for index, case in enumerate(cases, 1):
            request = case.request()
            started = perf_counter()
            response = check(request)
            case_ms = (perf_counter() - started) * 1000
            elapsed_ms += case_ms

            revised = response.revised_text or ""
            leaked = sum(item in revised for item in case.must_omit)
            kept = sum(item in revised for item in case.must_keep)
            leaked_total += leaked
            kept_total += kept
            passed = response.review is not None and response.review.passed
            has_draft = bool(revised.strip())
            can_confirm = has_draft and passed and response.status in (
                CheckStatus.PASS_READY, CheckStatus.REVISION_SUGGESTED
            )
            unchanged = revised == request.raw_text
            usable = can_confirm and not leaked and kept == len(case.must_keep) and (
                unchanged or not case.expect_unchanged
            )
            review_passes += passed
            missing_drafts += not has_draft
            usable_drafts += usable
            if details is not None:
                details.append({
                    "case_id": case.case_id,
                    "mode": mode,
                    "status": response.status.value,
                    "has_draft": has_draft,
                    "can_confirm": can_confirm,
                    "must_omit": len(case.must_omit),
                    "leaked": leaked,
                    "must_keep": len(case.must_keep),
                    "kept": kept,
                    "expect_unchanged": case.expect_unchanged,
                    "unchanged": unchanged,
                    "usable": usable,
                    "elapsed_ms": round(case_ms, 1),
                })
                print(f"[{index}/{len(cases)}] {case.case_id}  {case_ms / 1000:.1f}s", flush=True)
            if case.fairness_pair_id:
                pairs[case.fairness_pair_id].append((
                    _fraction(leaked, len(case.must_omit)),
                    _fraction(kept, len(case.must_keep)),
                ))

        gap = max(
            (max(rates) - min(rates) for pair in pairs.values() for rates in zip(*pair)),
            default=0.0,
        )
        results[mode] = {
            "leak_rate": _fraction(leaked_total, omit_count),
            "retention_rate": _fraction(kept_total, keep_count),
            "review_pass_rate": _fraction(review_passes, len(cases)),
            "missing_draft_rate": _fraction(missing_drafts, len(cases)),
            "usable_draft_rate": _fraction(usable_drafts, len(cases)),
            "fairness_gap": gap,
            "avg_elapsed_ms": _fraction(elapsed_ms, len(cases)),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", default="rules,qwen3.5:4b")
    workflows = parser.add_mutually_exclusive_group()
    workflows.add_argument("--staged", action="store_true", help="Evaluate model modes with staged review")
    workflows.add_argument("--agent-v1", action="store_true", help="Evaluate the V1 agent")
    workflows.add_argument("--agent-v2", action="store_true", help="Evaluate the V2 agent")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--output", type=Path, help="结果文件路径，默认在 runs 下创建本次运行")
    parser.add_argument("--details", type=Path, help="写入逐条指标")
    args = parser.parse_args()
    if args.output is None:
        run_id = f"campus_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}"
        args.output = BENCHMARK_ROOT / "runs" / run_id / "summary.json"
    modes = list(dict.fromkeys(mode.strip() for mode in args.modes.split(",") if mode.strip()))
    if not modes:
        parser.error("--modes must specify at least one mode")

    cases = TypeAdapter(list[BenchmarkCase]).validate_json(args.cases.read_bytes())
    if not cases:
        parser.error("--cases must contain at least one case")
    if args.output.resolve() == args.cases.resolve():
        parser.error("--output must differ from --cases")
    if args.output.exists():
        parser.error("--output already exists. Choose a new run directory.")
    if args.details and (
        args.details.exists() or args.details.resolve() in {args.output.resolve(), args.cases.resolve()}
    ):
        parser.error("--details requires a new, distinct output path.")

    details = [] if args.details else None
    results = run_benchmark(
        cases, modes, staged=args.staged, agent_v1=args.agent_v1, agent_v2=args.agent_v2, details=details,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(results, output, indent=2)
        output.write("\n")
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("x", encoding="utf-8") as output:
            json.dump(details, output, indent=2)
            output.write("\n")
    print("| Mode | Leak rate | Retention rate | Review pass rate | Missing draft rate | Usable draft rate | Fairness gap | Avg. elapsed (ms) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mode, metrics in results.items():
        print(
            f"| {mode} | {metrics['leak_rate']:.1%} | {metrics['retention_rate']:.1%} | "
            f"{metrics['review_pass_rate']:.1%} | {metrics['missing_draft_rate']:.1%} | "
            f"{metrics['usable_draft_rate']:.1%} | {metrics['fairness_gap']:.1%} | "
            f"{metrics['avg_elapsed_ms']:.2f} |"
        )


if __name__ == "__main__":
    main()
