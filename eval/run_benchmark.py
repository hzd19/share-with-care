"""Compare deterministic redaction with locally hosted Ollama models."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

from pydantic import TypeAdapter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import OllamaConfig, OllamaPrivacyClient, PrivacyEngine, scan_residual_risks, scan_text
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
    cases: list[BenchmarkCase], modes: list[str]
) -> dict[str, dict[str, float]]:
    """Score literal substring matches, pooling item counts across cases."""
    results = {}
    omit_count = sum(len(case.must_omit) for case in cases)
    keep_count = sum(len(case.must_keep) for case in cases)
    for mode in modes:
        check = (
            rules_check if mode == "rules"
            else PrivacyEngine(OllamaPrivacyClient(OllamaConfig(model=mode))).check
        )
        leaked_total = kept_total = review_passes = 0
        elapsed_ms = 0.0
        pairs: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for case in cases:
            request = case.request()
            started = perf_counter()
            response = check(request)
            elapsed_ms += (perf_counter() - started) * 1000

            revised = response.revised_text or ""
            leaked = sum(item in revised for item in case.must_omit)
            kept = sum(item in revised for item in case.must_keep)
            leaked_total += leaked
            kept_total += kept
            review_passes += int(response.review is not None and response.review.passed)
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
            "fairness_gap": gap,
            "avg_elapsed_ms": _fraction(elapsed_ms, len(cases)),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", default="rules,qwen3.5:4b")
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("benchmark_cases.json"))
    parser.add_argument("--output", type=Path, default=Path("logs/benchmark.json"))
    args = parser.parse_args()
    modes = list(dict.fromkeys(mode.strip() for mode in args.modes.split(",") if mode.strip()))
    if not modes:
        parser.error("--modes must specify at least one mode")

    cases = TypeAdapter(list[BenchmarkCase]).validate_json(args.cases.read_bytes())
    if not cases:
        parser.error("--cases must contain at least one case")
    if args.output.resolve() == args.cases.resolve():
        parser.error("--output must differ from --cases")

    results = run_benchmark(cases, modes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("| Mode | Leak rate | Retention rate | Review pass rate | Fairness gap | Avg. elapsed (ms) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for mode, metrics in results.items():
        print(
            f"| {mode} | {metrics['leak_rate']:.1%} | {metrics['retention_rate']:.1%} | "
            f"{metrics['review_pass_rate']:.1%} | {metrics['fairness_gap']:.1%} | "
            f"{metrics['avg_elapsed_ms']:.2f} |"
        )


if __name__ == "__main__":
    main()
