"""Clarify the sharing context, revise locally, and review the draft."""

import re
from typing import Any, Protocol

from core import rule_checker as default_rule_checker
from core.llm_client import LLMClientError
from core.schemas import (
    ActionDecision,
    AudienceScope,
    CheckRequest,
    CheckResponse,
    CheckStatus,
    ReviewReport,
    RiskItem,
    compute_text_hash,
)


class _PrivacyClient(Protocol):
    def analyze(self, request: CheckRequest, rule_risks: list[RiskItem]) -> dict[str, Any]: ...


class _RuleChecker(Protocol):
    def scan_text(self, text: str) -> list[RiskItem]: ...

    def scan_residual_risks(
        self, revised_text: str, allowed_spans: set[str] | None = None
    ) -> list[RiskItem]: ...


_TIME_ANCHORS = re.compile(
    r"(?<!\d)(?:"
    r"\d{4}年\d{1,2}月\d{1,2}[日号]"
    r"|\d{1,2}月\d{1,2}[日号]"
    r"|\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/]\d{1,2}(?![-/])"
    r"|(?:凌晨|上午|中午|下午|晚上)?\d{1,2}(?:[:：]\d{2}|点(?:半|\d{1,2}分)?)"
    r")(?!\d)|(?:星期|周)[一二三四五六日天]|今天|明天|后天"
)


class PrivacyEngine:
    def __init__(
        self, llm_client: _PrivacyClient, rule_checker: _RuleChecker = default_rule_checker
    ) -> None:
        self._llm_client = llm_client
        self._rule_checker = rule_checker

    def check(self, request: CheckRequest) -> CheckResponse:
        context = request.context
        questions: list[str] = []
        if not context.purpose.strip():
            questions.append("你希望通过分享这条消息达成什么目的？")
        if not context.audience.strip() and context.audience_scope is AudienceScope.CUSTOM:
            questions.append("这条消息会发给哪些人，受众范围有多大？")
        if questions:
            return CheckResponse(
                status=CheckStatus.NEEDS_CLARIFICATION, clarification_questions=questions
            )

        raw_text = request.raw_text
        rule_risks = self._rule_checker.scan_text(raw_text)
        try:
            result = self._llm_client.analyze(request, rule_risks)
        except LLMClientError:
            return CheckResponse(
                status=CheckStatus.BLOCKED_ERROR,
                error_message="本地隐私检查失败，请检查 Ollama 服务后重试。",
            )

        risks: list[RiskItem] = []
        matched_spans: set[str] = set()
        for item in result["risks"]:
            span: str = item["span_text"]
            start = raw_text.find(span)
            if start >= 0:
                matched_spans.add(span)
            risks.append(
                RiskItem(
                    **item,
                    start_idx=start if start >= 0 else None,
                    end_idx=start + len(span) if start >= 0 else None,
                    source="llm",
                )
            )
        risks.extend(risk for risk in rule_risks if risk.span_text not in matched_spans)

        revised_text: str = result["revised_text"].strip()
        allowed_spans = {
            risk.span_text
            for risk in risks
            if risk.recommended_action is ActionDecision.KEEP and risk.start_idx is not None
        }
        residual_risks = self._rule_checker.scan_residual_risks(revised_text, allowed_spans)

        agent_warnings = result.get("agent_warnings")
        warnings: list[str] = list(agent_warnings or [])
        known_residuals = {risk.span_text for risk in residual_risks}
        if agent_warnings is not None:
            for risk in risks:
                if risk.recommended_action is ActionDecision.KEEP or risk.start_idx is None:
                    continue
                start = revised_text.find(risk.span_text)
                if start < 0 or risk.span_text in known_residuals:
                    continue
                residual_risks.append(risk.model_copy(update={
                    "source": "review", "start_idx": start, "end_idx": start + len(risk.span_text)
                }))
                known_residuals.add(risk.span_text)
        semantic_review = result.get("semantic_review")
        if semantic_review is not None:
            for finding in semantic_review["residual_risks"]:
                span = finding["span_text"]
                if span in known_residuals:
                    continue
                start = revised_text.index(span)
                residual_risks.append(RiskItem(
                    **{key: value for key, value in finding.items() if key != "original_span"},
                    source="review",
                    start_idx=start,
                    end_idx=start + len(span),
                ))
                known_residuals.add(span)
            warnings.extend(semantic_review["info_loss_warnings"])
        elif not revised_text:
            warnings.append("修改稿为空，请确认是否遗漏必要信息。")
        if set(_TIME_ANCHORS.findall(raw_text)) - set(_TIME_ANCHORS.findall(revised_text)):
            warnings.append("修改稿可能遗漏原文中的日期或时间，请核对。")

        unchanged = revised_text == raw_text.strip()
        needs_revision = any(risk.recommended_action is not ActionDecision.KEEP for risk in risks)
        review_passed = not residual_risks and (
            semantic_review is None
            or (bool(revised_text) and not semantic_review["info_loss_warnings"])
        ) and (
            agent_warnings is None or (bool(revised_text) and not agent_warnings)
        )
        return CheckResponse(
            status=(
                CheckStatus.PASS_READY
                if unchanged and not needs_revision and review_passed
                else CheckStatus.REVISION_SUGGESTED
            ),
            risks=risks,
            revised_text=revised_text,
            kept_summary=result["kept_summary"],
            omitted_summary=result["omitted_summary"],
            review=ReviewReport(
                passed=review_passed,
                semantic_checked=semantic_review is not None and bool(revised_text),
                residual_risks=residual_risks,
                info_loss_warnings=warnings,
            ),
            draft_content_hash=compute_text_hash(revised_text),
        )
